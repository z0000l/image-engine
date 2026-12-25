"""Where a model's weights are: on the card as far as they fit, the rest in the computer's memory.

A model is a chain of blocks. The blocks that do not fit beside the work itself wait in the computer's memory and are
brought over, one at a time, for the moment they run; the card needs room for one of them. An 8 GB card runs models of
9 GB this way, slower by the time their bytes take over the bus. Weights never change, so making room on the card is
only letting go of them: they are read again from the file, which the system still has in its cache.

`Keeper` holds the models a job uses: what was used last stays on the card while there is room, and goes first when
another needs it."""

from __future__ import annotations

import logging
import math
import os
import sys
import weakref

import torch

from ..backends import NoDevice
from ..memory import unified_memory_bytes
from . import device as devices
from .checkpoint import BadCheckpoint
from .layers import Conv, Embedding, Linear, Stored

logger = logging.getLogger(__name__)
# Tensors start at multiples of this in a block's memory.
ALIGN = 64
# Left free beside everything else: the desktop's own needs come and go, and PyTorch's blocks do not fill up exactly.
# More on Windows, which does not refuse what no longer fits but moves it out to the computer's memory, and all crawls.
MARGIN = (768 if sys.platform == "win32" else 512) * devices.MB
# The most of the computer's memory that is pinned: Windows allows about half, and nothing else can use it meanwhile.
PINNED_SHARE = 0.4
# Smaller pieces are not worth pinning, and may share a page with one that is pinned already, which is refused.
PINNED_LEAST = devices.MB
# `AIGC_ENGINE_VRAM_GB`: use no more of the card than this.
ENV_LIMIT = "AIGC_ENGINE_VRAM_GB"


class FromFile:
    """A tensor of `shards`, read when it is needed. `turn`: its axes in another order. `rows`: only these rows (start,
    stop). `dtype`: another type than the file's."""

    def __init__(self, shards, key, turn=None, rows=None, dtype=None):
        self.shards, self.key, self.turn, self.stored = shards, key, turn, shards.entries[key].dtype
        shape = shards.entries[key].shape
        self.width = math.prod(shape[1:]) * self.stored.itemsize
        self.first, stop = rows or (0, shape[0] if shape else 1)
        shape = (stop - self.first, *shape[1:]) if shape else shape
        self.shape = shape if turn is None else tuple(shape[axis] for axis in turn)
        self.dtype = dtype or self.stored
        self.read_shape = shape
        self.bytes = math.prod(shape) * self.dtype.itemsize

    def write(self, target):
        """Its bytes into `target`, ordinary memory of their number."""
        start = self.first * self.width
        if self.turn is None and self.dtype == self.stored:
            self.shards.read_into(self.key, target.numpy(), start)
            return
        raw = torch.empty(math.prod(self.read_shape) * self.stored.itemsize, dtype=torch.uint8)
        self.shards.read_into(self.key, raw.numpy(), start)
        tensor = raw.view(self.stored).reshape(self.read_shape).to(self.dtype)
        target.copy_(_bytes(tensor if self.turn is None else tensor.permute(self.turn)))


class FromMemory:
    def __init__(self, tensor):
        self.raw = _bytes(tensor.detach())
        self.dtype, self.shape, self.bytes = tensor.dtype, tuple(tensor.shape), self.raw.numel()

    def write(self, target):
        target.copy_(self.raw)


def _bytes(tensor):
    return tensor.contiguous().reshape(-1).view(torch.uint8)


class _Pack:
    """The tensors of one block, side by side in one piece of memory."""

    def __init__(self, sources):
        self.parts, self.bytes = [], 0
        for layer, name, source in sources:
            self.parts.append((layer, name, source, self.bytes))
            self.bytes += (source.bytes + ALIGN - 1) // ALIGN * ALIGN
        self.place = None  # "card", "computer" or None
        self.waiting = None  # the block's bytes in the computer's memory

    def fill(self, memory):
        for _, _, source, start in self.parts:
            if source.bytes:
                source.write(memory[start:start + source.bytes])

    def show(self, memory):
        """The layers' tensors as views of `memory`; None: gone."""
        for layer, name, source, start in self.parts:
            layer._buffers[name] = None if memory is None else (
                memory[start:start + source.bytes].view(source.dtype).reshape(source.shape))


def _named_layers(module):
    return [(path, layer) for path, layer in module.named_modules() if isinstance(layer, Stored)]


def _without_ones(shape):
    return [size for size in shape if size != 1]


def _expected(layer):
    """(name, whether it must be there) of the tensors a layer reads from a checkpoint."""
    if isinstance(layer, (Linear, Conv)):
        return (("weight", True), *((("bias", True),) if layer.has_bias else ()))
    if hasattr(layer, "affine"):
        return (("weight", layer.affine), *((("bias", True),) if layer.has_bias else ()))
    return tuple((name, True) for name in layer._buffers)


class Model:
    """A module whose tensors live in `shards`. `blocks`: the parts, in the order they run, that may wait in the
    computer's memory; each must be used by calling it. `mlx`: convolution weights are laid out as MLX has them.
    `key`: the checkpoint's name of a layer's tensor, given the module's (None: the same)."""

    def __init__(self, name, module, shards, blocks=(), mlx=True, key=None):
        self.name, self.module, self.shards = name, module.eval(), shards
        self.blocks = list(blocks)
        self._sources = self._find(mlx, key or (lambda path: path))
        self.packs = self._packed()
        # What it was last given room for beside itself, and how much more than reckoned it turned out to need.
        self.work, self.extra = 0, 0
        self._staging = None
        for block, pack in zip(self.blocks, self.packs[1:]):
            block.register_forward_pre_hook(self._bring(pack))
            block.register_forward_hook(self._drop(pack), always_call=True)

    # MARK: what there is

    def _find(self, mlx, key):
        sources, missing = [], []
        for path, layer in _named_layers(self.module):
            if isinstance(layer, Embedding):
                missing += self._embedding(path, layer, key)
                continue
            for name, needed in _expected(layer):
                stored = key(f"{path}.{name}" if path else name)
                if stored not in self.shards:
                    if needed:
                        missing.append(stored)
                    continue
                turn = None
                if name == "weight" and isinstance(layer, Conv) and mlx:
                    turn = (0, layer.dims + 1, *range(1, layer.dims + 1))
                source = FromFile(self.shards, stored, turn)
                shape = tuple(layer.shape[:1] if name == "bias" else layer.shape)
                if _without_ones(source.shape) == _without_ones(shape):
                    source.shape = shape
                if source.shape != shape:
                    raise BadCheckpoint(f"{stored} is {source.shape} and not {shape}.")
                sources.append((layer, name, source))
                if name == "weight" and self.shards.entries[stored].packed:
                    for extra in ("scales", "biases"):
                        sources.append((layer, extra, FromFile(self.shards, key(f"{path}.{extra}"))))
        if missing:
            shown = ", ".join(missing[:4]) + (f" and {len(missing) - 4} more" if len(missing) > 4 else "")
            raise BadCheckpoint(f"{self.shards.path.name} has no {shown}.")
        return sources

    def _embedding(self, path, layer, key):
        """An embedding stays in the file: only the rows of a text's words are read."""
        names = {name: key(f"{path}.{name}") for name in ("weight", "scales", "biases")}
        if names["weight"] not in self.shards:
            return [names["weight"]]
        entry = self.shards.entries[names["weight"]]
        if entry.shape != tuple(layer.shape):
            raise BadCheckpoint(f"{names['weight']} is {entry.shape} and not {tuple(layer.shape)}.")
        layer.read_rows = lambda indices: {name: self.shards.rows(stored, indices) for name, stored in names.items()
                                           if name == "weight" or entry.packed}
        return []

    def _packed(self):
        inside = {id(layer): index for index, block in enumerate(self.blocks, 1) for _, layer in _named_layers(block)}
        groups = [[] for _ in range(len(self.blocks) + 1)]
        for layer, name, source in self._sources:
            groups[inside.get(id(layer), 0)].append((layer, name, source))
        return [_Pack(group) for group in groups]

    def linear_layers(self):
        """{path: layer} of what an adapter can go beside."""
        return {path: layer for path, layer in _named_layers(self.module) if isinstance(layer, Linear)}

    def add(self, adapters):
        """Puts `adapters` (each the path of a linear layer, a LoRA or LoKr, and where its tensors come from) beside
        their layers."""
        self.release()
        layers = dict(self.module.named_modules())
        for path, adapter, sources in adapters:
            layers[path].adapters.append(adapter)
            self._sources += [(adapter, name, source) for name, source in sources.items()]
        for pack, renewed in zip(self.packs, self._packed()):  # the blocks' hooks know the packs they were made with
            pack.parts, pack.bytes = renewed.parts, renewed.bytes

    @property
    def bytes(self):
        return sum(pack.bytes for pack in self.packs)

    @property
    def least(self):
        """What must be on the card for the model to run at all, beside one block at a time."""
        return self.packs[0].bytes

    @property
    def on_card(self):
        return sum(pack.bytes for pack in self.packs if pack.place == "card")

    @property
    def waiting(self):
        """How many blocks are brought over each time they run."""
        return sum(pack.place == "computer" for pack in self.packs)

    # MARK: moving

    def place(self, room):
        """Puts the weights in: up to `room` bytes of them on the card, the blocks beyond that in the computer's
        memory. What is not in a block is always on the card. Whatever a failure left undone, the next call does."""
        room -= self.packs[0].bytes
        largest = max((pack.bytes for pack in self.packs[1:]), default=0)
        fits, left = [True], room
        whole = sum(pack.bytes for pack in self.packs[1:]) <= room
        if not whole:
            left -= largest  # one block at a time passes through
        for pack in self.packs[1:]:
            fits.append(whole or pack.bytes <= left)
            left -= pack.bytes if fits[-1] and not whole else 0
        for pack, stays in zip(self.packs, fits):  # letting go first makes the room the others need
            if pack.place == "card" and not stays:
                self._let_go(pack)
        try:
            for pack, stays in zip(self.packs, fits):
                if stays and pack.place != "card":
                    self._to_card(pack)
                elif not stays and pack.place is None:
                    self._to_computer(pack)
        finally:
            self._staging = None

    def _to_card(self, pack):
        device = devices.current()
        if pack.waiting is not None:
            memory = pack.waiting
        elif device.torch.type == "cpu":
            memory = torch.empty(pack.bytes, dtype=torch.uint8)
            pack.fill(memory)
        else:
            if self._staging is None or self._staging.numel() < pack.bytes:
                self._staging = _host_memory(max(p.bytes for p in self.packs[1:]) if pack is not self.packs[0]
                                             and len(self.packs) > 1 else pack.bytes)
            memory = self._staging[:pack.bytes]
            pack.fill(memory)
        pack.show(memory.to(device.torch))
        pack.place, pack.waiting = "card", None

    def _to_computer(self, pack):
        memory = _host_memory(pack.bytes)
        pack.fill(memory)
        pack.place, pack.waiting = "computer", memory

    def _let_go(self, pack):
        pack.show(None)
        pack.place, pack.waiting = None, None

    def release(self):
        for pack in self.packs:
            self._let_go(pack)

    @staticmethod
    def _bring(pack):
        def bring(_module, _arguments):
            if pack.place == "computer":
                pack.show(pack.waiting.to(devices.current().torch, non_blocking=True))
            elif pack.place is None:
                raise RuntimeError("A model was run before its weights were placed.")
        return bring

    @staticmethod
    def _drop(pack):
        def drop(_module, _arguments, _output):
            if pack.place == "computer":
                # The card works through what it was given in order, so memory let go of here is used again only after
                # the block's own work is done.
                pack.show(None)
        return drop


class Whole:
    """A small model of another library that is on the card as a whole or not at all."""

    blocks, waiting = (), 0

    def __init__(self, name, module):
        self.name, self.module = name, module.eval()
        self.bytes = self.least = sum(tensor.nbytes for tensor in (*module.parameters(), *module.buffers()))
        self.on_card = self.work = self.extra = 0

    def place(self, _room):
        if not self.on_card:
            self.on_card = self.bytes
            try:
                self.module.to(devices.current().torch)
            except RuntimeError:
                self.release()  # a part of it may be there
                raise

    def release(self):
        """Back to the computer's memory, from where it is on the card again in a moment."""
        if self.on_card:
            self.module.to("cpu")
            self.on_card = 0


def _host_memory(size):
    """Memory the card can read by itself (pinned) as far as the system gives it, else ordinary memory. Pinned here and
    not by PyTorch, which rounds each piece up to a power of two and keeps what is let go of."""
    memory = torch.empty(size, dtype=torch.uint8)
    if size >= PINNED_LEAST and devices.current().is_cuda:
        _pin(memory)
    return memory


_pinned = 0


def _pin(memory):
    global _pinned
    address, size, there = memory.data_ptr(), memory.numel(), unified_memory_bytes()
    if there is not None and _pinned + size > there * PINNED_SHARE:
        return
    if not devices.pin(address, size):
        logger.info("no pinned memory for %d MB", size // devices.MB)
        return
    _pinned += size
    weakref.finalize(memory, _unpin, address, size).atexit = False


def _unpin(address, size):
    global _pinned
    devices.unpin(address)
    _pinned -= size


def visit(module, work, function):
    """`function(device)` with `module`, a small network, on the card for just that long, if it fits there with `work`
    bytes beside it as things are: nothing makes way. None when it did not run."""
    try:
        device = devices.current()
    except NoDevice:
        return None
    free, size = shared().free(), sum(tensor.nbytes for tensor in (*module.parameters(), *module.buffers()))
    if device.vendor == "cpu" or free is not None and free < size + work + MARGIN:
        return None
    try:
        module.to(device.torch)
        return function(device.torch)
    except RuntimeError as error:
        logger.warning("not done on the card: %s", str(error).split("\n")[0])
        return None
    finally:
        module.to("cpu")
        devices.empty_cache(device)


def _limit():
    value = os.environ.get(ENV_LIMIT, "").strip()
    return float(value) * devices.GB if value else None


NOT_READY = -1  # `work` of a model that has to be placed before it runs


class Keeper:
    """The models of a job and the room they share."""

    def __init__(self):
        self.models = []  # those with weights in memory, the one used last at the end

    def free(self):
        """How much more fits on the card. None: nobody can tell, and there is no limit."""
        free, limit = devices.free_bytes(), _limit()
        if limit is not None:
            allowed = limit - sum(model.on_card for model in self.models)
            return allowed if free is None else min(free, allowed)
        return free

    def spare(self, model):
        """How much work has room beside all of `model`, were it alone on the card. None: nobody can tell."""
        free = self.free()
        if free is None:
            return None
        return free + sum(each.on_card for each in self.models) - model.bytes - model.extra - MARGIN

    def use(self, model, work):
        """Gets `model` ready to run beside `work` bytes of its own results. Others make room when it takes that."""
        if self.models and model is self.models[-1] and work <= model.work:
            return
        if model in self.models:
            self.models.remove(model)
        self.models.append(model)
        model.work = NOT_READY  # as long as it is not in place, and after a failure on the way there
        if self.free() is None:
            model.place(math.inf)
            model.work = work
            return
        wanted = model.bytes - model.on_card + work + MARGIN
        for other in self.models[:-1]:
            if self.free() >= wanted:
                break
            self.release(other)
        model.place(self.free() + model.on_card - work - MARGIN)
        model.work = work
        logger.info("%s: %d MB, %d of %d blocks brought over as they run", model.name, model.bytes // devices.MB,
                    model.waiting, len(model.blocks))

    def run(self, model, work, function):
        """`function()` with `model` in place. When the card runs out of memory all the same, once more without the
        other models on it, then with less and less of this one, down to one block at a time."""
        extra = model.extra
        while True:
            try:
                self.use(model, work + model.extra)
                return function()
            except RuntimeError as error:
                others, movable = self.models[:-1], model.on_card - model.least
                if not devices.is_out_of_memory(error) or self.free() is None or not others and movable <= 0:
                    model.extra = extra  # what did not fit even so says nothing about the next job
                    raise
            # Out here the error, and with it every tensor of the failed run, is gone.
            if others:
                logger.warning("out of memory with %s; the other models make room", model.name)
                for other in others:
                    self.release(other)
            else:
                more = max(devices.GB, movable // 3)
                logger.warning("out of memory with %s; %d MB less of it on the card", model.name, more // devices.MB)
                model.extra += more
            model.work = NOT_READY
            devices.empty_cache()

    def release(self, model=None):
        """Lets go of one model's weights, or of all."""
        for each in list(self.models) if model is None else [model]:
            each.release()
            if each in self.models:
                self.models.remove(each)
        devices.empty_cache()


_shared = Keeper()


def shared():
    """The keeper of everything this process has on the card."""
    return _shared
