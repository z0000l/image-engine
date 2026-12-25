"""The graphics card the PyTorch backend runs on: which one, what it can do, how much memory it has left.

An AMD card under ROCm answers to `torch.cuda` like an NVIDIA one; `torch.version.hip` tells them apart.
`AIGC_ENGINE_DEVICE` picks the device (`cuda`, `cuda:1`, `mps`, `cpu`), `AIGC_ENGINE_DTYPE` the type models compute in
(`bfloat16`, `float16`, `float32`)."""

from __future__ import annotations

import gc
import logging
import os
import re
from dataclasses import dataclass
from threading import Thread

import torch

from ..backends import NoDevice
from ..memory import out_of_memory

ENV_DEVICE = "AIGC_ENGINE_DEVICE"
ENV_DTYPE = "AIGC_ENGINE_DTYPE"
MB, GB = 2**20, 2**30
# How long the card may take to answer after a job failed, before it counts as gone.
ANSWER_SECONDS = 60
logger = logging.getLogger(__name__)

# AMD cards before RDNA 3 have no bfloat16 arithmetic (gfx90a, a data centre card, does).
AMD_BEFORE_RDNA3 = ("gfx8", "gfx90", "gfx10")
DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


@dataclass(frozen=True)
class Device:
    vendor: str  # "nvidia", "amd", "apple" or "cpu"
    torch: torch.device
    name: str
    dtype: torch.dtype  # what models compute in
    arch: str = ""  # AMD: the gfx target

    @property
    def backend(self):
        """What the worker says it runs on."""
        return {"nvidia": "cuda", "amd": "rocm", "apple": "mps"}.get(self.vendor, "cpu")

    @property
    def is_cuda(self):
        """The `torch.cuda` interface works: NVIDIA, and AMD under ROCm."""
        return self.torch.type == "cuda"


def _before_rdna3(arch):
    return arch.startswith(AMD_BEFORE_RDNA3) and not arch.startswith("gfx90a")


def _pick(name):
    if name.startswith("cuda") or not name and torch.cuda.is_available():
        if not torch.cuda.is_available():
            raise NoDevice("PyTorch does not see a graphics card (torch.cuda.is_available() is false).")
        device = torch.device(name or f"cuda:{_largest()}")
        properties = torch.cuda.get_device_properties(device)
        if torch.version.hip:
            arch = str(getattr(properties, "gcnArchName", "")).split(":")[0]
            return Device("amd", device, properties.name, torch.float32 if _before_rdna3(arch) else torch.bfloat16, arch)
        # bfloat16 arithmetic came with compute capability 8 (RTX 30). Older cards compute in float32: the weights stay
        # at 8 bits, so it costs time and not much memory, and float16 would overflow in these models.
        return Device("nvidia", device, properties.name, torch.bfloat16 if properties.major >= 8 else torch.float32)
    if name == "mps":
        return Device("apple", torch.device("mps"), "Apple", torch.bfloat16)
    if name == "cpu":
        return Device("cpu", torch.device("cpu"), "CPU", torch.float32)
    raise NoDevice("No NVIDIA or AMD graphics card that PyTorch can use was found.")


def _built_for(properties, built):
    """Whether this PyTorch has code for the card: AMD's by its architecture; NVIDIA's when it was built for the card's
    generation or an earlier one of the same major number."""
    if torch.version.hip:
        return str(getattr(properties, "gcnArchName", "")).split(":")[0] in built
    made = (re.fullmatch(r"sm_(\d+)(\d)\w?", arch) for arch in built)
    return any(int(m[1]) == properties.major and int(m[2]) <= getattr(properties, "minor", 0) for m in made if m)


def _largest():
    """The card with the most memory among those this PyTorch was built for (`tools/install_pc.py` judges by the same
    rule). Graphics inside a processor, which may be listed first and count the computer's memory as theirs, only where
    there is no card."""
    built = torch.cuda.get_arch_list()

    def rank(i):
        properties = torch.cuda.get_device_properties(i)
        return (not built or _built_for(properties, built), not getattr(properties, "is_integrated", False),
                properties.total_memory)

    return max(range(torch.cuda.device_count()), key=rank)


_current = None


def current() -> Device:
    """The device of this process, picked once."""
    global _current
    if _current is None:
        try:
            picked = _pick(os.environ.get(ENV_DEVICE, "").strip().lower())
        except RuntimeError as error:  # a driver that does not start the card
            if isinstance(error, NoDevice) or out_of_memory(error):
                raise
            first = (str(error).splitlines() or [type(error).__name__])[0]
            raise NoDevice(f"The graphics card cannot be used: {first}") from error
        wanted = os.environ.get(ENV_DTYPE, "").strip().lower()
        if wanted:
            if wanted not in DTYPES:
                raise ValueError(f"{ENV_DTYPE} must be one of {', '.join(DTYPES)}: {wanted!r}")
            picked = Device(picked.vendor, picked.torch, picked.name, DTYPES[wanted], picked.arch)
        if picked.vendor == "amd" and not _before_rdna3(picked.arch):
            # MIOpen compiles a kernel for every new convolution size, minutes on a first picture, and needs far more
            # memory in the VAE; PyTorch's own convolutions do without both. ComfyUI switches it off for the same cards
            # and leaves it on for older ones.
            torch.backends.cudnn.enabled = False
        logger.info("device=%s vendor=%s arch=%s dtype=%s torch=%s", picked.name, picked.vendor, picked.arch or "-",
                    str(picked.dtype).removeprefix("torch."), torch.__version__)
        _current = picked
    return _current


def use(device: Device | str | None):
    """Runs on `device` (or the one of that name) from now on, for tests; None: picked again at the next `current()`."""
    global _current
    _current = _pick(device) if isinstance(device, str) else device


def lost(seconds=ANSWER_SECONDS) -> bool:
    """Whether the card this process has used no longer does what it is given. An illegal address, a launch that timed
    out or a driver reset leave CUDA broken in a process for good (NVIDIA: the process has to be started again), so this
    is asked after a job failed. A card that is only full is not lost; one that does not answer in `seconds` is."""
    device = _current
    if device is None or not device.is_cuda or not torch.cuda.is_initialized():
        return False
    answers = []

    def ask():
        try:
            one = torch.ones(1, device=device.torch) + 1
            synchronize(device)
            answers.append(one.item() == 2)
        except Exception as error:  # noqa: BLE001 - whatever it is
            answers.append(out_of_memory(error))

    thread = Thread(target=ask, name="is the card there", daemon=True)
    thread.start()
    thread.join(seconds)
    return not (answers and answers[0])


def free_bytes(device: Device | None = None) -> int | None:
    """How much more this process can put on the card: what the card has left plus what PyTorch holds unused. None
    where it cannot be told (Apple, CPU)."""
    device = device or current()
    if not device.is_cuda:
        return None
    free, _ = torch.cuda.mem_get_info(device.torch)
    return free + torch.cuda.memory_reserved(device.torch) - torch.cuda.memory_allocated(device.torch)


def total_bytes(device: Device | None = None) -> int | None:
    device = device or current()
    return torch.cuda.get_device_properties(device.torch).total_memory if device.is_cuda else None


def synchronize(device: Device | None = None):
    """Waits until the card has done what it was given, so a step's time and a cancel are real."""
    device = device or current()
    if device.is_cuda:
        torch.cuda.synchronize(device.torch)
    elif device.torch.type == "mps":
        torch.mps.synchronize()


def empty_cache(device: Device | None = None):
    """Gives memory no tensor uses any more back to the system."""
    gc.collect()
    device = device or current()
    if device.is_cuda:
        torch.cuda.empty_cache()
    elif device.torch.type == "mps":
        torch.mps.empty_cache()


def pin(address, size) -> bool:
    """Lets the card read `size` bytes of the computer's memory by itself; whether the system allowed it."""
    portable = 1
    try:
        with torch.cuda.device(current().torch):  # by itself it would be the first card, and start that one up
            if int(torch.cuda.cudart().cudaHostRegister(address, size, portable)) == 0:
                return True
        # The refusal may come up once more, with the next thing the card is given.
        torch.zeros(1, device=current().torch)
        synchronize()
    except (AttributeError, RuntimeError) as error:
        logger.info("no pinned memory: %s", str(error).split("\n")[0])
    return False


def unpin(address):
    try:
        synchronize()  # the card may still be reading it
    except RuntimeError:
        pass  # it reads nothing any more, and the memory has to be let go of all the same
    try:
        with torch.cuda.device(current().torch):
            torch.cuda.cudart().cudaHostUnregister(address)
    except (AttributeError, RuntimeError) as error:
        logger.warning("memory stays pinned: %s", str(error).split("\n")[0])


CARD_OUT_OF_MEMORY = ("out of memory", "hip_error_outofmemory", "cublas_status_alloc_failed",
                      "cudnn_status_alloc_failed", "cudnn_status_not_enough_memory")


def is_out_of_memory(error) -> bool:
    """Whether `error` is the card running out of memory (ROCm and Windows drivers also raise a plain RuntimeError)."""
    if isinstance(error, torch.OutOfMemoryError):
        return True
    text = str(error).lower()
    return isinstance(error, RuntimeError) and any(words in text for words in CARD_OUT_OF_MEMORY)
