"""Models written by another library (transformers), with the weights of an MLX checkpoint."""

import threading
from contextlib import contextmanager
from functools import partial

import torch.nn.functional as F
from torch import nn

from .checkpoint import BadCheckpoint
from .layers import convolved, dequantized


@contextmanager
def without_weights():
    """Modules made in here have their parameters on the meta device, which takes neither memory nor time; their
    buffers (tables they work out themselves) are real. Modules another thread makes meanwhile are left alone."""
    register, mine = nn.Module.register_parameter, threading.get_ident()

    def empty(module, name, parameter):
        register(module, name, parameter)
        if parameter is not None and threading.get_ident() == mine:
            module._parameters[name] = nn.Parameter(parameter.to("meta"), requires_grad=False)

    nn.Module.register_parameter = empty
    try:
        yield
    finally:
        nn.Module.register_parameter = register


class PackedLinear(nn.Module):
    """A linear layer whose weight stays at 8 bits."""

    def __init__(self, codes, scales, biases, bias):
        super().__init__()
        self.out_features, self.in_features = codes.shape
        for name, tensor in (("codes", codes), ("scales", scales), ("biases", biases), ("bias", bias)):
            self.register_buffer(name, tensor)

    @property
    def weight(self):
        return dequantized(self.codes, self.scales, self.biases, self.scales.dtype)

    def forward(self, x):
        return F.linear(x, dequantized(self.codes, self.scales, self.biases, x.dtype),
                        None if self.bias is None else self.bias.to(x.dtype))


class PackedEmbedding(nn.Module):
    def __init__(self, codes, scales, biases):
        super().__init__()
        for name, tensor in (("codes", codes), ("scales", scales), ("biases", biases)):
            self.register_buffer(name, tensor)

    def forward(self, ids):
        rows = ids.reshape(-1)
        out = dequantized(self.codes[rows], self.scales[rows], self.biases[rows], self.scales.dtype)
        return out.reshape(*ids.shape, -1)


def fill(module, shards):
    """Gives `module` (made in `without_weights`) its weights, which `shards` has under the same names, laid out as
    MLX has them; and the tables that belong to them (a persistent buffer: random until it is filled)."""
    missing = []
    for path, layer in list(module.named_modules()):
        packed = None
        for name, table in layer._buffers.items():
            if table is None or name in layer._non_persistent_buffers_set:
                continue
            stored = f"{path}.{name}" if path else name
            if stored not in shards:
                missing.append(stored)
            elif shards.entries[stored].shape != table.shape:
                raise BadCheckpoint(f"{stored} is {shards.entries[stored].shape} and not {tuple(table.shape)}.")
            else:
                layer._buffers[name] = shards.read(stored).to(table.dtype)
        for name, parameter in list(layer._parameters.items()):
            if parameter is None or packed is not None and name == "bias":
                continue
            stored = f"{path}.{name}" if path else name
            if stored not in shards:
                missing.append(stored)
                continue
            if shards.entries[stored].packed:
                base = stored.removesuffix("weight")
                parts = [shards.read(base + part) for part in ("weight", "scales", "biases")]
                if isinstance(layer, nn.Linear):
                    packed = PackedLinear(*parts, shards.read(base + "bias") if layer.bias is not None else None)
                elif isinstance(layer, nn.Embedding):
                    packed = PackedEmbedding(*parts)
                else:
                    raise BadCheckpoint(f"{stored} is at 8 bits in a {type(layer).__name__}.")
                shape = parts[0].shape
            else:
                tensor = shards.read(stored)
                if name == "weight" and isinstance(layer, nn.ConvTranspose2d):
                    tensor = tensor.permute(3, 0, 1, 2).contiguous()
                elif name == "weight" and isinstance(layer, nn.Conv2d):
                    tensor = tensor.permute(0, 3, 1, 2).contiguous()
                shape = tensor.shape
                layer._parameters[name] = nn.Parameter(tensor, requires_grad=False)
            if shape != parameter.shape:
                raise BadCheckpoint(f"{stored} is {tuple(shape)} and not {tuple(parameter.shape)}.")
        if packed is not None:
            parent, _, name = path.rpartition(".")
            setattr(module.get_submodule(parent), name, packed)
    if missing:
        raise BadCheckpoint(f"{shards.path.name} has no {', '.join(missing[:4])} ({len(missing)} missing).")
    return module.eval()


def _convolve(layer, x):
    padding = layer.padding[0]
    if layer.padding_mode != "zeros":
        x, padding = F.pad(x, layer._reversed_padding_repeated_twice, mode=layer.padding_mode), 0
    return convolved(x, layer.weight, layer.bias, layer.stride[0], padding, layer.groups)


def sparing(module):
    """The same module, its convolutions done as the engine's own are (`layers.convolved`)."""
    for layer in module.modules():
        if type(layer) is nn.Conv2d and max(layer.kernel_size) > 1:
            if layer.dilation != (1, 1) or len(set(layer.stride)) > 1 or len(set(layer.padding)) > 1:
                raise ValueError(f"{layer} is no convolution `convolved` does.")
            layer.forward = partial(_convolve, layer)
    return module
