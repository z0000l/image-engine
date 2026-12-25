"""The layers every model here is built from.

Weights stay as the checkpoint has them, at 8 bits (MLX's affine quantisation: each group of columns of a row has a
scale and an offset), and are written out to the computing type only for the moment a layer uses them. So a model takes
the memory of its file and no quantisation library is needed, which there is none of that runs on both kinds of card."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

# A weight is written out this many numbers at a time, so the float32 step between takes 64 MB and not four times the
# layer.
_AT_ONCE = 1 << 24
# At most about this many bytes of windows at once in a convolution that writes them out.
WINDOWS = 512 * 2**20


def dequantized(weight, scales, biases, dtype):
    """The matrix that `weight` (uint8, rows × columns) with `scales` and `biases` (rows × groups) stands for. Worked
    out in float32 and rounded once: done in bfloat16 it would be rounded twice, by up to half a quantisation step."""
    rows, columns = weight.shape
    groups = scales.shape[1]
    out = torch.empty((rows, columns), dtype=dtype, device=weight.device)
    step = max(1, _AT_ONCE // columns)
    for start in range(0, rows, step):
        part = weight[start:start + step].reshape(-1, groups, columns // groups).to(torch.float32)
        part.mul_(scales[start:start + step, :, None].to(torch.float32))
        part.add_(biases[start:start + step, :, None].to(torch.float32))
        out[start:start + step] = part.reshape(-1, columns)
    return out


class Stored(nn.Module):
    """A layer whose tensors are buffers that come and go (`residency`): None while they are not in memory."""

    def _tensors(self, *names):
        for name in names:
            self.register_buffer(name, None)


class Linear(Stored):
    """A linear layer, its weight whole or at 8 bits, with any number of LoRAs beside it (never merged into it: most of
    a step LoRA's change is smaller than half a step of the weight it would be added to)."""

    def __init__(self, inputs, outputs, bias=True):
        super().__init__()
        self.shape = (outputs, inputs)
        self.has_bias = bias
        self._tensors("weight", "scales", "biases", "bias")
        self.adapters = nn.ModuleList()

    def dense(self, dtype):
        if self.scales is None:
            return self.weight.to(dtype)
        return dequantized(self.weight, self.scales, self.biases, dtype)

    def forward(self, x):
        out = F.linear(x, self.dense(x.dtype), None if self.bias is None else self.bias.to(x.dtype))
        for adapter in self.adapters:
            out = out + adapter(x)
        return out


class Embedding(Stored):
    """The rows of the words asked for, read from the file as they are needed (`residency`): the whole table is a GB."""

    def __init__(self, count, size):
        super().__init__()
        self.shape = (count, size)
        self.read_rows = None

    def forward(self, ids, dtype, device):
        """`ids`: a list of numbers. Gives (1, their number, size)."""
        order = {token: place for place, token in enumerate(dict.fromkeys(ids))}
        rows = {name: tensor.to(device) for name, tensor in self.read_rows(list(order)).items()}
        table = rows["weight"].to(dtype) if "scales" not in rows else dequantized(**rows, dtype=dtype)
        return table[torch.tensor([order[token] for token in ids], device=device)][None]


def written_out(x):
    """Whether a convolution of `x` is PyTorch's own, which first writes out the window around every pixel, nine times
    the picture for 3×3: on the AMD cards where MIOpen is switched off (`device`)."""
    return x.is_cuda and not torch.backends.cudnn.enabled


def convolved(x, weight, bias=None, stride=1, padding=0, groups=1):
    """A 2D convolution, padded with zeros by `padding` on all sides."""
    if not written_out(x) or max(weight.shape[2:]) == 1:
        return F.conv2d(x, weight, bias, stride, padding, groups=groups)
    window = x.shape[1] * weight.shape[2] * weight.shape[3] * x.shape[3] * x.dtype.itemsize * x.shape[0]
    return convolved_in_rows(x, weight, bias, stride, padding, groups, max(16, WINDOWS // window))


def convolved_in_rows(x, weight, bias, stride, padding, groups, rows):
    """`convolved`, `rows` rows of the result at a time."""
    height, kernel = x.shape[2], weight.shape[2]
    total = (height + 2 * padding - kernel) // stride + 1
    out = None
    for start in range(0, total, rows):
        stop = min(start + rows, total)
        first, last = start * stride - padding, (stop - 1) * stride - padding + kernel
        part = F.pad(x[:, :, max(first, 0):min(last, height)],
                     (padding, padding, max(-first, 0), max(last - height, 0)))
        part = F.conv2d(part, weight, bias, stride, groups=groups)
        if out is None:
            out = torch.empty((*part.shape[:2], total, part.shape[3]), dtype=part.dtype, device=part.device)
        out[:, :, start:stop] = part
    return out


class Conv(Stored):
    """A 2D or 3D convolution, padded with zeros by `padding` on all sides."""

    def __init__(self, inputs, outputs, kernel, stride=1, padding=0, bias=True, groups=1, dims=2):
        super().__init__()
        kernel = (kernel,) * dims if isinstance(kernel, int) else tuple(kernel)
        self.shape = (outputs, inputs // groups, *kernel)
        self.stride, self.padding, self.groups, self.dims = stride, padding, groups, dims
        self.has_bias = bias
        self._tensors("weight", "bias")

    def forward(self, x):
        weight, bias = self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype)
        if self.dims == 3:
            return F.conv3d(x, weight, bias, self.stride, self.padding, groups=self.groups)
        return convolved(x, weight, bias, self.stride, self.padding, self.groups)


class GroupNorm(Stored):
    """Worked out in float32, given back in the input's type."""

    def __init__(self, groups, channels, eps=1e-6):
        super().__init__()
        self.groups, self.eps, self.shape = groups, eps, (channels,)
        self._tensors("weight", "bias")

    def forward(self, x):
        return F.group_norm(x.float(), self.groups, self.weight.float(), self.bias.float(), self.eps).to(x.dtype)


class LayerNorm(Stored):
    def __init__(self, size, eps=1e-6, affine=True, bias=True):
        super().__init__()
        self.shape, self.eps, self.affine, self.has_bias = (size,), eps, affine, affine and bias
        self._tensors("weight", "bias")

    def forward(self, x):
        weight = None if self.weight is None else self.weight.float()
        bias = None if self.bias is None else self.bias.float()
        return F.layer_norm(x.float(), self.shape, weight, bias, self.eps).to(x.dtype)


def rms_normed(x, eps):
    """`x` in float32 over the root of its mean square along the last axis."""
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


class RMSNorm(Stored):
    """`offset`: the checkpoint has the scale as its distance from one (Qwen3.5)."""

    def __init__(self, size, eps=1e-6, offset=False):
        super().__init__()
        self.shape, self.eps, self.offset = (size,), eps, offset
        self._tensors("weight")

    def forward(self, x):
        weight = self.weight.float()
        return (rms_normed(x, self.eps) * (1 + weight if self.offset else weight)).to(x.dtype)


class LoRA(Stored):
    """x·down·up·scale, with `down` (rank, inputs) and `up` (outputs, rank) as the files have them."""

    def __init__(self, scale):
        super().__init__()
        self.scale = scale
        self._tensors("down", "up")

    def forward(self, x):
        return F.linear(F.linear(x, self.down.to(x.dtype)), self.up.to(x.dtype)) * self.scale


class LoKr(Stored):
    """The change kron(w1, w2)·scale without writing it out. `rows`: only these of its output rows, for one of q, k
    and v out of a change of all three together."""

    def __init__(self, scale, rows=None):
        super().__init__()
        self.scale, self.rows = scale, rows or slice(None)
        self._tensors("w1", "w2")

    def forward(self, x):
        w1, w2 = self.w1.to(x.dtype), self.w2.to(x.dtype)
        parts = x.reshape(*x.shape[:-1], w1.shape[1], w2.shape[1])
        out = torch.matmul(w1, torch.matmul(parts, w2.T))
        return out.reshape(*x.shape[:-1], -1)[..., self.rows] * self.scale
