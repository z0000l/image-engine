"""Scaled dot product attention that never needs more memory than the card has.

With a fused kernel (NVIDIA; AMD RDNA 3 and later through AOTriton) attention takes next to no memory. Without one
PyTorch writes out the whole score matrix: at a megapixel with a reference that is several GB, the reason an RX 6800
runs out. There the scores are worked out a part at a time."""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F

from ..memory import out_of_memory
from . import device as devices

logger = logging.getLogger(__name__)
# At most this many bytes of scores at once without a fused kernel (and two to three times that beside them).
PART_BYTES = 128 * devices.MB
# AOTriton has no kernels for heads this wide on RDNA 3 (the VAE's single head of 384 or 512).
AMD_WIDEST_HEAD = 256

_fused = {}


def _runs_fused(device, dtype):
    """Whether the card really runs a fused kernel in `dtype`. Asking PyTorch is not enough: on some AMD cards it
    answers yes and the launch then fails without raising, so one is run and the error asked for."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    try:
        q = torch.ones((1, 2, 16, 64), dtype=dtype, device=device.torch)
        mask = torch.zeros((1, 1, 1, 16), dtype=dtype, device=device.torch)
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            plain = F.scaled_dot_product_attention(q, q, q)
            masked = F.scaled_dot_product_attention(q, q, q, attn_mask=mask)
        devices.synchronize(device)
        return bool(torch.isfinite(plain).all().item() and torch.isfinite(masked).all().item())
    except Exception as error:  # noqa: BLE001 - whatever it is, there is no fused kernel to use
        if out_of_memory(error):
            raise  # a full card says nothing about the kernel
        logger.info("no fused attention in %s on %s: %s", dtype, device.name,
                    str(error).splitlines()[0] if str(error) else type(error).__name__)
        return False


def fused(dtype, head_width=0):
    """Whether attention in `dtype` runs without writing its scores out."""
    device = devices.current()
    if device.vendor in ("cpu", "apple"):
        return True  # their own kernels do not write the scores out whole
    if (device, dtype) not in _fused:
        _fused[device, dtype] = _runs_fused(device, dtype)
        logger.info("fused attention in %s: %s", dtype, _fused[device, dtype])
    return _fused[device, dtype] and not (device.vendor == "amd" and head_width > AMD_WIDEST_HEAD)


def attention(q, k, v, mask=None, causal=False, scale=None):
    """Attention of `q` (batch, heads, length, width) over `k` and `v`. `mask`: added to the scores, broadcast to
    (batch, heads, length, keys); or boolean, true where a key is seen."""
    if fused(q.dtype, q.shape[-1]):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal, scale=scale)
    return in_parts(q, k, v, mask, causal, scale)


def in_parts(q, k, v, mask=None, causal=False, scale=None, part_bytes=None):
    """The same, a few heads and queries at a time."""
    batch, heads, length, width = q.shape
    keys = k.shape[2]
    scale = width ** -0.5 if scale is None else scale
    room = (PART_BYTES if part_bytes is None else part_bytes) // (4 * keys * batch)
    head_step = max(1, min(heads, room // length))
    row_step = max(1, min(length, room // head_step))
    out = torch.empty((batch, heads, length, v.shape[-1]), dtype=v.dtype, device=v.device)

    def cut(m, h, r):
        """The part of a mask for some heads and queries; axes of size one stay as they are."""
        m = m.reshape((1,) * (4 - m.ndim) + tuple(m.shape))
        m = m if m.shape[1] == 1 else m[:, h]
        return m if m.shape[2] == 1 else m[:, :, r]

    for first in range(0, heads, head_step):
        h = slice(first, first + head_step)
        turned = k[:, h].transpose(-1, -2)
        for start in range(0, length, row_step):
            r = slice(start, start + row_step)
            scores = torch.matmul(q[:, h, r], turned).float().mul_(scale)
            if mask is not None:
                part = cut(mask, h, r)
                scores = scores.masked_fill_(~part, float("-inf")) if part.dtype == torch.bool else scores.add_(part)
            if causal:
                rows = torch.arange(start, start + scores.shape[2], device=q.device)[:, None]
                scores.masked_fill_(torch.arange(keys, device=q.device)[None] > rows, float("-inf"))
            out[:, h, r] = torch.matmul(scores.softmax(-1).to(v.dtype), v[:, h])
            del scores
    return out
