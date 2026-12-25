"""Whether the graphics card computes, and computes right: `python -m aigc_engine.pytorch.check`, the last step of an
installation on a PC. Loads no model."""

import sys
import time

import torch
import torch.nn.functional as F

from ..backends import NoDevice
from . import attention, device as devices


def works(x, kernel):
    """A little of everything a model does with `x` (batch, channels, height, width)."""
    x = F.silu(F.group_norm(F.conv2d(x, kernel, padding=1), 4))
    rows = x.flatten(2).transpose(1, 2).unflatten(2, (4, -1)).transpose(1, 2)
    seen = attention.attention(rows, rows, rows)
    return F.interpolate(x, scale_factor=2.0, mode="nearest").mean() + (seen @ seen.transpose(-1, -2)).softmax(-1)


def main():
    print(f"PyTorch {torch.__version__}, Python {sys.version.split()[0]}")
    try:
        device = devices.current()
    except NoDevice as error:
        print(error)
        return 1
    total, free = devices.total_bytes(device), devices.free_bytes(device)
    memory = f", {total / devices.GB:.1f} GB, {free / devices.GB:.1f} GB free" if total else ""
    print(f"{device.name}{f' ({device.arch})' if device.arch else ''}{memory}")
    print(f"computes in {str(device.dtype).removeprefix('torch.')}, fused attention: {attention.fused(device.dtype)}")
    noise = torch.Generator().manual_seed(1)
    x, kernel = torch.randn((2, 32, 24, 24), generator=noise), torch.randn((32, 32, 3, 3), generator=noise) / 16
    theirs = [each.to(device.torch, device.dtype) for each in (x, kernel)]
    started = time.perf_counter()
    made = works(*theirs).float().cpu()
    devices.synchronize(device)
    print(f"first work took {time.perf_counter() - started:.1f} s")
    devices.use("cpu")
    try:
        off = (made - works(x, kernel)).abs().max().item()
    finally:
        devices.use(device)
    good = off < (0.05 if device.dtype != torch.float32 else 1e-3)  # not a number is no good either
    print(f"differs from the processor's own by {off:.1e}: {'good' if good else 'NOT GOOD'}")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
