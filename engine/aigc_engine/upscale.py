"""Enlarging a Qwen drawing with waifu2x swin_unet v3 ("art", 2x, no denoise) instead of a plain resize.

`enlarged(image, size)` is the one place a drawing is scaled up onto the original (`paste_back`): the drawing goes
through the upscaler (2x) as often as it takes to reach `size` (once more only while it is still smaller), then LANCZOS
to the exact size. A drawing that is already as large as `size`, or only a few percent short of it, is resized as
before and the upscaler never loads. Without the weights (`present()`), the resize is all there is.

The upscaler is loaded when first needed, runs on MPS (CPU if there is none) or on a PC's graphics card, and is freed as
soon as the enlarging is done. It is called from inside a job, which holds the model lock (`model_lock`) for the whole
job: it never runs beside another model of its own accord. On a Mac the Qwen model is gone by then (`qwen_edit.edit`
frees it); on a PC it stays on the card as far as there is room (`pytorch.residency`).

This module imports no torch: `waifu2x_swin` (the vendored network) is imported when the upscaler is used.
"""

from __future__ import annotations

import sys

from PIL import Image

from . import backends, paths
from .memory import clear_mlx_cache, empty_torch_cache, log_phase, out_of_memory

MODEL = paths.MODELS / "waifu2x-swin-unet-v3"
WEIGHTS = MODEL / "art" / "scale2x.pth"
FACTOR = 2
# A drawing short of the target by less than this (in both sides) is only resized: waifu2x would double it to bring it
# down again, for a pixel or two (a drawing 1567 wide for an original 1568 wide).
MIN_RATIO = 1.1
MAX_PASSES = 4
# What the network takes on a graphics card beside itself: for its tiles, and for each number of the result.
TILES_WORK = 2 * 2**30
RESULT_WORK = 16


def present():
    return WEIGHTS.is_file()


def passes(drawn, size, ratio=MIN_RATIO):
    """How many times a drawing of `drawn` (width, height) goes through the 2x upscaler to be enlarged onto `size`: none
    when it is already at least that large, or short of it by less than `ratio` on both sides; else one pass at a
    time while it is still smaller in either side."""
    if drawn[0] * ratio >= size[0] and drawn[1] * ratio >= size[1]:
        return 0
    count, width, height = 0, drawn[0], drawn[1]
    while (width < size[0] or height < size[1]) and count < MAX_PASSES:
        width, height, count = width * FACTOR, height * FACTOR, count + 1
    return count


class Upscaler:
    """The network on a device, loaded on first use and let go by `close`."""

    def __init__(self, weights=None):
        self.weights = weights or WEIGHTS
        self.model = None
        self.device = None
        self.held = None  # on a PC: the network among the models that share the card

    def load(self):
        if self.model is None:
            import torch

            from . import waifu2x_swin

            if backends.on_torch():
                from .pytorch import device, foreign, residency

                self.device = device.current().torch
                self.model = foreign.sparing(waifu2x_swin.load(self.weights, "cpu"))
                self.held = residency.Whole("waifu2x", self.model)
            else:
                self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
                self.model = waifu2x_swin.load(self.weights, self.device)
        return self.model

    def double(self, image):
        """`image` (RGB) at twice the size, drawn by the network."""
        import numpy as np
        import torch

        from . import waifu2x_swin

        model = self.load()
        x = torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32) / 255).permute(2, 0, 1).contiguous()

        def drawn():
            return waifu2x_swin.render(model, x.to(self.device)).cpu()

        if self.held is None:
            out = drawn()
        else:
            from .pytorch.residency import shared

            out = shared().run(self.held, TILES_WORK + RESULT_WORK * x.numel() * FACTOR ** 2, drawn)
        array = (out.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        return Image.fromarray(array)

    def close(self):
        if self.model is None:
            return
        if self.held is not None:
            from .pytorch.residency import shared

            shared().release(self.held)
        self.model = self.held = None
        empty_torch_cache()


def enlarged(image, size, upscaler=None):
    """`image` at exactly `size` (width, height): through the upscaler first when `size` is well beyond it (`passes`),
    then LANCZOS. `upscaler`: an object with `double(image)` and `close()`; by default the waifu2x network when its
    weights are there. Whatever it is, it is let go before this returns, a failure included (the plain resize then
    stands in; on a PC not for a lack of memory, which fails the job as anywhere else there)."""
    size = tuple(size)
    if image.size == size:
        return image
    count = passes(image.size, size)
    if count:
        if upscaler is None and present():
            upscaler = Upscaler()
        if upscaler is not None:
            clear_mlx_cache()
            log_phase("upscale_start", passes=count)
            try:
                for _ in range(count):
                    image = upscaler.double(image)
            except Exception as error:
                if backends.on_torch() and out_of_memory(error):
                    raise
                print(f"upscale: {type(error).__name__}: {error}; resized plainly", file=sys.stderr, flush=True)
            finally:
                upscaler.close()
                empty_torch_cache()
                log_phase("upscale_done")
    return image if image.size == size else image.resize(size, Image.Resampling.LANCZOS)
