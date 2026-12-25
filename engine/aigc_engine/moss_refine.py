"""Pure geometry, masking, and flow-matching helpers for local MOSS refine.

In generation from a camera view (full-body MOSS generation with a depth reference), a face or hand
is only ~100 px across, so faces lack fine detail and fingers turn into mush.
Redrawing small crops at 768 px and feather-pasting them back restores local detail.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

REFINE_WORK_SIZE = 768  # Multiple of 16 for the MOSS VAE and transformer.
REFINE_MIN_SIDE = 128
REFINE_SCALE = 1.5
REFINE_FEATHER_FRACTION = 0.15
REFINE_STEPS = 4
REFINE_START_STEP = 2


def square_crop_box(
    box: list[float] | tuple[float, float, float, float],
    image_size: tuple[int, int],
    *,
    min_side: int = REFINE_MIN_SIDE,
    scale: float = REFINE_SCALE,
) -> tuple[int, int, int, int]:
    """Compute an integer square crop (left, top, right, bottom) inside image_size."""
    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")
    x0, y0, x1, y1 = box
    cx = (x0 + x1) * 0.5 * width
    cy = (y0 + y1) * 0.5 * height
    box_w = (x1 - x0) * width
    box_h = (y1 - y0) * height
    side = max(round(max(min_side, max(box_w, box_h) * scale)), 1)
    side = min(side, width, height)
    left = max(0, min(round(cx - side * 0.5), width - side))
    top = max(0, min(round(cy - side * 0.5), height - side))
    return (left, top, left + side, top + side)


def map_crop_box(
    crop_box: tuple[int, int, int, int],
    from_size: tuple[int, int],
    to_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Map an integer crop box from one image size to another by fractions."""
    left, top, right, bottom = crop_box
    src_w, src_h = from_size
    dst_w, dst_h = to_size
    if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        raise ValueError("Image dimensions must be positive.")
    if (src_w, src_h) == (dst_w, dst_h):
        return (left, top, right, bottom)
    rx0 = max(0, min(dst_w - 1, round(left * dst_w / src_w)))
    ry0 = max(0, min(dst_h - 1, round(top * dst_h / src_h)))
    rx1 = max(rx0 + 1, min(dst_w, round(right * dst_w / src_w)))
    ry1 = max(ry0 + 1, min(dst_h, round(bottom * dst_h / src_h)))
    return (rx0, ry0, rx1, ry1)


def _axis_feather(length: int, touches_start: bool, touches_end: bool, margin: float) -> np.ndarray:
    weights = np.ones(length, dtype=np.float32)
    if margin <= 0:
        return weights
    coords = np.arange(length, dtype=np.float32)
    if not touches_start:
        t = np.clip(coords / margin, 0.0, 1.0)
        weights *= 0.5 * (1.0 - np.cos(np.pi * t))
    if not touches_end:
        t = np.clip((length - 1 - coords) / margin, 0.0, 1.0)
        weights *= 0.5 * (1.0 - np.cos(np.pi * t))
    return weights


def feather_mask(
    crop_box: tuple[int, int, int, int],
    image_size: tuple[int, int],
    *,
    fraction: float = REFINE_FEATHER_FRACTION,
) -> np.ndarray:
    """Return a float32 mask in [0, 1]: 1 in the center, cosine fall-off on interior edges."""
    left, top, right, bottom = crop_box
    image_width, image_height = image_size
    width = right - left
    height = bottom - top
    if width <= 0 or height <= 0:
        raise ValueError("Crop box must be non-empty.")
    margin = fraction * max(width, height)
    wx = _axis_feather(width, left == 0, right == image_width, margin)
    wy = _axis_feather(height, top == 0, bottom == image_height, margin)
    return (wy[:, None] * wx[None, :]).astype(np.float32)


def mix_start_latents(x0, noise, sigma: float):
    """Mix clean latents x0 and noise at flow-matching level sigma: (1 - sigma)*x0 + sigma*noise."""
    return (1.0 - sigma) * x0 + sigma * noise


def crop_image_for_refine(
    image: Image.Image,
    crop_box: tuple[int, int, int, int],
    work_size: int = REFINE_WORK_SIZE,
) -> Image.Image:
    """Crop the output image and Lanczos-resize to the refine work size."""
    return image.convert("RGB").crop(crop_box).resize((work_size, work_size), Image.Resampling.LANCZOS)


def crop_reference_for_refine(
    ref_image: Image.Image,
    crop_box: tuple[int, int, int, int],
    output_size: tuple[int, int],
    work_size: int = REFINE_WORK_SIZE,
) -> Image.Image:
    """Map crop_box onto the reference depth image by fractions and bilinear-resize to work_size."""
    ref_box = map_crop_box(crop_box, output_size, ref_image.size)
    return ref_image.convert("RGB").crop(ref_box).resize((work_size, work_size), Image.Resampling.BILINEAR)


def paste_region(
    canvas: Image.Image,
    patch: Image.Image,
    crop_box: tuple[int, int, int, int],
    mask: np.ndarray | None = None,
) -> Image.Image:
    """Resize patch with Lanczos if needed and feather-blend it onto canvas at crop_box."""
    left, top, right, bottom = crop_box
    crop_size = (right - left, bottom - top)
    if patch.size != crop_size:
        patch = patch.resize(crop_size, Image.Resampling.LANCZOS)
    if mask is None:
        mask = feather_mask(crop_box, canvas.size)
    base_arr = np.asarray(canvas.convert("RGB"), dtype=np.uint8).copy()
    patch_arr = np.asarray(patch.convert("RGB"), dtype=np.float32)
    region = base_arr[top:bottom, left:right].astype(np.float32)
    alpha = mask[:, :, None]
    blended = region * (1.0 - alpha) + patch_arr * alpha
    base_arr[top:bottom, left:right] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    return Image.fromarray(base_arr)
