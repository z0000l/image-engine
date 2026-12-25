"""Redraw selection: the region's box, the size it is drawn at, and putting the drawing back. Shared by both backends
(`moss_inpaint`, `pytorch.moss_engine`)."""

import cv2
import numpy as np
from PIL import Image

from .local_edit import TONE, toned

GROW = 1.0  # the box around the region, for the model to see what it meets
MIN_SHARE = 0.5  # and at least this share of the picture's width and height: a person around their clothes
PIXELS = 1024 * 1024


def box_of(mask, grow=GROW, min_share=MIN_SHARE):
    """The region's box in `mask` (a uint8 array), grown by `grow` of its sides and to at least `min_share` of the
    picture's sides, around the region's middle, within the picture. With only a little around it (a quarter), a
    region of clothes in a close-up was drawn as a scene of its own: a small person in a dress (measured)."""
    ys, xs = np.where(mask > 127)
    if xs.size == 0:
        raise ValueError("The region is empty.")
    height, width = mask.shape

    def side(lo, hi, size):
        span = min(size, max((hi - lo) * (1 + 2 * grow), size * min_share, 64))
        start = min(max(0, (lo + hi - span) / 2), size - span)
        return int(start), int(round(start + span))

    x0, x1 = side(xs.min(), xs.max() + 1, width)
    y0, y1 = side(ys.min(), ys.max() + 1, height)
    return x0, y0, x1, y1


def work_size(width, height, pixels=PIXELS):
    """The size a `width`×`height` box is drawn at: its shape at about `pixels`, to the model's 16 px."""
    scale = (pixels / (width * height)) ** 0.5
    return max(256, round(width * scale / 16) * 16), max(256, round(height * scale / 16) * 16)


def feathered(region):
    """The region, grown a little and softened, as the weight of the drawing over the original."""
    grown = cv2.dilate(np.asarray(region), np.ones((9, 9), np.uint8)).astype(np.float32) / 255
    return cv2.GaussianBlur(grown, (0, 0), 6)[..., None]


def drawn_cells(region, rows, columns):
    """1 on the latent cells of `region` (an image) that are drawn anew, a cell more all round, 0 on the others."""
    m = np.asarray(region.resize((columns, rows), Image.Resampling.BILINEAR), np.float32) / 255
    return cv2.dilate((m > 0.3).astype(np.float32), np.ones((3, 3), np.uint8))


def paste(image, drawn, region, box):
    """`drawn` (the box as drawn) put back into `image` at `box`, feathered by `region`."""
    crop = image.crop(box)
    weight = feathered(region)
    drawn = np.asarray(drawn.convert("RGB").resize(crop.size, Image.Resampling.LANCZOS), np.float32)
    # The drawing did not see what was there: skin drawn anew comes a shade off, a round patch. Its broad tone is
    # the picture's again where the two are nearly alike (`local_edit.toned`); what is drawn stays as drawn.
    drawn = toned(np.asarray(crop, np.float32), drawn, max(3.0, TONE * max(image.size)))
    out = drawn * weight + np.asarray(crop, np.float32) * (1 - weight)
    whole = image.copy()
    whole.paste(Image.fromarray(np.rint(out).clip(0, 255).astype(np.uint8)), box[:2])
    return whole
