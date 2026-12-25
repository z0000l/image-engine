"""A person's outline as the picture has it. A segmentation mask (SAM 3) is drawn at about a megapixel and upsampled:
its outline lies a few pixels off the picture's own edge, here inside the skin, there out in the background. Whatever
is then done through the mask (a person pasted back, skin made lighter) lands partly on the wrong side of the edge:
on a dark background, a light line beside the skin.

`refine` makes a matte of a mask: the mask says what the thing is, the picture where exactly it ends. Certain well
inside and well outside the mask's outline (a trimap by erosion and dilation, as matting from a segmentation is
done), and in the band between, each pixel's share of the thing is read from its colour between the thing's colour
and the surroundings' colour nearby (the two-colour model of alpha matting: Ruzon and Tomasi 2000, Chuang et al.
2001). `outward` feathers a matte on its outside only; `taken` is both, for what of
one picture is put over another, `same` tells where two pictures show the same thing at that closeness, and `within`
what may at most be taken beside an outline that stayed the same."""

from typing import NamedTuple

import cv2
import numpy as np

# The band either side of a mask's outline within which the picture decides, as a share of the picture's longer
# side (10 px of a megapixel): SAM 3's outline was measured 1 to 2 px off at a megapixel (measured).
BAND = 0.008
# How far apart (0-255, over the three channels) the thing's colour and the surroundings' must be for the picture to
# decide: fully from DISTINCT_TO, not at all up to DISTINCT_FROM, where the mask's own outline stays (a bare arm
# before a wall of its colour).
DISTINCT_FROM, DISTINCT_TO = 20.0, 45.0
# A share this near 0 or 1 is 0 or 1: the surroundings' grain and the skin's are not a matte.
SLACK = 0.08
# The colours nearby are smooth over the band: they are worked out on a grid of an eighth of the band (the whole
# picture up to 1600 px, a sixth of a 6000 px one), and each pixel's share from them at the picture's own size, a
# few megapixels at a time. A picture of 24 megapixels takes about as long per pixel as one megapixel.
COARSE = 8
ROWS = 4_000_000
# `taken`: the two pictures show the same thing where they differ, at a blur of half the feather, by no more than
# SAME_FROM (0-255, the largest channel), and another from SAME_TO: a red dress where a black one was is far above.
# At an outline they differ by how far it moved times how steep it is there (levels a pixel, at that blur): the same
# outline up to SHIFT_FROM pixels, another from SHIFT_TO, whatever its contrast. Qwen draws skin before a dark wall
# half a pixel to a pixel further out (measured +0.5 to +1.0 px), which at a contrast of 255 is 40 levels; a sleeve
# three pixels narrower is another outline at any contrast.
SAME_FROM, SAME_TO = 30.0, 60.0
SHIFT_FROM, SHIFT_TO = 1.3, 2.5


def _nearby(pixels, where, band):
    """The mean colour of `pixels` (H, W, 3 float32) over `where` (H, W float32, 1 where it counts) near each place,
    and how much of `where` there was to tell by (0 to 1): from within about `band`, and where that holds none (a
    hair thinner than a few pixels has no certain inside), from three times as far."""
    colour = np.zeros_like(pixels)
    told = np.zeros(where.shape, np.float32)
    for sigma in (band, 3 * band):
        weight = cv2.GaussianBlur(where, (0, 0), sigma)
        mean = cv2.GaussianBlur(pixels * where[..., None], (0, 0), sigma) / np.maximum(weight, 1e-6)[..., None]
        use = (1 - told) * np.clip(weight / 0.02, 0, 1)
        colour += use[..., None] * mean
        told += use
    return colour / np.maximum(told, 1e-6)[..., None], told


def _certain(depth, band):
    """Where `depth` (H, W float32: pixels inside an outline, on the grid of `band`) is certainly inside: deeper than
    `band`, and in what is narrower than twice that (a wrist, a finger, a person far off), deeper than 0.7 of how
    deep it gets nearby, and than 3 px: its middle, which a mask a pixel or two off still has right."""
    side = 2 * int(np.ceil(band)) + 1
    deepest = cv2.dilate(depth, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side)))
    return (depth > np.minimum(band, np.maximum(0.7 * deepest, 3.0))).astype(np.float32)


def _depth(on):
    """How many pixels each place lies inside (positive) or outside (negative) the outline of `on` (H, W uint8)."""
    return cv2.distanceTransform(on, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - on, cv2.DIST_L2, 5)


def refine(mask, pixels, band=None):
    """`mask` (H, W, set where not 0) as a matte of the same thing in `pixels` (H, W, 3 uint8): float32, 0 to 1.
    Further inside the mask than `band` pixels (default `BAND` of the longer side) it is 1, further outside 0;
    between, each pixel's share of the thing by its colour, where the thing and its surroundings differ in colour
    (`DISTINCT_FROM`), and the mask's own outline where they do not; towards the band's limits it comes to the
    mask's own 1 and 0."""
    on = np.ascontiguousarray(np.asarray(mask) > 0, dtype=np.uint8)
    if not on.any() or on.all():
        return on.astype(np.float32)
    height, width = on.shape
    band = max(1, int(band)) if band is not None else max(3, round(BAND * max(on.shape)))
    depth = _depth(on)
    # The trimap and the colours either side of it, on a coarser grid for a large picture.
    step = max(1, band // COARSE)
    rows, columns = -(-height // step), -(-width // step)

    def coarse(a):
        if step == 1:
            return a
        a = cv2.copyMakeBorder(a, 0, rows * step - height, 0, columns * step - width, cv2.BORDER_REPLICATE)
        return cv2.resize(a, (columns, rows), interpolation=cv2.INTER_AREA)

    deep = coarse(depth) / step
    image = coarse(np.ascontiguousarray(pixels)).astype(np.float32)
    thing, told_thing = _nearby(image, _certain(np.maximum(deep, 0), band / step), band / step)
    around, told_around = _nearby(image, _certain(np.maximum(-deep, 0), band / step), band / step)
    told = np.minimum(told_thing, told_around)
    half = band / 2
    alpha = on.astype(np.float32)
    count = max(8, ROWS // (columns * step * step))
    for top in range(0, rows, count):
        y0, y1 = top * step, min(height, (top + count) * step)
        near = np.abs(depth[y0:y1]) <= band
        if not near.any():
            continue

        def fine(a):
            # These rows of a coarse field at the picture's size: a row more either side, so they join.
            if step == 1:
                return a
            a0, a1 = max(0, top - 1), min(rows, top + count + 1)
            a = cv2.resize(a[a0:a1], (columns * step, (a1 - a0) * step), interpolation=cv2.INTER_LINEAR)
            return a[y0 - a0 * step:y1 - a0 * step, :width]

        own = pixels[y0:y1].astype(np.float32)
        base = fine(around)
        apart = fine(thing) - base
        distance = np.linalg.norm(apart, axis=2)
        share = ((own - base) * apart).sum(axis=2) / np.maximum(distance * distance, 1e-6)
        share = np.clip((share - SLACK) / (1 - 2 * SLACK), 0, 1)
        sure = np.clip((distance - DISTINCT_FROM) / (DISTINCT_TO - DISTINCT_FROM), 0, 1) * fine(told)
        m0, m1 = max(0, y0 - 4), min(height, y1 + 4)
        plain = cv2.GaussianBlur(on[m0:m1].astype(np.float32), (0, 0), 1.0)[y0 - m0:y1 - m0]
        # Within half the band of the mask's outline the picture decides alone; from there to the band's limits
        # it is brought to what the mask says, so the matte does not break off where the band ends (a reflection
        # of the skin's colour beside a hand, a bracelet of the wall's).
        d = depth[y0:y1]
        alpha[y0:y1] = np.clip(sure * share + (1 - sure) * plain, np.clip((d - half) / half, 0, 1),
                               np.clip((d + band) / half, 0, 1))
    return alpha


def _smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def same(under, over, reach):
    """Where the pictures `under` and `over` (H, W, 3 uint8) show the same thing, looked at as closely as a feather
    of `reach` pixels allows: float32, 1 there, 0 where they differ (`SAME_FROM`, `SAME_TO`; at an outline
    `SHIFT_FROM`, `SHIFT_TO`) and within the feather of such a place."""
    sigma = max(1.5, reach / 2)
    a = cv2.GaussianBlur(under.astype(np.float32), (0, 0), sigma)
    b = cv2.GaussianBlur(over.astype(np.float32), (0, 0), sigma)
    apart = np.abs(a - b).max(axis=2)
    near = np.ones((3, 3), np.uint8)
    # How steep the steeper of the two is at each place: levels a pixel.
    steep = np.maximum(cv2.dilate(a, near) - cv2.erode(a, near), cv2.dilate(b, near) - cv2.erode(b, near)).max(axis=2) / 2
    low, high = np.maximum(SAME_FROM, SHIFT_FROM * steep), np.maximum(SAME_TO, SHIFT_TO * steep)
    alike = np.clip((high - apart) / (high - low), 0, 1)
    # Brought back to 1 over the feather, and so that it is still 0 where they differ.
    side = 2 * int(np.ceil(max(reach, 0))) + 1
    return cv2.GaussianBlur(cv2.erode(alike, np.ones((side, side), np.uint8)), (0, 0), max(1.0, reach / 3))


def within(was, kept, reach):
    """How much of another picture may at most be put at each place for the outline `was` (H, W float32: a matte of
    the picture underneath) to stay as it is where `kept` (float32 of any size, `same`) says so: float32, 0 to 1.
    There: none outside the outline, up to `reach` pixels from it (and from twice that, anything again: what
    changed further off is not the outline's), and inside it, more over `reach` pixels inwards."""
    solid = (was >= 0.5).astype(np.uint8)
    if not solid.any() or solid.all():
        return np.ones(was.shape, np.float32)
    if kept.shape != was.shape:
        kept = cv2.resize(kept, was.shape[::-1], interpolation=cv2.INTER_LINEAR)
    reach = max(reach, 1.0)
    inwards = _smooth(cv2.distanceTransform(solid, cv2.DIST_L2, 5) / reach)
    close = 1 - _smooth(cv2.distanceTransform(1 - solid, cv2.DIST_L2, 5) / reach - 1)
    return (1 - kept * close * (1 - inwards)).astype(np.float32)


class Taken(NamedTuple):
    alpha: np.ndarray  # how much of the picture over is put on the one under for the thing
    most: np.ndarray  # how much may at most be put there for anything else (`within`)
    kept: np.ndarray  # where both show the same (`same`)


def taken(mask, under, over, reach, redrawn=False):
    """How much of the picture `over` is put on the picture `under` (both H, W, 3 uint8) for the thing `mask` (H, W
    bool) marks in them, as it was and as it is now: `Taken`, float32, 0 to 1.

    Where its outline moved or what it is changed (`SAME_TO`): all of it up to its outline in either picture
    (`refine`), and feathered over `reach` pixels beyond that only (`outward`), where both show what is around it.
    Feathered across the outline, half of what lies just inside it stays the picture's underneath: where the thing
    is now a few pixels narrower or to one side, its old edge shows through at half strength, on a dark background a
    light line beside an arm; and where it is wider, half of the new edge lies over the old background.

    Where both show the same outline (`SAME_FROM`): the outline stays the one underneath, and the picture over it
    comes in over `reach` pixels inwards from where both show the thing. A redrawn outline is never quite the old
    one: skin drawn half a pixel wider, laid over the old dark background, is a light rim a pixel wide, and drawn
    as much narrower, the background comes in as a dark one inside the old edge. Nothing else may be taken across
    such an outline either (`most`): a dress beside the arm that changed colour, told at a coarse look.

    `redrawn`: the thing was drawn again as a whole (a new outfit on a figure): all of it up to its outline in either
    picture, nothing kept of what lay there before and nothing held back beside an outline: an old dress about as
    light as the ground, kept as the picture underneath has it, would stay as a ghost of the old shape."""
    was, now = refine(mask, under), refine(mask, over)
    whole = outward(np.maximum(was, now), reach)
    if redrawn:
        return Taken(whole.astype(np.float32), np.ones_like(whole), np.zeros_like(whole))
    kept = same(under, over, reach)
    most = within(was, kept, reach)
    both = (np.minimum(was, now) >= 0.5).astype(np.uint8)
    inwards = _smooth(cv2.distanceTransform(both, cv2.DIST_L2, 5) / max(reach, 1.0))
    alpha = kept * np.minimum(inwards, whole) + (1 - kept) * whole
    return Taken(alpha.astype(np.float32), most, kept)


def outward(alpha, reach):
    """`alpha` (H, W float32, 0 to 1) feathered on its outside only: as it is where it is set, and falling smoothly
    to 0 over `reach` pixels beyond where it is at least a half. A feather centred on an outline takes half of what
    lies just inside it from elsewhere."""
    solid = (alpha >= 0.5).astype(np.uint8)
    if reach <= 0 or not solid.any():
        return alpha
    away = cv2.distanceTransform(1 - solid, cv2.DIST_L2, 5)
    return np.maximum(alpha, _smooth(1 - away / reach).astype(np.float32))
