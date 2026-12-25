"""Local edit: a selected region of a picture drawn anew so that it meets the rest of the picture. What every way of
drawing it shares: the edit model following an instruction (MOSS's edit LoRA or Qwen, `local`) and plain MOSS drawing
what a description names (redraw selection, `inpaint`).

1. Cut out with its surroundings (`plan`). The region's box, grown for the model to see what it meets, is drawn by
   itself at about a megapixel: a small region gets the model's full detail, and the rest of the picture is never
   redrawn at all.
2. Met through a band, not at an outline (`band`, `free`). Outside the band the latents are held to the picture's own,
   noised to each step's level. Within it they are let go one after another as the steps go (differential diffusion:
   a place of weight w is drawn freely once the noise is below w), so what is drawn last is drawn to meet both sides.
   Held right up to the region's outline at every step, a drawing of four steps had no step left to fit itself to the
   picture: a hard edge, skin of another tone, a line that does not go on.
   A place to keep (`plan`'s `keep`: a face in a change of clothes) is never let go, and what is drawn beside it is
   let go late, to meet it.
3. Put back in pixels where it was the model's to draw (`let_go`, `stitch`), at the original's resolution: whole
   where a place was let go early, less where late, and not at all where it was held to the end. When the box was
   drawn smaller than it is, the picture's own fine detail goes back in wherever the drawing could keep its shapes (at
   both coarse and fine looks, and outside the neighbourhood of what changed, so a removed thin mark never ghosts back
   in). Where the drawing was held, and on a place to keep, every pixel is the original's.

An edit model drawing the whole picture, and the region then cut out of that (as before), met the picture nowhere:
drawn a little shifted, zoomed and off in tone, its outline showed all round."""

from dataclasses import dataclass, replace
from math import ceil, sqrt

import cv2
import numpy as np
from PIL import Image

GROW = 1.0  # the box around the region, for the model to see what it meets
# And at least this share of the picture's width and height (a person around their clothes), but no more than
# MIN_MOST of the picture's own pixels: the box is drawn at about a megapixel whatever its size, so a mark on a cheek
# in half of a large photo was drawn small and came back enlarged, a round patch of smoother skin, and a mole was too
# small for the model to act on. Community crop-and-stitch draws a mark's surroundings at the model's size for the
# same reason; at MIN_MOST a small mark is drawn at about twice its size.
MIN_SHARE, MIN_MOST = 0.5, 512
PIXELS = 1024 * 1024
# The band around the region where the drawing meets the picture, as a share of the longer side of the box as drawn,
# and at least this many of its pixels: a few latent cells (16 px each).
BAND, MIN_BAND = 0.06, 40
NARROW_BAND = 16  # the least band of a drawing that does not see the picture (`plan`)
# A selection points at what to change; it is not a wall (`plan`'s `carry`): a necklace hangs lower than the dab on
# the neck, a sleeve runs the whole arm. Grown only a little (half its width, 9% of the picture), a drawing that
# wanted more was cut off where it was held: a jagged straight edge through a sleeve. So all of the box is drawn, and
# only a band along its cut edges is held, which keeps the drawing in place against the picture around the box.
# `taken`: the drawing is taken whole wherever it was let go with TAKEN of the noise or more still to come off, less
# where later, and not at all where it was held to the end. There its latents are the picture's own, and its pixels
# only the decoder's reading of them, a little softer and off in tone (`matched`): the picture keeps its own. Mixed
# by the weights all through the band, what the drawing carried on there (the chain, the hem) came out half through.
TAKEN = 0.5
# `eased` (`plan`'s `ease`): an edit model that redraws all it is let go (Qwen) draws it a little differently all
# over: legs standing together come out a little further apart, an arm a little thinner. Let go whole up to a band
# of a few latent cells along the box's cut edges, a contour that had moved met the picture's own within two or
# three cells: a step sideways along a straight line, the gap between two knees wide on one side of it and narrow
# on the other. So the drawing comes back to the picture over EASE of the box's shorter side as drawn, let go the
# later the nearer the cut edge (differential diffusion with a wide ramp): what is let go late is drawn from less
# noise and stays closer to the picture, and a contour finds its way back to its own on the way. The weights rise
# as the root of the way in: only the last steps start from little enough noise to hold a contour in place, and
# they get the outer part of the ramp; the early ones, free to draw anything, share the rest.
EASE = 0.15
# `reached`, `grown` (redraw in a larger box): what an instruction asks for may be larger than the box around the
# selection (stockings from a dab on a thigh): the drawing is then eased out towards the cut edge it ran into, a patch
# that fades away. It ran into a cut edge when REACHED of that edge's ramp or more differs from the picture at a coarse
# look (`SAME`; a contour drawn a little off does not show there). The box is then grown towards that edge by GROWN of
# its own side, within the picture (`grown`), and drawn once more. Grown by one side only, stockings from a thigh still
# stopped at the calves; how far the drawing would go cannot be told from where it was stopped, and there is only the
# one more drawing.
REACHED, GROWN = 0.02, 1.5
# `toned`: the broad look is over TONE of the picture's longer side (a dozen pixels of a 2000 px photo, wider than a
# mole); a broad difference of up to TONE_FROM levels is tone, from TONE_TO it is what was asked for.
TONE, TONE_FROM, TONE_TO = 0.006, 10.0, 28.0
KEEP_BAND = 24  # within this many drawn pixels of a place to keep, the drawing is let go later the nearer it is
# `detail`: where the drawing and the picture differ by at most DETAIL_FROM (largest channel difference, blurred), the
# picture's fine detail goes back in full; from DETAIL_TO none of it. A fine look (`FINE_FROM`, `FINE_TO`) catches thin
# marks (a chain, a wrinkle, a stroke) that the drawing removed.
DETAIL_FROM, DETAIL_TO = 4.0, 20.0
FINE_FROM, FINE_TO = 10.0, 25.0
# `matched`: a drawing that changes much of its box (a grey sweater to a black jacket) comes back a little darker or
# warmer all over, also where its latents were held to the picture's own (the decoder is not local): ten levels and
# more, a dark rim of background around the person once put back. Where it was held all along both show the same
# thing, so there the drawing's colours are told by the picture's. With less of the box held than MATCH_LEAST there is
# too little to tell by, and a held place further off than MATCH_MOST levels is not a tint: the drawing is left as it
# is. (Colour correction of an inpainting against the picture around it, as web UIs do it.)
MATCH_LEAST, MATCH_MOST = 0.02, 40.0
# `untouched`: around what the edit is of, the drawing is taken only where it changed the picture: by more than SAME
# (mean channel difference at a coarse look, 1/SAME_CELL of the size) or by a thin mark (`FINE_FROM`, `FINE_TO`).
# Elsewhere the picture keeps its own pixels: a drawing is always a little softer than them. Where a drawing was held
# to the picture all along it is within 8 of it at that look (once in its colours); in the band it redraws lights out
# of focus a little differently, up to 12 or so; a wider jacket, a hem, a shadow it cast are well above.
SAME, SAME_CELL = 12.0, 8


@dataclass
class Local:
    box: tuple  # (left, top, right, bottom) of the picture: what is drawn
    size: tuple  # (width, height) it is drawn at
    crop: Image.Image  # the box of the picture, RGB, at the picture's resolution
    region: Image.Image  # L, the crop's size: 255 on the region
    weights: np.ndarray  # float32 (height, width) at `size`: 1 on the region, falling to 0 across the band
    # `crop` stretched to `size`: what MOSS is given, so `_encode_latent`'s fit does not cut or zoom it against
    # `weights` and `stitch`.
    seen: Image.Image
    keep: Image.Image | None = None  # L, the crop's size: 255 where the picture is never drawn; None: nowhere
    # L, the crop's size: 255 on what the edit is of, when the region is that with room around it (people and the
    # room for a wider dress); None: the region itself.
    core: Image.Image | None = None


def box_of(mask, grow=GROW, min_share=MIN_SHARE, min_most=MIN_MOST):
    """The region's box in `mask` (a uint8 array), grown by `grow` of its sides and to at least `min_share` of the
    picture's sides (`min_most` pixels at most), around the region's middle, within the picture. With only a little
    around it (a quarter), a region of clothes in a close-up was drawn as a scene of its own: a small person in a
    dress (measured)."""
    ys, xs = np.where(mask > 127)
    if xs.size == 0:
        raise ValueError("The region is empty.")
    height, width = mask.shape

    def side(lo, hi, size):
        span = min(size, max((hi - lo) * (1 + 2 * grow), min(size * min_share, min_most), 64))
        start = min(max(0, (lo + hi - span) / 2), size - span)
        return int(start), int(round(start + span))

    x0, x1 = side(xs.min(), xs.max() + 1, width)
    y0, y1 = side(ys.min(), ys.max() + 1, height)
    return x0, y0, x1, y1


def work_size(width, height, pixels=PIXELS, multiple=16):
    """The size a `width`×`height` box is drawn at: its shape at about `pixels`, to the model's `multiple` px. A box
    already about that large and to the model's pixels (a whole picture the engine drew) is drawn as it is: resized
    by a hair there and back it would only come out softer."""
    if width % multiple == 0 and height % multiple == 0 and 0.9 <= width * height / pixels <= 1.1:
        return width, height
    scale = (pixels / (width * height)) ** 0.5
    return (max(256, round(width * scale / multiple) * multiple),
            max(256, round(height * scale / multiple) * multiple))


def band(region, reach):
    """The region (uint8, 255 on it) with a band of `reach` pixels around it, as weights: 1 on the region, falling
    smoothly to 0 at the band's outer edge."""
    on = (np.asarray(region) > 127).astype(np.uint8)
    if not on.any():
        return np.zeros(on.shape, np.float32)
    away = cv2.distanceTransform(1 - on, cv2.DIST_L2, 5)
    t = np.clip(1 - away / max(1.0, reach), 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32)  # smoothstep: no crease at either edge of the band


def eased(size, cut, reach):
    """A box of `size` (width, height) as drawn, as weights: 0 on its cut edges (`cut`: left, top, right, bottom),
    rising over `reach` pixels inwards to 1, as the root of the way (`EASE`). An edge that is the picture's own cuts
    nothing: 1 up to it."""
    width, height = size
    xs, ys = np.arange(width, dtype=np.float32)[None, :], np.arange(height, dtype=np.float32)[:, None]
    away = np.full((height, width), np.inf, np.float32)
    for edge, distance in zip(cut, (xs, ys, width - 1 - xs, height - 1 - ys)):
        if edge:
            away = np.minimum(away, distance)
    return np.sqrt(np.clip(away / max(1.0, reach), 0, 1)).astype(np.float32)


def reached(local, drawn, picture):
    """The cut edges (left, top, right, bottom: booleans) of `local`'s box that `drawn` (the box as the model drew
    it) ran into: where the drawing still differs from the picture within the ramp towards that edge (`REACHED`).
    `picture`: the picture's (width, height)."""
    width, height = local.size
    small = (max(1, width // SAME_CELL), max(1, height // SAME_CELL))

    def low(image):
        a = np.asarray(image.convert("RGB").resize(local.size, Image.Resampling.LANCZOS), np.float32)
        return cv2.GaussianBlur(cv2.resize(a, small, interpolation=cv2.INTER_AREA), (0, 0), 1)

    changed = np.abs(low(local.seen) - low(drawn)).mean(axis=2) > SAME
    reach = max(1, round(EASE * min(local.size) / SAME_CELL))
    strips = (changed[:, :reach], changed[:reach], changed[:, -reach:], changed[-reach:])
    cut = (local.box[0] > 0, local.box[1] > 0, local.box[2] < picture[0], local.box[3] < picture[1])
    return tuple(bool(edge and strip.mean() >= REACHED) for edge, strip in zip(cut, strips))


def grown(box, edges, picture):
    """`box` grown towards each of `edges` (left, top, right, bottom: booleans) by `GROWN` of its own side, within
    the picture of size `picture`; and to the picture's edge when less than half that would be left to it: a cut
    edge just short of the picture's would ease the drawing out over what is there (the feet under stockings)."""
    left, top, right, bottom = box
    wide, high = round(GROWN * (right - left)), round(GROWN * (bottom - top))

    def low(start, by):
        return 0 if start - by < by / 2 else start - by

    def up(end, by, size):
        return size if size - end - by < by / 2 else end + by

    return (low(left, wide) if edges[0] else left, low(top, high) if edges[1] else top,
            up(right, wide, picture[0]) if edges[2] else right,
            up(bottom, high, picture[1]) if edges[3] else bottom)


def plan(image, mask, multiple=16, narrow=False, keep=None, carry=False, core=None, ease=False, box=None):
    """How the region of `mask` (L, any size of the picture's shape) of `image` is drawn: see `Local`. `narrow`: the
    band reaches no further than half the region's own width (and at least a latent cell), for a drawing that does not
    see the picture (plain MOSS): what it draws in the band is new, so a dot on a cheek must not take the lips with
    it. An edit model draws the band as the picture has it, and may need it to finish what a dab only started.
    `keep` (L, like `mask`): what is never drawn, in the region or in its band; every pixel of it stays the picture's.
    `carry`: the region is a selection of the user's, which says where to look, not where to stop: all of its box
    is drawn but a band along the box's cut edges, so the drawing can carry on what the instruction asks for. `ease`:
    with `carry`, the drawing comes back to the picture over a wide ramp towards the cut edges instead of that band
    (`eased`). `core` (L, like `mask`): what of the region the edit is of, the rest being room around it
    (`Local.core`). `box`: the box to draw instead of the one around the region (`grown`)."""
    mask = mask.convert("L")
    if mask.size != image.size:
        mask = mask.resize(image.size, Image.Resampling.BILINEAR)
    on = np.asarray(mask) > 127
    kept_all = None
    if keep is not None:
        keep = keep.convert("L")
        if keep.size != image.size:
            keep = keep.resize(image.size, Image.Resampling.BILINEAR)
        kept_all = np.asarray(keep) > 127
        on = on & ~kept_all
    region_all = (on * 255).astype(np.uint8)
    box = box_of(region_all) if box is None else tuple(box)
    crop = image.convert("RGB").crop(box)
    size = work_size(*crop.size, multiple=multiple)
    seen = crop.resize(size, Image.Resampling.LANCZOS)
    region = Image.fromarray(region_all).crop(box)
    if core is not None:
        core = core.convert("L")
        if core.size != image.size:
            core = core.resize(image.size, Image.Resampling.BILINEAR)
        core = Image.fromarray((((np.asarray(core) > 127) & on) * 255).astype(np.uint8)).crop(box)
    smaller = size[0] * size[1] < crop.width * crop.height
    resample, cutoff = (Image.Resampling.BOX, 50) if smaller else (Image.Resampling.BILINEAR, 127)
    drawn = ((np.asarray(region.resize(size, resample)) > cutoff) * 255).astype(np.uint8)
    ys, xs = np.nonzero(drawn)
    if xs.size == 0:
        raise ValueError("The region is too small to draw.")

    def cut_distances(xs, ys):
        # Distance from the region to each cut edge of the box (edges on the picture's border do not cut).
        edges = []
        if box[0] > 0:
            edges.append(int(xs.min()))
        if box[1] > 0:
            edges.append(int(ys.min()))
        if box[2] < image.width:
            edges.append(size[0] - 1 - int(xs.max()))
        if box[3] < image.height:
            edges.append(size[1] - 1 - int(ys.max()))
        return edges

    cut = (box[0] > 0, box[1] > 0, box[2] < image.width, box[3] < image.height)
    if carry and not narrow and ease:
        weights = eased(size, cut, EASE * min(size))
    else:
        if carry and not narrow:
            # All of the box but a band along its cut edges: what the instruction asks for may reach well past the
            # selection (a sleeve from a dab on the arm), and a drawing stopped short of it is cut off where it
            # stops. The band alone holds the drawing to the picture around the box.
            inset = max(MIN_BAND, round(BAND * max(size)))
            left, top, right, bottom = (inset if edge else 0 for edge in cut)
            if size[0] - left - right > 0 and size[1] - top - bottom > 0:
                drawn = np.zeros_like(drawn)
                drawn[top:size[1] - bottom, left:size[0] - right] = 255
                ys, xs = np.nonzero(drawn)
        reach = max(MIN_BAND, BAND * max(size))
        if narrow:
            reach = min(reach, max(NARROW_BAND, 0.5 * xs.size ** 0.5))
        if edges := cut_distances(xs, ys):
            reach = min(reach, max(1, min(edges)))
        weights = band(drawn, reach)
    kept = None
    if kept_all is not None:
        kept = Image.fromarray((kept_all * 255).astype(np.uint8)).crop(box)
        if kept.getbbox() is None:
            kept = None
        else:
            # A drawn pixel with any of a kept place in it is kept; beside it the drawing is let go late.
            k = np.asarray(kept.resize(size, resample)) > 0
            near = np.clip(cv2.distanceTransform((~k).astype(np.uint8), cv2.DIST_L2, 5) / KEEP_BAND, 0, 1)
            weights = weights * (near * near * (3 - 2 * near)).astype(np.float32)
    if not (weights[drawn > 0] > 0).any():
        raise ValueError("The region is too small to draw.")
    return Local(box, size, crop, region, weights, seen, kept, core)


def over(local, image):
    """`local` as planned, over another picture of the same size: the picture as an earlier region of the same edit
    left it."""
    crop = image.convert("RGB").crop(local.box)
    return replace(local, crop=crop, seen=crop.resize(local.size, Image.Resampling.LANCZOS))


def weights_of(picture, size):
    """How early each place is let go, as a client says it (`picture`, L: 255 from the first step, 0 never), as weights
    at `size` (width, height): float32, 0 to 1. What is white stays exactly 1 where the scaled pixel is all white."""
    given = np.asarray(picture.convert("L"), np.float32) / 255
    smaller = size[0] * size[1] < given.shape[0] * given.shape[1]
    return np.clip(cv2.resize(given, size, interpolation=cv2.INTER_AREA if smaller else cv2.INTER_LINEAR), 0, 1)


def latent_weights(weights, rows, columns):
    """`weights` on a latent grid of `rows`×`columns`: each cell the mean of its pixels, and 1 where any pixel of it
    is of the region itself (weight 1), so a region smaller than a cell is still drawn freely from the first step."""
    mean = cv2.resize(weights, (columns, rows), interpolation=cv2.INTER_AREA)
    full = cv2.resize((weights >= 1).astype(np.float32), (columns, rows), interpolation=cv2.INTER_AREA) > 0
    return np.where(full, np.float32(1), mean)


def free(weights, sigma):
    """Where the latents are drawn freely in a step that starts at noise level `sigma` (float32, 1 there): a place of
    weight w once the noise is below w. The region (w = 1) from the first step, the band's outer edge only in the
    last. A place not free when a step starts is back on the picture when it ends, so nothing is stepped down from
    more noise than it was let go at: of MOSS's four steps one runs from 0.72 to 0.02, and a band given the end of
    that step for its own was drawn anew in it, whole, soft and off in tone."""
    return ((weights >= 1) | (weights > sigma)).astype(np.float32)


def let_go(weights, starts):
    """The noise level each place of `weights` was let go at by a drawing whose steps start at the levels `starts`
    (falling): where its first free step started (`free`), 0 where it was held to the picture to the end."""
    starts = np.asarray(starts, np.float32)
    steps = np.stack([free(weights, float(level)) for level in starts])
    return np.where(steps[-1] > 0, starts[steps.argmax(axis=0)], np.float32(0)).astype(np.float32)


def taken(let, size):
    """How much of a drawing is the model's own at each pixel of `size` (width, height): float32, 0 to 1. `let` is the
    noise level each latent cell was let go at (`let_go`, `TAKEN`). A cell taken whole is taken to its edge, as it
    was drawn, and fades out over half a cell beyond."""
    t = np.clip(let / TAKEN, 0, 1)
    t = t * t * (3 - 2 * t)
    whole = cv2.resize((t >= 1).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    away = cv2.distanceTransform(1 - whole, cv2.DIST_L2, 5) if whole.any() else np.full(whole.shape, np.inf)
    fade = np.clip(1 - away / (0.5 * size[0] / let.shape[1]), 0, 1).astype(np.float32)
    return np.maximum(cv2.resize(t, size, interpolation=cv2.INTER_LINEAR), fade * fade * (3 - 2 * fade))


def _blur(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def detail(original, drawn, scale):
    """`drawn` (float32 RGB, the crop's size) with the picture's own fine detail wherever it kept the picture's shapes
    (at any `scale`, the root of the crop-to-drawn area ratio): there its softer detail is exchanged for the
    original's. Elsewhere, a place that differs at a coarse or fine look — and its neighbourhood, so a removed thin
    stroke or chain does not ghost back in — stays as drawn."""
    fine = max(1.5, 1.2 * scale)
    coarse = 2 * fine
    d = np.abs(_blur(original, coarse) - _blur(drawn, coarse)).max(axis=2)
    f = np.abs(_blur(original, fine / 2) - _blur(drawn, fine / 2)).max(axis=2)
    gate = np.minimum(
        np.clip((DETAIL_TO - d) / (DETAIL_TO - DETAIL_FROM), 0.0, 1.0),
        np.clip((FINE_TO - f) / (FINE_TO - FINE_FROM), 0.0, 1.0),
    ).astype(np.float32)
    side = 2 * ceil(coarse) + 1
    same = _blur(cv2.erode(gate, np.ones((side, side), np.uint8)), coarse)[..., None]
    return drawn + same * ((original - _blur(original, fine)) - (drawn - _blur(drawn, fine)))


def matched(original, drawn, held):
    """`drawn` (float32 RGB, the crop's size) in the picture's own colours: a line per channel, the picture's value by
    the drawing's, fitted where the drawing was held to the picture all along (`held`, bool, the crop's size) and
    applied to all of it. As it is with too little held to tell by (`MATCH_LEAST`), or when what was held is not
    the picture's at all (`MATCH_MOST`)."""
    held = cv2.erode(held.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
    if held.sum() < MATCH_LEAST * held.size:
        return drawn
    o, d = cv2.blur(original, (8, 8)), cv2.blur(drawn, (8, 8))
    lines = []
    for channel in range(3):
        x, y = d[..., channel][held], o[..., channel][held]
        clear = (x > 4) & (x < 251) & (y > 4) & (y < 251)  # not clipped
        x, y = x[clear], y[clear]
        if x.size < 100:
            lines.append((1.0, 0.0))
            continue
        if abs(float(y.mean() - x.mean())) > MATCH_MOST:
            return drawn
        # Few tones held (a wall): only how far off, not how steep.
        gain = float(np.clip(np.cov(x, y)[0, 1] / x.var(), 0.8, 1.25)) if x.std() >= 8 else 1.0
        lines.append((gain, float(y.mean() - gain * x.mean())))
    out = np.stack([gain * drawn[..., channel] + offset for channel, (gain, offset) in enumerate(lines)], axis=2)
    return np.clip(out, 0, 255).astype(np.float32)


def toned(original, drawn, sigma):
    """`drawn` (float32 RGB, the crop's size) in the picture's own tone and shading where it is the same stuff as
    before: a redraw does not see what was there, and skin drawn anew on a cheek comes a shade lighter, a round patch.
    The broad difference between the two (over `sigma` pixels; the picture's small marks, a mole asked away, left out
    of it by a median) is taken off the drawing where it is slight (`TONE_FROM`), not where the drawing is of
    something else (`TONE_TO`: a red dress where a white shirt was). Fine things drawn stay: a chain, a pattern."""
    side = min(255, 2 * round(1.5 * sigma) + 1)
    plain = cv2.medianBlur(np.clip(original, 0, 255).astype(np.uint8), side).astype(np.float32)
    broad = _blur(drawn, sigma) - _blur(plain, sigma)
    slight = np.clip((TONE_TO - np.abs(broad).max(axis=2, keepdims=True)) / (TONE_TO - TONE_FROM), 0, 1)
    return drawn - broad * slight


def untouched(original, drawn, scale):
    """Where `drawn` (float32 RGB, the crop's size, in the picture's colours) left the picture as it was: float32,
    1 there, feathered. Not where the two differ at a coarse look (`SAME`), nor where a thin mark was put in or taken
    out (`detail`'s fine look), nor right beside either."""
    height, width = original.shape[:2]
    cell = max(1, round(SAME_CELL * max(1.0, scale)))
    small = (max(1, width // cell), max(1, height // cell))

    def low(a):
        return cv2.GaussianBlur(cv2.resize(a, small, interpolation=cv2.INTER_AREA), (0, 0), 1)

    changed = (np.abs(low(original) - low(drawn)).mean(axis=2) > SAME).astype(np.uint8)
    changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # specks
    changed = cv2.dilate(changed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    changed = cv2.resize(changed.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
    fine = max(1.5, 1.2 * scale)
    f = np.abs(_blur(original, fine / 2) - _blur(drawn, fine / 2)).max(axis=2)
    plain = np.clip((FINE_TO - f) / (FINE_TO - FINE_FROM), 0.0, 1.0).astype(np.float32)
    side = 2 * ceil(3 * fine) + 1  # all of a thin mark is the drawing's, and a little beside it
    plain = _blur(cv2.erode(plain, np.ones((side, side), np.uint8)), fine)
    return (1 - np.clip(_blur(changed, 1.25 * cell), 0, 1)) * plain


def stitch(image, drawn, local, let, tone=False):
    """`drawn` (the box as the model drew it, any size) put back into `image` where it was the model's to draw (`let`:
    the noise level each latent cell was let go at, `let_go`; `taken`): in the picture's colours (`matched`), around
    what the edit is of only where it changed the picture (`untouched`), and with the picture's fine detail where it
    kept its shapes (`detail`). `tone`: the drawing did not see the picture (a redraw) and takes its tone (`toned`)."""
    original = np.asarray(local.crop, np.float32)
    width, height = local.crop.size
    scale = sqrt((width * height) / (drawn.width * drawn.height))
    held = cv2.resize(local.weights, (width, height), interpolation=cv2.INTER_LINEAR) == 0
    weight = taken(let, (width, height))
    if local.box[0] > 0:
        weight[:, 0] = 0
    if local.box[1] > 0:
        weight[0, :] = 0
    if local.box[2] < image.width:
        weight[:, -1] = 0
    if local.box[3] < image.height:
        weight[-1, :] = 0
    if local.keep is not None:
        weight = weight * (np.asarray(local.keep) <= 127)
    size = Image.Resampling.LANCZOS
    drawn = np.asarray(drawn.convert("RGB").resize((width, height), size), np.float32)
    drawn = matched(original, drawn, held)
    if tone:
        drawn = toned(original, drawn, max(3.0, TONE * max(image.size)))
    core = np.asarray(local.core if local.core is not None else local.region, np.float32) / 255
    weight = (weight * (1 - untouched(original, drawn, scale) * (1 - _blur(core, 4))))[..., None]
    drawn = detail(original, drawn, scale)
    out = drawn * weight + original * (1 - weight)
    whole = image.convert("RGB").copy()
    whole.paste(Image.fromarray(np.rint(out).clip(0, 255).astype(np.uint8)), local.box[:2])
    return whole
