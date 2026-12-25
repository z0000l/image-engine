"""Put back the long hair a whole-picture Qwen edit cut short (`hair_check`), as layers.

Why the hair is cut: Qwen takes the hair that hung behind or over the old clothes away with them. The original still has
all of the hair that was seen: above, and below the old hem down to the floor. What it never had is the hair the old
clothes hid. A new outfit that is narrower or shorter leaves that stretch open, and nobody ever drew what is there.
So the work splits in three, each from one source:
 - the hair that was seen comes back as the original's own pixels (`known`), sharp, never the old clothes between its
   strands (`old`, the original's person that is not hair);
 - the hair that was hidden (`hidden`) is drawn by Qwen, in one pass over a crop, with everything outside it held to
   the picture (`qwen_edit.edit` `hold`, as a local edit): it sees the hair above and below as they are and continues them.
   What Qwen starts from there is a guide: each column's hair right below the hem, carried straight up (long hair
   falls straight), never a flat patch of one colour;
 - the new figure (the drawing's person, its hair apart) lies over all of it: the long hair hangs behind her, so no
   hair is drawn over the new outfit's front.

Where the hair was hidden, column by column at the paste's size: a stretch of `old` the new figure does not cover,
starting below `start` (JOIN of the figure's height above the drawing's hair end), with the original's hair right below
it (the hem), and hair or the new figure right above it (the hair comes down from there). Columns open above (the old
coat's outer edge over the ground) are taken only inside the hull of the hem and those capped above: the hair widens
downwards from the shoulders, it does not hang in a block.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from . import texts
from .hair_check import lowest

# The join starts this share of the figure's height above where the drawing's hair ends.
JOIN = 0.05
# Above or below a stretch, within this many pixels, the hair or figure that caps it or the hem that ends it.
REACH = 6
# The rows under the hem (share of the figure's height) that carry its shadow: the guide covers them too and is taken
# from below them, fading into the original's hair across them (no horizontal seam at the hem).
SKIP = 0.012
# The rows (share of the figure's height) whose hair gives a column's colour in the guide.
SAMPLE = 0.015
# The segmenter's hair stops short of its dark outline: dark pixels (every channel below LINE) within OUTLINE pixels
# of the hair are its line art, taken with it unless they are the old clothes.
LINE = 70
OUTLINE = 3
# Strands the segmenter missed (a thin strand over a prop, light tips on the ground): followed from the hair in steps of
# FOLLOW pixels, at most STEPS times, through pixels that have a hair colour (a bin next to a common one) and differ
# from the paste by DIFF or more (something the paste no longer shows), never the old clothes or the new figure.
FOLLOW = 4
STEPS = 40
DIFF = 20
# Pieces of seen hair smaller than this share of the picture that touch no other hair are dropped, not left as specks.
PIECE = 0.0003
# A stretch smaller than this share of the picture is a speck between the strands, not hidden hair.
SPECK = 0.0002
# A piece of the original's person outside its hair this big (share of the picture) is its body and clothes; a smaller
# one whose pixels mostly (MOSTLY) have colours common in the hair (COMMON of its pixels, in bins of BIN levels) is hair
# the segmenter left out (light strand tips), not old clothes.
BODY = 0.01
MOSTLY = 0.7
COMMON = 0.0002
BIN = 16
# The ring (pixels) around the hidden hair that Qwen draws as well, and the band (pixels) its hold fades out over.
RING = 6
BAND = 12
# Qwen draws the hidden hair's own outer edge in a band this share of the width beside the hidden region (the region's
# own edge is only a hull), and continues its strands this share of the figure's height into the hair below the hem,
# taken there fading out along the strands.
EDGE = 0.012
OVERLAP = 0.03
# The new figure's mask comes from a smaller picture, in steps: its edge over the hair is softened by this blur (pixels).
FIGURE_EDGE = 1.5
# A pixel Qwen drew is hair when no channel is further than this from the hair's colour near it.
HAIR_REACH = 70
# Qwen draws the strands, a little darker or bluer than the hair round them: its colour below this blur (pixels) is the
# guide's, which is the original's hair; the strands, finer than that, stay Qwen's.
TONE = 10
# The crop is the hidden hair's box padded by this share of the paste's width.
CROP_PAD = 0.04
# Qwen draws at about a megapixel, an edge of about 1000: a crop with fewer pixels is first enlarged to that (at most
# DRAW_MOST times), drawn there and scaled back to the crop's size with a good filter. Asked for a small size, it draws
# at that size and its strands come out thicker and softer than the original's.
DRAW_PIXELS = 1000 * 1000
DRAW_MOST = 2.5
SEED = 730301


def _disk(px):
    size = max(3, int(round(px)) * 2 + 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def grow(mask, px):
    return cv2.dilate(mask.astype(np.uint8), _disk(px)) > 0 if px > 0 else mask.astype(bool)


def soft(mask, sigma):
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma) if sigma > 0 else mask.astype(np.float32)


def runs(column):
    """The (start, end) of each run of True in the 1-D bool array `column`."""
    edges = np.flatnonzero(np.diff(np.r_[0, column.astype(np.int8), 0]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def hair_of(O, hair_o, person_o):
    """`hair_o` with the hair the segmenter left out of it: see BODY."""
    rest = person_o & ~hair_o
    if not hair_o.any() or not rest.any():
        return hair_o
    count, labels, stats, _ = cv2.connectedComponentsWithStats(rest.astype(np.uint8), connectivity=8)
    q = (O // BIN).astype(np.int32)
    levels = 256 // BIN
    key = (q[..., 0] * levels + q[..., 1]) * levels + q[..., 2]
    common = np.bincount(key[hair_o], minlength=levels ** 3) >= COMMON * hair_o.sum()
    out = hair_o.copy()
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] >= BODY * rest.size:
            continue
        piece = labels == i
        if common[key[piece]].mean() >= MOSTLY:
            out |= piece
    return out


def hair_colours(O, hair_o):
    """A function telling which pixels have a hair colour: a bin of BIN levels next to one common in `hair_o`."""
    levels = 256 // BIN
    q = (O // BIN).astype(np.int32).clip(0, levels - 1)
    key = (q[..., 0] * levels + q[..., 1]) * levels + q[..., 2]
    common = (np.bincount(key[hair_o], minlength=levels ** 3) >= COMMON * max(1, hair_o.sum())).reshape((levels,) * 3)
    near = common.copy()
    for axis in range(3):
        for step in (-1, 1):
            near |= np.roll(common, step, axis)
    return near.ravel()[key]


def strands(O, P, hair, allowed):
    """`hair` with the strands that continue it (see FOLLOW): pixels of `allowed` with a hair colour that differ from
    the paste `P`."""
    differs = np.abs(cv2.GaussianBlur(O, (0, 0), 0.7) - cv2.GaussianBlur(P, (0, 0), 0.7)).max(-1) >= DIFF
    way = allowed & differs & hair_colours(O, hair)
    out = hair.copy()
    for _ in range(STEPS):
        more = grow(out, FOLLOW) & way & ~out
        if not more.any():
            break
        out |= more
    return out


def whole_pieces(mask, anchor):
    """`mask` without its pieces smaller than PIECE of the picture that touch no `anchor`."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    touching = set(np.unique(labels[grow(anchor, 2) & mask]).tolist())
    keep = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= PIECE * mask.size or i in touching]
    return np.isin(labels, keep)


def hidden(open_, hair_o, capping, start):
    """The hair the old outfit hid (bool): of `open_` (the old outfit the new figure no longer covers), each column's
    stretches with `hair_o` within REACH below, capped within REACH above by `capping` (hair, the new figure); stretches
    open above count inside the hull of the capped ones' tops and all of their bottoms (see the module)."""
    height, width = open_.shape
    open_ = open_.copy()
    open_[:start] = False
    ending = np.zeros(open_.shape, bool)
    capped = np.zeros(open_.shape, bool)
    for x in np.flatnonzero(open_.any(axis=0)):
        for top, bottom in runs(open_[:, x]):
            if not hair_o[bottom:bottom + REACH, x].any():
                continue
            ending[top:bottom, x] = True
            if top > start and capping[max(0, top - REACH):top, x].any():
                capped[top, x] = True
    out = np.zeros(open_.shape, bool)
    count, labels = cv2.connectedComponents(ending.astype(np.uint8), connectivity=8)
    for i in range(1, count):
        piece = labels == i
        if piece.sum() < SPECK * piece.size:
            continue
        tops = piece & capped
        if not tops.any():
            continue
        bottoms = piece & ~np.vstack([piece[1:], np.zeros((1, width), bool)])
        by, bx = np.nonzero(bottoms)
        ty, tx = np.nonzero(tops)
        points = np.concatenate([np.stack([bx, by], 1), np.stack([tx, ty], 1)]).astype(np.int32)
        hull = np.zeros(open_.shape, np.uint8)
        cv2.fillConvexPoly(hull, cv2.convexHull(points), 1)
        out |= piece & (hull > 0)
    # no ragged single-pixel spurs along the strands' edges
    return cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_OPEN, _disk(1)) > 0


def guide(O, P, hair_o, hair_d, gone, skip, sample):
    """The picture Qwen starts from in `gone` (and the hem rows under it), and the region it covers (bool), over `P`.
    Each column's run of `gone` takes the median of the original's hair in the `sample` rows below its hem (`skip` rows
    under the run), carried straight up; across the `skip` rows it fades into the original's hair. Where the drawing's
    hair lies in the run, it stays as drawn."""
    out = P.copy()
    drawn = np.zeros(gone.shape, bool)
    height = gone.shape[0]
    for x in np.flatnonzero(gone.any(axis=0)):
        for top, bottom in runs(gone[:, x]):
            low = min(height, bottom + skip)
            rows = np.arange(low, min(height, low + sample))
            hair = rows[hair_o[rows, x]]
            if len(hair) == 0:
                continue
            colour = np.median(O[hair, x], axis=0)
            mine = hair_d[top:bottom, x]
            out[top:bottom, x] = np.where(mine[:, None], P[top:bottom, x], colour)
            band = np.arange(bottom, low)
            t = ((band - bottom + 1) / max(1, low - bottom))[:, None]
            out[band, x] = colour * (1 - t) + O[band, x] * t
            drawn[top:low, x] = True
    return out, drawn


@dataclass
class Layers:
    composite: np.ndarray  # float32 RGB: the paste with the known hair, the guide and the figure on top
    under: np.ndarray  # float32 RGB: the same without the guide (what shows where Qwen draws no hair)
    free: np.ndarray  # bool: where Qwen draws (the hidden hair, its hem rows and a ring)
    guided: np.ndarray  # bool: the hidden hair and its hem rows, where the guide is the hair's own colour
    take: np.ndarray  # float32 0..1: how much of Qwen's drawing is taken
    hold: np.ndarray  # float32 0..1: local edit weights (`hold_weights`, and the overlap below the hem)
    figure: np.ndarray  # float32 0..1: the new figure, laid over everything last
    start: int


def layers(original, pasted, hair_o, hair_d, person_o, person_d, figure_height):
    """The layers of the picture (`Layers`), or None when no hair below the drawing's is to come back. All arguments at
    the paste's size: `original`, `pasted` RGB; `hair_o`, `hair_d`, `person_o`, `person_d` bool (the original's and the
    aligned drawing's hair and people)."""
    O = np.asarray(original.convert("RGB"), np.float32)
    P = np.asarray(pasted.convert("RGB"), np.float32)
    end = lowest(hair_d)
    if end is None:
        return None
    start = max(0, end - max(2, round(JOIN * figure_height)))
    below = np.zeros(hair_o.shape, bool)
    below[start:] = True
    if not (hair_o & below & ~grow(hair_d, 1)).any():
        return None
    hair_o = hair_of(O, hair_o, person_o)
    figure = person_d & ~hair_d
    old = person_o & ~hair_o
    height, width = hair_o.shape
    hair_o = strands(O, P, hair_o, ~old & ~figure & below)
    # The original's hair from the junction down, with its line art, its rim only where that is no old clothes.
    line = grow(hair_o, OUTLINE) & (O.max(-1) < LINE) & ~old
    known = (hair_o | line | (grow(hair_o, 1) & ~old)) & below & ~figure
    known = whole_pieces(known, hair_d | figure)
    gone = hidden(old & ~figure & ~grow(hair_o, 1), hair_o, hair_o | hair_d | figure, start)
    k = soft(known, 0.7)[..., None]
    composite = P * (1 - k) + O * k
    skip = max(1, round(SKIP * figure_height))
    sample = max(2, round(SAMPLE * figure_height))
    under = composite.copy()
    composite, drawn = guide(O, composite, hair_o, hair_d, gone, skip, sample)
    free = grow(drawn, RING) & ~figure & below
    take = soft(free, 1.5)
    if drawn.any():
        # Beside the hidden hair Qwen draws its own outer edge: free over the band, taken fully over its inner half.
        edge = max(2, round(EDGE * width))
        away = cv2.distanceTransform((~drawn).astype(np.uint8), cv2.DIST_L2, 5)
        band = (away <= edge) & ~figure & ~known & below
        free |= band
        take = np.maximum(take, np.where(band, np.clip(2 - 2 * away / edge, 0, 1), 0).astype(np.float32))
        # Below the hem its strands run on into the original's hair, taken less and less along them.
        over = max(2, round(OVERLAP * figure_height))
        bottoms = np.full(width, -1)
        cols = np.flatnonzero(drawn.any(axis=0))
        bottoms[cols] = height - 1 - np.argmax(drawn[::-1, cols], axis=0)
        rows = np.arange(height)[:, None]
        depth = rows - bottoms[None, :]
        lower = (bottoms[None, :] >= 0) & (depth > 0) & (depth <= over) & known & ~figure
        ramp = np.where(lower, 1 - depth / over, 0).astype(np.float32)
        take = np.maximum(take, ramp)
    else:
        ramp = np.zeros(free.shape, np.float32)
    # Held to the picture outside `free`; in the overlap let go the later the deeper, so the strands Qwen continues
    # there stay on the original's.
    hold = np.maximum(hold_weights(free), ramp) if free.any() else ramp
    free = free | (ramp > 0)
    take = take * (1 - soft(figure, FIGURE_EDGE))
    f = soft(figure, FIGURE_EDGE)[..., None]
    composite = composite * (1 - f) + P * f
    under = under * (1 - f) + P * f
    return Layers(composite, under, free, drawn, take, hold, f[..., 0], start)


def sixteen(box, size):
    """`box` as a box of multiples of 16 in width and height inside `size`, covering it where it can."""
    left, top, right, bottom = box
    width, height = size

    def fit(low, high, limit):
        span = max(16, -(-(high - low) // 16) * 16)
        span = min(span, limit // 16 * 16)
        low = min(max(0, low - (span - (high - low)) // 2), limit - span)
        return low, low + span

    left, right = fit(left, right, width)
    top, bottom = fit(top, bottom, height)
    return left, top, right, bottom


def hold_weights(free):
    """Local edit weights for a crop: 1 on `free` (drawn from the first step), falling to 0 across BAND pixels."""
    away = cv2.distanceTransform((~free).astype(np.uint8), cv2.DIST_L2, 5)
    return np.clip(1 - away / BAND, 0, 1).astype(np.float32)


def toned(drawn, guide, guided, sigma=TONE):
    """`drawn` (float, crop) with the colour of `guide` below a blur of `sigma` pixels, as it is in `guided` and spread
    from there smoothly (normalised blur): the strands Qwen drew in the hair's own tone."""
    weight = soft(guided, sigma)[..., None]
    mean = lambda image: soft(image * guided[..., None], sigma) / np.maximum(weight, 1e-3)
    # full inside the guided hair, fading out beside it (the edge band, where Qwen may draw the ground or a prop)
    return drawn + np.where(weight > 1e-3, mean(guide) - mean(drawn), 0) * np.clip(weight / 0.5, 0, 1)


def hair_like(drawn, guide, guided, sigma=3 * TONE, reach=HAIR_REACH):
    """Where `drawn` is hair (bool): within `reach` (max channel) of the hair's colour near it (the guide's), small holes
    between strands closed. Qwen decides where the hidden hair's outer edge runs and may draw the prop or ground beside
    it, even inside the guide's hull: only its hair is taken, the rest stays the paste's."""
    weight = soft(guided, sigma)[..., None]
    near = soft(guide * guided[..., None], sigma) / np.maximum(weight, 1e-3)
    hair = (np.abs(drawn - near).max(-1) < reach) & (weight[..., 0] > 1e-3)
    hair = cv2.morphologyEx(hair.astype(np.uint8), cv2.MORPH_CLOSE, _disk(2)) > 0
    return cv2.morphologyEx(hair.astype(np.uint8), cv2.MORPH_OPEN, _disk(1)) > 0


def crop_box(free, size):
    """The crop Qwen draws in: the box of `free` padded by CROP_PAD of the width, in multiples of 16."""
    width, height = size
    pad = round(CROP_PAD * width)
    ys, xs = np.nonzero(free)
    box = (max(0, xs.min() - pad), max(0, ys.min() - pad), min(width, xs.max() + pad + 1),
           min(height, ys.max() + pad + 1))
    return sixteen(box, size)


def drawn_near_native(redraw, picture, prompt, weights):
    """`redraw(picture, prompt, weights)` with a small `picture` drawn at about DRAW_PIXELS: enlarged (LANCZOS) with its
    weights (bilinear) to a size in multiples of 32, drawn, and scaled back (LANCZOS, a good filter for the reduction) to
    the picture's own size."""
    width, height = picture.size
    scale = min(DRAW_MOST, (DRAW_PIXELS / (width * height)) ** 0.5)
    if scale < 1.05:
        return redraw(picture, prompt, weights)
    big = (max(32, round(width * scale / 32) * 32), max(32, round(height * scale / 32) * 32))
    enlarged = picture.resize(big, Image.LANCZOS)
    held = cv2.resize(weights.astype(np.float32), big, interpolation=cv2.INTER_LINEAR)
    drawn = redraw(enlarged, prompt, held).convert("RGB")
    return drawn.resize((width, height), Image.LANCZOS)


def restore(original, pasted, hair_o, hair_d, person_o, person_d, figure_height, redraw):
    """(the picture with the hair back, how many Qwen passes) for `pasted`, the paste of an edit that cut the hair short.
    Arguments as `layers`; `redraw(picture, prompt, weights)` returns `picture` drawn again by Qwen as an image of its
    size, held to it as `weights` (float32 of its size, `hold_weights`) say."""
    plan = layers(original, pasted, hair_o, hair_d, person_o, person_d, figure_height)
    if plan is None:
        return pasted, 0
    composite = plan.composite
    passes = 0
    if plan.free.any():
        left, top, right, bottom = crop_box(plan.free, pasted.size)
        crop = composite[top:bottom, left:right]
        free = plan.free[top:bottom, left:right]
        picture = Image.fromarray(np.clip(crop + 0.5, 0, 255).astype(np.uint8))
        drawn = np.asarray(drawn_near_native(redraw, picture, texts.get("hairRestore"), plan.hold[top:bottom, left:right]).convert("RGB"),
                           np.float32)
        passes = 1
        drawn = toned(drawn, crop, plan.guided[top:bottom, left:right])
        guided = plan.guided[top:bottom, left:right]
        take = plan.take[top:bottom, left:right]
        take = take * soft(hair_like(drawn, crop, guided), 0.8)
        a = take[..., None]
        composite[top:bottom, left:right] = plan.under[top:bottom, left:right] * (1 - a) + drawn * a
        # The new figure stays on top of what Qwen drew next to it.
        P = np.asarray(pasted.convert("RGB"), np.float32)
        f = plan.figure[..., None]
        composite = composite * (1 - f) + P * f
    return Image.fromarray(np.clip(composite + 0.5, 0, 255).astype(np.uint8)), passes
