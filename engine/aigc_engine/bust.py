"""Chest reduction: a drawn person's bust made smaller by moving the picture's own pixels; nothing is redrawn.

An edit model does not make a bust smaller (the reference pins its outline), and a pinch placed from pose joints
warps what is in front of it. Here the bust, as the segmentation part finds it, is narrowed about the body's upright
line as one piece, so what is drawn on it keeps its proportions. The picture around its new outline is drawn out to
follow. What is held in front of it stays where it is, and so do the arms and what is behind the person but for a
strip next to the bust. Pixels that do not move are returned as they came.

A side of the bust whose outline lies against what is held cannot move, and then nothing on that side does: a bust
between a weapon and the body's line is left as it is.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

# The bust becomes narrower by this share, per level: a place on it moves towards the body's line by that share of its
# distance from it, ...
PULL = {1: 0.06, 2: 0.12, 3: 0.18}
# ... and by no more than this share of the face's width.
MOST = 0.25
# The top of the bust, this share of its height, moves less and less: it joins the shoulders and the collar there.
TOP = 0.35
# Around the bust's new outline the person follows it, less and less, for this many times the move.
REACH = 4.0
# What is not the person stays where it is, but for what lies within the move and this share of the face's width of the
# bust's new outline: it is drawn out over the place the bust left, so that nothing there is drawn out too thin. An
# arm has more drawn on it than what is behind the person: its strip is wider.
BEHIND = 0.12
ARM = 0.25
# Towards what stays where it is the move dies away without a slope over this share of the way there (and in a
# straight line before it): the edge of what stays is found only roughly, and a line drawn along it would come out
# wavy if the picture next to it moved by as much as it does further in.
EASE = 0.4
# The bust moves less within this many times the move of what is held in front of it.
BAND = 2.0
# Along the bust's outline, how much a side may move changes over this share of the face's width at the quickest.
ALONG = 0.1
# The least a place may be drawn out to across (1 is unchanged, 0 a fold); below it the slopes are widened, then the
# move is made smaller.
SQUEEZE = 0.15
# The bust's and the person's outlines are drawn just outside what is found, and so is the outline of what is held:
# each is taken wider by this share of the face's width.
RIM = 0.02
# How sure the segmentation part must be of a chest (a shirt under a coat scores 0.2 to 0.3, a bare one above 0.5), ...
FOUND = 0.15
# ... of a neck, and of a face, a person, a limb and what is held.
NECK = 0.3
SURE = 0.5
# Arms, sleeves and shoulders are no part of a bust that is found over them, as long as this share of it is left; they
# stay where they are but for the strip next to the bust.
LIMBS = ("sleeve", "arm", "shoulder")
LEFT = 0.2
HELD = ("weapon", "hand")
# A found weapon, hand or limb larger than this share of the picture is not one.
SHARE = 0.12
# What `look` is asked for.
PHRASES = ("face", "chest", "breasts", "person", "neck", *HELD, *LIMBS)
# The picture is worked on this many face widths around the bust.
MARGIN = 1.5
# A side of the body's line on which the bust reaches less than this share of its reach on the other has no bust.
SIDE = 0.1
# A bust that moves less than this many pixels is left as it is, and so is a place that moves less than a tenth of one.
LEAST = 1.0
CHANGED = 0.1


@dataclass
class Parts:
    """What a bust is narrowed by: four bool arrays of the picture's size, and two lengths in its pixels."""

    bust: np.ndarray
    held: np.ndarray  # what is held in front of the bust: it stays where it is
    person: np.ndarray  # the person without its arms: what follows the bust
    limbs: np.ndarray  # its arms
    axis: float  # the column of the body's upright line
    unit: float  # the face's width

    def cut(self, rows, columns):
        return Parts(self.bust[rows, columns], self.held[rows, columns], self.person[rows, columns],
                     self.limbs[rows, columns], self.axis - columns.start, self.unit)


@dataclass
class Smaller:
    image: Image.Image
    box: tuple  # of the pixels that changed, (left, top, right, bottom); four zeros when none did
    moved: float  # how far the bust's outline moved at most, in pixels


def _smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _eased(t, knee=EASE):
    """`t` (0 to 1) without a slope at 0 and in a straight line from `knee` on."""
    return np.where(t < knee, t * t / (knee * (2 - knee)), (2 * t - knee) / (2 - knee))


def _distance(mask):
    """Each place's distance to `mask` (0 on it); far everywhere when the mask is empty."""
    if not mask.any():
        return np.full(mask.shape, 1e6, np.float32)
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)


def _largest(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count <= 2:
        return mask
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def _filled(mask):
    """`mask` with its holes filled."""
    padded = np.pad(mask.astype(np.uint8), 1)
    cv2.floodFill(padded, None, (0, 0), 2)
    return (padded != 2)[1:-1, 1:-1]


def _grown(mask, pixels):
    side = 2 * max(1, round(pixels)) + 1
    return cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))) > 0


def _columns(mask):
    columns = np.flatnonzero(mask.any(axis=0))
    return int(columns[0]), int(columns[-1]) + 1


def _all(look, phrases, shape):
    """What `look` is sure of for `phrases`, in one mask; without what is too large to be one of them."""
    found = np.zeros(shape, bool)
    for phrase in phrases:
        for _, mask in look(phrase, SURE):
            if mask.mean() < SHARE:
                found |= mask
    return found


def find(look):
    """The parts a bust is narrowed by, or None when the picture shows no face or no bust.

    `look(phrase, threshold)` is what the segmentation part finds for a phrase: `(score, mask)` for each thing, the
    surest first, `mask` a bool array of the picture's size.
    """
    faces = look("face", SURE)
    if not faces or not faces[0][1].any():
        return None
    left, right = _columns(faces[0][1])
    unit = float(right - left)
    if unit < 8:
        return None
    # The best of "chest" and of "breasts": together when they are of the same place (one often stops short of the
    # outline the other reaches), else the surer one.
    best = [found[0] for found in (look("chest", FOUND), look("breasts", FOUND)) if found]
    best = sorted(((score, _filled(_largest(mask))) for score, mask in best), key=lambda item: -item[0])
    if not best or not best[0][1].any():
        return None
    bust = best[0][1]
    if len(best) > 1:
        other = best[1][1]
        if np.count_nonzero(bust & other) >= 0.5 * min(np.count_nonzero(bust), np.count_nonzero(other)):
            bust = _filled(bust | other)
    # The person the bust is on; a chest that is on nobody is something else (a box, a pattern).
    people = [_filled(mask) for _, mask in look("person", SURE)]
    person = max(people, key=lambda mask: np.count_nonzero(mask & bust), default=None)
    if person is not None and np.count_nonzero(person & bust) < 0.5 * np.count_nonzero(bust):
        return None
    limbs = _all(look, LIMBS, bust.shape)
    without = _largest(bust & ~limbs)
    if np.count_nonzero(without) >= LEFT * np.count_nonzero(bust):
        bust = _filled(without)
    bust = _grown(bust, RIM * unit)
    person = bust if person is None else (_grown(person, RIM * unit) & ~limbs) | bust
    necks = look("neck", NECK)
    left, right = _columns(necks[0][1] if necks and necks[0][1].any() else faces[0][1])
    low, high = _columns(bust)
    axis = float(min(max((left + right) / 2, low), high))
    held = _all(look, HELD, bust.shape)
    if held.any():
        # What lies on the bust itself moves with it.
        held = _grown(held, RIM * unit) & ~(cv2.erode(bust.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    return Parts(bust, held, person, limbs & ~bust, axis, unit)


def sides(parts):
    """How far the bust reaches to the left and to the right of its line, in pixels; 0 for a side it hardly reaches
    into."""
    left, right = _columns(parts.bust)
    spans = (max(parts.axis - left, 0.0), max(right - 1 - parts.axis, 0.0))
    return tuple(span if span >= SIDE * max(spans) else 0.0 for span in spans)


def reach(parts):
    """How far from its line the bust reaches at most, in pixels."""
    return max(sides(parts))


def displacement(parts, move, band=BAND, around=REACH):
    """For each place of the result, how far to the right of it the place of the picture it shows is (pixels).

    The bust is narrowed about its line as one piece, the place farthest from the line moving by `move`; less at its
    top, and less next to what is held. A side whose end lies against what is held stays as a whole. Around the new
    outline the picture follows it, less and less with the distance: the person for `around` times the move, its arms
    and what is not the person only as far as the bust's old outline and a strip beyond.
    """
    bust = parts.bust
    height, width = bust.shape
    still = np.zeros(bust.shape, np.float32)
    far = reach(parts)
    if far < 1 or move <= 0:
        return still
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    dx = xx - np.float32(parts.axis)
    rows = np.flatnonzero(bust.any(axis=1))
    top, bottom = int(rows[0]), int(rows[-1])
    free = np.clip(_distance(parts.held) / max(8.0, band * move), 0, 1)
    # How much the left and the right side of each row may move: as much as its end of the bust.
    ends = np.zeros((height, 2), np.float32)
    for row in rows:
        columns = np.flatnonzero(bust[row])
        first, last = int(columns[0]), int(columns[-1])
        ends[row] = (free[row, first] if first < parts.axis else 0.0, free[row, last] if last > parts.axis else 0.0)
    ends[:top], ends[bottom + 1:] = ends[top], ends[bottom]
    ends = cv2.GaussianBlur(ends, (1, 0), ALONG * parts.unit, borderType=cv2.BORDER_REPLICATE)
    part = _smooth((yy - top) / max(1.0, TOP * (bottom - top)))
    part *= np.minimum(free, np.where(dx < 0, ends[:, :1], ends[:, 1:]))
    # Beyond the bust nothing moves farther than the bust's farthest place on that side.
    to_left, to_right = (span * move / far for span in sides(parts))
    inner = np.clip(dx * part * (move / far), -to_left, to_right)
    moved = cv2.remap(bust.astype(np.uint8), xx + inner, yy, cv2.INTER_NEAREST) > 0
    out = _distance(moved)
    weight = _smooth(1 - out / max(12.0, around * move))
    strip = np.where(parts.limbs, ARM, BEHIND) * parts.unit
    stop = _distance(~parts.person & (out > move + strip))
    weight = np.minimum(weight, _eased(stop / np.maximum(stop + out, 1e-3)))
    weight = cv2.GaussianBlur(np.where(moved, 1.0, weight).astype(np.float32), (0, 0), 2.0)
    return (inner * weight).astype(np.float32)


def squeeze(shift):
    """The least a place is drawn out to across by `shift` (1 is unchanged, 0 and below a fold)."""
    return float((1 + np.gradient(shift, axis=1)).min()) if shift.shape[1] > 1 else 1.0


def narrowed(pixels, parts, level):
    """`pixels` (an array, rows by columns by channels) with the bust narrowed by `level`, and the displacement."""
    move = min(PULL[level] * reach(parts), MOST * parts.unit)
    band, around = BAND, REACH
    for attempt in range(12):
        shift = displacement(parts, move, band, around)
        if squeeze(shift) >= SQUEEZE:
            break
        if attempt < 4:
            band, around = band * 1.25, around * 1.25
        else:
            move *= 0.85
    else:
        shift = np.zeros(parts.bust.shape, np.float32)
    if float(np.abs(shift).max()) < LEAST:
        return pixels, np.zeros(parts.bust.shape, np.float32)
    height, width = parts.bust.shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    shift[np.abs(shift) < CHANGED] = 0
    pixels, maps, kernel = np.ascontiguousarray(pixels), (xx + shift, yy), np.ones((3, 3), np.uint8)
    warped = cv2.remap(pixels, *maps, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    # The sharp resampling overshoots beside a hard edge, and where the picture is drawn out that shows as a pale or
    # a dark line along it: no value goes beyond those around the place it is taken from.
    low = cv2.remap(cv2.erode(pixels, kernel), *maps, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    high = cv2.remap(cv2.dilate(pixels, kernel), *maps, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    warped = np.clip(warped, low, high)
    return np.where((shift != 0)[..., None], warped, pixels), shift


def smaller(image, parts, level):
    """`image` with the person's bust smaller by `level` (1 to 3); `parts` as `find` gave them for it, and None, for
    a picture with no bust, gives None.

    `moved` 0 says the bust was found and nothing can move: its outline lies against what is held on both sides.
    """
    if parts is None:
        return None
    image = image.convert("RGB")
    pixels = np.asarray(image)
    height, width = pixels.shape[:2]
    margin = int(MARGIN * parts.unit)
    x, y, w, h = cv2.boundingRect(parts.bust.astype(np.uint8))
    rows = slice(max(0, y - margin), min(height, y + h + margin))
    columns = slice(max(0, x - margin), min(width, x + w + margin))
    out = pixels.copy()
    out[rows, columns], shift = narrowed(pixels[rows, columns], parts.cut(rows, columns), level)
    changed = shift != 0
    if not changed.any():
        return Smaller(image, (0, 0, 0, 0), 0.0)
    x, y, w, h = cv2.boundingRect(changed.astype(np.uint8))
    box = (columns.start + x, rows.start + y, columns.start + x + w, rows.start + y + h)
    return Smaller(Image.fromarray(out), box, round(float(np.abs(shift).max()), 1))
