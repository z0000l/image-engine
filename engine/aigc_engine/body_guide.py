"""A figure's overall proportions measured on its still and painted flat over what it wears, with the
weights that hold the rest of the picture. Overall proportion only: neck, shoulders, the trunk's outline as one smooth
shape, arms, legs. A plain flat shape, no detail. Loads no model."""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from . import body_outline as bo
from . import limb_widths as lib
from . import outfit_zones as oz
from .outfit_base import LONG_HAIR

PLACES = (0.0, 0.25, 0.5, 0.75, 1.0)     # where along a bone a limb's width is kept
KINDS = {"upper arm": bo.UPPER_ARM, "forearm": bo.FOREARM, "thigh": bo.THIGH, "calf": bo.CALF}
JOINTS = {"upper arm": (bo.SHOULDERS, bo.ELBOWS), "forearm": (bo.ELBOWS, bo.WRISTS),
          "thigh": (bo.HIPS, bo.KNEES), "calf": (bo.KNEES, bo.ANKLES)}
# a bare limb's width at its middle, as a share of `measures_of`: the median of the limbs 42 official stills show bare
WIDTHS = {"upper arm": 0.1091, "forearm": 0.0977, "thigh": 0.2282, "calf": 0.1637}
FEW = 4                  # a mask is grown by more than this over its distances: a kernel takes the square of it as long
SURE = lib.SURE          # a joint less sure than this makes its limbs unknown
TRUNK = 0.4              # a shoulder or a hip down to this passes when the four of them are sure on average
END_ON = 0.25            # a bone shorter than this share of the trunk is seen end on (as `limb_widths.limbs`)
LEG_ODD = 1.35           # a leg this much longer or shorter than the trunk tells is seated or seen at an angle
# how a limb's width runs along its bone, against its middle, at `PLACES` (`limb_widths.SHAPE`, carried on to the joints)
FORM = {"upper arm": (1.03, 1.01, 1.0, 0.93, 0.90), "forearm": (1.16, 1.18, 1.0, 0.79, 0.70),
        "thigh": (1.14, 1.11, 1.0, 0.81, 0.76), "calf": (1.06, 1.12, 1.0, 0.73, 0.62)}
# a thigh is fuller on its outer side towards the hip: how far its middle lies off the bone there, against its width
# (10 stills bare to the upper thigh: the outer half is 1.12 to 1.32 of its middle at a quarter, the inner stays even)
LEAN = {"thigh": (0.08, 0.065, 0.0, -0.01, -0.01)}
LEAN_LEAST = 0.2         # hips nearer than this (share of the trunk) are seen from the side: there is no outer side
REST = 0.75              # how far a figure's own factor is trusted for a limb of another kind (0.7 to 0.9 is best)
ODD = 1.45               # a limb this many times off the template is a measuring fault, not a build
STOCKING = 4             # what is found as skin and is less yellow than the face by this (LAB) is white cloth
PUMP = 0.15              # a shoe that hides this much of a foot hides its toes
STRIP = 0.35             # skin between two pieces of clothing shorter than this (share of its limb) is painted over with the rest
BLUE = 8                 # what is this much bluer than the face, and no redder, is cloth (Lab b)
CUFF_PART = 0.25         # the part of a glove, from the wrist on, that is its cuff
CUFF = 0.05              # the wrist end of a glove is painted as arm this far in (share of the scale)
ASIDE = 0.25             # a place whose middle lies further than this share of the width from the others' is a hem's, not the limb's
END_PLACES = 5           # places, a twentieth of the bone apart, that tell a limb by the end of it that shows
TIGHT = 1.25             # a cover no wider than this against what the limb is told to be is tight: its outline is the limb's
BOXED, BOX_LEAST = 0.6, 0.006  # a find's piece with two sides straight for this share, this share of the picture long, is a box
SUIT = (128, 128, 128)
LEG_LINE = 0.18          # the suit's straight leg line, this share of the way down the thigh
LINE, DARK = 0.008, 0.8  # the line where a limb lies over the body: its width (share of the scale), its tone. None goes round
#                          the figure: with one, image 1 looks finished and the model leaves it as it is (akane, airi: flat
#                          tubes without toes; akane drawn twice from a paint without it: a finished figure)
SMOOTH = 0.03            # the trunk's corners are rounded over this share of the scale
REACH = 0.8              # how far from a bone the outline is looked for, share of the scale
CLAIM = 0.08             # today's padded body this near a measured part belongs to that part
TOES = 0.2               # a foot in a shoe is rounded over this share of the shoe's width
TOE_HALF = 0.6           # a shoe's width is taken beyond this share of the way from the ankle to its tip
FOOT_IN = 0.11           # a foot is painted this far inside its shoe (share of the shoe's width)
SPECKS, SPECK_NEAR = 0.03, 14  # holes in the skin find this small (share of the scale) and this near the skin's colour (Lab) are skin
CLOTH = 3                # so much less yellow (Lab b) than the face: cloth (shaded skin 0 to 1.4 less, cloth 4.4 to 11.3)
GLOVED = 0.4             # a hand with less bare skin than this is gloved
PIXELS, GRID = 1_000_000, 32
BORDER, MOST = 0.012, 0.98  # the soft border on the kept side: its reach (share of the shorter side), its top weight
EXTRA = ("weapon", "wheelchair", "wings", "tail")   # kept like a held thing: they are no clothes
FOREARM_FULL = 0.5       # from the elbow to the hand's middle when it is not foreshortened (share of the scale)
ELBOW_MOVE = 0.25        # an elbow found for sure is moved by this share of the trunk at most to lie on its sleeve,
SLEEVED = 0.75           # which must cover this much of the forearm
FOREARM_LONG = 1.0       # from the elbow to the hand's middle, against the upper arm's length
FOREARM_LEAST, FOREARM_MOST = 0.15, 0.95  # and the shortest and longest it may be (shares of the scale)
MITT = 0.17, 0.12        # a hidden hand is painted this long beyond the wrist and this wide (shares of the scale)
HAND_LEAST = 0.004       # a hand find smaller than this (share of the scale squared) is a fleck
LOOSE = 0.1              # a piece of a held find smaller than this against its largest may be a bow or a badge
GLOVE_MOST = 0.12        # a glove is no larger than this (share of the scale squared)
OWN_NEAR, OWN_MOST = 0.5, 0.8  # a piece of the wings by itself: this near them (share of the scale), this much in their colours
OWN_LEAST = 0.012        # and has at least this area (share of that distance squared)
OWN_WORN = 0.25          # a piece round which more than this has these colours on the limb beside it is of what the limb wears
OWN = 4                  # a colour this many times more frequent on the wings than on the clothes is the wings'
SOLE_LEAST = 0.06        # a figure that ends nearer to the ankle than this has its foot's place already
SOLE = 0.5               # how far beyond an ankle without a foot find its sole is looked for, share of the scale
PALE, YELLOW = 1.5, 0.5   # a face less yellow than this (Lab) tells nothing; a hand below this share of it is gloved
BUCKLE, TIE_MOST = 0.5, 0.02  # a buckle reaches this far beside its strap (share of its width); cloth on it is this small (scale squared)
SLUNG = 0.02             # a strap that carries a thing comes this near to it or to a hand (share of the scale)
HUNG = 0.4               # a strap that hangs from a hand is at least this long (share of the scale)
BRIDGE = 0.2             # the widest strap or bow across a limb that shows bare on both sides of it (share of the scale)
BESIDE_BONE = 0.9        # how far from its bone a limb's own bare skin is looked for (share of its width)
ACROSS = 0.75            # and how much of the limb's width it covers there
SOCK = 0.02              # so much of a sock's length (share of the scale) tells where the ankle is
SPIKE = 0.03             # ground laid into the clothes in a spike less than twice this wide (share of the scale) is none
SCRAPS = 0.03            # clothes left with the ground round most of them: smaller than this (scale squared) is dropped
SAME_THING = 60          # colours nearer than this (sum of the channels) are one thing
SLIT = 0.03              # gaps up to twice this wide (share of the scale) between shoulder, arm and trunk are closed
SLIT_LEAST = 0.002       # an opening between the thighs smaller than this (scale squared) is none
CRUMB = 0.004            # a piece left alone in the air is a crumb of the clothes' outline below this (scale squared)
RIM = 0.08               # over such a prop the clothes' outline and tips are looked for this far from the outfit
SCRAP = 0.02             # over a prop whose layer is known, a held piece narrower than this (share of the scale) is worn
SHOWN_LEAST = 0.12       # a limb bare over a shorter stretch of its bone than this is drawn as if it were covered
SHADOW, LIT = 0.5, 12    # how far below a hem its shadow is looked for (share of the scale), what lit skin varies by (Lab L)
BESIDE = 0.3             # the ground this near a limb that is held stays as it is (share of the scale)
SHADED = 25              # skin this much darker (Lab L) than the skin that shows lies in a shade
HEM = 0.12               # below a hem the skin is let go this far (share of the scale): the old clothes' shadow lies there
STRAY, STRAY_NEAR, STRAY_SIDE = 0.05, 0.02, 0.3  # clothes the person find left out: this small against the outfit, near it, beside it
SAME = 6                 # a layer's pixel this near the still's (sum of channel differences) is what the still shows
SHADE = (0.97, 0.91, 0.90), (0.86, 0.86, 0.87)  # the shaded side of the painted skin and of the suit, against their tone
ROUND = 0.45             # the shade runs in from an edge over this share of half the shape's width
YOKE = 0.10              # the shoulders slope up to the neck by this share of the trunk
SIDES = 0.15             # the sides from waist to thigh are rounded over this share of the scale


@dataclass
class Guide:
    """What `build` returns. `image`: image 1 at the still's size; `sized`, `reference`: image 1 and the still at
    `size`; `weights`: float32 (height, width) at `size`; `body`: the measured body (bool, the still's size);
    `paint`, `let`: where flat paint lies and what is let go (bool, the still's size); `record`; `debug`; `things`: how
    much of each pixel of `size` a kept thing with its own outline takes (float32: what is held or worn on the head);
    `parts`: the finds, set right (`_parts`), None without a guide."""
    image: Image.Image
    sized: Image.Image
    reference: Image.Image
    weights: np.ndarray
    body: np.ndarray
    paint: np.ndarray
    let: np.ndarray
    record: dict
    debug: Image.Image
    things: np.ndarray = None
    parts: dict = None


def size_of(still):
    """(width, height) the base is drawn at: about a million pixels of the still's shape, on a grid of 32."""
    wide, high = still.size
    scale = (PIXELS / (wide * high)) ** 0.5
    return tuple(max(GRID, round(side * scale / GRID) * GRID) for side in (wide, high))


def _line(widths, t=PLACES):
    return [float(widths[0] + (widths[1] - widths[0]) * place) for place in t]


def measures_of(points, scores, scale):
    """What a limb of each kind is measured by (px): `scale` for the arms; for a calf the leg's own length, for a thigh
    the mean of both, brought to the trunk's size (legs told that way are nearer, a trunk is often seen at an
    angle or hidden in the clothes). `scale` where no leg's joints are sure."""
    leg = lib.leg_length(points, scores)
    leg = scale if leg is None else float(np.clip(leg * lib.LEG_TRUNK, scale / LEG_ODD, scale * LEG_ODD))
    return {"upper arm": scale, "forearm": scale, "thigh": (leg * scale) ** 0.5, "calf": leg}


def template_of():
    """Limb widths as shares of the figure's measures (`measures_of`) at `PLACES`, per kind: `WIDTHS` along `FORM`."""
    return {"kinds": {kind: [width * form for form in FORM[kind]] for kind, width in WIDTHS.items()}, "neck": _line(bo.NECK)}


def _ellipse(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _grow(mask, r):
    if r <= 0:
        return mask.astype(bool)
    if r <= FEW:
        return cv2.dilate(mask.astype(np.uint8), _ellipse(r)) > 0
    free = np.uint8(~mask.astype(bool))
    if free.all():
        return np.zeros(mask.shape, bool)
    return cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= r + 0.25  # the same circle, in no time


def _shrink(mask, r):
    return cv2.erode(mask.astype(np.uint8), _ellipse(r)) > 0 if r > 0 else mask.copy()


def _open(mask, r):
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, _ellipse(r)) > 0


def _crumbs(base, px, ground, most, keep, gone):
    """What is left of the clothes' outline in the air (bool array): pieces of `base` smaller than `most` that stand
    alone in the `ground`, were part of something larger in the picture itself (`px`), are in no find (`keep`) and lie
    along the clothes that are `gone` (a strand of hair or a claw only starts there)."""
    now, was = (np.uint8(np.abs(image.astype(np.int16) - ground).sum(-1) >= 24) for image in (base, px))
    _, whole, sizes, _ = cv2.connectedComponentsWithStats(was)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(now)
    out, along = np.zeros(now.shape, bool), _grow(gone, 4)
    for label in range(1, count):
        x, y, wide, high, area = stats[label]
        if area >= most:
            continue
        box = np.s_[y:y + high, x:x + wide]
        piece = labels[box] == label
        if keep[box][piece].mean() < 0.5 < along[box][piece].mean() and sizes[np.bincount(whole[box][piece]).argmax(), cv2.CC_STAT_AREA] > 4 * area:
            out[box] |= piece
    return out


def _touching(mask, seed):
    """The connected pieces of `mask` that `seed` lies in."""
    count, labels = cv2.connectedComponents(mask.astype(np.uint8))
    return np.isin(labels, np.setdiff1d(np.unique(labels[seed & mask]), [0]))


def _tones(px, tone, limbs, bands, bare, let, feet, ends, scale, line):
    """The colour each place of the legs and arms is painted in (float32, every pixel, RGB): that of the skin that shows
    on the same limb nearby, or on the other half of the same leg or arm, and the face's `tone` where none shows."""
    said, inner = {}, _shrink(bare, line)
    for name, band in bands.items():
        near = inner & band & _grow(band & let, round(0.3 * scale))
        if near.sum() >= 0.02 * scale * scale:
            said[name] = np.median(px[near], axis=0)
    out = np.empty((*px.shape[:2], 3), np.float32)
    out[:] = tone
    if not said:
        return out
    pair = {"thigh": "calf", "calf": "thigh", "forearm": "upper arm", "upper arm": "forearm"}
    yy, xx = np.nonzero(feet)
    calves = [name for name in bands if name.startswith("calf")]
    far = np.array([(xx - ends[name][0]) ** 2 + (yy - ends[name][1]) ** 2 for name in calves])
    for name, band in bands.items():
        own = said.get(name, said.get(f"{pair[limbs[name]['kind']]} {name[-1]}"))
        if own is None:
            continue
        out[_grow(band, 2)] = own
        if name in calves and len(xx):  # its foot
            mine = far.argmin(0) == calves.index(name)
            out[yy[mine], xx[mine]] = own
        limbs[name]["tone"] = [int(v) for v in own]
    return cv2.GaussianBlur(out, (0, 0), max(1.0, 0.04 * scale))


def _end_level(kind, cover, a, b, trunk):
    """(the limb's width at its middle, what tells it: [(share, width, off the bone), ...]) where a close cover shows for
    a part of the limb only (a stocking between a long skirt and the shoe): widths a twentieth of the bone apart against
    `FORM`. None when fewer than `END_PLACES` of them, or less than 0.7 of what shows, run as the limb does."""
    shares = np.arange(0.1, 0.96, 0.05)
    rows = lib.across(cover, a, b, trunk, 3, shares=shares)
    said = [(row[0] / np.interp(share, PLACES, FORM[kind]), (float(share), *row)) for row, share in zip(rows, shares) if row]
    if len(said) < END_PLACES:
        return None
    middle, off = np.median([v for v, _ in said]), np.median([row[2] for _, row in said])
    good = [(v, row) for v, row in said if abs(v / middle - 1) <= lib.EVEN and abs(row[2] - off) <= ASIDE * row[1]]
    if len(good) < max(END_PLACES, 0.7 * len(said)):
        return None
    return float(np.median([v for v, _ in good])), [row for _, row in good]


def _by_sock(sock, shod, plain, a, b, wide, scale):
    """Where a calf from `a` ends whose hem hides all but the sock: under a long skirt the ankle `b` is a guess. `sock`:
    the feet as they are found without their shoes, `shod`: with them (a whole boot says nothing); `plain`: what covers none of it (the ground, a prop behind), so an
    edge of the sock beside it is the leg's own; `wide`: the ankle. None when too little of it shows."""
    piece = bo.near(sock, [b], 0.1 * scale)[0][0] if sock.any() else None
    if piece is None or piece.sum() > 0.7 * _touching(shod, piece).sum():
        return None
    along = (b - a) / max(float(np.linalg.norm(b - a)), 1.0)
    aside = np.array((-along[1], along[0]))
    steps, rows = np.arange(-0.35 * scale, 0.35 * scale), []
    look = lambda mask, spots: mask[tuple(np.clip(np.round(spots).astype(int), 0, np.array(mask.shape[::-1]) - 1).T[::-1])]
    for far in np.arange(-0.2 * scale, 0.12 * scale, 2):
        spots = b + along * far + aside * steps[:, None]
        on = np.nonzero(look(piece, spots))[0]
        if len(on) < 0.25 * wide:
            continue
        low, high = steps[on[0]], steps[on[-1]]
        free = [look(plain, b + along * far + aside * (edge + way * np.arange(4, 8))[:, None]).all() for edge, way in ((low, -1), (high, 1))]
        if all(free) and 0.7 * wide < high - low < 1.35 * wide:
            rows.append((far, (low + high) / 2))
        elif free[0] != free[1]:
            rows.append((far, low + wide / 2 if free[0] else high - wide / 2))
    if len(rows) < SOCK * scale / 2:
        return None
    far, off = np.median(rows[:max(4, len(rows) // 3)], axis=0)  # further down the instep begins
    to = b + along * far + aside * off - a
    return np.float32(a + to / np.linalg.norm(to) * np.linalg.norm(b - a))


def _pieces(mask, least=0):
    """Its connected pieces of `least` pixels or more, one bool array each."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= least:
            yield labels == label


def _reach(inside, clothed, at, way, most):
    """How far from `at` along `way` the clothed figure goes on: the last pixel of `clothed` before the walk leaves
    `inside` (hair or a held thing before the body is walked through; 2 px gaps allowed). -1 when there is none."""
    steps = np.arange(max(1, int(most)))
    xs = np.round(at[0] + way[0] * steps).astype(int)
    ys = np.round(at[1] + way[1] * steps).astype(int)
    ok = (xs >= 0) & (ys >= 0) & (xs < inside.shape[1]) & (ys < inside.shape[0])
    xs, ys = np.clip(xs, 0, inside.shape[1] - 1), np.clip(ys, 0, inside.shape[0] - 1)
    out = ~(inside[ys, xs] & ok)
    gone = np.flatnonzero(out[:-2] & out[1:-1] & out[2:]) if len(out) > 2 else np.array([], int)
    stop = int(gone[0]) if len(gone) else len(out)
    on = np.flatnonzero(clothed[ys, xs][:stop] & ok[:stop])
    return int(on[-1]) if len(on) else -1


def _bounded(widths, a, b, inside, clothed, scale, offsets=None):
    """`widths` (px at `PLACES` along a to b, their middles `offsets` off the bone) clamped to the clothed outline across
    the bone there: (widths, bounds, offsets), the offsets moved where one side of the outline is nearer."""
    along = b - a
    side = np.array([-along[1], along[0]], np.float32) / max(float(np.linalg.norm(along)), 1e-6)
    out, bounds, moved = [], [], []
    for t, width, off in zip(PLACES, widths, offsets or [0.0] * len(PLACES)):
        at = a + along * t + side * off
        left, right = (_reach(inside, clothed, at, side * way, REACH * scale) for way in (-1, 1))
        bound = 0 if max(left, right) < 0 else max(left, 0) + max(right, 0) + 1
        width = float(min(width, bound))
        half = width / 2
        if half > max(left, 0):
            off += half - max(left, 0)
        elif half > max(right, 0):
            off -= half - max(right, 0)
        out.append(width)
        bounds.append(int(bound))
        moved.append(off)
    return out, bounds, moved


def _band(shape, a, b, widths, offsets=None, by=1.0):
    """A limb from a to b as a bool array: its widths (px) at `PLACES`, round at both ends."""
    mask = np.zeros(shape, np.uint8)
    along = b - a
    length = float(np.linalg.norm(along))
    side = np.array([-along[1], along[0]], np.float32) / max(length, 1e-6)
    offsets = offsets or [0.0] * len(PLACES)
    for t in np.linspace(0, 1, max(2, int(np.ceil(length / 2))) + 1):
        width = float(np.interp(t, PLACES, widths)) * by
        if width >= 1:
            x, y = a + along * t + side * float(np.interp(t, PLACES, offsets))
            cv2.circle(mask, (round(float(x)), round(float(y))), max(1, round(width / 2)), 1, -1)
    return mask > 0


def _in_shoe(shoe, end, width):
    """A foot in its `shoe` (bool arrays), a flat shape: the shoe less its sides, the toes' end round (a sole's corners
    are the shoe's), straight from the leg's `end` (the shin's last bit) to them. None when nothing is left."""
    foot = _shrink(shoe, round(FOOT_IN * width))
    toes = _open(foot, round(TOES * width))
    if not toes.any():
        return None
    hull = cv2.convexHull(np.argwhere(toes | end)[:, ::-1].astype(np.int32))
    return foot & (cv2.fillConvexPoly(np.zeros(shoe.shape, np.uint8), hull, 1) > 0)


def _trunk(shape, points, scale, inside, clothed):
    """The trunk as one smooth shape (bool array) and its record: body_outline's half widths, unpadded, each side
    clamped to the clothed outline at the shoulders, the waist and the hips."""
    top, bottom = points[list(bo.SHOULDERS)].mean(0), points[list(bo.HIPS)].mean(0)
    down = bottom - top
    span = float(np.linalg.norm(points[bo.SHOULDERS[0]] - points[bo.SHOULDERS[1]]))
    hips = float(np.linalg.norm(points[bo.HIPS[0]] - points[bo.HIPS[1]]))
    square = np.array([-down[1], down[0]], np.float32) / max(float(np.linalg.norm(down)), 1e-6)
    said, sides = {}, []
    for name, share, half in (("shoulders", 0, max(bo.SHOULDER_HALF * span, bo.SIDE_HALF * scale)),
                              ("waist", bo.WAIST_AT, max(bo.WAIST_HALF * span, bo.SIDE_WAIST_HALF * scale)),
                              ("hips", bo.HIPS_AT, max(bo.HIP_HALF * hips, bo.SIDE_HALF * scale))):
        centre = top + down * share
        pair, bound = [], []
        for way in (-1, 1):
            far = _reach(inside, clothed, centre, square * way, REACH * scale)
            bound.append(far)
            pair.append(centre + square * way * (min(half, far) if far > 0 else half))
        sides.append(pair)
        said[name] = {"template": round(float(half), 1), "bound": bound,
                      "value": [round(float(min(half, far) if far > 0 else half), 1) for far in bound]}
    (a, b), (c, d), (e, f) = sides
    polygon = np.array([a, b, d, f, top + down * bo.CROTCH_AT, e, c], np.float32)
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 1)
    smooth = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), max(1.0, SMOOTH * scale)) > 0.5
    return smooth, said


def _sides(trunk, legs, points, scores, scale):
    """`trunk` with its sides from the waist to the thighs as one curve; nothing between the legs."""
    small = cv2.resize(np.uint8(trunk | legs), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, _ellipse(max(1, round(SIDES * scale * 0.25)))).astype(np.float32)
    closed = cv2.resize(cv2.GaussianBlur(closed, (0, 0), max(0.6, 0.01 * scale)), trunk.shape[::-1]) > 0.5
    top, bottom = points[list(bo.SHOULDERS)].mean(0), points[list(bo.HIPS)].mean(0)
    down = bottom - top
    yy, xx = np.mgrid[:trunk.shape[0], :trunk.shape[1]].astype(np.float32)
    place = ((xx - top[0]) * down[0] + (yy - top[1]) * down[1]) / float(down @ down)
    return trunk | (closed & (place > 0.45) & (place <= 1.0))


def _yoke(shape, points, scale, neck, arm):
    """From the neck's sides down to the shoulders, which slope: the skin above the suit."""
    left, right = points[bo.SHOULDERS[0]], points[bo.SHOULDERS[1]]
    top = (left + right) / 2
    up = top - points[list(bo.HIPS)].mean(0)
    side = np.array([-up[1], up[0]], np.float32) / max(float(np.linalg.norm(up)), 1e-6)
    if (right - left) @ side < 0:
        side = -side
    lift = up / max(float(np.linalg.norm(up)), 1e-6)
    line = [left, left + lift * arm * 0.45, top + up * YOKE - side * neck / 2, top + up * YOKE + side * neck / 2,
            right + lift * arm * 0.45, right]
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.int32(np.round(line))], 1)
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), max(1.0, 0.012 * scale)) > 0.5


def _unspeckled(skin, px, r):
    """The skin find `skin` with its holes filled up to about 2 `r` across, where the picture has the colour of the skin
    around them: a highlight is found in specks at times."""
    if r < 1 or not skin.any():
        return skin
    solid, lab = skin.astype(np.float32), cv2.cvtColor(px, cv2.COLOR_RGB2LAB).astype(np.float32)
    weight = cv2.GaussianBlur(solid, (0, 0), r / 2)
    around = cv2.GaussianBlur(lab * solid[..., None], (0, 0), r / 2) / np.maximum(weight, 1e-3)[..., None]
    same = np.linalg.norm(lab - around, axis=-1) < SPECK_NEAR
    return skin | (cv2.morphologyEx(np.uint8(skin), cv2.MORPH_CLOSE, _ellipse(r)) > 0) & same


def _shown(bare, a, b, widths, offsets):
    """(from, to): the longest stretch of a to b, in shares of it, where the limb lies bare across most of its width."""
    along = b - a
    side = np.array([-along[1], along[0]], np.float32) / max(float(np.linalg.norm(along)), 1e-6)
    places, runs, start = np.linspace(0, 1, 41), [], None
    for t in places:
        half = float(np.interp(t, PLACES, widths)) * 0.35
        at = a + along * t + side * float(np.interp(t, PLACES, offsets))
        xy = np.int32(np.round(at + side * np.linspace(-half, half, 7)[:, None]))
        x, y = np.clip(xy[:, 0], 0, bare.shape[1] - 1), np.clip(xy[:, 1], 0, bare.shape[0] - 1)
        if bare[y, x].mean() >= 0.7:
            start = t if start is None else start
            runs.append((t - start, start, t))
        else:
            start = None
    return max(runs)[1:] if runs else (0.0, 0.0)


def _lit(light, a, b, widths, offsets, low, top, reach):
    """Where along a to b, from `low` on, a limb leaves the shadow of the hem above it (`light`: Lab L): the first place
    lit about as widely as any up to `top`. `low` when there is no such place within `reach`, all three in shares of a
    to b."""
    side = np.array([a[1] - b[1], b[0] - a[0]], np.float32) / max(float(np.linalg.norm(b - a)), 1e-6)
    places, rows = np.linspace(low, top, 61), []
    for t in places:
        half = float(np.interp(t, PLACES, widths)) * 0.42
        at = a + (b - a) * t + side * float(np.interp(t, PLACES, offsets))
        xy = np.int32(np.round(at + side * np.linspace(-half, half, 21)[:, None]))
        rows.append(light[np.clip(xy[:, 1], 0, light.shape[0] - 1), np.clip(xy[:, 0], 0, light.shape[1] - 1)])
    lit = (np.array(rows) >= np.percentile(rows, 75) - LIT).mean(1)
    first = float(places[int(np.argmax(lit >= 0.9 * lit.max()))])
    return first if first - low <= reach else low


def _tone(px, bare, parts, points):
    """The face's skin tone (RGB): the median of the bare skin found in the head."""
    face = bare & (parts.get("face", parts["head"]) | parts["head"])
    if face.sum() < 20:
        x, y = np.round(points[bo.NOSE]).astype(int)
        patch = px[max(0, y - 3):y + 4, max(0, x - 3):x + 4].reshape(-1, 3)
        return np.median(patch, axis=0) if len(patch) else np.array((235, 200, 180), np.float32)
    return np.median(px[face], axis=0)


def unboxed(mask, sure=None):
    """`mask` without the pieces that are the inside of a find's box: the segmenter at times fills what lies around a
    small thing up to its box, and such a piece has two straight sides that meet. A real edge runs that straight
    along one side at most (a hem). With `sure`, another find of the same thing, one such side is enough for a piece
    that is mostly not in it."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    out = mask.copy()
    least = max(8, round(BOX_LEAST * max(mask.shape)))
    for label in range(1, count):
        x, y, wide, high, _ = stats[label]
        if wide < least or high < least:
            continue
        piece = labels[y:y + high, x:x + wide] == label
        rows = [piece[0].mean() >= BOXED, piece[-1].mean() >= BOXED]
        columns = [piece[:, 0].mean() >= BOXED, piece[:, -1].mean() >= BOXED]
        doubted = sure is not None and sure[y:y + high, x:x + wide][piece].mean() < 0.5
        if (any(rows) and any(columns)) or (doubted and any(rows + columns)):
            out[y:y + high, x:x + wide][piece] = False
    return out


def at_head(worn, face, hair):
    """The pieces of a "headwear" or "hair ornament" find that are worn there: their middle lies no lower than the face
    does, or they lie in the hair. A bow or a tie on the chest is found as headwear too, and is clothing."""
    rows = np.flatnonzero(face.any(1))
    if not len(rows):
        return worn
    low = rows[-1] + 0.15 * (rows[-1] - rows[0])
    out = np.zeros_like(worn)
    for piece in _pieces(worn):
        ring = _grow(piece, max(2, round(0.004 * max(worn.shape)))) & ~piece
        if np.flatnonzero(piece.any(1)).mean() <= low or (ring & hair).sum() > 0.5 * ring.sum():
            out |= piece
    return out


def own_head(parts):
    """(head, face, what is neither) of the "head" and "face" finds: the figure's are the largest piece and those round
    it; a face on a badge or a doll is found as well."""
    pieces = sorted(_pieces(parts["head"]), key=lambda piece: -piece.sum())
    if len(pieces) < 2:
        return parts["head"], parts["face"], np.zeros_like(parts["head"])
    rows, columns = (np.flatnonzero(pieces[0].any(axis)) for axis in (1, 0))
    more = 0.25 * max(len(rows), len(columns))
    head = np.zeros_like(parts["head"])
    for piece in pieces:
        y, x = np.argwhere(piece).mean(0)
        if rows[0] - more <= y <= rows[-1] + more and columns[0] - more <= x <= columns[-1] + more:
            head |= piece
    return head, parts["face"] & _grow(head, 6), (parts["head"] | parts["face"]) & ~_grow(head, 6)


def _as_skin(light, mask, tone):
    """The gloved hand `mask` in the skin's `tone` (RGB float, every pixel): its own folds and lines by their lightness."""
    low, high = np.percentile(light[mask], (10, 90))
    rel = np.clip((light.astype(np.float32) - low) / max(float(high - low), 8.0), -2, 1)
    return np.clip(tone * (0.82 + 0.18 * rel)[..., None], 0, 255)


def _far(xx, yy, a, b):
    """How far each pixel lies from the line between `a` and `b`."""
    a, b = np.float32(a), np.float32(b)
    along = b - a
    share = np.clip(((xx - a[0]) * along[0] + (yy - a[1]) * along[1]) / max(float(along @ along), 1.0), 0, 1)
    return np.hypot(xx - a[0] - share * along[0], yy - a[1] - share * along[1])


def _bridged(bare, worn, a, b, on, wide, scale, others=()):
    """What a strap, a garter or a bow (`worn`) covers of a limb from `a` to `b` (and `on` beyond, about `wide` across)
    that is bare on both sides of it: the gap closed by lines that run along the limb, so that the outline goes on from
    the one bare part to the other. Skin nearer to one of the `others` (bones) is another limb's. A list of (mask, first
    and last place along the limb in pixels)."""
    a, b = np.float32(a), np.float32(b)
    along = (b - a) / max(float(np.linalg.norm(b - a)), 1.0)
    end, near = b + along * on, BESIDE_BONE * wide
    x0, y0 = np.maximum(np.floor(np.minimum(a, end) - near), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(np.maximum(a, end) + near), bare.shape[::-1]).astype(int)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return []
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    place = (xx - a[0]) * along[0] + (yy - a[1]) * along[1]
    aside = (yy - a[1]) * along[0] - (xx - a[0]) * along[1]
    mine = bare[y0:y1, x0:x1] & (np.abs(aside) < near) & (place > -near) & (place < float(np.linalg.norm(end - a)))
    own = _far(xx, yy, a, end)
    for bone in others:
        mine &= own < _far(xx, yy, *bone)
    step = max(1, round(BRIDGE * scale / 40))
    small = cv2.resize(np.float32(mine), None, fx=1 / step, fy=1 / step, interpolation=cv2.INTER_AREA)
    small = cv2.copyMakeBorder(np.uint8(small > 0.5), 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=0)
    size = round(BRIDGE * scale / step) | 1
    closed = np.zeros_like(small)
    for turn in np.radians((-30, -15, 0, 15, 30)):
        to = (along[0] * np.cos(turn) - along[1] * np.sin(turn), along[0] * np.sin(turn) + along[1] * np.cos(turn))
        line, half = np.zeros((size, size), np.uint8), size // 2
        cv2.line(line, *(tuple(int(round(half + sign * half * v)) for v in to) for sign in (-1, 1)), 1, 1)
        closed |= cv2.morphologyEx(small, cv2.MORPH_CLOSE, line)
    closed = cv2.resize(np.float32(closed[24:-24, 24:-24]), mine.shape[::-1], interpolation=cv2.INTER_LINEAR) > 0.5
    out = []
    for piece in _pieces(closed & worn[y0:y1, x0:x1] & ~mine, CRUMB * scale * scale):
        first, last = np.percentile(place[piece], (2, 98))
        beside = _grow(piece, 4) & mine
        rows = (place > first) & (place < last) & (closed | mine)
        wide_here, all_here = (float(np.ptp(np.percentile(aside[part], (3, 97)))) for part in (piece, rows))
        if last - first > BRIDGE * scale or wide_here < ACROSS * all_here:
            continue  # a skirt's corner beside a slit
        if min((beside & (place < first + 0.3 * (last - first))).sum(), (beside & (place > last - 0.3 * (last - first))).sum()) < 4:
            continue  # bare on one side only: a hem's own curve
        mask = np.zeros(bare.shape, bool)
        mask[y0:y1, x0:x1] = piece
        out.append((mask, float(first), float(last)))
    return out


def _whole(px, kept, room, margin=None, near=0):
    """`kept` (wings, a tail) with the pieces of `room` that go on from it in its own colours: where it passes behind a
    leg its end is found as part of the leg. Its own colours are those far more frequent on it than in `room`. A piece
    that shows by itself, between the legs, counts up to `near` px away when nearly all of it has these colours and it
    has the ground beside it. None whose colours go on over the limb beside it is one (a stocking's edge). At last
    what goes on into the `margin` round the limbs."""
    if kept.sum() < 500 or not room.any():
        return kept
    lab = cv2.cvtColor(px, cv2.COLOR_RGB2LAB) >> 4
    bins = lab[..., 0].astype(np.int32) * 256 + lab[..., 1] * 16 + lab[..., 2]
    on, off = (np.bincount(bins[mask], minlength=4096) / mask.sum() for mask in (kept, room))
    own = (on > 0.004) & (on > OWN * off)
    r = max(2, round(0.004 * min(kept.shape)))
    alike = cv2.morphologyEx(np.uint8(_open(own[bins] & room, 1)), cv2.MORPH_CLOSE, _ellipse(r)) > 0
    out, touching = kept.copy(), _grow(kept, 3 * r)
    far = cv2.distanceTransform(np.uint8(~kept), cv2.DIST_L2, 5)
    plain = np.abs(px.astype(np.int16) - oz._corner(px)).sum(-1) < oz.GROUND_NEAR
    for piece in _pieces(alike & room, 200):
        ring = _grow(piece, 2 * r) & ~piece
        if margin is not None and (own[bins] & margin & ring).sum() > OWN_WORN * ring.sum():
            continue
        alone = (piece.sum() > OWN_LEAST * near * near and far[piece].min() <= near
                 and own[bins[piece]].mean() > OWN_MOST and plain[ring].mean() > 0.3)
        if (piece & touching).any() or alone:
            out |= piece
            touching |= _grow(piece, 3 * r)
    if margin is not None:
        more = cv2.morphologyEx(np.uint8(_open(own[bins] & margin, 1)), cv2.MORPH_CLOSE, _ellipse(r)) > 0
        out |= _touching(more | out, out) & _grow(out, 10 * r)
    return out


def _sole(free, knee, ankle, most, half):
    """Where a foot that no find names ends: (the middle of its end, how far beyond the `ankle` that is). `free` is the
    figure's own there; looked for at most `most` on along the shin, within `half` beside it (px)."""
    along = (ankle - knee) / max(float(np.linalg.norm(ankle - knee)), 1.0)
    yy, xx = np.nonzero(free)
    off = np.stack([xx, yy], 1) - ankle
    far, side = off @ along, off @ np.float32((-along[1], along[0]))
    ok = (far > -0.2 * half) & (far < most) & (np.abs(side) < half)
    near = np.zeros(free.shape, bool)
    near[yy[ok], xx[ok]] = True
    near = _open(near, max(2, round(0.1 * half)))
    foot = max(_pieces(near), key=lambda piece: piece.sum(), default=None)
    if foot is None:
        return ankle, 0.0
    spots = np.argwhere(foot)[:, ::-1].astype(np.float32)
    far = (spots - ankle) @ along
    end = float(np.percentile(far, 99))
    return spots[far > 0.85 * end].mean(0) if end > 0 else ankle, end


def _shoes(parts, points, scores):
    """What the foot find left out of a shoe (the find of a stockinged foot in a loafer is the stocking): the figure's
    own pixels that no other find claims, beside a found foot, no farther from it than one and a half times its size, and farther
    from the knee than its middle."""
    out = np.zeros(parts[oz.FOOT].shape, bool)
    claimed = np.any([mask for key, mask in parts.items() if key not in (oz.FIGURE, oz.FOOT)], axis=0)
    free = _open(parts[oz.FIGURE] & ~claimed & ~parts[oz.FOOT], 2)
    for foot in _pieces(parts[oz.FOOT]):
        area, middle = float(foot.sum()), np.argwhere(foot).mean(0)[::-1]
        knees = [points[i] for i in bo.KNEES if scores[i] >= SURE]
        if area < HAND_LEAST * bo.scale_of(points, scores) ** 2 or not knees:
            continue
        knee = min(knees, key=lambda at: np.linalg.norm(at - middle))
        far = cv2.distanceTransform(np.uint8(~foot), cv2.DIST_L2, 5)
        yy, xx = np.nonzero(free & (far < 1.6 * np.sqrt(area)))
        beyond = np.hypot(xx - knee[0], yy - knee[1]) > np.linalg.norm(middle - knee)
        near = np.zeros(foot.shape, bool)
        near[yy[beyond], xx[beyond]] = True
        touching, whole = _grow(foot, 4), foot.copy()
        for piece in _pieces(near):
            if (piece & touching).any() and piece.sum() < 3 * area:
                whole |= piece
        if whole.sum() > 1.05 * area:  # the stocking and its shoe are one foot, a strap's lines included
            r = max(2, round(0.015 * bo.scale_of(points, scores)))
            out |= (cv2.morphologyEx(np.uint8(whole), cv2.MORPH_CLOSE, _ellipse(r)) > 0) & parts[oz.FIGURE] & ~parts[oz.KEPT[2]]
    return out


def _between(legs, cloth, ground, others):
    """The clothes `cloth` that hang between the two legs in front of nothing but the ground: between the legs' inner
    outlines (rows where `legs` has a gap), nearer to `ground` that shows than to any of `others` (the hair, a thing
    whose own layer is not known). Left there, the drawing widens the thighs over them."""
    out = np.zeros(cloth.shape, bool)
    if not ground.any():
        return out
    for y in np.flatnonzero(legs.any(1)):
        xs = np.flatnonzero(legs[y])
        cut = int(np.argmax(np.diff(xs))) if len(xs) > 1 else 0
        if len(xs) > 1 and xs[cut + 1] - xs[cut] > 1:
            out[y, xs[cut] + 1:xs[cut + 1]] = True
    out &= cloth
    if others.any() and out.any():
        far = lambda mask: cv2.distanceTransform(np.uint8(~mask), cv2.DIST_L2, 5)
        near = far(ground) < far(others)
        for piece in _pieces(out):  # one gap shows one thing: what most of it is nearer to
            if near[piece].mean() < 0.5:
                out &= ~piece
    return out


def _off_colour(px, hands, face):
    """The pieces of `hands` that wear a glove by their colour, whatever the skin find says: the light part of bare skin
    is as yellow as the face's, a white or a dark glove is not. Nothing where the face itself is as pale as a sheet."""
    out = np.zeros(hands.shape, bool)
    if not face.any():
        return out
    lab = cv2.cvtColor(np.float32(px) / 255, cv2.COLOR_RGB2LAB)

    def yellow(mask):
        light, b = lab[mask][:, 0], lab[mask][:, 2]
        return float(np.median(b[light >= np.percentile(light, 40)]))

    if (skin := yellow(face)) < PALE:
        return out
    for hand in _pieces(hands):
        if yellow(hand) < YELLOW * skin:
            out |= hand
    return out


def _shade(mask, dark):
    """The light on a painted shape (float, every pixel, RGB): 1 along its middle, `dark` at its edges."""
    inner = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    r = max(1.0, float(np.percentile(inner[mask], 95))) if mask.any() else 1.0
    half = cv2.GaussianBlur(cv2.dilate(inner, _ellipse(round(min(r, 60)))), (0, 0), max(1.0, r / 2))
    far = np.clip(inner / np.maximum(ROUND * half, 1), 0, 1)[..., None]
    far = far * far * (3 - 2 * far)
    return np.float32(dark) + (1 - np.float32(dark)) * far


def _held(held, person, hand, weapon):
    """A find of held things without its pieces that lie on the figure and touch no hand: the small ones (a bow, a
    badge), and beside a weapon the large ones that are none (a pouch at the belt)."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(held))
    if count < 3:
        return held
    by_hand, most = _grow(hand, 6), LOOSE * stats[1:, cv2.CC_STAT_AREA].max()
    out = held.copy()
    for label in range(1, count):
        piece = labels == label
        if stats[label, cv2.CC_STAT_AREA] < most or (weapon.any() and weapon[piece].mean() < 0.1):
            if person[piece].mean() > 0.8 and not (piece & by_hand).any():
                out &= ~piece
    return out


def _not_worn(kept, garment):
    """`kept` (wings, a held thing) without what is really a garment: where both finds claim a piece, it goes to the one
    it borders on more of its rim (a coat's back taken for a wing, a jacket's pocket for a held case)."""
    both = kept & garment
    if not both.any():
        return kept
    r = max(2, round(0.006 * min(kept.shape)))
    worn, own = _open(garment & ~both, r // 2), _open(kept & ~both, r // 2)  # (one find's rim round the other is neither)
    out = kept.copy()
    for piece in _pieces(_open(both, r)):
        ring = _grow(piece, r)
        if (ring & worn).sum() > (ring & own).sum():
            out &= ~_grow(piece, r)
    return out


def _by_strap(held, strap, scale):
    """The held things' find without the cloth it takes along with a strap (a tie that lies over it): the small pieces
    that hang on it and reach further beside it than a buckle does."""
    out = held.copy()
    for piece in _pieces(strap, 0.002 * scale * scale):
        wide = piece.sum() / max(cv2.minAreaRect(cv2.findNonZero(np.uint8(piece)))[1])
        near = round(BUCKLE * wide)
        close, by = _grow(piece, near), _grow(piece, near + 3)
        for loose in _pieces(held & ~close):
            if loose.sum() < TIE_MOST * scale * scale and (loose & by).any():
                out &= ~_grow(loose, near + 1) | strap
    return out


def _slung(strap, held, hands, garment, scale):
    """The pieces of the engine's carried straps that carry something: they reach a held thing or a hand. A harness, a
    ribbon or a coat's braid that hangs from the shoulder reaches none, or lies in the find of the garment it is of."""
    near = _grow(held | hands, round(SLUNG * scale))
    return np.any([piece for piece in _pieces(strap) if (piece & near).any() and garment[piece].mean() < 0.5]
                  or [np.zeros_like(strap)], axis=0)


def _hung(strap, hands, scale):
    """The long thin pieces of a "strap" find that a hand holds (a bag's strap that hangs from it): no clothing."""
    out, near = np.zeros_like(strap), _grow(hands, 6)
    for piece in _pieces(strap, 0.002 * scale * scale):
        if (piece & near).any():
            long = max(cv2.minAreaRect(cv2.findNonZero(np.uint8(piece)))[1])
            if long >= HUNG * scale and long * long >= oz.STRAP_LONG * piece.sum():
                out |= piece
    return out


def _gloves(parts, points, scores):
    """The "strap" pieces that are a gloved hand: a sure wrist lies in them and no hand was found for that arm."""
    scale = bo.scale_of(points, scores)
    out = np.zeros_like(parts[oz.HAND])
    tips = hands_at(points, scores, parts[oz.HAND], scale, parts[oz.FIGURE])
    for side, wrist in zip("LR", bo.WRISTS):
        if side in tips or scores[wrist] < SURE:
            continue
        x, y = np.round(points[wrist]).astype(int)
        for piece in _pieces(unboxed(parts[oz.STRAP])):
            if piece[max(0, y - 5):y + 6, max(0, x - 5):x + 6].any() and piece.sum() < GLOVE_MOST * scale * scale:
                out |= piece
    return out


def _parts(masks, shape, pose=None):
    """What the zones need of the finds, by phrase: hair with the long hair, what is held with weapon and wheelchair."""
    masks = {key.replace("_", " "): np.asarray(value).astype(bool) for key, value in masks.items()
             if key not in ("points", "scores")}
    nothing = np.zeros(shape, bool)
    parts = {phrase: masks.get(phrase, nothing).copy() for phrase in (*oz.PHRASES, LONG_HAIR, "face", "skin", *EXTRA)}
    boxes = parts[oz.HAND] & ~(hands := unboxed(parts[oz.HAND], parts["skin"] if parts["skin"].any() else None))
    for piece in _pieces(hands & masks.get("weapon", nothing)):  # a gun's pale grip is found as a hand: no hand lies in
        whole = _touching(hands, piece)                           # the weapon's own find
        if (whole & masks["weapon"]).sum() > 0.5 * whole.sum() and (whole & parts["skin"]).sum() < 0.5 * whole.sum():
            hands &= ~whole
    parts[oz.HAND] = hands
    parts["skin"] = unboxed(parts["skin"] & ~_grow(boxes, 2))
    parts["head"], parts["face"], other = own_head(parts)
    parts["skin"] &= ~_grow(other, 6)
    parts["hair"] = parts["hair"] | parts[LONG_HAIR]
    for phrase in oz.WORN:
        parts[phrase] = at_head(parts[phrase], parts["face"] if parts["face"].any() else parts["head"] & ~parts["hair"], parts["hair"])
    if pose is not None:
        parts[oz.HAND] |= (gloves := _gloves(parts, *pose))
        parts[oz.STRAP] &= ~gloves
    garment = masks.get("garment", nothing) & ~parts["hair"]
    for phrase in (oz.KEPT[2], "weapon", "wings", "tail"):
        parts[phrase] = _not_worn(parts[phrase], garment)
    parts[oz.KEPT[2]] = _held(parts[oz.KEPT[2]] | parts["weapon"], parts[oz.FIGURE], parts[oz.HAND], parts["weapon"])
    parts["weapon"] &= parts[oz.KEPT[2]]
    parts["sock"] = parts[oz.FOOT] & parts["leg"]
    if pose is not None:
        # a fleck near the ankle would be taken for its foot, in place of the foot itself
        parts[oz.FOOT] = np.any([piece for piece in _pieces(parts[oz.FOOT])
                                 if piece.sum() >= 0.5 * HAND_LEAST * bo.scale_of(*pose) ** 2] or [nothing], axis=0)
        parts[oz.FOOT] |= _shoes(parts, *pose)
    # by what is held, before a wheelchair or a tail counts as such; with nothing held a strap is part of the clothes
    parts[oz.CARRIED] = oz.carried(parts, pose) if parts[oz.KEPT[2]].any() else nothing
    if pose is not None:
        parts[oz.CARRIED] = _slung(parts[oz.CARRIED] | _hung(parts[oz.STRAP], parts[oz.HAND], bo.scale_of(*pose)),
                                   parts[oz.KEPT[2]], parts[oz.HAND], garment, bo.scale_of(*pose))
        parts[oz.KEPT[2]] = _by_strap(parts[oz.KEPT[2]], parts[oz.CARRIED], bo.scale_of(*pose))
        parts["weapon"] &= parts[oz.KEPT[2]]
    for phrase in EXTRA:
        parts[oz.KEPT[2]] |= parts[phrase]
    return parts


def _strays(px, parts, outfit):
    """`outfit` with the small pieces beside it that are clothing too: what the person find has and the outfit's
    opening dropped, straps that carry nothing, and what no find covers but touches the clothes and nothing that is kept
    (a fur's tips), or lies against them for `STRAY_SIDE` of its rim, or is a mere fleck. (Against the outfit counts as
    well where nothing kept is near: the finds have holes.) What touches a hand is held,
    what only comes near the clothes hangs or floats there; what touches the head or the hair is their rim."""
    kept = parts[oz.HAND].copy()
    for phrase in (*oz.KEPT, *oz.WORN, oz.CARRIED):
        kept |= parts[phrase]
    ground = np.abs(px.astype(np.int16) - oz._corner(px)).sum(-1) < oz.GROUND_NEAR
    person = parts[oz.FIGURE]
    own = (person | parts[oz.STRAP]) & ~kept & ~ground
    left = ~ground & ~kept & ~outfit
    clothes = _grow(_open(own, round(oz.RIM * min(ground.shape) / 2)), 3)  # not a find's rim
    by_hand, by_head = _grow(parts[oz.HAND], 6), _grow(parts[oz.KEPT[0]] | parts["hair"], 3)
    by_kept, by_outfit = by_head | _grow(kept, 3), _grow(outfit, 2)
    near = cv2.distanceTransform(np.uint8(~outfit), cv2.DIST_L2, 5) <= STRAY_NEAR * min(outfit.shape)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(left))
    most, fleck = STRAY * outfit.sum(), 0.00004 * outfit.size
    out = outfit.copy()
    for label in np.unique(labels[(near | own) & left]):
        x, y, wide, high, area = stats[label]
        if not label or area > most:
            continue
        at = np.s_[max(0, y - 2):y + high + 2, max(0, x - 2):x + wide + 2]
        piece = labels[at] == label
        if (piece & by_hand[at]).any():
            continue
        rim = piece & ~_shrink(np.pad(piece, 1), 1)[1:-1, 1:-1]
        beside = (rim & clothes[at]).sum() >= STRAY_SIDE * rim.sum()
        against = (rim & by_outfit[at]).sum() >= STRAY_SIDE * rim.sum() and not (piece & by_kept[at]).any()
        found = own[at][piece].mean() > 0.5 and not (piece & by_head[at]).any()
        alone = (piece & clothes[at]).any() and not (piece & by_kept[at]).any()
        # (a thin line between the clothes and a kept thing is that thing's own edge)
        if found or alone or against or (area <= fleck and not (piece & by_head[at]).any()) or (beside and _shrink(piece, 3).any()):
            out[at] |= _grow(piece, 2) & ~kept[at]
    return out


def _weights(let, size):
    """(weights, one): 1 where `let` is, at `size`; a soft border on the other side only."""
    one = cv2.resize(let.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0
    r = max(3, round(BORDER * min(size)))
    soft = cv2.GaussianBlur(_grow(one, r).astype(np.float32), (0, 0), r / 2) * MOST
    return np.where(one, np.float32(1), soft).astype(np.float32), one


def _sized(image, still, size, let=None, known=None):
    """`image` and `still` at `size`; the same wherever nothing was let go or laid in (`let`, `known`)."""
    def at(picture):
        shrink = size[0] * size[1] < picture.width * picture.height
        return cv2.resize(np.asarray(picture), size, interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)
    guide, reference = at(image), at(still)
    if let is not None:
        same = cv2.resize(np.float32(let | known), size, interpolation=cv2.INTER_AREA) == 0
        guide[same] = reference[same]
    return Image.fromarray(guide), Image.fromarray(reference)


def _debug(px, body, paint, points, scores, limbs, spans):
    canvas = px.copy()
    for mask, colour, thick in ((body, (255, 0, 0), 2), (paint, (0, 110, 255), 1)):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(canvas, contours, -1, colour, thick, cv2.LINE_AA)
    colours = {"seen": (0, 170, 60), "tight": (0, 150, 220), "told": (240, 140, 0), "template": (150, 60, 220), "unknown": (140, 140, 140)}
    for name, limb in limbs.items():
        a, b = (tuple(int(v) for v in np.round(at)) for at in spans[name])
        cv2.line(canvas, a, b, colours[limb["source"]], 3, cv2.LINE_AA)
    for (x, y), score in zip(points, scores):
        cv2.circle(canvas, (round(float(x)), round(float(y))), 5, (0, 0, 0) if score >= SURE else (200, 200, 200), -1)
    return Image.fromarray(canvas)


def hands_at(points, scores, hands, scale, person=None):
    """Where the forearms end, {"L": (x, y), "R": ...}: the hand at a wrist that is sure; for an unsure wrist (a crossed
    or a hidden arm, or one that lies off the `person`) the hand that lies a forearm's length from the elbow. Both arms
    are settled together, a hand goes to one arm. A side is left out when no hand fits."""
    on = _grow(person | hands, round(0.03 * scale)) if person is not None else None

    def sure(wrist):
        x, y = np.round(points[wrist]).astype(int)
        return scores[wrist] >= SURE and (on is None or (0 <= y < on.shape[0] and 0 <= x < on.shape[1] and on[y, x]))

    count, _, stats, centres = cv2.connectedComponentsWithStats(hands.astype(np.uint8))
    middles = [centres[i] for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= HAND_LEAST * scale * scale]
    costs = {}
    for side, shoulder, elbow, wrist in zip("LR", bo.SHOULDERS, bo.ELBOWS, bo.WRISTS):
        costs[side] = [np.inf] * len(middles)
        if min(scores[shoulder], scores[elbow]) < bo.LEAST:
            continue
        upper = float(np.linalg.norm(points[elbow] - points[shoulder]))
        for i, middle in enumerate(middles):
            long = float(np.linalg.norm(middle - points[elbow]))
            near = sure(wrist) and min(np.linalg.norm(at - points[wrist]) for at in middles) <= 1.5 * bo.HAND_REACH * scale
            if near:
                far = float(np.linalg.norm(middle - points[wrist]))
                costs[side][i] = far if far <= 1.5 * bo.HAND_REACH * scale else np.inf
            elif FOREARM_LEAST * scale <= long <= FOREARM_MOST * scale:
                costs[side][i] = abs(long - FOREARM_LONG * upper)
    best, out = np.inf, {}
    for i in (None, *range(len(middles))):
        for j in (None, *range(len(middles))):
            if i is not None and i == j:
                continue
            cost = sum(0.6 * scale if at is None else costs[side][at] for side, at in (("L", i), ("R", j)))
            if cost < best:
                best = cost
                out = {side: np.float32(middles[at]) for side, at in (("L", i), ("R", j)) if at is not None}
    return out


def _covered(sleeve, hidden, hand, elbow, wide):
    """The share of a forearm of the width `wide` from `hand` to `elbow` that lies on `sleeve`, of what nothing hides
    (`hidden`), its hand left out; 0 when less than half of it can be seen."""
    along = elbow - hand
    side = np.float32([-along[1], along[0]]) / max(float(np.linalg.norm(along)), 1.0) * wide
    t, u = np.meshgrid(np.linspace(0.25, 1.0, 13), np.linspace(-0.42, 0.42, 7))
    x, y = np.round(hand + along * t.reshape(-1, 1) + side * u.reshape(-1, 1)).astype(int).T
    on = (x >= 0) & (y >= 0) & (x < sleeve.shape[1]) & (y < sleeve.shape[0])
    x, y = np.clip(x, 0, sleeve.shape[1] - 1), np.clip(y, 0, sleeve.shape[0] - 1)
    free = ~(hidden[y, x] & on)
    return float((sleeve[y, x] & on & free).sum()) / float(free.sum()) if free.mean() >= 0.5 else 0.0


def elbows_by_sleeves(points, scores, tips, sleeve, hidden, hands, scale, trunk):
    """(points, scores, {"L": how, ...}) with the elbows set where the sleeve that touches the hand ends: the forearm
    of a crossed or a raised arm is often found beside its sleeve. `sleeve`: the arm find and bare skin. An elbow is
    moved when the sleeve covers the forearm there and did not before, a sure one only by `ELBOW_MOVE` of the trunk."""
    points, scores, said = np.array(points), np.array(scores), {}
    count, labels = cv2.connectedComponents(np.uint8(sleeve | hands))
    wide = 0.13 * scale
    for side, elbow, hand in ((side, "LR".index(side), tips[side]) for side in tips):
        joint = bo.ELBOWS[elbow]
        hand = np.float32(hand)
        at = np.zeros(sleeve.shape, np.uint8)
        cv2.circle(at, tuple(int(round(float(v))) for v in hand), max(1, round(0.1 * scale)), 1, -1)
        own = np.unique(labels[(at > 0) & hands])
        mine = np.isin(labels, own[own > 0]) & sleeve & ~hands
        if mine.sum() < 0.02 * scale * scale:
            continue
        was = _covered(mine, hidden, hand, points[joint], wide)
        sure = scores[joint] >= SURE
        best, spot, covers = np.inf, None, 0.0
        for angle in np.radians(np.arange(0, 360, 5)):
            way = np.float32([np.cos(angle), np.sin(angle)])
            for long in np.arange(0.25, 0.61, 0.05):
                at = hand + way * long * scale
                far = float(np.linalg.norm(at - points[joint])) / trunk
                if sure and far > ELBOW_MOVE:
                    continue
                covered = _covered(mine, hidden, hand, at, wide)
                cost = (1 - covered) + max(0.0, FOREARM_FULL - long) + 0.3 * far
                if cost < best:
                    best, spot, covers = cost, at, covered
        said[side] = [round(was, 2), round(covers, 2)]
        if spot is not None and covers >= SLEEVED and covers - was > 0.15:
            points[joint], scores[joint] = spot, max(scores[joint], SURE)
            said[side].append("moved")
    return points, scores, said


def _none(still, size, why, let=None, body=None):
    """No guide: image 1 is the still, and what was found as the outfit is let go."""
    shape = (still.height, still.width)
    let = np.zeros(shape, bool) if let is None else let
    weights, one = _weights(let, size)
    sized, reference = _sized(still, still, size)
    return Guide(still.copy(), sized, reference, weights, np.zeros(shape, bool) if body is None else body,
                 np.zeros(shape, bool), let, {"guide": False, "why": why, "size": list(size)}, still.copy())


def build(still, masks, points, scores, layers=None, template=None, size=None, rest=REST, hold_bare=True, erase=True):
    """The guide for `still` (PIL). `masks`: the finds by phrase (`_` or spaces), bool arrays of the still's shape;
    `points` (17, 2), `scores` (17,): the body keypoints; `layers`: the still's slots (PIL RGBA of its size, lowest
    first) or None; `template`: `template_of` (None: the constants); `size`: (width, height) of the drawing (None:
    `size_of`); `rest`: 0..1, how far the figure's own factor is trusted for a covered limb of a kind not seen;
    `hold_bare`: the bare skin of limbs that were seen is held and not let go; `erase`: old clothes beside the body give
    way to the plain ground where that is thought to lie behind them. False: the body is laid over the picture and all
    else is left for the model to take off, so that a wrong find can cost nothing (a suitcase found as clothes)."""
    still = still.convert("RGB")
    px = np.asarray(still)
    shape = px.shape[:2]
    size = tuple(size or size_of(still))
    template = template or template_of()
    points = np.asarray(points, np.float32).reshape(17, 2)
    scores = np.nan_to_num(np.asarray(scores, np.float32).reshape(17))
    scale = bo.scale_of(points, scores)
    parts = _parts(masks, shape, (points, scores) if scale else None)
    person = parts[oz.FIGURE]
    four = [*bo.SHOULDERS, *bo.HIPS]
    sure = bool(scale) and scores[four].min() >= TRUNK and scores[four].mean() >= SURE
    if sure:
        scores[four] = np.maximum(scores[four], SURE)
    pose = (points, scores) if scale else None
    found = oz.figure(still, parts, pose)
    if found is None:
        return _none(still, size, "no outfit")
    outfit, today = found
    outfit = _strays(px, parts, outfit)
    for phrase in ("wings", "tail"):
        if parts[phrase].any():
            room = outfit & ~parts[phrase]
            limbs_, core = np.zeros(shape, bool), np.zeros(shape, bool)
            for bones in JOINTS.values():  # what lies on a limb's bone is the limb's
                for i, j in zip(*bones):
                    if scale and min(scores[i], scores[j]) >= SURE:
                        limbs_ |= _band(shape, points[i], points[j], [0.24 * scale] * 5)
                        core |= _band(shape, points[i], points[j], [0.17 * scale] * 5)
            room &= ~_grow(parts[oz.FOOT], round(0.03 * (scale or 0)))  # nor is a sole's shadow
            whole = _whole(px, parts[phrase], room & ~limbs_, room & limbs_ & ~core, OWN_NEAR * (scale or 0))
            parts[oz.KEPT[2]] |= whole
            outfit = outfit & ~(whole & ~parts[phrase])
            parts[phrase] = whole
    layers = [layer.convert("RGBA") for layer in layers or [] if layer.size == still.size]
    behind = oz.behind_of(layers, person) if layers else None
    known = np.zeros(shape, bool)
    if behind is not None:
        layer = np.asarray(behind)
        # where the layer itself shows on the figure (the very same colours over a patch), it is worn: a coat's back or a
        # sleeve can lie in the slot of a wing. Beside the figure it is the prop as anyone sees it
        shows = _open((np.abs(layer[..., :3].astype(np.int16) - px).sum(-1) <= SAME) & person, 3)
        known = (layer[..., 3] > 127) & ~_grow(shows, 4)
        behind = Image.fromarray(np.where(known[..., None], layer, 0).astype(np.uint8), "RGBA")
        # the clothes' own outline over the prop lies outside their finds, a fringe's tips are found as held: small pieces
        # that touch the outfit and look unlike the prop
        rim = (layer[..., 3] > 127) & ~shows & _grow(outfit, round(RIM * (scale or 0))) & ~(known & outfit)
        rim &= (np.abs(layer[..., :3].astype(np.int16) - px).sum(-1) > 3 * SAME) & ~parts["hair"] & ~parts["head"] & ~parts[oz.HAND]
        _, labels, stats, _ = cv2.connectedComponentsWithStats(rim.astype(np.uint8))
        small = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < SCRAPS * (scale or 0) ** 2)
        rim &= np.isin(labels, np.intersect1d(small, np.unique(labels[rim & _grow(outfit, 3)])))
        known |= rim
        outfit = outfit | rim
        parts[oz.KEPT[2]] &= ~rim
        behind = Image.fromarray(np.where(known[..., None], layer, 0).astype(np.uint8), "RGBA")
        if sure:  # the end of a strap or a shawl's outline over the prop, found as part of it: the prop itself looks otherwise
            scrap = known & person & parts[oz.KEPT[2]] & ~parts["hair"] & ~parts["head"] & ~parts[oz.HAND]
            scrap &= np.abs(layer[..., :3].astype(np.int16) - px).sum(-1) > 6 * SAME
            scrap &= ~_open(scrap, max(2, round(SCRAP / 2 * scale)))
            parts[oz.KEPT[2]] &= ~scrap
            outfit = outfit | scrap
    if not sure:
        return _none(still, size, "no shoulders or hips", outfit & ~(known & ~today), today)

    # the clothed figure's own outline: nothing of the body is wider than it
    over = parts["hair"] | parts[oz.KEPT[2]]
    clothed = person & ~over
    inside = person | over | parts[oz.STRAP] | parts[oz.HAND]
    # a small thing that floats before the clothes (a sweet, a petal) is a hole in the person find: covered with them
    plain = np.abs(px.astype(np.int16) - oz._corner(px)).sum(-1) < oz.GROUND_NEAR
    holes = outfit & ~inside & ~plain
    inside |= holes & ~_open(holes, max(1, round(0.006 * scale)))  # (mere specks and rims at once)
    for piece in _pieces(holes, 0.0002 * scale * scale):
        if piece.sum() < SCRAPS * scale * scale and inside[_grow(piece, 3) & ~piece].mean() > 0.6:
            inside |= piece
    through = cv2.morphologyEx(np.uint8(inside), cv2.MORPH_CLOSE, _ellipse(3)) > 0  # the finds leave gaps between them
    light = cv2.cvtColor(px, cv2.COLOR_RGB2LAB)[..., 0]
    found_skin = None  # by colour without the find
    if parts["skin"].any():
        found_skin = parts["skin"] & person
        for foot in _pieces(parts[oz.FOOT]):  # a shoe is found as skin at times
            if found_skin[foot].mean() < 0.5 or np.median(light[foot]) < lib.WALL:
                found_skin &= ~foot
        found_skin = _unspeckled(found_skin, px, round(SPECKS * scale)) & person & ~over
    bare = lib.skin(px, points) & person if found_skin is None else found_skin
    bare = cv2.morphologyEx(np.uint8(bare), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    seen = lib.limbs(px, person, points, scores, found_skin)["limbs"]
    lab = cv2.cvtColor(px, cv2.COLOR_RGB2LAB).astype(np.int16)
    face_light = np.median(lab[..., 0][parts["face"] & bare]) if (parts["face"] & bare).any() else 240
    pale = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128) < 9
    yellow = np.median(lab[..., 2][parts["face"] & bare]) if (parts["face"] & bare).any() else 134
    for piece in _pieces(_open(bare & pale & (lab[..., 0] < face_light - 25), 2)):  # pale and in the shade:
        if lab[..., 2][piece].mean() < yellow - CLOTH:  # skin keeps the face's yellow there, white cloth turns grey
            bare &= ~piece
    red = np.median(lab[..., 1][parts["face"] & bare]) if (parts["face"] & bare).any() else 130
    blue = (lab[..., 2] < yellow - BLUE) & (lab[..., 1] < red + 4) & ~parts["face"] & ~parts["head"]
    for piece in _pieces(_open(bare & blue, 2)):  # a grey or a blue sleeve found as skin: in the shade skin turns red
        bare &= ~_grow(piece, 2)
    if yellow >= 131:  # a white stocking or a glove in the light: less yellow than the face, and no redder (skin in the shade is)
        said = [(np.median(lab[piece], axis=0), piece) for piece in
                _pieces(bare & ~parts["face"] & ~parts["head"], 0.5 * HAND_LEAST * scale * scale)]
        cloth = [tone for tone, _ in said if tone[2] <= yellow - STOCKING and tone[1] < red + STOCKING]
        for tone, piece in said:  # and what is almost so and of the same colour as such a piece
            if any(np.abs(tone[1:] - other[1:]).sum() <= 2 and tone[2] < yellow - 2 for other in cloth):
                bare &= ~piece
    trunk_length = float(np.linalg.norm(points[list(bo.SHOULDERS)].mean(0) - points[list(bo.HIPS)].mean(0)))
    hands = oz.hands_of(parts[oz.HAND], parts[oz.BODY[0]], pose)
    feet = oz.feet_of(parts[oz.FOOT], pose)
    bare &= ~_off_colour(px, parts[oz.HAND], parts["face"] & bare)

    by = measures_of(points, scores, scale)

    # 1. every limb: seen (bare), tight (its cover follows it), told (from the figure's other limbs), template or unknown
    limbs, factors = {}, {}

    def leans(name):
        """How far the limb's middle lies off its bone at `PLACES`, against its width, along the bone's side."""
        kind, side = name[:-2], "LR".index(name[-1])
        if kind not in LEAN or np.linalg.norm(points[bo.HIPS[0]] - points[bo.HIPS[1]]) < LEAN_LEAST * trunk_length:
            return [0.0] * len(PLACES)
        (a, b), other = spans[name], points[bo.HIPS[1 - side]]
        inner = (b - a)[0] * (other - a)[1] - (b - a)[1] * (other - a)[0]  # > 0: the other hip lies on the bone's side
        return [-far if inner > 0 else far for far in LEAN[kind]]

    def measured(name, said, source):
        """The limb's own widths where it shows, its kind's form elsewhere."""
        limb = limbs[name]
        level, at = said["width"] / by[limb["kind"]] / template["kinds"][limb["kind"]][2], said["at"]
        if not 1 / ODD < level < ODD:
            return
        kept = [(share, *row) for share, row in zip(lib.SHARES, at) if row]
        off = np.median([row[2] for row in kept])
        kept = [row for row in kept if abs(row[2] - off) <= ASIDE * row[1]] or kept
        shares, widths, offs = zip(*kept)
        lean = [far * said["width"] for far in leans(name)]
        first, last = (float(np.interp(t, PLACES, lean)) for t in (shares[0], shares[-1]))
        limb.update(source=source, factor=level,
                    off=[float(np.interp(t, shares, offs)) + (more - first if t < shares[0] else more - last if t > shares[-1] else 0.0)
                         for t, more in zip(PLACES, lean)],
                    own=[float(np.interp(t, shares, widths)) if shares[0] <= t <= shares[-1] else None for t in PLACES])
        factors.setdefault(limb["kind"], {})[name[-1]] = level

    tips, spans = hands_at(points, scores, parts[oz.HAND], scale, person), {}
    for piece in _pieces(parts[oz.HAND] & ~hands):  # a hand whose wrist was put elsewhere is a hand all the same
        if any(piece[int(round(float(y))), int(round(float(x)))] or np.linalg.norm(np.argwhere(piece).mean(0) - (y, x)) < 2
               for x, y in tips.values()):
            hands = hands | piece
    points, scores, sleeved = elbows_by_sleeves(points, scores, tips, (parts["arm"] | bare) & person & ~parts["face"], over,
                                                parts[oz.HAND], scale, trunk_length)
    for kind, (starts, ends) in JOINTS.items():
        for side, i, j in zip("LR", starts, ends):
            name = f"{kind} {side}"
            a, b, score = points[i], points[j], min(scores[i], scores[j])
            if kind == "forearm" and side in tips:  # wrists are the least sure of the keypoints: the hand says more
                b, score = tips[side], score if scores[j] >= SURE else scores[i]
            spans[name] = (a, b)
            limb = {"kind": kind, "joints": [i, j], "score": round(float(score), 2),
                    "length": round(float(np.linalg.norm(b - a)), 1), "source": "unknown"}
            limbs[name] = limb
            if limb["score"] < SURE:
                limb["why"] = "unsure joints"
            elif limb["length"] < END_ON * trunk_length:
                limb["why"] = "seen end on"
            else:
                limb["source"] = "covered"
                if (seen.get(name) or {}).get("width"):
                    measured(name, seen[name], "seen")

    def own_factor():
        own = [k for sides in factors.values() for k in sides.values()]
        return own, float(np.median(own)) if own else 1.0

    told = own_factor()[1] ** rest
    for name, limb in limbs.items():  # stockings, tights, a close sleeve: the cover's outline is the limb's
        if limb["source"] != "covered":
            continue
        kind = limb["kind"]
        cover = parts["arm" if kind in ("upper arm", "forearm") else "leg"] & clothed
        rows = lib.across(cover, *spans[name], trunk_length, 3)
        said = lib.level(kind, rows)
        if said and 1 / TIGHT < said[0] / by[kind] / (template["kinds"][kind][2] * told) < TIGHT:
            measured(name, {"width": said[0], "at": [row if n in said[1] else None for n, row in enumerate(rows)]}, "tight")
        elif not said and kind == "calf" and (end := _end_level(kind, cover, *spans[name], trunk_length)):
            level = end[0] / by[kind] / template["kinds"][kind][2]
            if 1 / TIGHT < level / told < TIGHT:
                shares, widths, offs = zip(*end[1])
                limb.update(source="tight", factor=float(level), ends=[round(shares[0], 2), round(shares[-1], 2)],
                            off=[float(np.interp(t, (0.0, *shares), (0.0, *offs))) for t in PLACES],
                            own=[float(np.interp(t, shares, widths)) if shares[0] <= t <= shares[-1] else None for t in PLACES])
                factors.setdefault(kind, {})[name[-1]] = level
    own, factor = own_factor()
    told = factor ** rest
    for name, limb in limbs.items():
        if limb["source"] == "covered":
            pair = factors.get(limb["kind"], {})
            if pair:  # left and right share
                limb.update(source="told", by="the other side", factor=float(np.mean(list(pair.values()))))
            elif own:
                limb.update(source="told", by="the figure", factor=told)
            else:
                limb.update(source="template", factor=1.0)

    for name, limb in limbs.items():
        if limb["kind"] == "calf" and limb["source"] in ("told", "template"):
            wide = template["kinds"]["calf"][-1] * limb["factor"] * by["calf"]
            end = _by_sock(parts["sock"] & ~bare, parts[oz.FOOT], ~person & ~parts["hair"], *spans[name], wide, scale)
            if end is not None:
                limb["ankle"] = [round(float(v), 1) for v in end - spans[name][1]]
                spans[name], points[limb["joints"][1]] = (spans[name][0], end), end

    # 2. widths, clamped to the outline; the shapes
    arms, legs, cuts = np.zeros(shape, bool), np.zeros(shape, bool), np.zeros(shape, bool)
    feet_in, held, shadows, strips = (np.zeros(shape, bool) for _ in range(4))
    yy, xx = np.mgrid[:shape[0], :shape[1]].astype(np.float32)
    shown, bands = {}, {}  # from where to where along its bone a limb is bare; its shape
    for name, limb in limbs.items():
        if limb["source"] == "unknown":
            continue
        kind, (i, j) = limb["kind"], limb["joints"]
        a, b = spans[name] if limb["source"] != "seen" else (points[i], points[j])
        widths = [share * limb["factor"] * by[kind] for share in template["kinds"][kind]]
        widths = [mine or width for mine, width in zip(limb.pop("own", None) or [None] * len(PLACES), widths)]
        lean = [far * template["kinds"][kind][2] * limb["factor"] * by[kind] for far in leans(name)]
        widths, bounds, offsets = _bounded(widths, a, b, through, clothed, scale, limb.pop("off", None) or lean)
        if sum(bound < 2 for bound in bounds) >= 3:
            limb.update(source="unknown", why="off the figure")
            continue
        limb.update(value=[round(w, 1) for w in widths], bound=bounds, width=round(widths[2], 1),
                    share=round(widths[2] / scale, 4), level=round(widths[2] / by[kind], 4), clamped=[w >= bound for w, bound in zip(widths, bounds)])
        band = bands[name] = _band(shape, a, b, widths, offsets)
        along = b - a
        place = ((xx - a[0]) * along[0] + (yy - a[1]) * along[1]) / float(along @ along)  # 0 at a, 1 at b
        low, top = _shown(bare, a, b, widths, offsets)
        if low > 0.04 and top < 0.96 and top - low < STRIP:  # a strip between a skirt and a stocking, in their shade
            strip = _touching(bare & ~parts["face"] & ~parts["head"] & ~parts[oz.HAND],
                              bare & _band(shape, a, b, widths, offsets) & (place >= low) & (place <= top))
            if strip.sum() < STRIP * band.sum() * 2:
                strips |= strip
        elif top - low >= SHOWN_LEAST:  # skin that shows is the still's own, whatever the limb's width was told from
            shown[name] = low, top
            limb["shown"] = [round(float(low), 2), round(float(top), 2)]
            if hold_bare:
                above = {"calf": "thigh", "forearm": "upper arm"}.get(kind)
                hem = low > 0.04 or (above and shown.get(f"{above} {name[-1]}", (0, 0))[1] < 0.96)
                if hem:  # the old clothes' shadow is painted over, and the skin let go to a little beyond it
                    light_from = _lit(light, a, b, widths, offsets, low, top, SHADOW * scale / limb["length"])
                    shadows |= _band(shape, a, b, widths, offsets, 1.15) & (place >= low - 0.05) & (place <= light_from)
                    low = max(low + HEM * scale / limb["length"], light_from + 0.05 * scale / limb["length"])
                else:
                    low = -1.0
                top = top - 0.04 * scale / limb["length"] if top < 0.96 else 2.0
                skin_here = bare & _band(shape, a, b, widths, offsets, 1.15) & (place >= low) & (place <= top)
                skin_here = cv2.morphologyEx(np.uint8(skin_here), cv2.MORPH_CLOSE, _ellipse(max(2, round(0.02 * scale)))) > 0
                held |= _open(skin_here & person & ~over, 2)
        if kind in ("upper arm", "forearm"):
            arms |= band
            continue
        legs |= band
        if kind == "thigh":  # the suit ends at a straight line across the thigh
            cuts |= band & (place <= LEG_LINE)
        else:
            blob, middle = (got[0] for got in bo.near(feet, [points[j]], bo.FOOT_REACH * scale)) if feet.any() else (None, None)
            in_shoe = blob is not None and (blob & ~bare).sum() > PUMP * blob.sum()
            if not in_shoe:  # no find of it, or of the bare instep only
                other = spans[f"calf {'LR'['RL'.index(name[-1])]}"]  # (the other leg and its foot are not this one's)
                own_foot = person & ~over & ~bare & ~feet & ~_band(shape, *other, [0.2 * scale] * 5)
                end, far = _sole(own_foot, a, b, SOLE * scale, 0.2 * scale)
                if far > SOLE_LEAST * scale:
                    last = band & (place > 0.9) & (place <= 1)  # the shin's own end: a covered ankle's point may lie beside it
                    start = np.argwhere(last).mean(0)[::-1].astype(np.float32) if last.any() else b
                    reach = max(float(np.linalg.norm(end - start)), 1.0)
                    wide = widths[-1]
                    if blob is not None:  # a pump's toe is as wide as the shoe round it
                        shoe = _touching(own_foot, _band(shape, start, end, [wide] * 5) & own_foot)
                        wide = max(wide, (1 - 2 * FOOT_IN) * 2 * float(cv2.distanceTransform(shoe.astype(np.uint8), cv2.DIST_L2, 5).max()))
                    foot = _band(shape, start, end - (end - start) / reach * min(wide, reach) / 2,
                                 list(np.linspace(widths[-1], wide, len(PLACES)))) & inside
                    feet_in |= foot if blob is None else foot & ~bare
            else:
                deep = cv2.distanceTransform(blob.astype(np.uint8), cv2.DIST_L2, 5)
                away = np.hypot(xx - b[0], yy - b[1])
                tip = away[blob].max()
                shin = band & (place > 0.9) & (place <= 1.02)
                # its width is taken at the toes: a boot's shaft and a heel are wider
                foot = _in_shoe(blob, shin, 2 * float(deep[blob & (away > TOE_HALF * tip)].max()))
                foot = np.zeros(shape, bool) if foot is None else foot
                foot |= _band(shape, b, middle, [widths[-1]] * 5) & inside
                feet_in |= foot if bare[blob].mean() < GLOVED else foot & ~bare  # (a pump leaves the instep bare)
    bare &= ~strips
    worn = outfit & person & ~over & ~parts[oz.HAND]
    for name, band in bands.items():
        a, b = spans[name]
        kind, limb = name[:-2], legs if name[:-2] in ("thigh", "calf") else arms
        for bridge, first, last in _bridged(bare & ~parts["face"] & ~parts["head"] & ~parts[oz.HAND], worn & ~bare, a, b,
                                            {"calf": 0.35, "forearm": 0.1}.get(kind, 0.0) * scale, limbs[name]["width"], scale,
                                            [spans[n] for n in spans if n[-1] != name[-1] and (n[:-2] in ("thigh", "calf")) == (limb is legs)]):
            along = (b - a) / max(float(np.linalg.norm(b - a)), 1.0)
            place = (xx - a[0]) * along[0] + (yy - a[1]) * along[1]
            rows = (place >= first) & (place <= last)
            limb &= ~(rows & band & ~bare)  # the strap's bow is no limb
            limb |= _grow(bridge, 3) & outfit & ~over
            limbs[name].setdefault("bridged", []).append([round(first / scale, 2), round(last / scale, 2)])
    held &= ~(shadows & (light < np.median(light[bare]) - SHADED if bare.any() else False))  # (another limb's shade beside it)
    neck, neck_said = np.zeros(shape, bool), {"source": "unknown"}
    head = (points[list(bo.EARS)].mean(0) if min(scores[list(bo.EARS)]) >= SURE
            else points[bo.NOSE] if scores[bo.NOSE] >= SURE else None)
    if head is not None:
        low = points[list(bo.SHOULDERS)].mean(0)
        widths, bounds, offsets = _bounded([share * told * scale for share in template["neck"]], head, low, inside,
                                           clothed, scale)
        neck = _band(shape, head, low, widths, offsets)
        neck_said = {"source": "told" if own else "template", "value": [round(w, 1) for w in widths], "bound": bounds}
    mitts = np.zeros(shape, bool)  # a hand the clothes hide but for its fingers: a flat shape, for the drawing to be told of it
    for side, elbow, wrist in zip("LR", bo.ELBOWS, bo.WRISTS):
        if side in tips or min(scores[elbow], scores[wrist]) < SURE:
            continue
        _, at = (got[0] for got in bo.near(parts[oz.HAND], [points[wrist]], bo.HAND_REACH * scale)) if parts[oz.HAND].any() else (None, None)
        to = (points[wrist] if at is None else np.float32(at)) - points[elbow]
        to = to / max(float(np.linalg.norm(to)), 1.0) * MITT[0] * scale
        mitts |= _band(shape, points[wrist], points[wrist] + to, [share * MITT[1] * scale for share in (0.8, 1.0, 1.0, 0.9, 0.7)])
    mitts &= outfit & ~over
    arms |= mitts
    # an arm whose joints are not known lies before the trunk: its old sleeve stays in the picture, the hand's own arm
    front = np.zeros(shape, bool)
    if any(limb["source"] == "unknown" for limb in limbs.values() if limb["kind"] in ("upper arm", "forearm")):
        front = _open(parts["arm"] & ~parts[oz.HAND] & ~_grow(arms, round(0.05 * scale)) & ~over, 3)
        front = _touching(front, _grow(parts[oz.HAND], round(0.03 * scale)))
    trunk, trunk_said = _trunk(shape, points, scale, inside, clothed)
    trunk = _sides(trunk, legs, points, scores, scale) & inside & ~front
    yoke = _yoke(shape, points, scale, template["neck"][-1] * told * scale, template["kinds"]["upper arm"][0] * told * scale)
    neck = (neck | yoke) & inside

    upper = trunk | neck | arms  # a slit left between the shoulder's line, the arm and the trunk is shoulder
    for slit in _pieces((cv2.morphologyEx(np.uint8(upper), cv2.MORPH_CLOSE, _ellipse(round(SLIT * scale))) > 0) & ~upper):
        if slit.sum() < 0.01 * scale * scale and (_grow(slit, 2) & neck).any() and (_grow(slit, 2) & trunk).any():
            neck |= slit

    slits = np.zeros(shape, bool)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(~(trunk | legs)))
    for label in range(1, count):  # a slit left open between the thighs, closed all round, is suit
        if stats[label, cv2.CC_STAT_AREA] < SLIT_LEAST * scale * scale:
            hole = labels == label
            if (_grow(hole, 2) & trunk).any():
                slits |= hole
    trunk = trunk | slits

    # 3. the body, and the zones of what the outfit hid beside it; an unknown limb keeps today's padded place
    body = (trunk | neck | arms | legs | feet_in) & inside
    line = max(2, round(LINE * scale))
    claimed = _grow(body, round(CLAIM * scale) + line)
    # skin that shows is body wherever it lies: never taken for something that hangs beside it. A find off the body is none
    hoped = np.zeros(shape, bool)
    for name, limb in limbs.items():
        if limb["source"] == "unknown" and limb.get("why") != "off the figure":
            hoped |= _band(shape, *spans[name], [0.4 * scale] * 5)
    hoped = _open(today & ~claimed & hoped, 2)
    by_body = _grow(body, round(0.03 * scale)) | hoped | parts[oz.HAND] | parts[oz.KEPT[0]] | feet
    for piece in _pieces(bare):
        if by_body[piece].mean() < 0.5:
            bare &= ~piece
    bare &= _grow(by_body, round(0.03 * scale))
    shod = np.zeros(shape, bool)
    for foot in _pieces(feet):
        if bare[foot].mean() < GLOVED:
            shod |= foot
    zone_body = body | (feet & ~shod) | (hoped & ~shod) | (_grow(bare, 2) & person)
    zones, shares = oz.zones_of(still, outfit, zone_body, behind)

    def on(name):
        mask = getattr(zones, name)
        return np.zeros(shape, bool) if mask is None else np.asarray(mask.convert("L")) > 127

    known &= outfit & ~zone_body
    # Beside the body: the ground and a prop's own layer where they are known. Elsewhere the old clothes stay in the
    # picture: the editor takes them off and draws what they hid, a smear of the colours around it is kept as it is.
    base = px.copy()
    corner = corner_still = np.abs(px.astype(np.int16) - oz._corner(px)).sum(-1) < 24
    ground, unknown = on("ground") & erase, on("first_step") & erase
    thin = ground & ~_open(ground | corner, round(SPIKE * scale))
    for piece in _pieces(thin):  # a spike of ground into the clothes, from a gap between two props
        if unknown[_grow(piece, 3) & ~piece].mean() > 0.6:
            ground &= ~piece
    base[ground] = oz._corner(px)
    things = (over | zone_body | parts[oz.KEPT[0]]) if behind is None else over | zone_body | parts[oz.KEPT[0]] | known
    for piece in _pieces(unknown):  # the tip of a shawl with nothing but its own rim beside it
        if (_grow(piece, 6) & things).sum() < 0.5 * np.sqrt(piece.sum()):
            base[piece] = oz._corner(px)
    others = _open(parts["hair"] | parts["tail"] | parts["wings"] | (parts[oz.KEPT[2]] if behind is None else np.zeros(shape, bool)), 2)
    if erase:
        base[_between(legs, outfit & ~zone_body, _open(corner & ~person, 3), others)] = oz._corner(px)
    if behind is not None:
        real = outfit & ~zone_body & (layer[..., 3] > 127)
        base[real] = layer[..., :3][real]

    corner = np.abs(base.astype(np.int16) - oz._corner(px)).sum(-1) < 24
    for piece in _pieces(outfit & ~zone_body & ~known & ~corner & erase):  # a scrap left in the air, beside a wing or a strand
        if piece.sum() >= SCRAPS * scale * scale:
            continue
        ring = _grow(piece, 5) & ~piece & ~body  # (the body itself is painted there)
        beside = _grow(piece, 8) & others & ~piece
        same = beside.sum() > 20 and np.abs(np.median(px[piece], 0) - np.median(px[beside], 0)).sum() < SAME_THING
        if corner[ring].mean() > 0.5 and not same:  # (in a wing's colours beside the wing it is the wing's)
            base[_grow(piece, 2) & outfit & ~zone_body] = oz._corner(px)
        elif known[ring].mean() > 0.5 and piece.sum() < CRUMB * scale * scale:  # a lace's edge on a prop
            patch = _grow(piece, 2) & outfit & ~zone_body
            y, x = np.nonzero(patch)
            at = np.s_[max(0, y.min() - 9):y.max() + 10, max(0, x.min() - 9):x.max() + 10]
            base[at] = cv2.inpaint(base[at], np.uint8(patch[at]), 3, cv2.INPAINT_TELEA)

    # 4. what is let go, and the flat paint inside it
    gloved = np.zeros(shape, bool)
    for hand in _pieces(hands):
        if bare[hand].mean() < GLOVED:
            gloved |= hand
    held &= ~gloved
    let = ((outfit & ~known) | gloved) & ~held
    let &= ~(corner_still & _grow(held, round(BESIDE * scale)))        # nor is there anything to draw on the ground beside
    let &= ~(let & ~_open(let, line + 1) & _grow(held, 2 * line + 2))  # it, and its outline stays with it
    base[~let & ~known] = px[~let & ~known]  # what is kept is the still's own pixels; a prop's layer where it was hidden
    tone = _tone(px, bare, parts, points).astype(np.float32)
    cuffs = np.zeros(shape, bool)
    if (gloved & let).any():
        covered = gloved & let & ~bare  # (the fingers a glove leaves bare stay)
        base[covered] = _as_skin(light, gloved, tone)[covered]
        cuffs = mitts & _grow(mitts & ~parts[oz.HAND], round(CUFF * scale))  # its cuff goes with the sleeve
        for hand in _pieces(gloved):
            for name in ("forearm L", "forearm R"):
                elbow, end = spans[name]
                x, y = np.clip(np.round(end).astype(int), 0, (shape[1] - 1, shape[0] - 1))
                if name in bands and hand[y, x]:
                    along = ((xx - end[0]) * (end - elbow)[0] + (yy - end[1]) * (end - elbow)[1])
                    first, last = np.percentile(along[hand], (2, 98))
                    cuffs |= hand & bands[name] & (along <= first + CUFF_PART * (last - first))
        cuffs &= gloved & let
    bare &= ~shadows
    for piece in _pieces(bare & ~parts[oz.KEPT[0]]):  # specks of a find on a cuff
        if piece.sum() < CRUMB * scale * scale:
            bare &= ~piece
    paintable = let & ~bare & ~parts[oz.HAND] & ~(feet & ~shod) & ~over & ~parts[oz.KEPT[0]] | (feet_in & let) | cuffs
    crumbs = _crumbs(base, px, oz._corner(px), CRUMB * scale * scale, over | parts[oz.KEPT[0]] | parts[oz.HAND] | feet | bare,
                     outfit & ~known)
    crumbs = (_grow(crumbs, 2) & ~let & (np.abs(px.astype(np.int16) - oz._corner(px)).sum(-1) > 0) | crumbs) & erase
    base[crumbs] = oz._corner(px)
    let |= crumbs
    suit = trunk | cuts
    tones = _tones(px, tone, limbs, bands, bare & ~shadows, let, feet_in, {n: spans[n][1] for n in bands}, scale, line)
    colours = np.zeros((*shape, 3), np.float32)
    colours[suit] = (np.float32(SUIT) * _shade(suit, SHADE[1]))[suit]
    skin = np.zeros(shape, bool)
    edge = np.zeros(shape, bool)
    for part in (neck, (legs & ~cuts) | feet_in, arms):
        if part is not neck:  # (the suit's neckline is a change of colour, no line)
            edge = (edge & ~part) | (part & ~_shrink(part, line) & (suit | skin))  # where a limb lies over the body
        colours[part] = (tones * _shade(part, SHADE[0]))[part]
        skin |= part
    edge &= ~_grow(slits, line + 1)
    figure = suit | skin
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(~figure & _grow(slits, 3 * line)))
    for label in range(1, count):  # what the limbs' own outlines left open of such a slit
        if stats[label, cv2.CC_STAT_AREA] < SLIT_LEAST * scale * scale:
            hole = labels == label
            if not (_grow(hole, 1) & ~hole & ~figure).any():
                colours[hole], figure = np.float32(SUIT), figure | hole
                suit = suit | hole
    colours[edge] = tones[edge] * DARK
    paint = (suit | skin) & paintable & inside
    solid = paint.astype(np.float32)
    cover = cv2.GaussianBlur(solid, (0, 0), 0.8)
    spread = cv2.GaussianBlur(colours * solid[..., None], (0, 0), 0.8) / np.maximum(cover, 1e-4)[..., None]
    cover[paint & _shrink(paint, 1)] = 1   # antialiased at the edges only,
    cover[~let | bare] = 0                 # and never over what is kept or skin that shows
    image = Image.fromarray(np.uint8(np.clip(np.rint(base * (1 - cover[..., None]) + spread * cover[..., None]), 0, 255)))

    weights, one = _weights(let, size)
    sized, reference = _sized(image, still, size, let, known)
    for limb in limbs.values():
        limb.pop("factor", None) if limb["source"] == "unknown" else limb.update(factor=round(limb["factor"], 3))
    record = {"guide": True, "size": list(size), "scale": round(float(scale), 1), "factor": round(factor, 3),
              "rest": rest, "seen": len(own), "limbs": limbs, "neck": neck_said,
              "trunk": trunk_said, "sleeves": sleeved, "tone": [int(v) for v in tone], "zones": shares,
              "shares": {name: round(float(mask.mean()), 4) for name, mask in
                         (("outfit", outfit), ("let", let), ("paint", paint), ("body", body), ("bare", bare),
                          ("held bare", held), ("gloved", gloved), ("known", known))}}
    things = np.any([parts[phrase] for phrase in (oz.KEPT[2], *oz.WORN)], axis=0) & ~let
    return Guide(image, sized, reference, weights, body, paint, let, record,
                 _debug(px, body, paint, points, scores, limbs, spans),
                 cv2.resize(np.float32(things), size, interpolation=cv2.INTER_AREA), parts)
