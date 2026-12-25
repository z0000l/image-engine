"""Whose each pixel of a drawn figure on a flat ground is: its hair, what it wears, its face, what it holds and what stands
beside it; for a change of the hair or of the clothes that leaves all the rest as it is.

The segmenter finds the large pieces. What it leaves out is told by where it lies and by its colours: a lock seen between a
sleeve and a bag, a loose strand over the ground, the fringe of a shawl, a cuff found as a strap.

Lengths and areas are in pixels of a figure of `pose_change.scale` 1 and go with the figure's own scale."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from .edit_region import worn_on_head
from .pose_change import _blobs, _closed, _disc, _grown, _opened, _shrunk, _union, figure_share, ground_of

HELD = ("gun", "weapon")
TIES = ("hair ribbon", "hairpin")
# Under this name a figure's finds have what grows on her, all of it together: the client knows what that is. A tail in the colours of her
# hair is found as hair too: a piece of that away from her face is the tail when more than this share of it is.
OWN, OWN_HAIR = "own", 0.4
# And under this one the ears and the horns on her head, which stay as they are when her hair changes. Those are found as something worn on
# it, and hair between two of them with them, a bun or the crown behind her goggles; hair is what has the colours of hair there, in a
# patch of so much and no narrower than twice this. A lock that stands up is found as a horn, too: more than this share of it is in the
# colours of her hair, and nothing like it (within so many times its area) is at the other side of her face.
ON_HEAD, PATCH_LEAST, PATCH_WIDE, LOCK, PAIR = "ears and horns", 300, 5, 0.9, 2.5
# Hair down to her feet that comes out below a coat is found as a cape and not as hair, but by this name. It finds the lining of a
# coat too: it counts only when it has a piece the hair lacks of so much of its area, and then all its pieces do that are no crumbs.
LONG_HAIR, LONG_LEAST, LONG_CRUMB = "long hair", 0.2, 0.02
# What the segmenter is asked for on the picture.
PHRASES = ("person", "hair", "face", "glasses", "hat", "headwear", *TIES, "hand", "glove", *HELD, "strap", "bag", "clothes", "skin",
           "shoe", LONG_HAIR)

# A lock or a strand: colours this near those of the hair round it (Lab), and hair at most so far away.
LIKE, LIKE_THIN, NEAR_HAIR = 11, 20, 170
# The segmenter's edge is off by up to so much. The drawn one is looked for that far, in windows of this side.
EDGE, WINDOW = 10, 150
# Clothes in the colours of her hair may be hair when they are of this area and so near to it.
MAYBE_LEAST, BY_HAIR = 1500, 40
# What is found as one of these is neither clothes nor hair.
NO_CLOTHES = ("face", "glasses", "hand", "glove", "skin", "shoe", "hat", *HELD, "strap", "bag", *TIES, OWN, ON_HEAD)
# On light hair (Lab, its lightness) a thing no find has is told by its colour, so near to the hair; what is seen of the hair through it is in
# patches of at most this area.
LIGHT, ON_HAIR, SEEN_MOST = 130, 24, 4000
# What ties the hair is small, and no hat; a find that is most of something larger worn on the head is that.
TIE_MOST = 9000
# A strap is at least so many times as long as it is wide; anything shorter beside a hand is a cuff.
STRAP_LONG, CUFF_MOST = 4.5, 9000
# What stands beside the figure by itself is larger than this.
BESIDE_LEAST = 20000


def nearest(colours, palette):
    """How far each of `colours` (N, 3) is from the nearest of `palette`; far from everything when there is none."""
    if palette is None or not len(colours):
        return np.full(len(colours), 99.0, np.float32)
    return np.linalg.norm(colours[:, None] - palette[None], axis=-1).min(1)


def palette(lab, mask, count=8, least=0.0):
    """The `count` colours the pixels of `mask` come down to, each with at least that share of them, or None for too few pixels."""
    pixels = lab[mask]
    if len(pixels) < 40:
        return None
    cv2.setRNGSeed(1)
    pixels = pixels[::max(1, len(pixels) // 3000)].astype(np.float32)
    ends = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    _, labels, colours = cv2.kmeans(pixels, min(count, len(pixels)), None, ends, 2, cv2.KMEANS_PP_CENTERS)
    return colours[np.bincount(labels[:, 0], minlength=len(colours)) > least * len(pixels)]


def away(mask):
    """How far each pixel is from `mask`."""
    if not mask.any():
        return np.full(mask.shape, 1e6, np.float32)
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)


def hull(masks):
    """All of `masks` and what lies between them."""
    out = np.zeros(masks[0].shape, np.uint8)
    points = np.concatenate([np.argwhere(mask) for mask in masks])
    if len(points):
        cv2.fillConvexPoly(out, cv2.convexHull(points[:, ::-1].astype(np.int32)), 1)
    return out > 0


def beyond(mask, colours):
    """`colours` (H, W, 3, or one value a pixel) with each pixel outside `mask` in the colour of the nearest one in it."""
    if not mask.any():
        return colours.reshape(*mask.shape, -1)
    _, labels = cv2.distanceTransformWithLabels((~mask).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    index = np.zeros(labels.max() + 1, np.int64)
    index[labels[mask]] = np.flatnonzero(mask)
    return colours.reshape(mask.size, -1)[index[labels]]


def part_of(picture, mask):
    """How much of each pixel of `picture` belongs to `mask`, 0 to 1: beside its edge by where the colour lies between those
    on both sides. With it the colours of `mask` and of what lies beside it, each as if it went on there."""
    deep, far = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5), away(mask)
    core = mask & ((deep > 3) | (deep >= cv2.dilate(deep, _disc(2))))   # of a thin strand its middle
    ours, theirs = beyond(core, picture), beyond(far > 3, picture)
    line = ours - theirs
    long = (line ** 2).sum(-1)
    at = np.clip(((picture - theirs) * line).sum(-1) / np.maximum(long, 1), 0, 1)
    mixed = (long > 900) & (((picture - theirs - at[..., None] * line) ** 2).sum(-1) < 0.06 * long)   # else it is a drawn line
    edge = (deep <= 3) & (far <= 3) & ~core
    share = np.where(edge & mixed, at, mask).astype(np.float32)
    # A single pixel unlike all round it is read wrong; the point of a strand is no wider than two.
    broad = cv2.dilate(deep, _disc(4)) > 3
    return np.where(broad, cv2.medianBlur(share, 3), share), ours, theirs


def pieces(mask, least, most, reach):
    """The connected pieces of `mask` of `least` to `most` pixels, each as (its mask, where): cut `reach` round it."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    for i in range(1, count):
        x, y, width, height, size = stats[i]
        if least <= size <= most:
            at = np.s_[max(0, y - reach):y + height + reach, max(0, x - reach):x + width + reach]
            yield labels[at] == i, at


@dataclass
class Figure:
    """A picture (float32) of a figure on a flat ground, with the segmenter's `finds` (bool masks by phrase) and its
    `scale`; and what follows from it: the `ground`, how much of the figure each pixel shows (`share`), its Lab colours."""

    picture: np.ndarray
    finds: dict
    scale: float
    ground: np.ndarray = field(init=False)
    share: np.ndarray = field(init=False)
    on: np.ndarray = field(init=False)
    lab: np.ndarray = field(init=False)
    long_hair: bool = field(init=False)   # her hair comes out again below her clothes
    both: np.ndarray = field(init=False)  # found as hair and as clothes

    def __post_init__(self):
        finds, clothes = _with_long_hair(self.finds), self.finds.get("clothes")
        self.long_hair, self.finds = finds is not self.finds, finds
        self.ground = ground_of(self.picture)
        self.share = figure_share(self.picture, self.ground)
        self.on = self.share > 0.5
        self.both = np.zeros_like(self.on) if clothes is None else self.found("hair") & clothes
        self.lab = cv2.cvtColor(np.uint8(np.clip(self.picture, 0, 255)), cv2.COLOR_RGB2LAB).astype(np.float32)

    def px(self, length):
        return max(1, round(length * self.scale))

    def area(self, size):
        return size * self.scale ** 2

    def found(self, *phrases):
        return _union([self.finds[phrase] for phrase in phrases if phrase in self.finds], self.on.shape)

    def grows(self, own):
        """`own` (bool), her wings and her tail, grows on her: what of it was found as hair is none."""
        hair, face = self.finds["hair"], _grown(self.found("face"), self.px(8))
        tails = [piece for piece in _blobs(hair) if (piece & own).sum() > OWN_HAIR * piece.sum() and not (piece & face).any()]
        own = _union([own, *tails], own.shape)
        self.finds = dict(self.finds, hair=hair & ~own, **{OWN: own})

    def maybe_hair(self, hair, others):
        """What was found as clothes, or as nothing, but has the colours of the `hair` and lies by it: white hair looks like the white
        lining of a coat. `others` is neither."""
        place, like = self.on & ~(hair | others | self.found(*NO_CLOTHES)), np.zeros_like(hair)
        like[place] = nearest(self.lab[place], palette(self.lab, _shrunk(hair, 3), 12)) < LIKE
        like = _opened(_closed(like, 2) & place, self.px(4))
        return _union([blob for blob in _blobs(like, self.area(MAYBE_LEAST)) if (_grown(blob, self.px(BY_HAIR)) & hair).any()], self.on.shape)

    def is_hair(self, hair, clothes):
        """What was found as clothes and is `hair` after all, and the other way round."""
        found = self.finds
        self.finds = dict(found, hair=found["hair"] & ~clothes | hair, clothes=found["clothes"] & ~hair | clothes)
        self.both &= ~(hair | clothes)

    def has_on_head(self, found):
        """`found` (bool), her ears or her horns: what of it is at her head and no strand, lock or pin that was taken for one."""
        px, hair, face = self.px, self.found("hair"), self.found("face")
        head = _grown(self.found("hair", "headwear", "hat") & ~_grown(self.found("clothes"), px(4)), px(6))
        pieces = [blob for blob in _blobs(_opened(found & self.on, px(7)), self.area(400)) if (blob & head).any()]
        wide = [cv2.distanceTransform(blob.astype(np.uint8), cv2.DIST_L2, 5).max() for blob in pieces]
        colours = palette(self.lab, _shrunk(hair & ~found & ~self.found("headwear", "hat"), 3), 12)
        side = [np.nonzero(blob)[1].mean() - (np.nonzero(face)[1].mean() if face.any() else 0) for blob in pieces]

        def is_lock(i):
            if (pieces[i] & hair).sum() < 0.6 * pieces[i].sum():
                return False
            if wide[i] <= 0.4 * max(wide):
                return True
            paired = any(abs(side[i] + side[k]) < 0.7 * max(abs(side[i]), abs(side[k]))
                         and 1 / PAIR < pieces[k].sum() / pieces[i].sum() < PAIR for k in range(len(pieces)))
            return not paired and colours is not None and (nearest(self.lab[pieces[i]], colours) < LIKE).mean() > LOCK

        broad = _union([blob for i, blob in enumerate(pieces) if not is_lock(i)], self.on.shape)
        whole = _closed(_grown(broad, px(8)) & found, px(6)) & self.on & ~self.found("face", "glasses")
        self.finds = dict(self.finds, **{ON_HEAD: whole})


def _with_long_hair(finds):
    """`finds` with the hair that was only found as `LONG_HAIR`, which is then no part of the clothes."""
    if LONG_HAIR not in finds or not finds["hair"].any():
        return finds
    hair, long = finds["hair"], finds[LONG_HAIR]
    size, more = hair.sum(), _opened(long & ~hair, 4)
    pieces = _blobs(more, LONG_CRUMB * size)
    if not any(piece.sum() > LONG_LEAST * size for piece in pieces):
        return finds
    more = _grown(_union(pieces, hair.shape), 4) & long
    # Its outlines and the strands between were clothes too; left there, all the hair round them would be let go.
    clothes = finds["clothes"] & ~more
    lines = clothes & ~_grown(_opened(clothes, 4), 4) & _grown(more, 12)
    more |= lines
    others = (finds["person"] | clothes) & ~more
    for blob in _blobs(clothes & ~lines):
        if blob.sum() < LONG_CRUMB * size:
            ring = _grown(blob, 3) & ~blob
            if (ring & more).sum() > 2 * (ring & others).sum():
                more |= blob
    return dict(finds, hair=hair | more, clothes=clothes & ~more)


@dataclass
class Hair:
    """The hair of a figure, what ties it included (`ties`), what is worn on the head (`worn`), the `frame` of glasses, and the
    `things` on the hair that no find has."""

    hair: np.ndarray
    ties: np.ndarray
    worn: np.ndarray
    frame: np.ndarray
    things: np.ndarray


def hair_of(figure, moving=None):
    """The `Hair` of a `figure`. `moving` (bool): where its other expressions draw something else: an eye, a brow, a mouth, no
    strand of hair."""
    lab, on, px = figure.lab, figure.on, figure.px
    moving = np.zeros_like(on) if moving is None else moving
    found, face = figure.found("hair"), figure.found("face", "glasses")
    clothes, hand = figure.found("clothes"), figure.found("hand")

    def drawn(mask):
        return Image.fromarray(np.uint8(mask) * 255)

    worn = worn_on_head(on.shape[::-1], [drawn(figure.found("headwear")), drawn(figure.found("hat"))], drawn(figure.found("face")),
                        drawn(found), drawn(clothes))
    worn = np.zeros_like(on) if worn is None else np.asarray(worn) > 127
    colours = palette(lab, _shrunk(found & ~worn, 3), 12)
    if colours is None:
        return Hair(*(np.zeros_like(on) for _ in range(2)), worn, *(np.zeros_like(on) for _ in range(2)))

    def of_hair(blob, share):
        return (nearest(lab[blob], colours) < LIKE).mean() > share

    # Of one colour and found in part as hair, the rest as a thing: it is wholly what most of it is (a tail found as a strap, hair
    # behind an arm).
    held = figure.found(*HELD, "strap", "bag") & on
    for blob in _blobs(found & on, 40):
        if blob.sum() < 0.1 * found.sum() and (blob & held).sum() > 0.8 * blob.sum():
            even = held & blob
            even[held] |= nearest(lab[held], palette(lab, blob, 6)) < LIKE
            even = _union([piece for piece in _blobs(even) if (piece & blob).any()], on.shape)
            if even.sum() < 0.1 * found.sum():
                whole = _closed(even, px(3)) & held
                found = found | whole if (even & found).sum() > 0.5 * even.sum() else found & ~_grown(whole, 2)

    ears = figure.found(ON_HEAD)
    if ears.any():
        maybe = worn & found & ~ears & ~figure.found("hat", *TIES)
        patch = maybe.copy()
        patch[maybe] = nearest(lab[maybe], colours) < LIKE
        patch = _union(_blobs(_opened(_closed(patch, 1), px(PATCH_WIDE)), figure.area(PATCH_LEAST)), on.shape)
        if patch.any():   # with its lines, and what is left of the find between them
            rest = worn & ~ears & ~(_grown(patch, px(PATCH_WIDE + 3)) & maybe)
            worn = _union(_blobs(_grown(_opened(rest, px(4)), px(5)) & rest, figure.area(PATCH_LEAST)), on.shape)
        worn |= ears
    # A lock that stands off the head is found as an ornament too.
    worn &= ~_union([blob for blob in _blobs(worn) if (blob & found).sum() > 0.6 * blob.sum() and of_hair(blob, 0.8)
                     and not (blob & ears).any()], on.shape)
    ties, charms = np.zeros_like(on), np.zeros_like(on)
    for blob in _blobs(figure.found(*TIES) & ~face & on, 40):
        size, on_head = blob.sum(), _union([piece for piece in _blobs(worn) if (piece & blob).any()], on.shape)
        beside = _grown(blob, px(8)) & ~_grown(blob, px(2)) & on
        if (size < figure.area(TIE_MOST) and (beside & found).sum() > 0.4 * beside.sum() and (blob & (clothes | hand)).sum() < 0.3 * size
                and (blob & figure.found("hat")).sum() < 0.5 * size
                and (on_head.sum() < figure.area(TIE_MOST) or (blob & on_head).sum() < 0.5 * on_head.sum())):
            ties |= blob
        elif not (_grown(blob, px(8)) & found).any():   # a charm that hangs from what she holds ties no hair
            charms |= blob
    worn &= ~_grown(ties, 2)
    strands = _blobs(found & ~worn, 60)
    if not strands:
        return Hair(*(np.zeros_like(on) for _ in range(2)), worn, *(np.zeros_like(on) for _ in range(2)))
    head = max(blob.sum() for blob in strands)
    hair = _union([blob for blob in strands if blob.sum() > 0.02 * head or of_hair(blob, 0.6)], on.shape)
    others = worn | face | ties | _grown(charms, 2) | _grown(figure.found(OWN), px(4))
    things = _told_by_colour(figure, hair, others, moving)
    _add_loose(figure, hair, others | things)
    ties = _tied_only(figure, ties, colours)
    dark = figure.found("glasses") & (lab[..., 0] < 90)
    frame = dark | _shrunk(_closed(dark, px(2)), 1)   # with the light on it, but no hair in its corners
    frame[frame & ~dark] = nearest(lab[frame & ~dark], colours) > 8
    never = ~on | worn | frame | things | _grown(charms, 2)
    hair = _closed(hair | ties, px(2)) & ~never
    bare = on & ~never & ~figure.found("clothes", "hand", "glove", *HELD, "strap", "bag", "shoe", "hat", "headwear", OWN)
    hair = _on_its_line(figure, hair, never, bare & figure.found("skin", "face") & ~moving, moving)
    shade = _shade(figure, hair)
    hair &= ~shade
    _add_strands(figure, hair, bare & ~shade, moving)
    hair |= _closed(hair | frame | things, 2) & _grown(hair, 2) & ~(never | moving)   # the lines on it, and what is left beside a frame
    hair |= ties
    # its soft edge over the ground, where nothing else lies beside it
    others = on & ~_grown(hair, 1)
    hair |= _grown(hair, px(3)) & ~_grown(others, 1) & (figure.share > 0.02) & ~on
    return Hair(hair, ties & hair, worn, frame, things)


def _told_by_colour(figure, hair, others, moving):
    """What lies on light hair, is larger than what ties hair and no find has, a feather, a ring with its chain: its points are found as
    hair, and the hair seen through it as nothing. Puts both right in `hair`, and returns all of the thing."""
    lab, on, px, area = figure.lab, figure.on, figure.px, figure.area
    colours, none = palette(lab, _shrunk(hair, 3), 12, 0.04), np.zeros_like(on)   # without that of its lines
    if colours is None or np.median(lab[hair][:, 0]) < LIGHT:
        return none
    loose = on & ~(hair | others | figure.found("clothes", *HELD, "strap", "bag", "skin", "hand", "glove", "shoe"))
    loose &= ~(_grown(figure.found("face"), px(4)) | moving)   # the line of the strand before it
    place, to_hair, to_own = hair | loose & (away(hair) < px(NEAR_HAIR)), np.zeros(on.shape, np.float32), np.full(on.shape, 99, np.float32)
    line = place & (lab[..., 0] < 90)
    line &= ~_grown(_opened(line, 2), 2)   # of the hair: a dark thing is broader
    to_hair[place] = nearest(lab[place], colours)
    broad = _blobs(_opened(loose & ~line & (to_hair > 2 * LIKE), 1), area(150))
    thing = _union([blob for blob in broad if (_grown(blob, px(ON_HAIR)) & hair).any()], on.shape)
    own = palette(lab, thing, 8, 0.03)
    if own is None:
        return none
    to_own[place] = nearest(lab[place], own)
    closer = place & (to_own < to_hair)
    thing |= closer & loose & ~line & _grown(thing, px(ON_HAIR))
    points = hair & closer & (to_own < LIKE)
    broad = _opened(points & ~line | thing, 1) & hair
    thing |= _union([_grown(blob, 1) & hair & closer for blob in _blobs(broad, 4) if (_grown(blob, 2) & thing).any()], on.shape)
    for _ in range(px(10)):   # up to the end of a point
        thing |= _grown(thing, 1) & points
    seen = loose & place & ~closer & (lab[..., 0] > 90)
    broad = _opened(seen, 1)
    patches = [blob for blob in _blobs(broad, 12) + _blobs(seen & ~broad & _grown(thing, 3), 3)
               if blob.sum() < area(SEEN_MOST) and (_ring(blob) & thing).sum() > 0.2 * _ring(blob).sum()]
    # It has hair all round; what the hair lies on, a coat no find has, has not. In the face it is an eye.
    among, face, out = hair | _union(patches, on.shape), hull([figure.found("face")]), none.copy()
    for blob in _blobs(_grown(thing, 2), area(TIE_MOST)):
        blob = _union(_blobs(blob & thing, 12), on.shape)
        ring = _ring(blob)
        if (ring & among).sum() > 0.5 * ring.sum() and (blob & face).sum() < 0.5 * blob.sum():
            out |= blob
    hair |= _union([_grown(blob, 1) & seen for blob in patches if (_grown(blob, 3) & out).any()], on.shape)
    hair &= ~out
    return out


def _ring(mask):
    return _grown(mask, 3) & ~_grown(mask, 1)


def _add_loose(figure, hair, others):
    """Into `hair` what no find has and what has the colours of the hair near it: a lock seen behind something (the ground
    goes on beside it), a thin strand over the ground, hair seen between the fingers (its colours are not the skin's). What
    stands alone on the face is a brow."""
    lab, on, px, area = figure.lab, figure.on, figure.px, figure.area
    skin, things = figure.found("skin"), figure.found("clothes", *HELD, "bag")
    loose = on & ~(hair | others | things | skin | figure.found("hand", "glove", "shoe"))
    face = figure.found("face", "glasses")
    body = palette(lab, _shrunk(figure.found("face") & ~hair & (lab[..., 0] > 150), 2)
                   | _shrunk(figure.found("hand") & skin & ~figure.found("glove"), 2), 8)
    broad, slim = _opened(loose, 1), loose & ~_grown(_opened(on, px(6)), 1)   # what stands out into the ground is weighed by itself too
    left = [*pieces(broad, 40, area(12000), px(NEAR_HAIR)), *pieces(loose & ~_grown(broad, 1), 8, area(3000), px(NEAR_HAIR)),
            *pieces(slim, 20, area(6000), px(NEAR_HAIR))]
    for _ in range(3):   # a strand goes on from strand to strand
        rest = []
        for blob, at in left:
            near, core = hair[at] & (away(blob) < px(NEAR_HAIR)), _shrunk(blob, 1)
            ring = _grown(blob, 2) & ~blob
            colours = lab[at][core if core.sum() > 15 else blob]
            apart = nearest(colours, palette(lab[at], near) if near.sum() >= 400 else None)
            like, open_side = (apart < LIKE).mean(), (ring & ~on[at]).sum() / ring.sum()
            behind = like > 0.7 and open_side > 0.15 and (ring & face[at]).sum() < 0.3 * ring.sum()
            alike, lines = apart < LIKE_THIN, colours[:, 0] < 90
            goes_on = alike.mean() > 0.25 and (alike | lines).mean() > 0.6 and (_grown(blob, 2) & hair[at]).any()   # as little but its lines
            strand = open_side > 0.6 and (alike.mean() > 0.6 or goes_on) and not _shrunk(blob, px(7)).any()
            alone = (ring & face[at]).sum() > 0.5 * ring.sum() and not (_grown(blob, 2) & hair[at]).any()
            among = (like > 0.6 and body is not None and not alone and (ring & things[at]).sum() < 0.3 * ring.sum()
                     and (apart + 5 < nearest(colours, body)).mean() > 0.7)
            if behind or strand or among:
                hair[at] |= _grown(blob, 1) & loose[at]
            else:
                rest.append((blob, at))
        if len(rest) == len(left):
            break
        left = rest


def _tied_only(figure, ties, colours):
    """`ties` without the hair seen through a bow or between its ends (`colours`: those of the hair)."""
    out = ties.copy()
    for blob in _blobs(ties):
        to_hair = np.full(ties.shape, 99.0, np.float32)
        to_hair[blob] = nearest(figure.lab[blob], colours)
        own = palette(figure.lab, blob & (to_hair > 2 * LIKE), 6)
        if own is not None and (blob & (to_hair > 2 * LIKE)).sum() > 0.3 * blob.sum():
            at = np.nonzero(blob)
            out[at] = nearest(figure.lab[at], own) < to_hair[at]
    return _opened(_closed(out, 1), 1)


def _on_its_line(figure, hair, never, bare, moving, rounds=3):
    """`hair` with its edge where the picture has it: up to EDGE from its own, by the colours on both sides there. A strand
    keeps its middle. Over `bare` skin it goes on as far as its colours do, beside what is `moving` hardly at all."""
    band, side = figure.px(EDGE), max(96, figure.px(WINDOW)) // 2 * 2
    picture = np.uint8(np.clip(figure.picture, 0, 255))[..., ::-1].copy()
    ramp = np.hanning(side + 2)[1:-1].astype(np.float32)
    reach = (_grown(hair, band) & ~moving) | _grown(hair, figure.px(3)) | bare
    for step in range(rounds):
        deep = cv2.distanceTransform(hair.astype(np.uint8), cv2.DIST_L2, 5)
        ridge = hair & (deep > 1.5) & (deep > 0.6 * cv2.dilate(deep, _disc(band)))
        sure = (deep > band) | ridge
        near = _grown(hair, band) & ~sure & ~never & reach

        def window(at):
            here = np.s_[at[0]:at[0] + side, at[1]:at[1] + side]
            ours, among, middle = hair[here], near[here], sure[here]
            if middle.sum() < 60 or (~ours).sum() < 60:
                return here, None
            guess = np.where(among, np.where(ours, cv2.GC_PR_FGD, cv2.GC_PR_BGD), np.where(middle, cv2.GC_FGD, cv2.GC_BGD)).astype(np.uint8)
            cv2.setRNGSeed(1)
            cv2.grabCut(picture[here].copy(), guess, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
            return here, (guess == cv2.GC_FGD) | (guess == cv2.GC_PR_FGD)

        starts = [(y, x) for y in range(0, hair.shape[0], side // 2) for x in range(0, hair.shape[1], side // 2)
                  if near[y:y + side, x:x + side].any()]
        votes, weight = np.zeros(hair.shape, np.float32), np.full(hair.shape, 1e-3, np.float32)
        with ThreadPoolExecutor(4) as pool:
            for here, found in pool.map(window, starts):
                if found is not None:
                    much = np.outer(ramp, ramp)[:found.shape[0], :found.shape[1]]
                    votes[here] += much * found
                    weight[here] += much
        new = np.where(near & (weight > 0.01), votes > 0.5 * weight, hair)
        if (new ^ hair).sum() < 20:
            break
        hair = new
    return hair


def _shade(figure, hair):
    """What of the `hair` over the face is skin in the shadow of a strand: a drawn line parts it from all that was found as
    hair, and the skin close by has its colour too."""
    lab, light, px = figure.lab, np.uint8(figure.lab[..., 0]), figure.px
    out, sure = np.zeros_like(hair), figure.found("skin", "face") & ~_grown(hair, 1)
    line = (light < 90) | (cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, _disc(px(3))) > 18)
    for blob, at in pieces(hair & ~line & hull([figure.found("face", "glasses")]), 12, figure.area(1500), px(20)):
        same = np.linalg.norm(lab[at] - np.median(lab[at][blob], 0), axis=-1) < 5
        if not (blob & figure.found("hair")[at]).any() and (sure[at] & same).sum() > max(figure.area(30), 0.2 * blob.sum()):
            out[at] |= _grown(blob, 1)
    return out


def _add_strands(figure, hair, bare, moving):
    """Into `hair` the strands before `bare` skin and what is seen of it through glasses: what has its colours rather than the
    skin's (no brow or lash: nothing `moving`), and what goes on from it between two lines, like the tip of a strand that
    takes on the colour of the skin."""
    place = bare & (away(hair) < figure.px(60)) & (figure.lab[..., 0] > 90)
    if (place & ~hair).any():
        strands = _Strands(figure, hair, place, ~moving)
        strands.by_colour()
        strands.by_what_goes_on()
        strands.by_two_lines()
        strands.to_their_points()
        strands.thin_ones()
        strands.to_their_lines()


class _Strands:
    """The cut-out of a figure round the `place` where strands are looked for; `mine`, the hair, is written into. `still`: where
    no other expression draws something else."""

    def __init__(self, figure, hair, place, still):
        rows, columns = np.nonzero(place)
        crop = np.s_[rows.min():rows.max() + 1, columns.min():columns.max() + 1]
        self.px, self.area, self.mine = figure.px, figure.area, hair[crop]
        self.lab, self.light = figure.lab[crop], np.uint8(figure.lab[..., 0][crop])
        self.place, self.free = place[crop], (place & still)[crop]
        px, sure = self.px, figure.found("skin", "face")
        # What nothing is found on tells the skin's colours too (a neck in the shade), but not within glasses or beside a hand:
        # there it is hair that shows through.
        known = (sure | ~hull([figure.found("glasses")]) & ~_grown(figure.found("hand", "glove"), px(12)))[crop]
        self.sure, self.skin = sure[crop], _shrunk(self.free & known & ~_grown(self.mine, 3), 1)
        self.face, self.frame = _shrunk(hull([figure.found("face")]), px(6))[crop], figure.found("glasses")[crop] & (self.light < 90)
        left = self.free & ~self.mine
        self.to_hair, self.to_skin = self.apart(left, _shrunk(self.mine, 1), 99.0), self.apart(left, self.skin, 0.0, 0.02)
        self.fine = self.lines(1.6) > 14   # a line, no shade: that is wider
        self.dark, self.ink = self.lines(3) > 8, (self.lines(3) > 18) | (self.light < 90)

    def lines(self, wide):
        return cv2.morphologyEx(self.light, cv2.MORPH_BLACKHAT, _disc(max(1, self.px(wide))))

    def apart(self, where, of, other, least=0.0):
        """How far the colours `where` are from those `of` something near them; `other` elsewhere."""
        out, tile = np.full(where.shape, other, np.float32), max(32, self.px(50))
        for y in range(0, where.shape[0], tile):
            for x in range(0, where.shape[1], tile):
                at = np.s_[y:y + tile, x:x + tile]
                wide = np.s_[max(0, y - tile):y + 2 * tile, max(0, x - tile):x + 2 * tile]
                if where[at].any():
                    out[at][where[at]] = nearest(self.lab[at][where[at]], palette(self.lab[wide], of[wide], 10, least))
        return out

    def lined(self, blob, at):
        return (self.ink[at] | self.mine[at])[_grown(blob, 2) & ~blob].mean() > 0.6

    def on_skin(self, blob, at):
        ring = _grown(blob, self.px(5)) & ~_grown(blob, 2) & ~self.mine[at]
        return (ring & self.sure[at]).sum() > 0.5 * ring.sum()

    def joint(self, blob, at):
        """Where `blob` hangs on the hair, and how long it is."""
        return _grown(blob, 1) & self.mine[at], np.hypot(*np.subtract(blob.shape, 8))

    def by_colour(self):
        to_hair, to_skin, px = self.to_hair, self.to_skin, self.px
        like = _closed((to_hair < 16) & (to_hair + 4 < to_skin) & ~self.fine, 1) & self.free & ~self.fine
        for blob, at in pieces(like, 12, self.area(4000), px(12)):
            far, clear, own_line = np.median(to_hair[at][blob]), np.median((to_skin - to_hair)[at][blob]), self.lined(blob, at)
            beside = (_grown(blob, px(10)) & self.mine[at]).any()
            if (beside and (far < 14 and clear > 8 and (own_line or blob.sum() > self.area(45)) or far < 7 and clear > 4 and own_line)
                    or far < 7 and clear > 20 and own_line):   # the last between fingers
                self.mine[at] |= blob | _grown(blob, 2) & self.ink[at] & self.place[at] & (to_hair < to_skin)[at]

    def by_what_goes_on(self):
        """What goes on from the hair between two lines without a change of colour. Of the skin's own colour it is thin."""
        px = self.px
        for _ in range(3):
            more = [(blob, at) for blob, at in pieces(_flowing(self.lab, self.mine, self.place & ~self.ink, px(50)), 6, self.area(4000), 4)
                    if self.lined(blob, at) and not _shrunk(blob, px(18) if np.median(self.to_skin[at][blob]) > 3 else px(7)).any()]
            for blob, at in more:
                self.mine[at] |= blob | _grown(blob, 3) & self.ink[at] & self.place[at]
            if not more:
                break

    def by_two_lines(self):
        """A thin one on the skin whose lines tell it: two of the hair's, near each other."""
        px, to_hair = self.px, self.to_hair
        lines = self.fine & ~_grown(self.frame, 2) & (to_hair < 16) & (to_hair + 4 < self.to_skin) & self.free
        between = _closed(lines, px(3)) & (lines | (to_hair < 14) & (self.to_skin > 4))   # what the skin has itself is none
        for blob, at in pieces(_opened(between, 2) & self.free & ~self.mine, 12, self.area(1500), px(10)):
            within = blob & ~self.fine[at]
            if ((_grown(blob, px(8)) & self.mine[at]).any() and self.on_skin(blob, at) and not _shrunk(blob, px(5)).any()
                    and within.any() and np.median(to_hair[at][within]) < 14):
                self.mine[at] |= blob | _grown(blob, 2) & lines[at]

    def to_their_points(self):
        """The point of a strand on the skin, where its two lines meet and run on as one."""
        px = self.px
        thick = cv2.dilate(cv2.distanceTransform(self.mine.astype(np.uint8), cv2.DIST_L2, 5), _disc(px(10)))
        for blob, at in pieces(_closed(self.dark, 1) & self.free & ~self.mine, 3, self.area(300), 4):
            joint, long = self.joint(blob, at)
            if joint.any() and long <= px(45) and blob.sum() < 5 * long and thick[at][joint].max() <= px(5) and self.on_skin(blob, at):
                self.mine[at] |= blob

    def thin_ones(self):
        """A thin strand of its own before the face, by the colours of the skin without anything thin and dark on it."""
        thin = self.dark & self.face & self.free & ~self.mine & (self.to_hair < 14)
        thin &= self.apart(thin, self.skin & ~self.dark, 0.0, 0.02) > self.to_hair + 8
        for blob, at in pieces(_closed(thin, 1), 12, self.area(600), 4):
            joint, long = self.joint(blob, at)
            if joint.any() and blob.sum() < self.px(6) * long:
                self.mine[at] |= blob

    def to_their_lines(self):
        """What is left between the two lines of a thin one, and the lines they are drawn with."""
        self.mine |= _closed(self.mine, self.px(2)) & self.free
        fine = self.fine & ~_grown(self.frame, 2)
        for _ in range(self.px(2)):
            self.mine |= _grown(self.mine, 1) & fine & self.free


def _flowing(lab, mask, place, steps, step=5):
    """What of `place` can be reached from `mask` in so many `steps`, from pixel to pixel of nearly the same colour."""
    reached = mask.copy()
    alike = [(axis, by, np.abs(lab - np.roll(lab, by, axis)).max(-1) < step) for axis in (0, 1) for by in (1, -1)]
    for _ in range(steps):
        new = _union([np.roll(reached, by, axis) & same for axis, by, same in alike], mask.shape) & place & ~reached
        if not new.any():
            break
        reached |= new
    return reached & ~mask


@dataclass
class Dress:
    """A figure as a change of its clothes sees it; every pixel of it is in one of these. `clothes`: what goes with the old
    outfit, gloves, shoes and the skin below the head included; `props`: what she holds or carries; `bare`: hands that wear
    no gloves; `own`: her wings, her tail, her horns (found as OWN); `beside`: what stands beside her. `gloved`: whether the
    old outfit has gloves."""

    clothes: np.ndarray
    worn: np.ndarray
    hair: np.ndarray
    ties: np.ndarray
    face: np.ndarray
    props: np.ndarray
    bare: np.ndarray
    own: np.ndarray
    beside: np.ndarray
    gloved: bool


def dress_of(figure):
    """The `Dress` of a `figure`."""
    on, px, area = figure.on, figure.px, figure.area
    head = hair_of(figure)
    hair, worn = head.hair, head.worn
    face = _grown(figure.found("face"), px(3)) | figure.found("glasses")
    clothes, hand, glove = figure.found("clothes"), figure.found("hand"), figure.found("glove")
    rows = np.mgrid[0:on.shape[0], 0:on.shape[1]][0]
    chin = np.nonzero(figure.found("face"))[0].max() if figure.found("face").any() else 0
    # A gun, and what hangs on it; "weapon" and "strap" alone are found in bows and buckles too.
    props = figure.found("gun") if figure.found("gun").sum() > area(2000) else figure.found("weapon")
    cuffs = _union([blob for blob in _blobs(figure.found("strap"), 60) if _is_cuff(blob, hand | glove, figure)], on.shape)
    props = props & ~_grown(cuffs, 1)
    hung = figure.found("weapon", "strap", "bag") & ~cuffs
    props |= _union([blob for blob in _blobs(hung, 100) if (blob & _grown(props, px(6))).any()], on.shape)
    gloved = bool((glove & _grown(hand, px(4))).sum() > 0.1 * hand.sum()) if hand.any() else False
    bare = hand & _grown(figure.found("skin"), px(2)) if not gloved else np.zeros_like(on)
    own = figure.found(OWN) & ~(face | hair | props | bare)
    worn = worn & ~own
    person = _closed(figure.found("person", "clothes", "shoe"), px(6))
    below = rows > chin - 40 * figure.scale
    taken = face | hair | props | bare | worn | own
    # everything of the person below the head that is nothing else, thin leftovers aside
    old = _opened(on & person & ~taken & (below | clothes), px(2)) | clothes & on & below & ~taken
    ornaments = _on_her_own(figure, old, own)
    own, old = own | ornaments, old & ~ornaments
    beside = on & ~_grown(person, px(3)) & ~taken & ~old   # a fringe among it goes back by its colours
    kinds = dict(clothes=old, worn=worn, hair=hair, face=face, props=props, bare=bare, own=own, beside=beside)
    kinds = _shared_out(figure, kinds)
    kinds["face"] |= face
    return Dress(**kinds, ties=head.ties, gloved=gloved)


def _on_her_own(figure, old, own):
    """What of the `old` clothes no find has as such and lies on her wings or her horns (`own`) or by them: a cap, a gem."""
    out = np.zeros_like(old)
    if not own.any():
        return out
    sure = old & figure.found("clothes", "shoe", "glove", "skin")
    to_own, to_clothes = away(own), away(sure)
    for blob in _blobs(_opened(old & ~sure, figure.px(3)), 40):
        ring = _grown(blob, figure.px(6)) & ~blob
        beside = (ring & own).sum(), (ring & sure).sum()
        if beside[0] > beside[1] or not any(beside) and to_own[blob].min() < min(to_clothes[blob].min(), figure.px(EDGE * 6)):
            out |= _grown(blob, figure.px(3)) & old & ~sure
    return out


def _is_cuff(blob, hands, figure):
    length = max(cv2.minAreaRect(cv2.findNonZero(blob.astype(np.uint8)))[1])
    return (length < STRAP_LONG * blob.sum() / max(length, 1) and blob.sum() < figure.area(CUFF_MOST)
            and (blob & _grown(hands, figure.px(6))).any())


def _shared_out(figure, kinds):
    """`kinds` (name: mask) with every pixel of the figure in one of them: what none has goes to its neighbour, and pieces
    of what stands beside the clothes that have their colours and hang on them (a fringe) go back to the clothes."""
    lab, on, scale = figure.lab, figure.on, figure.scale
    names = [name for name, mask in kinds.items() if mask.any()]
    owner = np.where(on, np.stack([away(kinds[name]) for name in names]).argmin(0), -1)
    out = {name: owner == names.index(name) if name in names else np.zeros_like(on) for name in kinds}
    going = out["clothes"] | out["worn"]
    far = away(going)
    near = out["beside"] & (far < 40 * scale)
    # what is surely no part of the clothes: what she holds, and the large things beside her a little way off them
    large = _union([blob for blob in _blobs(out["beside"]) if blob.sum() > figure.area(BESIDE_LEAST)], on.shape)
    others = palette(lab, out["props"] | large & (far > 12 * scale), 16, 0.004)
    given, tile = np.zeros_like(on), max(24, round(48 * scale))
    for y in range(0, on.shape[0], tile):
        for x in range(0, on.shape[1], tile):
            at = np.s_[y:y + tile, x:x + tile]
            if not near[at].any():
                continue
            wide = np.s_[max(0, y - tile):y + 2 * tile, max(0, x - tile):x + 2 * tile]
            ours = palette(lab[wide], going[wide])
            to_ours = nearest(lab[at][near[at]], ours)
            given[at][near[at]] = (to_ours < 12) & (nearest(lab[at][near[at]], others) > to_ours + 10)
    given = _opened(_closed(given, 1), 1)
    back, reach = np.zeros_like(on), _grown(going, max(1, round(6 * scale)))
    for blob, at in pieces(given, 12, given.size, 0):
        if (blob & reach[at]).any():
            back[at] |= blob
    for blob, at in pieces(out["beside"], 12, figure.area(4000), 0):   # half of a small loose piece given back: all of it
        if (blob & back[at]).sum() > 0.25 * blob.sum():
            back[at] |= blob
    out["clothes"] |= back
    out["beside"] &= ~back
    return out
