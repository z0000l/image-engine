"""Hair change and clothes change: the hair or the clothes of a figure on a flat ground drawn anew by words of their
own; whatever they do not touch keeps the picture's own pixels.

1. What goes is told apart from the rest (`figure_parts`): the hair with what ties it, or the outfit with its gloves, its
   shoes and what is worn on the head. A thing on the hair that nothing is found on, a feather or a chain, stays (`Plan.things`).
2. What the model is shown (`Plan.start`) is the picture itself, so that face, line and colouring stay hers. A model copies
   what it sees, stripes and gloves too: the old clothes are shown as an uncoloured sketch, which still says how she stands
   and holds her arms (`_sketch`), and hands that lose their gloves in the colour of her skin (`_bare`). Where they hide how
   she is built she came out slim: there she is shown as another drawing has her, in a plain suit (`plain`). The old hair is
   shown in the new colour, which a small drawing made first tells (`Plan.coloured`); it also tells white hair from the white
   lining of a coat, by what it leaves as it was (`Plan.settled`).
3. One drawing of all of it, held to the picture (`let_go`): what goes is free from the first step, so is the ground round
   it, as new hair or a wider skirt needs room. What lies beside it is let go for the last three steps, to be covered or to
   join; things before the old clothes only for the last, since their edge is all there is to draw.
   The face is never let go. Where the other expressions of a picture differ (`moves`), the strands before it keep their
   shape and change only their colour (`Plan.tint`), in each of them alike: what they hide is on no picture.
4. Put back (`Plan.put`): the new hair or clothes and what is seen now where the old ones were come from the drawing, the
   rest from the picture; the border runs where both show the same (`pose_change._seam`).

Lengths and areas are in pixels of a figure of `pose_change.scale` 1."""

import re
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from . import texts
from . import outfit_base
from .figure_parts import (BESIDE_LEAST, HELD, LIKE, LIKE_THIN, NO_CLOTHES, ON_HAIR, OWN, _flowing, away, beyond, dress_of, hair_of, hull,
                           nearest, palette, part_of, pieces)
from .pose_change import (LAST, LUMA, START, _apart, _blobs, _closed, _disc, _grown, _in_place, _inked, _key, _opened, _seam, _shrunk, _soft,
                          _union, figure_share)

# What the segmenter is asked for on the drawing.
DRAWN_PHRASES = {"hair": ("hair", "hair ribbon", "face", "clothes", "skin", "hand", "hat", "headwear", "gun"),
                 "clothes": ("person", "clothes", "shoe", "skin", "hand", "hair", "glove", "face", "gun")}
DRAFT_PHRASES = ("hair",)
# The most pixels of the drawing (`qwen_edit.MAX_BASE` squared) and of the draft that tells the new colour of the hair.
MOST, DRAFT = 2.2e6, 0.6e6
# Beside what goes, so far: let go for the last three steps, for the last one. And so far round new hair for the last three.
NEAR, FURTHER, ROUND = 40, 70, 24
# How far beside the old hair the picture shows its line and its colour: that is drawn anew with it. And how broad such a line is.
RIM, LINE = 3, 3
# Hair and what lies beside it that are nearer to each other than this (RGB) are of one colour for the edge between them.
ALIKE = 60
# Room for wider clothes and for other hair: free up to the first length, not at all from the second.
CLOTHES_ROOM, HAIR_ROOM = (100, 150), (160, 230)
# A small piece in her hair's colours with no hair this near (px at scale 1) and other things all round it is seen between them.
ALONE = 40
# What is this far from the colours of the new hair (Lab) and lies by something else that was found is no hair.
UNLIKE = 30
# Hair this near its old colour (Lab, each channel) has not changed it.
SAME_COLOUR = 9
# The draft left alone what is this near to it (Lab); where that is more than this share of the old hair, it is hair that stays.
LEFT_ALONE, MOSTLY = 12, 0.3
# Words that ask for headwear, and for gloves.
# Chinese: hat, headdress, head scarf, hair band (two words), crown, helmet, veil.
HEADWEAR = re.compile(r"\b(hats?|caps?|hood up|headband|headdress|beret|crown|tiara|veil|hairband|helmet)\b|\u5e3d|\u5934\u9970|\u5934\u5dfe|\u53d1\u5e26|\u53d1\u7b8d|\u7687\u51a0|\u5934\u76d4|\u9762\u7eb1", re.I)
# Chinese: gloves.
GLOVES = re.compile(r"glove|mitten|gauntlet|\u624b\u5957", re.I)
# Let go after the first of the eight steps: how she stands is the picture's, and all else is free.
SECOND = 0.989


@dataclass
class Plan:
    """A change of the hair or the clothes: what is drawn, from what, and where it goes back."""

    kind: str
    figure: object                  # figure_parts.Figure
    gone: np.ndarray                # what goes, bool
    levels: np.ndarray              # how early each pixel is let go, 0 to 1
    base: np.ndarray                # the picture the drawing is laid into: the figure's own, its hair in the new colour
    shown: np.ndarray               # what the model is shown, H, W, 3 float32
    face: np.ndarray
    worn: np.ndarray
    props: np.ndarray               # what she holds or carries (clothes only)
    fringe: np.ndarray              # hair that changes only its colour
    crown: np.ndarray               # hair the new colour is read from
    gloved: bool = False            # she loses her gloves
    plain: bool = False             # the model is shown her in a plain suit, not a sketch of the old clothes
    grown: tuple = ()               # what grows on her, as it is called: her wings are no clothes, her tail is no hair
    hair: np.ndarray = None         # the hair that stays, what ties it included (clothes only)
    tied: np.ndarray = None         # what ties the hair
    rim: np.ndarray = None          # what goes with the old hair beside it: the edges of what it lay on
    frame: np.ndarray = None        # that of her glasses, the light on it included, and the `things`
    things: np.ndarray = None       # what lies on the hair and no find has
    table: np.ndarray = None        # the new colour of the hair by its old lightness, 256 x 3
    picture: np.ndarray = None      # the result
    taken: np.ndarray = None        # what of it comes from the drawing
    steady: np.ndarray = None       # where it is to be seen in the client's other pictures, too, whatever they show there
    maybe: np.ndarray = None        # found as clothes, and hair by its colours: the draft tells which
    box: tuple = field(init=False)

    def __post_init__(self):
        ys, xs = np.nonzero(self.levels > 0)
        height, width = self.levels.shape
        round_it = self.figure.px(30)
        top = ys.min() - round_it
        if self.kind == "clothes" and self.face.any():   # her head goes with it: the style of the whole is hers
            top = min(top, np.nonzero(self.face)[0].min() - self.figure.px(70))
        self.box = (int(max(0, xs.min() - round_it)), int(max(0, top)), int(min(width, xs.max() + round_it)), int(min(height, ys.max() + round_it)))

    @property
    def drafted(self):
        """Whether a small drawing comes first."""
        return self.kind == "hair"

    def size(self, most=MOST):
        """The size of a drawing of at most so many pixels, sides multiples of 32."""
        width, height = self.box[2] - self.box[0], self.box[3] - self.box[1]
        by = min(1.0, (most / (width * height)) ** 0.5)
        return tuple(max(256, int(side * by / 32) * 32) for side in (width, height))

    def start(self, draft=False):
        """What the model is shown and how early each pixel of it is let go: two pictures of the drawing's size."""
        size, levels = self.size(DRAFT if draft else MOST), self.levels
        if draft:   # only its colour counts
            levels = np.where(self.fringe, 1, levels)
        shown = Image.fromarray(np.uint8(np.clip(np.rint(self.shown), 0, 255))).crop(self.box).resize(size, Image.LANCZOS)
        return shown, Image.fromarray(np.uint8(np.rint(levels * 255))).crop(self.box).resize(size, Image.NEAREST)

    def instruction(self, words, draft=False):
        return hair_instruction(self, words, draft) if self.kind == "hair" else clothes_instruction(self, words)

    @property
    def first(self):
        """The plan of the draft: what may be hair is let go there as well."""
        return replace(self, levels=np.where(self.maybe, 1, self.levels).astype(np.float32)) if self.maybe is not None and self.maybe.any() else self

    def placed(self, drawn, found):
        """The draft (`found`: DRAFT_PHRASES on it) at its place in the picture, and where it shows hair."""
        left, top, right, bottom = self.box
        at, size = np.s_[top:bottom, left:right], (right - left, bottom - top)
        there, whole = np.zeros_like(self.gone), self.figure.picture.copy()
        there[at] = cv2.resize(found["hair"].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        whole[at] = np.asarray(drawn.convert("RGB").resize(size, Image.LANCZOS)).astype(np.float32)
        return whole, there

    def settled(self, draft):
        """Whether the `draft` (at its place) tells what the finds left open, and so changes what is hair on the figure. It was free to
        change all of it: what it left as it was is no hair where it was found as clothes too, and what was found as clothes only
        is hair where it took it away. So it is with the small pieces that were found as nothing. Of hair that keeps its colour nothing
        can be told."""
        figure, px, area = self.figure, self.figure.px, self.figure.area

        def colours(picture):
            return cv2.GaussianBlur(cv2.cvtColor(np.uint8(np.clip(picture, 0, 255)), cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), max(1, 4 * figure.scale))

        gone = self.gone & ~self.tied
        same = np.linalg.norm(colours(draft) - colours(figure.picture), axis=-1) < LEFT_ALONE
        if same[gone].mean() > MOSTLY:
            return False
        clothes = _union([blob for blob in _blobs(gone & figure.both, area(400)) if same[blob].mean() > 0.5], gone.shape)
        bare, hair = figure_share(draft, figure.ground) < 0.2, np.zeros_like(gone)
        if self.maybe is not None:
            for blob in _blobs(_opened(self.maybe & ~same, px(4)), area(400)):
                if bare[blob].mean() > 0.5:
                    hair |= blob
        # What nothing found lies between the finds: it goes on in one of them, is something seen between them far from her hair, or was
        # hair all the same.
        lab, loose = figure.lab, figure.on & ~figure.found(*NO_CLOTHES, "hair", "clothes")
        for blob, at in pieces(_opened(gone & loose & same, 1), area(30), area(3000), px(ALONE) + 1):
            ring, own = _grown(blob, 5) & ~_grown(blob, 1), palette(lab[at], blob, 4) if blob.sum() >= area(80) else None
            on = ring & ~gone[at] & figure.on[at]
            framed = on.sum() > 0.95 * ring.sum() and not (_grown(blob, px(ALONE)) & ~_grown(blob, 3) & gone[at]).any()
            if framed or own is not None and on.any() and (nearest(lab[at][on], own) < LEFT_ALONE / 2).sum() > 0.3 * ring.sum():
                clothes[at] |= _grown(blob, 1) & gone[at] & loose[at]
        like = loose & bare & ~gone
        like[like] = nearest(lab[like], palette(lab, _shrunk(gone, 3), 12, 0.04)) < LIKE   # not that of its lines
        for blob, at in pieces(_opened(like, 1), area(80), area(3000), figure.px(RIM) + 4):
            if (_grown(blob, figure.px(RIM) + 2) & gone[at]).any():
                hair[at] |= blob
        if not (clothes.any() or hair.any()):
            return False
        figure.is_hair(hair, clothes)
        return True

    def coloured(self, draft, there):
        """Reads off the `draft` (at its place, with hair `there`) the new colour of the hair, in which the old one is shown from now
        on, and where the new hair will lie: what it leaves alone is held to the picture until the last step."""
        figure = self.figure
        self.table = _table(self, draft, there)
        if self.table is not None:
            soft = self._strands(self.gone)[..., None]
            self.base = self.shown = figure.picture * (1 - soft) + self._in_new(figure.picture) * soft
        beside = figure.on & ~(self.gone | self.rim | self.worn | _grown(self.face, figure.px(3)))
        if (there & self.figure.on).sum() > figure.area(1500):
            covered = _grown(there, figure.px(ROUND))
            self.levels = np.where(beside, np.where(covered, START, np.minimum(self.levels, LAST)), self.levels)

    def _in_new(self, colours):
        return self.table[np.uint8(np.clip(colours @ LUMA, 0, 255))]

    def _strands(self, place):
        """How much of the new colour each pixel takes for the hair of `place` in it to have changed its own, 0 to 1; what ties
        the hair is none. The line that ends it is the hair's, though it is found on neither side."""
        picture, light = self.figure.picture, self.figure.lab[..., 0]
        much, ours, theirs = part_of(picture, place & ~self.tied)
        much = np.where(self.figure.share < 1, np.minimum(much, np.clip(self.figure.share, 0, 1)), much)
        # Beside a dark line, or the frame of glasses, only that lies between them, whatever is beyond it.
        dark, glasses = light < 90, self.frame & ~self.things
        much[place & ~self.tied & _grown(dark & ~place, 1)] = 1
        much[self.frame] = 0
        edge = glasses & dark & _grown(place, 1)
        if edge.any():
            deep = cv2.erode(light, _disc(2))
            much[edge] = np.clip((light - deep) / np.maximum(ours @ LUMA - deep, 1), 0, 1)[edge]
            theirs = np.where(edge[..., None], beyond(glasses & dark & ~edge, picture), theirs)
        edge = self.things & _grown(place, 2)
        if edge.any():
            deep = cv2.distanceTransform(self.things.astype(np.uint8), cv2.DIST_L2, 5)
            own = beyond(self.things & (deep >= cv2.dilate(deep, _disc(2))), picture)
            line = ours - own
            much[edge] = np.clip(((picture - own) * line).sum(-1) / np.maximum((line ** 2).sum(-1), 900), 0, 1)[edge]
            theirs = np.where(edge[..., None], own, theirs)
        soft = (much > 0) & (much < 1)
        whole = self._in_new(picture)
        wanted = np.where(soft[..., None], much[..., None] * self._in_new(ours) + (1 - much[..., None]) * theirs, picture)
        hair, at = place & ~self.tied & (much > 0), np.zeros_like(place)
        for there, colours in (self._lined(hair), self._by_place(hair)):
            there &= self.figure.share >= 1
            wanted, at = np.where(there[..., None], colours, wanted), at | there
        fitted = np.clip(((wanted - picture) * (whole - picture)).sum(-1) / np.maximum(((whole - picture) ** 2).sum(-1), 1), 0, 1)
        return np.where(soft | at, fitted, much).astype(np.float32)

    def _to_its_line(self, hair, luma):
        """The `hair` up to the middle of the line that ends it, which was found on neither side: beyond that a pixel shares in what lies there.
        With the lines of the picture, their middles, and where that end is."""
        plain, dark = cv2.morphologyEx(luma, cv2.MORPH_CLOSE, _disc(LINE)), cv2.erode(luma, _disc(2))
        line = plain - luma > 12
        middle = line & _middles(luma)
        # Only a line has a middle so near: a pin on the hair is dark beside it, too.
        end, inside = _grown(hair, LINE) & ~(self.gone | self.tied | self.frame) & line & _grown(middle, LINE - 1), hair.copy()
        for _ in range(LINE):
            inside |= _grown(inside, 1) & end & (plain - luma < 0.75 * (plain - dark))
        return inside, line, middle, end

    def _lined(self, hair):
        """Where a pixel shares in a line of the `hair` or in what lies beside that, and its colour with each of them in its own new
        one: by its lightness alone such a pixel would be all line or all hair, and the line fall to pieces."""
        picture, luma = self.figure.picture, self.figure.picture @ LUMA
        inside, line, middle, end = self._to_its_line(hair, luma)
        middle &= luma <= cv2.erode(luma, _disc(1))   # its darkest places
        deep, far = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5), away(inside)
        at = (inside & ((deep <= LINE + 1) | _grown(middle, 2)) | end | (far <= 2) & ~self.gone) & ~self.frame & ~self.tied
        ours = beyond(inside & ~line & ((deep > 2) | (deep >= cv2.dilate(deep, _disc(2)))), picture)[at]
        ink = np.where((away(middle) <= LINE)[at][:, None], beyond(middle, picture)[at], ours)
        theirs = np.where((deep > LINE + 1)[at][:, None], ours, beyond(far > LINE, picture)[at])
        side = np.where(inside, 8, -8)[at]   # tells where the hair and what lies beside it are of one colour
        four = [np.column_stack([colours, last]) for colours, last in (
            (picture[at], side), (ours, np.full(len(ours), 8)), (ink, side), (theirs, np.full(len(ours), -8)))]
        shares, off = _shares(*four)
        out = picture.copy()
        out[at] = shares[:, :1] * self._in_new(ours) + shares[:, 1:2] * self._in_new(ink) + shares[:, 2:] * theirs
        at[at] = off < 24   # else it is of something else
        return at, out

    def _by_place(self, hair):
        """The same where the `hair` and what lies beside it are nearly of one colour, white hair before pale skin: which of them a pixel
        is only its place tells, before or past the middle of the line between them, and its lightness how much it has of that."""
        picture, luma = self.figure.picture, self.figure.picture @ LUMA
        inside, line, middle, _ = self._to_its_line(hair, luma)
        inside = (cv2.medianBlur(inside.astype(np.uint8), 5) > 0) | (inside & _grown(middle, 1))
        # What was found goes on past the last line in it by a pixel or two.
        deep = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5)
        last = middle & inside & (deep <= LINE)
        last &= deep <= cv2.erode(np.where(last, deep, 99), _disc(LINE + 1)) + 0.5
        inside &= ~((away(last) <= LINE) & (deep < beyond(last, deep)[..., 0] - 0.5))
        deep, far = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5), away(inside)
        at = (hair | inside | (far <= 2) & ~self.gone) & ((deep <= LINE + 1) | _grown(middle, 2)) & ~self.frame & ~self.tied
        middle &= _grown(inside, 1)
        ours = beyond(inside & ~line & ((deep > 2) | (deep >= cv2.dilate(deep, _disc(2)))), picture)[at]
        theirs = np.where((deep > LINE + 1)[at][:, None], ours, beyond(far > LINE, picture)[at])
        ink, to_line = beyond(middle, picture)[at], away(middle)[at]
        of_hair = cv2.GaussianBlur(inside.astype(np.float32), (3, 3), 0.7)[at][:, None]
        depth = (of_hair * ours + (1 - of_hair) * theirs - ink) @ LUMA
        of_line = np.clip((depth - (picture[at] - ink) @ LUMA) / np.maximum(depth, 1), 0, 1) * np.clip(LINE - to_line, 0, 1) * (depth > 12)
        of_line, out = of_line[:, None], picture.copy()
        out[at] += of_line * (self._in_new(ink) - ink) + (1 - of_line) * of_hair * (self._in_new(ours) - ours)
        at[at] = np.linalg.norm(ours - theirs, axis=-1) < ALIKE
        return at, out

    def put(self, drawn, found):
        """The drawing laid back; `found`: DRAWN_PHRASES on it, bool masks of its size."""
        (_put_hair if self.kind == "hair" else _put_clothes)(self, drawn, found)

    @property
    def image(self):
        return Image.fromarray(np.uint8(np.clip(np.rint(self.picture), 0, 255)))

    @property
    def tint(self):
        """The hair that changed only its colour, by `table`: how much of each pixel is hair, as a picture (L). None when
        there is none."""
        if self.table is None or not self.fringe.any():
            return None
        return Image.fromarray(np.uint8(np.rint(self._strands(self.fringe) * 255)))

    @property
    def changed(self):
        """Where the result is no longer the picture it was made from."""
        return _closed(np.abs(self.picture - self.figure.picture).max(-1) > 3, 2)


def _middles(luma, least=8):
    """The middle of each line of a picture, by its lightness: in some direction darker than what lies on both sides of it."""
    height, width = luma.shape
    wide, out = cv2.copyMakeBorder(luma, 2, 2, 2, 2, cv2.BORDER_REPLICATE), np.zeros(luma.shape, bool)
    for down, right in ((0, 1), (1, 0), (1, 1), (1, -1)):
        near, far, back, further = (wide[2 + by * down:2 + by * down + height, 2 + by * right:2 + by * right + width] for by in (1, 2, -1, -2))
        out |= (luma <= near) & (luma <= back) & (np.maximum(near, far) - luma > least) & (np.maximum(back, further) - luma > least)
    return out


def _shares(pixels, first, second, last):
    """How much of each of the `pixels` (N, C) is of each of three colours (N, C each), none of them less than nothing and all of them
    one: what comes nearest to it (N, 3), and how far off that is."""
    u, v, w = first - last, second - last, pixels - last
    uu, uv, vv, uw, vw = ((a * b).sum(-1) for a, b in ((u, u), (u, v), (v, v), (u, w), (v, w)))
    broad = uu * vv - uv * uv
    a, b = (vv * uw - uv * vw) / np.maximum(broad, 1e-3), (uu * vw - uv * uw) / np.maximum(broad, 1e-3)

    def between(x, y):   # how much of `x`, were it of `x` and `y` alone
        return np.clip(((pixels - y) * (x - y)).sum(-1) / np.maximum(((x - y) ** 2).sum(-1), 1e-3), 0, 1)

    all_three, none = (a >= 0) & (b >= 0) & (a + b <= 1) & (broad > 1e-3 * uu * vv), np.zeros_like(a)
    a, b = np.where(all_three, a, between(first, last)), np.where(all_three, b, 0)
    c, d = between(second, last), between(first, second)
    ways = np.stack([np.stack(way, -1) for way in ((a, b, 1 - a - b), (none, c, 1 - c), (d, 1 - d, none))])
    off = np.linalg.norm(pixels - (ways[..., :1] * first + ways[..., 1:2] * second + ways[..., 2:] * last), axis=-1)
    return ways[off.argmin(0), np.arange(len(a))], off.min(0)


def whole_instruction(kind, words):
    """What the model is told for a picture on which neither the hair nor the clothes are found: it draws all of it."""
    return texts.get("wholeHair" if kind == "hair" else "wholeClothes", words=words)


def _beside(far, scale):
    """How early what lies `far` from what goes is let go."""
    return np.where(far <= NEAR * scale, START, np.where(far <= FURTHER * scale, LAST, 0)).astype(np.float32)


def _room(far, room, scale):
    ramp = np.clip((room[1] * scale - far) / ((room[1] - room[0]) * scale), 0, 1)
    return ramp * ramp * (3 - 2 * ramp)


# --- the clothes -------------------------------------------------------------------------------------------------------

def plain_instruction():
    """What the model is told for a picture of her in a plain suit (`outfit_base`), with nothing left on her head either. Skirts are
    named, and what is under them: of a long one some was often left, behind her legs or all of it."""
    return outfit_base.base_instruction("auto", plain=True)


def clothes(figure, words, moves=None, plain=None, body=None, grown=()):
    """The `Plan` of new clothes for a `figure`, or None when none are found on it. `moves`: as for `hair`. `plain`: a picture
    of her in a plain suit (`plain_instruction`), which the new clothes are drawn over, and `body`: what of her on it they are
    held to, her legs not: with those held a skirt down to the ankles had slits up to the hips, and with the ground round them
    held too it was a short one."""
    dress, scale, px = dress_of(figure), figure.scale, figure.px
    old, worn = dress.clothes, dress.worn
    if old.sum() < figure.area(4000):
        return None
    others = dress.hair | dress.props | dress.bare | dress.own | dress.beside
    held = dress.face | dress.props | dress.bare | dress.own | dress.beside | (dress.hair & ~_grown(old | worn, px(2)))
    free = (_grown(old, px(4)) | _grown(worn, px(5))) & ~held
    far = away(old)
    near = np.minimum(far, away(worn) * (NEAR / 24))   # beside what was worn on the head less far than beside the clothes
    levels = np.where(figure.on, 0, _room(far, CLOTHES_ROOM, scale)).astype(np.float32)
    levels[others] = _beside(near, scale)[others]
    # A thing before the old clothes: they go on at both its sides, or the hand that holds it lies there.
    before = dress.props & (_closed(old, px(45)) | _grown(figure.found("hand"), px(26)))
    levels[before & (near <= FURTHER * scale)] = LAST
    levels[free] = 1
    levels[dress.face if moves is None else dress.face | moves] = 0
    bare = dress.gloved and not GLOVES.search(words)
    none = np.zeros_like(old)
    if plain is None:
        shown = _sketch(figure, old, _gloves(figure, old) if bare else none)
    else:
        # Also over the ground round them: hair that ended where the old clothes had was drawn with an end cut straight.
        soft = _soft(_grown(old | worn, px(4)) | (levels > 0) & ~_grown(figure.share > 0, 3), 1.5)[..., None]
        shown = figure.picture * (1 - soft) + np.asarray(plain.convert("RGB")).astype(np.float32) * soft
        levels[body] = np.minimum(levels, SECOND)[body]
    return Plan("clothes", figure, old | worn, levels, figure.picture, shown, dress.face, worn, dress.props, none, none,
                hair=dress.hair | dress.ties, tied=dress.ties, gloved=bare, plain=plain is not None, grown=grown)


def clothes_instruction(plan, words):
    if HEADWEAR.search(words):
        left = texts.get("clothesNothingLeft")
    else:
        left = texts.get("clothesBareHeadTied" if plan.tied.any() else "clothesBareHead")
    return texts.sentences(
        texts.get("clothesChange", words=words),
        texts.get("clothesOverSuit" if plan.plain else "clothesOverSketch"),
        left,
        texts.get("clothesBareHands") if plan.gloved else "",
        texts.get("clothesGrown", grown=texts.get("joinAndHer").join(plan.grown)) if plan.grown else "",
        texts.get("clothesLongHair") if plan.figure.long_hair else "",
        texts.get("clothesKeepSuit" if plan.plain else "clothesKeepSketch"))


def _gloves(figure, old):
    return _grown(figure.found("glove") & _grown(figure.found("hand"), figure.px(6)), figure.px(2)) & old


def _sketch(figure, old, gloves):
    """The picture with the `old` clothes as an uncoloured sketch: light grey, a hint of the light on their large shapes,
    and their long lines; and with the `gloves` as bare hands."""
    px, area, scale = figure.px, figure.area, figure.scale
    flesh = figure.found("skin", "hand") & ~figure.found("clothes", "shoe")
    dressed = figure.found("clothes", "shoe", "glove", "strap")
    for blob, at in pieces(old & ~flesh & ~dressed, 6, area(20000), 4):   # a hole in the find of the skin
        ring = _grown(blob, 2) & ~blob
        if (ring & flesh[at]).sum() > 0.6 * ring.sum():
            flesh[at] |= blob
    cloth = _opened(old & ~_grown(flesh, 1), 1)
    out = figure.picture
    if cloth.any():
        # what is not cloth filled with the nearest of it, so that nothing else bleeds in
        _, labels = cv2.distanceTransformWithLabels((~cloth).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        index = np.zeros(labels.max() + 1, np.int64)
        index[labels[cloth]] = np.flatnonzero(cloth)
        light = np.uint8(figure.lab[..., 0]).reshape(-1)[index[labels]].reshape(old.shape)
        broad = _soft(cv2.medianBlur(light, min(255, 2 * round(38 * scale) + 1)), 12 * scale)
        ink = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(3.2 * scale) + 1,) * 2))
        long = np.zeros_like(old)
        for blob, at in pieces(ink > 26, max(4, round(20 * scale)), ink.size, 0):
            if max(blob.shape) > 46 * scale:
                long[at] |= blob
        ink = np.where(_grown(long, 1), ink, 0).astype(np.float32)
        grey = np.clip(np.clip(196 + 0.16 * (broad - np.median(broad[cloth])), 178, 218) - 0.9 * ink, 60, 222)
        soft = _soft(_shrunk(cloth, px(2)), 0.8)[..., None]
        out = out * (1 - soft) + grey[..., None] * soft
    return _bare(figure, out, gloves) if gloves.any() else out


def _bare(figure, shown, gloves):
    """The picture `shown` with the `gloves` in the colours of her skin, light for light; their lines stay."""
    lab, light = figure.lab, figure.lab[..., 0]
    skin = (_grown(figure.found("skin"), 1) & ~figure.found("glove", "clothes") & (light > 140)
            | _opened(figure.found("face") & (light > 200), figure.px(3)))
    if skin.sum() < 400:
        return shown
    steps = np.linspace(0, 1, 33)
    was = np.maximum.accumulate(np.quantile(light[gloves], steps) + np.arange(33) * 1e-3)
    new = np.interp(light, was, np.quantile(light[skin], np.clip(steps * 0.9 + 0.05, 0, 1)))
    order = np.argsort(light[skin])
    at = light[skin][order]
    tint = [np.interp(new, at[::7], cv2.blur(lab[..., i][skin][order].reshape(-1, 1), (1, 401))[::7, 0]) for i in (1, 2)]
    flesh = cv2.cvtColor(np.uint8(np.clip(np.stack([new, *tint], -1), 0, 255)), cv2.COLOR_LAB2RGB).astype(np.float32)
    soft = _soft(gloves & (light >= np.quantile(light[gloves], 0.06)), 0.8)[..., None]
    return shown * (1 - soft) + flesh * soft


# --- the hair ----------------------------------------------------------------------------------------------------------

def hair(figure, words, moves=None, grown=()):
    """The `Plan` of other hair for a `figure`, or None when none is found on it. `moves` (bool): where the picture's other
    expressions show something else (eyes, brows, a mouth)."""
    scale, px, on = figure.scale, figure.px, figure.on
    moves = np.zeros_like(on) if moves is None else _opened(moves, 1)
    head, moving = hair_of(figure, _grown(moves, 2)), _grown(moves, px(8))
    old, worn, frame, face = head.hair, head.worn | head.things, head.frame | head.things, figure.found("face", "glasses")
    if old.sum() < figure.area(1500) or not figure.found("face").any():
        return None
    rows = np.nonzero(figure.found("face"))[0]
    fringe = _fringe(figure, old, moving, _between(moving, (rows.min() + rows.max()) / 2 + 10 * scale))
    far, near_face = away(old), _grown(face, px(3)) & ~old
    levels = np.where(on, 0, _room(np.minimum(far, away(face) - 60 * scale), HAIR_ROOM, scale)).astype(np.float32)
    beside = on & ~old
    levels[beside] = _beside(far, scale)[beside]
    levels[near_face] = np.where(far <= 6 * scale, LAST, 0)[near_face]
    levels[worn] = np.where(far <= 14 * scale, LAST, 0)[worn]
    free = _grown(old & ~fringe, px(RIM))
    rim = free & on & ~(old | moving | frame)
    levels[(free & ~on) | (old & ~fringe) | rim] = 1
    levels[fringe] = np.where(free, START, LAST)[fringe]
    crown = (_shrunk(old & ~head.ties, px(6)) & ~_grown(worn, px(8)) & (away(figure.found("face")) < 160 * scale)
             & (np.mgrid[0:on.shape[0], 0:on.shape[1]][0] < rows.min() + px(40)))
    return Plan("hair", figure, old, levels, figure.picture, figure.picture, face, worn, np.zeros_like(on), fringe, crown, tied=head.ties,
                rim=rim, frame=frame, things=head.things, grown=grown, maybe=figure.maybe_hair(old & ~head.ties, worn | head.ties))


def hair_instruction(plan, words, draft=False):
    fringe = plan.fringe.sum() > plan.figure.area(400) and not draft
    kept = [texts.get(name) for name in ("keptFace", "keptExpression", "keptEyes")]
    kept += [texts.get("keptGlasses")] if plan.figure.found("glasses").any() else []
    kept += [texts.get(name) for name in ("keptPose", "keptHands", "keptClothes")]
    kept += [texts.get("keptHeadwear")] if plan.worn.any() else []
    kept += [texts.get("keptGrown", name=name) for name in plan.grown]
    return texts.sentences(
        texts.get("hairChange", words=words),
        texts.get("hairFringe") if fringe else "",
        texts.get("hairKeep", kept=texts.get("listComma").join(kept)),
        texts.get("hairStyle"))


def _between(moving, lower):
    """The eyes and the brows (what moves above the row `lower`) as one place: the strands between them hang together."""
    above = [blob for blob in _blobs(moving, 60) if np.nonzero(blob)[0].mean() < lower]
    return hull(above) if above else np.zeros_like(moving)


def _fringe(figure, old, moving, eyes):
    """The strands of the `old` hair before the `eyes` and all else that is `moving`, with what hangs on them further down the
    face, and the hair seen through glasses."""
    strands = old & (moving | eyes | hull([figure.found("glasses")]))
    if not strands.any():
        return strands
    lower = np.arange(old.shape[0])[:, None] >= (np.nonzero(eyes if eyes.any() else strands)[0].min())
    return strands | _union([blob for blob in _blobs(old & lower & hull([figure.found("face")]) & ~strands, 4) if (_grown(blob, 1) & strands).any()], old.shape)


def _table(plan, new, there):
    """The colour of the hair in the draft `new` (`there` on the picture) by the lightness it had before, 256 x 3; None when it
    stayed the same or the draft shows hardly any where the crown was."""
    place = plan.crown & _shrunk(there, plan.figure.px(4))
    if place.sum() < max(400, 0.25 * plan.crown.sum()):
        return None
    was, now = plan.figure.lab[place], cv2.cvtColor(np.uint8(new), cv2.COLOR_RGB2LAB)[place].astype(np.float32)
    if np.abs(np.median(was, 0) - np.median(now, 0)).max() < SAME_COLOUR:
        return None
    was, now = plan.figure.picture[place] @ LUMA, new[place]
    luma, steps = now @ LUMA, np.linspace(0, 1, 65)
    a = np.maximum.accumulate(np.quantile(was, steps) + np.arange(65) * 1e-3)
    b = np.quantile(luma, steps)
    brightest = min(255, b[-1] + 255 - a[-1]) if b[-1] > 200 else b[-1]
    light = np.interp(np.arange(256), np.r_[0, a, 256], np.r_[0, b, max(b[-1], brightest)])
    # what hue the new hair has at that lightness
    bins = np.clip((luma / 4).astype(int), 0, 63)
    count = np.bincount(bins, minlength=64)
    known = np.nonzero(count > 30)[0]
    hue = np.stack([np.interp(np.arange(64), known, (np.bincount(bins, now[:, i] - luma, 64) / np.maximum(count, 1))[known]) for i in range(3)], 1)
    hue = cv2.GaussianBlur(hue.astype(np.float32), (1, 0), sigmaX=0.01, sigmaY=1.5) if len(known) > 1 else hue
    at = np.clip(light / 4, 0, 63)
    return np.clip(light[:, None] + np.stack([np.interp(at, np.arange(64), hue[:, i]) for i in range(3)], 1), 0, 255).astype(np.float32)


# --- back into the picture ---------------------------------------------------------------------------------------------

def _laid(plan, drawn, found):
    """The drawing in the colours and at the size of its place, and what is needed to choose between the two there."""
    left, top, right, bottom = plan.box
    at, size = np.s_[top:bottom, left:right], (right - left, bottom - top)
    figure = plan.figure
    o, levels = figure.picture[at], plan.levels[at]
    d, share = _in_place(np.asarray(drawn.convert("RGB")).astype(np.float32), o, levels, figure.ground, size, figure.scale)
    let = _closed(levels > 0.1, 3)
    d, share = _cleared(figure, d, share, let)
    masks = {phrase: cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0 for phrase, mask in found.items()}
    return SimpleNamespace(at=at, o=o, base=plan.base[at], d=d, share=share, now=share > 0.5, before=figure.on[at], levels=levels,
                           let=let, found=masks, gone=plan.gone[at], shape=levels.shape)


def _cleared(figure, d, share, let):
    """The drawing `d` and its `share` without what is only half there and no edge of anything: the ground between two things
    in a wrong colour, a strand the model did not quite leave out. Only a key colour tells."""
    if not _key(figure.ground):
        return d, share
    px, half = figure.px, let & (share > 0.06) & (share < 0.94)
    d, share = _without_haze(figure, d, share, let, _blobs(_opened(half, max(2, px(2))), figure.area(100)))
    half &= (share > 0.06) & (share < 0.94)
    faint = half & ~_grown(share >= 0.94, 2)
    faint = _union([blob for blob in _blobs(faint) if (blob & _opened(half, 1)).any() or share[blob].max() < 0.7], let.shape)
    faint = _grown(faint, 1) & half
    d, share = np.where(faint[..., None], figure.ground, d).astype(np.float32), np.where(faint, 0, share).astype(np.float32)
    return _without_haze(figure, d, share, let, _blobs(_opened(half & ~faint, 2), figure.area(24)))


def _without_haze(figure, d, share, let, places):
    """The drawing without the `places` that fade into the ground, as far as they go on in nearly the same colour, but not into what
    is solid: a pale patch beside hair of its colour took a hole out of that."""
    px, haze = figure.px, _union(places, let.shape)
    if not haze.any():
        return d, share
    lab = cv2.cvtColor(np.uint8(np.clip(d, 0, 255)), cv2.COLOR_RGB2LAB).astype(np.float32)
    lines = cv2.morphologyEx(np.uint8(lab[..., 0]), cv2.MORPH_BLACKHAT, _disc(px(3))) > 14
    haze |= _flowing(lab, haze, let & ~lines & (share > 0) & ~_opened(share > 0.97, px(6)), px(60), 6)
    haze |= _grown(haze, px(4)) & let & (np.abs(d - beyond(_shrunk(haze, 2), d)).max(-1) < 40)   # its corners
    much, ours, _ = part_of(d, haze)
    d = np.where(haze[..., None], figure.ground, np.clip(d + much[..., None] * (figure.ground - ours), 0, 255)).astype(np.float32)
    return d, np.where(haze, 0, np.where(much > 0, figure_share(d, figure.ground), share)).astype(np.float32)


def _finish(plan, laid, theirs, ours):
    figure, area = plan.figure, plan.figure.area
    taken = _seam(laid.base, laid.d, theirs, ours)
    # The edge of what stays is the picture's with its line, where the drawing has only the ground there.
    own = _opened(laid.before & ~_grown(laid.gone, figure.px(RIM)), 2)
    line = taken & own & ~laid.now & _grown(~taken & own, 3)
    taken &= ~(_grown(line, 1) & ~laid.now & (figure.share[laid.at] > 0) & ~_grown(laid.gone, figure.px(RIM)))
    soft = _soft(taken, 0.8)[..., None]
    soft[~laid.let] = 0
    drawn = np.where((laid.share < 0.12)[..., None], figure.ground, laid.d)   # the ground a model draws is not quite the ground
    out = drawn * soft + _over(plan, laid, taken) * (1 - soft)
    # a crumb left alone on the ground is of what went, or of the drawing's edge
    for least in (0.3, 0.1):
        solid = figure_share(out, figure.ground) > least
        crumbs, rest = np.zeros_like(solid), np.zeros_like(solid)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(solid.astype(np.uint8))
        let = np.bincount(labels[laid.let], minlength=count)
        for i in range(1, count):
            small = stats[i, cv2.CC_STAT_AREA] < area(120) and let[i] > 0.5 * stats[i, cv2.CC_STAT_AREA]
            (crumbs if small else rest)[labels == i] = True
        out[_grown(crumbs, 2) & ~_grown(rest, 1)] = figure.ground
    plan.picture = plan.base.copy()
    plan.picture[laid.at] = out
    plan.taken = np.zeros_like(plan.gone)
    plan.taken[laid.at] = taken


def _over(plan, laid, taken):
    """The picture as it goes under the drawing: where one of its own edges now has something new behind it and no longer the
    ground, that shows through the edge and up to it."""
    share = np.clip(plan.figure.share[laid.at], 0, 1)
    new = taken & laid.now
    at = ~taken & (share < 0.98) & laid.now & _grown(new, 3) & _grown(laid.before & ~laid.gone, 3)
    if not at.any():
        return laid.base
    behind = beyond(_shrunk(new, 2) if _shrunk(new, 2).any() else new, laid.d)
    return np.where(at[..., None], laid.base + (1 - share)[..., None] * (behind - plan.figure.ground), laid.base)


def _put_clothes(plan, drawn, found):
    figure, px, area = plan.figure, plan.figure.px, plan.figure.area
    laid = _laid(plan, drawn, found)
    new, gone, let, face, props = laid.found, laid.gone, laid.let, plan.face[laid.at], plan.props[laid.at]
    hands, guns = figure.found("hand")[laid.at], figure.found("gun")[laid.at]
    # Of what was found as the gun, a piece the drawing still shows as one stays the picture's, but for the hand drawn
    # before it; one that it no longer shows as a gun was of the clothes (a dark cuff beside it).
    in_hand, no_gun = np.zeros_like(gone), np.zeros_like(gone)
    for piece in _blobs(_opened(props & _grown(guns, px(3)), px(4)), area(60)):
        if (_grown(piece, px(8)) & hands).any():
            still = (piece & new["gun"]).sum() / piece.sum()
            if still > 0.12:
                in_hand |= _grown(piece, px(4)) & props
            elif still < 0.03:
                no_gun |= _grown(piece, px(4)) & props
    in_hand &= ~no_gun & ~_grown((new["hand"] | new["skin"] | new["glove"]) & laid.now, 3)
    in_hand = _shrunk(in_hand, 2)   # the edge of its line holds the old clothes' colour
    # What the drawing shows of her below the head; where it shows the same as the picture beside the old clothes, the
    # picture's own stays.
    wear = (new["clothes"] | new["shoe"] | new["glove"] | new["skin"] | (new["person"] & ~new["hair"] & ~new["face"])) & laid.now & let & ~face
    same = _opened((_apart(laid.d, laid.o, 2) < 22) & ~_grown(gone, 2) & laid.before, 2)
    wear = _closed(wear & ~same, px(3)) & let
    wear = _union([blob for blob in _blobs(wear) if blob.sum() > area(300) and (_grown(blob, 3) & gone).any()], laid.shape)
    # What is no longer there right beside the old clothes and hangs on them was of them: the tip of a fringe, an outline.
    lost = (_apart(laid.d, laid.o, 1) > 30) & laid.before & let & ~(gone | face | plan.hair[laid.at] | _grown(in_hand, 1))
    lost = _union([blob for blob in _blobs(lost) if (_grown(blob, 2) & gone).any()], laid.shape)
    # What goes on over the ground from where they were: hair they hid, longer there than they were broad.
    over = laid.now & ~laid.before & let & ~face
    hangs = _opened(over, 1)
    hangs = _union([blob for blob in _blobs(_grown(hangs, px(24)) & over) if (blob & hangs).any() and (_grown(blob, 3) & gone).any()], laid.shape)
    laid.d = _inked(laid.d, wear & laid.now, laid.share, SimpleNamespace(before=laid.o, ground=figure.ground, old=gone | no_gun, prop=props & ~no_gun))
    fresh = wear | lost | hangs
    ours = (_shrunk((gone | no_gun) & let, 1) | _grown(fresh, 2)) & let & ~_grown(in_hand, 1)
    beside = ~_grown(fresh, 3) & ~_grown(gone, 3)
    theirs = (_shrunk(~let, 3) | in_hand | _shrunk(beside, 4) | _shrunk(same, 4) & ~_grown(fresh, 6)) & ~ours
    _finish(plan, laid, theirs, ours)


def _without_copies(plan, laid):
    """Takes off the drawing old hair it shows again as it was where that is nothing any more: a tip against the ground no hair
    leads to. The line of what it lay on stays."""
    figure, old = plan.figure, laid.gone & ~plan.fringe[laid.at] & ~plan.tied[laid.at]
    light = cv2.cvtColor(np.uint8(np.clip(laid.d, 0, 255)), cv2.COLOR_RGB2LAB)[..., 0]
    lines = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, _disc(figure.px(3))) > 14
    inside, same = old & laid.now & ~lines, _apart(laid.d, laid.base, 1.5) < 40
    broad = _opened(inside, 1)
    for blob in _blobs(inside, figure.area(80)):
        ring = _grown(blob, figure.px(6)) & ~_grown(blob, 1)
        if ((ring & ~laid.now).sum() < 0.15 * ring.sum() or same[blob].mean() < 0.7 or not (blob & broad).any()
                or max(mask[blob].mean() for mask in laid.found.values()) > 0.3):
            continue
        rest, deep = _opened(laid.now & ~lines & ~blob, 1), cv2.erode(light, _disc(2)).astype(np.float32)
        much = np.clip((light - deep) / np.maximum(np.median(light[blob]) - deep, 1), 0, 1)
        stays = lines & _grown(rest, 3) & ((much < 0.35) | (away(rest) < away(blob)))
        goes = _grown(blob, figure.px(4)) & (laid.share > 0) & ~stays & (blob | lines | ~laid.now | _grown(blob, 1))
        much = np.where(_grown(stays, 2), much, 1)[..., None]
        laid.d = np.where(goes[..., None], much * figure.ground + (1 - much) * beyond(stays, laid.d), laid.d).astype(np.float32)
        laid.share = np.where(goes, 1 - much[..., 0], laid.share).astype(np.float32)
    laid.now = laid.share > 0.5


def _in_its_colours(plan, laid, hair):
    """The new `hair` beside the ground, and in a gap that is only half open, in the hues it has elsewhere at that lightness:
    there models give it something of the ground's colour, or of the opposite."""
    px, ground, share = plan.figure.px, plan.figure.ground, laid.share
    if not _key(ground):
        return
    near = _grown(share < 0.06, px(16)) | _grown(hair & (share < 0.94), px(3))
    inside = _shrunk(hair & laid.now, 1) & ~near
    if inside.sum() < 2000:
        return
    own = np.clip((laid.d - (1 - share)[..., None] * ground) / np.maximum(share, 0.2)[..., None], 0, 255)   # without the ground in it
    lab = cv2.cvtColor(np.uint8(own), cv2.COLOR_RGB2LAB).astype(np.float32)
    step, known = np.uint8(lab[..., 0] // 8), []
    for i in range(32):
        at = inside & (step == i)
        if at.sum() > 40:
            known.append((8 * i + 4, *np.median(lab[at][:, 1:], 0)))
    light, *hues = np.float32(known).T
    hue = np.stack([np.interp(lab[..., 0], light, h) for h in hues], -1)
    off = np.hypot(*np.moveaxis(lab[..., 1:] - hue, -1, 0))
    other = hair & (off > max(6, np.quantile(off[inside], 0.97)))
    ribbon = _grown(_opened(_closed(other, px(6)), px(12)), px(14))   # too broad to be a tint
    much = _soft(_grown(other & near & (share > 0.2) & ~ribbon, 1), 0.7) * hair
    lab[..., 1:] += much[..., None] * (hue - lab[..., 1:])
    own = cv2.cvtColor(np.uint8(np.clip(np.rint(lab), 0, 255)), cv2.COLOR_LAB2RGB).astype(np.float32)
    open_to = _grown(share < 0.06, 2)   # a soft edge; a gap in it is closed
    share = np.where((much > 0.5) & ~open_to, 1, share).astype(np.float32)
    laid.d = np.where((much > 0.02)[..., None], share[..., None] * own + (1 - share)[..., None] * ground, laid.d).astype(np.float32)
    laid.share, laid.now = share, share > 0.5


def _put_hair(plan, drawn, found):
    figure, px, area = plan.figure, plan.figure.px, plan.figure.area
    laid = _laid(plan, drawn, found)
    _without_copies(plan, laid)
    new, old, let = laid.found, laid.gone, laid.let
    face, worn, fringe, rim = (mask[laid.at] for mask in (plan.face, plan.worn, plan.fringe, plan.rim))
    lab = cv2.cvtColor(np.uint8(np.clip(laid.d, 0, 255)), cv2.COLOR_RGB2LAB).astype(np.float32)
    hair = _union([blob for blob in _blobs(new["hair"] & laid.now & let, area(60)) if (_grown(blob, px(8)) & (old | face)).any()], laid.shape)
    others = _union([new[phrase] for phrase in ("clothes", "skin", "hand", "hat", "headwear", "gun", "face")], laid.shape)
    colours = palette(lab, _shrunk(hair, 3), 10)
    # loose strands nothing is found on
    for blob, at in pieces(laid.now & let & ~hair & ~others & ~_shrunk(laid.before & ~old, 2), 10, laid.gone.size, px(10)):
        if (nearest(lab[at][blob], colours) < 18).mean() > 0.55 and (_grown(blob, px(10)) & hair[at]).any():
            hair[at] |= blob
    ties = new["hair ribbon"] & laid.now & let & ~others
    hair |= _union([blob for blob in _blobs(ties, 30) if (_grown(blob, px(5)) & hair).any()], laid.shape)
    # What hangs on it where only the ground was is hers, whatever it was found as: a ribbon, the thinnest strand. Not the
    # edge of what stays, drawn a little further out, nor what the old hair lay on and is seen now, a coat in its own colour.
    seen = old & let & laid.now & _grown(others, px(8))
    seen[seen] = nearest(lab[seen], colours) > UNLIKE
    bare = ~_grown(laid.before & ~old, 3) & ~seen
    for blob, at in pieces((laid.share > 0.12) & let & (bare | hair), 12, laid.gone.size, 2):
        if (blob & hair[at]).any():
            hair[at] |= blob
    hair &= ~worn | _shrunk(new["hair"], 2)
    # A small thing seen between the strands had its shape from them: where the drawing leaves it out it goes with them.
    along = np.zeros_like(old)
    for blob in _blobs(_opened(laid.before & ~old & let & ~laid.now, 2), 20):
        ring = _grown(blob, 6) & ~_grown(blob, 1)
        if blob.sum() < area(2500) and (ring & old).sum() > 0.5 * ring.sum():
            along |= _grown(blob, px(RIM))
    # So does the thin end of a strand nothing found, sticking out of what stays.
    thick = _opened(laid.before & ~old, 2)
    for blob in _blobs(laid.before & ~old & let & ~laid.now & ~thick, 8):
        if (blob & ~_grown(thick, 3)).sum() >= 6 and (_grown(blob, px(20)) & old).any():
            along |= _grown(blob, 1) & ~thick
    same = _opened((_apart(laid.d, laid.base, 2) < 22) & ~_grown(old, 2) & laid.before, 2)
    hers = _opened(hair & ~same, 1) | hair & (_grown(old, 2) | ~laid.before)
    # Behind glasses the hair keeps its shape: all of it stays the picture's, with the frame.
    lens = hull([figure.found("glasses")])[laid.at] & (laid.levels < 1)
    # So do the strands before the face, with the line that ends them; the two meet where they go on into hair drawn anew, or where that
    # covers what was seen beside them.
    over = _opened(hers & laid.before & ~old, 2)
    strands = _grown(fringe, px(RIM)) & (fringe | laid.before & ~old) & ~_grown(old & ~fringe | over, px(RIM) + 1)
    held = _shrunk(fringe, px(3)) | strands | lens | ((face & ~rim | plan.things[laid.at]) & ~_grown(hers, 2)) | (laid.levels == 0)
    ours = (rim | along | _grown(old & ~fringe, px(RIM)) & ~laid.before | _shrunk(old & ~fringe, 1) | _grown(hers & ~fringe, 2)) & let & ~held
    beside = ~_grown(hers, 3) & ~_grown(old, px(RIM) + 2)
    theirs = (_shrunk(~let, 3) | held | _shrunk(beside, 3) | _shrunk(same, 4) & ~_grown(hers, 5)) & ~ours
    _in_its_colours(plan, laid, (hers | hair & ~same) & ~held & ~_grown(_closed(ties, px(6)), 3))
    laid.d = _inked(laid.d, hers & laid.now & ~held, laid.share,
                    SimpleNamespace(before=laid.base, ground=figure.ground, old=old, prop=np.zeros_like(old)))
    _finish(plan, laid, theirs, ours)
    _without_ends(plan)


def _without_ends(plan):
    """Takes out of the result the ends of the old hair that the plan has not as hair: found as such, in its colours, or hardly there at
    all, they hung on nothing else and lie on the ground alone now, or stick out of what they ran behind. So does the scrap of a thing
    that showed between its strands."""
    figure, rim = plan.figure, plan.figure.px(RIM)
    near, faint = rim + 4, figure.px(ON_HAIR)   # a fine strand may be found on neither side for a while
    colours, named = palette(figure.lab, _shrunk(plan.gone, 2), 12), figure.found(OWN, *HELD, "bag", "hand", "skin", "hat", "headwear")
    found = figure.found("hair")
    for least in (0.3, 0.1):
        share = figure_share(plan.picture, figure.ground)
        solid, ends = share > least, np.zeros_like(plan.gone)
        if least == 0.1:   # a fine strand that ran behind a thing sticks out of it
            for blob, at in pieces(solid & ~_grown(_opened(solid, figure.px(4)), 2), 8, figure.area(BESIDE_LEAST), near + 3):
                if ((_grown(blob, near) & plan.gone[at]).any() and np.median(share[at][blob]) < 0.6 and plan.taken[at][blob].mean() < 0.5
                        and named[at][blob].mean() < 0.3):
                    ends[at] |= blob
        for blob, at in pieces(solid, 1, figure.area(BESIDE_LEAST), max(near, faint) + 3):
            thin = share[at][blob].max() < 0.6
            if (_grown(blob, faint if thin else near) & plan.gone[at]).any() and plan.taken[at][blob].mean() < 0.5:
                ring = _grown(blob, near + 2) & ~_grown(blob, rim)
                scrap = blob.sum() < figure.area(2500) and (ring & plan.gone[at]).sum() > 0.5 * ring.sum()
                if scrap or named[at][blob].mean() < 0.3 and (thin or found[at][blob].mean() > 0.5
                                                              or (nearest(figure.lab[at][blob], colours) < LIKE_THIN).mean() > 0.5):
                    ends[at] |= blob
        plan.picture[_grown(ends, 3) & ~_grown(solid & ~ends, 1)] = figure.ground
