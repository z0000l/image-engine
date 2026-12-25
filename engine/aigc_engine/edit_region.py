"""Editing people (clothes change, the body sliders, one person only): what of the picture the edit model may draw,
decided before it draws (`people_region`), so that the rest is never redrawn (`local_edit`). The people meant, with room
around them for clothes wider or longer than the ones worn and for a fuller figure; never the other people in the
picture (a passer-by, the one beside the person picked), and, when the faces are to stay, never a face, its glasses or
the hair around it.

Before, the edit model drew the whole picture and what to take from it was worked out afterwards from where the two
pictures differed: a face a pixel off showed twice, a background redrawn a little softer came back in patches.

A local edit (a pin, a dab, a thing selected) has its region from the user; what it must keep is the faces the selection
does not point at (`faces_kept`): a T-shirt turned red reaches up to a chin. A pin that means the thing it is on, or
the person, gets that from what is found at its point (`thing_at`, `person_at`).

The head (`head_question`, `head_asked`, `worn_on_head`). An instruction in words may or may not be about the head: a
new dress is not, a smile is, "do not take the hairpin away" is not. An edit model handed the head redraws it whether
asked or not: softer, a little another face, and small things in the hair (a pin, a thin braid) are gone, the more so
the smaller the head is in the picture. So the instruction is read first, by the edit model's own Qwen3-VL (as mflux
reads it to locate a mask or to check an edit), and the face and the hair with what is worn in it are each kept to
the original's pixels unless it asks to change them."""

import json
import re

import cv2
import numpy as np
from PIL import Image

from . import texts

GROW = 0.05  # of the picture's shorter side, around the people meant
MAIN = 0.3  # a person at least this large against the largest is meant; smaller ones are passers-by
OVER = 0.02  # of the picture's shorter side: hair within this of the clothes lies over them and is drawn with them
ON = 0.5  # a selection with this share on a face, or covering this share of it, points at the face
NEAR = 0.06  # of the picture's shorter side: a piece of a thing this near the pin's piece is of the same thing
A_PERSON = 0.7  # a mask that meets a person's own this well (what both cover, of what either covers) is that person
A_PAIR = 0.6  # two outlines that agree this well, side by side at this much the same height, are a pair
# What is worn on the head, as the segmentation part is asked for it: a pin, a clip, a ribbon, an earring; a hat, a
# crown. Only pieces within WORN of the picture's shorter side of the face or the hair on the head count (a flower on
# a dress is not), and none that lies on the clothes by WORN_CLOTHES or more of itself (a hood down on the shoulders,
# a bow at the collar: they go with the clothes).
WORN_PHRASES = ("hair ornament", "headwear")
WORN, WORN_CLOTHES = 0.02, 0.3
# A face kept while the hair or what is worn on the head changes is kept below the brow only: the top BROW of its
# height is let go, for a fringe or a brim to come down over the forehead.
BROW = 0.28
# A part is where it was when the original's and the edit's share at least this much of the larger of the two
# (`in_place`): a head drawn a few pixels off is, one of another pose or framing is not.
IN_PLACE = 0.6
# Asked of the edit model's Qwen3-VL with the picture, before an edit by words is drawn (`head_asked`).
def head_question(instruction):
    """What the edit model's Qwen3-VL is asked of an edit's `instruction` (`texts.json`); its reply is read by `head_asked`."""
    return texts.get("headQuestion", instruction=instruction)


def _on(mask, size):
    if mask is None:
        return np.zeros((size[1], size[0]), bool)
    if isinstance(mask, np.ndarray):
        return mask.astype(bool)
    mask = mask.convert("L")
    return np.asarray(mask if mask.size == size else mask.resize(size, Image.Resampling.BILINEAR)) > 127


def _grown(a, by):
    side = 2 * max(1, round(by)) + 1
    return cv2.dilate(a.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))) > 0


def _picture(a):
    return Image.fromarray(a.astype(np.uint8) * 255)


def head_asked(reply):
    """(face, hair) from the reply to `head_question`: whether the instruction asks to change the face, and the hair
    or what is worn on the head. A reply that cannot be read, or that answers twice and not the same, counts as
    asking for both: nothing is kept that the instruction may have meant to change. So does one that says the
    instruction changes the pose or the whole picture (its style, its light): the head then moves or changes with it."""
    answers = set()
    for found in re.finditer(r"\{[^{}]*\}", reply or ""):
        try:
            answer = json.loads(found.group(0))
        except ValueError:
            continue
        if isinstance(answer, dict) and all(type(answer.get(key)) is bool for key in ("face", "hair", "whole")):
            # The whole picture or the pose: the head is drawn anew with the rest.
            answers.add((True, True) if answer["whole"] else (answer["face"], answer["hair"]))
    return answers.pop() if len(answers) == 1 else (True, True)


def in_place(was, now, least=IN_PLACE):
    """Whether a part found in the original (`was`, bool) is where the edit shows it (`now`, bool, the same size): the
    two share at least `least` of the larger. A head drawn elsewhere (another pose, another framing) is not."""
    larger = max(was.sum(), now.sum())
    return bool(larger) and (was & now).sum() >= least * larger


def below_brow(faces, size):
    """`faces` (L or bool) without the top `BROW` of each face's height: an L picture."""
    on = _on(faces, size)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(on.astype(np.uint8), connectivity=8)
    out = on.copy()
    for i in range(1, count):
        top = stats[i, cv2.CC_STAT_TOP]
        brow = slice(top, top + round(BROW * stats[i, cv2.CC_STAT_HEIGHT]))
        out[brow][labels[brow] == i] = False
    return _picture(out)


def worn_on_head(size, found, faces=None, hair=None, clothes=None, free=None):
    """What of `found` (masks of `size`, one for each of `WORN_PHRASES`) is worn on the head: the pieces that lie
    within `WORN` of the face or of the hair that does not lie over `clothes`, and not on the clothes themselves
    (`WORN_CLOTHES`), each only where it does not lie over them. `free`: where nothing is kept (a face that is to change: its sunglasses, its mask). An L
    picture, or None when there is none."""
    short = min(size)
    worn_clothes = _on(clothes, size)
    over = _grown(worn_clothes, OVER * short)
    head = _on(faces, size) | _on(hair, size) & ~over
    if not head.any():
        return None
    near = _grown(head, WORN * short)
    worn = np.zeros_like(head)
    for mask in found:
        on = _on(mask, size)
        count, labels = cv2.connectedComponents(on.astype(np.uint8), connectivity=8)
        for i in np.unique(labels[near & on]):
            piece = labels == i
            if i and (piece & worn_clothes).sum() < WORN_CLOTHES * piece.sum():
                worn |= piece
    # Like the hair, not where it lies over the clothes (a braid found as an ornament): drawn with them.
    worn &= ~_on(free, size) & ~over
    return _picture(worn) if worn.any() else None


def head_held(size, kept, people, was, now):
    """Where an edit of the whole picture, drawn in the original's place, is never taken (the original's pixels
    stay): an L picture of `size`, or None. `kept` (face, hair): which of the face (with its glasses) and the hair
    (with what is worn on the head) the instruction does not ask to change. `people`: each person found in the
    original, their own mask (none: the picture is taken as one). `was`: what was found in the original (`face`,
    `glasses`, `hair`, `clothes`, and `worn`, a list, one for each of `WORN_PHRASES`); `now`: in the edit (`face`,
    `hair`, `clothes`). Each person is judged alone: their head is held only when the edit shows it where it was
    (`in_place`, by the face, or by the hair when the face is to change or none shows): the head of another pose or
    framing would float beside the new figure. The face only where the edit still shows a face (not under a new
    brim or a hand), the hair only where it lies over no clothes, old or new."""
    face, hair = kept
    if not (face or hair):
        return None
    short = min(size)
    was = {part: [_on(m, size) for m in found] if part == "worn" else _on(found, size) for part, found in was.items()}
    now = {part: _on(found, size) for part, found in now.items()}
    clothes = was["clothes"] | now["clothes"]
    over = _grown(clothes, OVER * short)
    locks, locks_now = was["hair"] & ~over, now["hair"] & ~over
    worn = np.zeros_like(over)
    if hair:
        worn = _on(worn_on_head(size, was["worn"], was["face"], was["hair"], clothes, None if face else was["face"]),
                   size)
    held = np.zeros_like(over)
    for person in [_on(p, size) for p in people] or [np.ones_like(over)]:
        around = _grown(person, WORN * short)
        mine = was["face"] & around
        by_face = face and mine.any()
        if not in_place(mine if by_face else locks & around, (now["face"] if by_face else locks_now) & around):
            continue
        if face:
            held |= (mine | was["glasses"] & around) & _grown(now["face"] | was["glasses"], 1)
        if hair:
            held |= (locks | worn) & around
    return _picture(held) if held.any() else None


def people_region(size, people, given=None, faces=None, glasses=None, hair=None, clothes=None, also=None, worn=None):
    """(region, keep, core), three L pictures of `size`, for an edit of the people in a picture of `size`: what may
    be drawn, what never is, and what of the region the edit is of (the people meant; the rest of the region is room
    around them, for a wider dress). `people`: everyone
    found in it, each their own L mask; `given` (L) the ones meant, when the user picked or corrected them, else the
    large ones of `people`. The other people are kept. `faces`, `glasses`, `hair` (L): kept when given, the hair only
    where it does not lie over `clothes`; `worn` (L, `worn_on_head`): kept whole. A face kept while the hair changes
    is given without its forehead (`below_brow`). `also` (L): drawn with the people
    (the band a person made shorter left bare). Raises ValueError when there is nobody to edit, or nothing of them left to draw."""
    short = min(size)
    found = [_on(person, size) for person in people]
    if given is not None:
        mine = _on(given, size)
        # Someone else: most of the smaller of the two lies outside the other.
        others = [person for person in found if (person & mine).sum() < 0.5 * min(person.sum(), mine.sum())]
    else:
        largest = max((person.sum() for person in found), default=0)
        meant = [person.sum() >= MAIN * largest for person in found]
        mine = np.logical_or.reduce([p for p, m in zip(found, meant) if m], initial=False, axis=0) if largest else None
        others = [p for p, m in zip(found, meant) if not m]
    if mine is None or not np.any(mine):
        raise ValueError("No person was found.")
    keep = np.zeros_like(mine)
    for person in others:
        keep |= person & ~mine
    head = _on(faces, size) | _on(glasses, size)
    if hair is not None:
        over = _grown(_on(clothes, size), OVER * short) if clothes is not None else np.zeros_like(head)
        head |= _on(hair, size) & ~over
    head |= _on(worn, size)
    keep |= head
    also_on = _on(also, size)
    if not ((mine & ~keep).any() or (also_on & ~keep).any()):
        raise ValueError("Nothing of the people is left to draw.")
    region = (_grown(mine, GROW * short) | also_on) & ~keep
    core = (mine | also_on) & ~keep
    return tuple(Image.fromarray((part * 255).astype(np.uint8)) for part in (region, keep, core))


def faces_kept(size, region, faces, glasses=None):
    """What of the faces in a picture of `size` a selection (`region`, L) must not have drawn: an L picture, or None.
    `faces`: every face found, each its own L mask; `glasses` (L) are kept with the face they are on. A face the
    selection lies mostly on or covers most of is what it points at and is not kept at all; any other face is kept
    whole with its glasses, also where the selection touches it."""
    selected = _on(region, size)
    area = selected.sum()
    worn = _on(glasses, size)
    keep = np.zeros_like(selected)
    short = min(size)
    for face in faces:
        face = _on(face, size)
        on_face = (face & selected).sum()
        if on_face < ON * area and on_face < ON * face.sum():
            keep |= face | (worn & _grown(face, OVER * short))
    return Image.fromarray((keep * 255).astype(np.uint8)) if keep.any() else None


def _piece(on, point):
    """The connected piece of `on` (bool) the point lies on, with the pieces right beside it (parted from it by what
    lies over the thing: hair over a sleeve, a strap over a shirt), or None."""
    x, y = int(point[0]), int(point[1])
    if not (0 <= y < on.shape[0] and 0 <= x < on.shape[1]) or not on[y, x]:
        return None
    _, labels = cv2.connectedComponents(on.astype(np.uint8))
    beside = _grown(labels == labels[y, x], NEAR * min(on.shape)) & on
    return np.isin(labels, np.unique(labels[beside])) & on


def thing_at(point, found, people=()):
    """The whole item at a pin: of `found` around `point` ([x, y] in the picture's pixels; `Selection.masks`: L masks
    small to large, each with how good the model thinks it is) the best one, as SAM is meant to be used after a single
    click. But not the largest when that is one of `people` (as for `person_at`): that is the whole person. When the
    best one misses the point, the smallest that holds it. Of it only the piece the pin is on and those right beside it
    (the same skin shows on a cheek and on an arm, but a sleeve behind a strand of hair is of the same shirt); but one
    shoe, glove or eye of somebody goes with the other when the next mask holds both. An L picture, or None when nothing
    found holds the point."""
    masks = [np.asarray(mask.convert("L")) > 127 for mask, _ in found]
    if len(masks) > 1 and any(_meets(masks[-1], np.asarray(person.convert("L")) > 127) > A_PERSON for person in people):
        masks.pop()
    best = max(range(len(masks)), key=lambda i: found[i][1], default=None)
    for mask in ([] if best is None else [masks[best]]) + masks:
        piece = _piece(mask, point)
        if piece is not None:
            if mask is masks[0] and len(masks) > 1 and person_at(point, people) is not None:
                piece = piece | _other(piece, masks[1])
            # Its outline without the notches a shadow or a fold bites into it.
            side = 2 * max(1, round(NEAR / 3 * min(piece.shape))) + 1
            smooth = cv2.morphologyEx(piece.astype(np.uint8), cv2.MORPH_CLOSE,
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side)))
            return Image.fromarray(smooth * 255)
    return None


def _meets(one, other):
    """What both masks (bool) cover, of what either covers."""
    return np.count_nonzero(one & other) / max(1, np.count_nonzero(one | other))


def _other(one, both):
    """The second of a pair in `both` (bool): beside `one` and like it, the same way round or mirrored. Nothing on when
    there is none."""
    rest = (both & ~_grown(one, NEAR / 20 * min(one.shape))).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(rest)
    none = np.zeros_like(one)
    if len(stats) < 2:
        return none
    other = labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    if np.count_nonzero(other) < 0.7 * np.count_nonzero(rest) \
            or not 1 / 4 < np.count_nonzero(other) / np.count_nonzero(one) < 4:
        return none
    spans, outlines = [], []
    for mask in (one, other):
        ys, xs = np.where(mask)
        spans.append((ys.min(), ys.max() + 1))
        cut = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8) * 255
        outlines.append(cv2.resize(cut, (48, 48), interpolation=cv2.INTER_AREA) > 127)
    (top, bottom), (other_top, other_bottom) = spans
    level = (min(bottom, other_bottom) - max(top, other_top)) / min(bottom - top, other_bottom - other_top)
    alike = max(_meets(outlines[0], outlines[1]), _meets(outlines[0], outlines[1][:, ::-1]))
    return other if min(level, alike) > A_PAIR else none


def person_at(point, people):
    """The whole person at a pin: the one of `people` (each their own L mask) the point lies on, all of them; None on
    nobody."""
    x, y = int(point[0]), int(point[1])
    for person in people:
        on = np.asarray(person.convert("L")) > 127
        if 0 <= y < on.shape[0] and 0 <= x < on.shape[1] and on[y, x]:
            return Image.fromarray((on * 255).astype(np.uint8))
    return None
