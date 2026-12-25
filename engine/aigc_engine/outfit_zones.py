"""Outfit change: the zones (`moss_reference.ReferenceZones`) that let a whole-picture edit replace what a figure wears.

A reference edit copies what it sees: asked for a new outfit, it keeps pieces of the old one, and where the old outfit
is merely hidden it fills the outfit's whole outline with something (a cape, a braid, a third arm). So the old outfit
is split by what is behind it, without naming any garment:

- over the body (arms, legs, trunk and the column between trunk and feet): hidden, the new outfit is drawn there;
- beside the body, where the nearest thing outside the outfit is the ground: shown as ground. A new garment wider
  than the body is still drawn over it;
- beside the body, over a prop the caller knows whole (`behind`, the prop's own layer): shown as the prop;
- beside the body, over hair or anything else: shown to the first step only, as the neighbours' colours spread
  inwards, so the first step lays nothing of the figure there and the later steps draw the place themselves.

Hands, head, hair and what the hands hold are kept as they are: the copied hands are what holds the pose of the arms.
"""

import cv2
import numpy as np
from PIL import Image

from .band import band_of
from .body_outline import ANKLES, FOOT_REACH, HAND_REACH, LEAST, SHOULDERS, WRISTS, near, outline, scale_of
from .moss_reference import ReferenceZones

# What the segmenter is asked for. None names a garment or a prop.
FIGURE = "person"
KEPT = ("head", "hair", "held object")
WORN = ("hair ornament", "headwear")  # what is worn on the head stays with it
HAND = "hand"
BODY = ("arm", "leg", "torso")
FOOT = "foot"
CARRIED = "carried"  # not a phrase: the strap pieces `carried` keeps, once worked out
STRAP = "strap"     # what a held thing hangs from: a sling, a bag's strap. Only the finds that reach the thing count
PHRASES = (FIGURE, *KEPT, *WORN, HAND, *BODY, FOOT, STRAP)
SLINGS = ("gun strap", "bag strap")  # asked for as well, where `carried` keeps a strap: is it one of these, or the clothes'
SLING = "sling"     # not a phrase: the finds of `SLINGS` together
# Sizes as shares of the picture's shorter side.
OUTFIT_GROW = 0.025   # how far the outfit is widened to cover its loose edges
RIM = 0.012           # outfit thinner than this is a rim left between two finds
POSE_GROW = 0.015     # the same for a body drawn from keypoints
BODY_GROW = 0.02      # the body's parts are found a little narrow
ARM_REACH = 0.012     # a hand is a "hand" find this near an arm (the fringe of a shawl is found as a hand too)
VIEW_GROW = 0.02
THIN = 0.008          # a hidden strip thinner than this beside the ground goes with the ground
SPREAD_SCALE = 0.35   # the spread is smooth anyway: done small, it is fast
GROUND_NEAR = 60      # a pixel this near the corner colour (sum of channel differences) is ground
STRAP_REACH = 0.03      # a strap find this near what is held is what it hangs from
STRAP_TOUCH = 0.004     # and how far a piece that touches it may lie from it, by the finds' loose edges
STRAP_LONG = 4.5        # a strap is at least this many times as long as it is wide
STRAP_SHOULDER = 0.3    # a strap this near a shoulder (shares of the figure's scale) hangs from it
STRAP_LOW = 0.5         # a sling starts above this far below the shoulder line (shares of the figure's scale)
STRAP_LEAST = 0.00005   # a strap find smaller than this share of the picture is a fleck
STRAP_SHORT = 0.35      # a strap piece shorter than this share of the longest is a bit seen between the old clothes
STRAP_SLING = 0.5       # a piece of which less than this share is found as one of `SLINGS` is a tie, a ribbon or a shoulder strap
STRAP_LIKE = 28         # (0..255) by the hand, what is found as a strap is this one where it is this near the far end's colours
STRAP_STRAIGHT = 0.45   # a strap's far end is straight: its pixels spread no further to its sides (shares of its width)
FIGURE_SHARE = 0.5      # a slot's layer is the figure's when the person covers this much of what shows of it


def _grown(mask, share):
    k = round(min(mask.shape) * share) // 2 * 2 + 1
    return cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0


def _corner(px):
    """The ground's colour: the picture's corner, a little in from the edge."""
    return px[min(2, px.shape[0] - 1), min(2, px.shape[1] - 1)].astype(np.int16)


def _opened(mask, k):
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0


def hands_of(hand, arm, pose=None):
    """The "hand" finds that are hands. With `pose` (points, scores of the keypoints) and both wrists found: the finds
    near a wrist, whatever the segmenter calls an arm (a sleeve is found as an arm, its frill as a hand, and an arm
    under a cape is not found at all). Otherwise those that touch an arm, and those near the wrist that is found."""
    out = np.zeros_like(hand)
    wrists = []
    if pose is not None and (scale := scale_of(*pose)) is not None:
        wrists = [pose[0][i] for i in WRISTS if pose[1][i] >= LEAST]
        for blob in near(hand, wrists, HAND_REACH * scale)[0]:
            if blob is not None:
                out |= blob
    if len(wrists) < len(WRISTS):
        count, labels = cv2.connectedComponents(hand.astype(np.uint8))
        beside = _grown(arm, ARM_REACH)
        for label in range(1, count):
            one = labels == label
            if (one & beside).any():
                out |= one
    return out


def carried(parts, pose=None, still=None):
    """What a held thing hangs from (bool array): a sling or a bag's strap. It runs over the clothes, so left to the
    finds it is taken for clothing and goes with the old outfit. Of the pieces found as a strap, it is those that are
    long and thin (a wrist's cuff or a buckle is not), reach the held object or run from a shoulder into a hand, and start
    in the upper trunk: a strap of the clothes themselves, low on a coat, that only the held thing lies behind stays
    outfit, and so does a piece much shorter than the longest (`STRAP_SHORT`), whether it lies by itself or was found in
    one with the strap: a tie clip under it, the coat's loop it runs through (`band_of`). A tie or a ribbon that what is
    held touches does all that too: with the finds of `SLINGS` in `parts[SLING]`, only the pieces found as such a strap
    count.
    `pose` (points, scores of the body keypoints, or None): without it, or without its shoulders, only the pieces
    that reach the held object count. `still` (PIL RGB, or None): the picture, for where such a piece ends and the strap
    begins. `parts[CARRIED]` once worked out is taken as it is."""
    if CARRIED in parts:
        return parts[CARRIED]
    strap = parts.get(STRAP)
    nothing = np.zeros(parts[FIGURE].shape, bool)
    if strap is None or not strap.any():
        return nothing
    held, slings = parts.get(KEPT[2]), parts.get(SLING)
    near_held = _grown(held, STRAP_REACH) if held is not None and held.any() else nothing
    touching = _grown(held, STRAP_TOUCH) if held is not None and held.any() else nothing
    near_hand = _grown(parts[HAND], STRAP_REACH) if parts.get(HAND) is not None else nothing
    shoulders, scale = [], None
    if pose is not None and (scale := scale_of(*pose)) is not None:
        shoulders = [pose[0][i] for i in SHOULDERS if pose[1][i] >= LEAST]
    least = max(1, round(STRAP_LEAST * parts[FIGURE].size))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(strap.astype(np.uint8))
    kept = []
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < least:
            continue
        piece = labels == label
        if slings is not None and (piece & slings).sum() < STRAP_SLING * stats[label, cv2.CC_STAT_AREA]:
            continue
        points = cv2.findNonZero(piece.astype(np.uint8))
        length = max(cv2.minAreaRect(points)[1])
        if length < STRAP_LONG * stats[label, cv2.CC_STAT_AREA] / max(length, 1):  # length / width
            continue
        by_held = bool((piece & near_held).any())
        if shoulders:
            ys, xs = np.nonzero(piece)
            by_shoulder = (min(float(np.hypot(xs - x, ys - y).min()) for x, y in shoulders) <= STRAP_SHOULDER * scale
                           and (piece & near_hand).any())
            line = float(np.mean([y for _, y in shoulders]))
            if not (by_held or by_shoulder) or ys.min() > line + STRAP_LOW * scale:
                continue
        elif not by_held:
            continue
        kept.append((length, piece, bool((piece & touching).any())))
    # where one piece touches the held thing, another that is only near it or its hand is the same strap only when it runs
    # into the hand that holds the first; a belt or a braid over the chest beside that hand is the clothes'
    hung = np.logical_or.reduce([piece for _, piece, touches in kept if touches] or [nothing])
    if hung.any():
        kept = [(length, piece, touches) for length, piece, touches in kept
                if touches or next(beyond_hand(piece, hung, parts[HAND], parts[FIGURE]), None) is not None]
    # a short bit where the strap shows through a gap in the old clothes, or its loose end over them, would lie on
    # the new clothes by itself
    least = STRAP_SHORT * max((length for length, *_ in kept), default=0)
    px = None if still is None else np.asarray(still.convert("RGB"))
    out = nothing.copy()
    for length, piece, _ in kept:
        if length >= least:
            out |= band_of(piece, least, px)
    return out


def _holding(hand, strap):
    """The hands (bool) that hold the `strap`: those it goes into."""
    hands = cv2.connectedComponents(hand.astype(np.uint8))[1]
    return np.isin(hands, np.setdiff1d(hands[_grown(strap, STRAP_REACH)], 0))


def beyond_hand(found, strap, hand, figure):
    """The pieces (bool arrays) of `found` that are more of the `strap`, beyond the hand that holds it: the strap goes into
    the hand and comes out of it again, in one line with where it went in or not. What else is found as a strap (one of
    the clothes, a belt) is told from it by where it points: such a piece is straight and thin, and its line runs over the
    `figure` into that hand. All bool arrays."""
    if not (strap.any() and hand.any()):
        return
    holding = _holding(hand, strap)
    high, wide = strap.shape
    least = max(1, round(STRAP_LEAST * strap.size))
    count, labels, stats, _ = cv2.connectedComponentsWithStats((found & ~strap).astype(np.uint8))
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < least:
            continue
        piece = labels == label
        middle, way, length, width, spread = straight(piece)
        if length < STRAP_LONG * width or spread > STRAP_STRAIGHT * width:
            continue
        over = figure | piece
        for ahead in (way, -way):
            x, y = np.rint(middle + ahead * np.arange(high + wide)[:, None]).astype(int).T
            inside = (x >= 0) & (x < wide) & (y >= 0) & (y < high)
            x, y = x[inside], y[inside]
            if (into := holding[y, x]).any() and over[y, x][: into.argmax() + 1].mean() > 0.9:
                yield piece
                break


def straight(piece):
    """The straight line a `piece` (bool array) follows: its middle (x, y), its way (a unit vector), its length, its width
    and how far its pixels spread to the sides of that line."""
    points = np.argwhere(piece)[:, ::-1].astype(np.float64)
    middle = points.mean(0)
    _, axes = np.linalg.eigh(np.cov((points - middle).T))
    across, along = ((points - middle) @ axes).T
    length = max(float(np.ptp(along)), 1.0)
    return middle + axes[:, 1] * (along.min() + along.max()) / 2, axes[:, 1], length, len(points) / length, across.std()


def far_end(parts):
    """The far end (bool) of the strap that `carried` keeps, where a hand holds it: the strap runs on behind the hand and
    the arm to the held thing, and all that is seen of it may be the last bit, beside the thing (`beyond_hand`). That bit
    starts far too low to be told from a strap of the clothes by where it is."""
    out = np.zeros(parts[FIGURE].shape, bool)
    hand, held, found = (parts.get(name) for name in (HAND, KEPT[2], STRAP))
    if any(part is None or not part.any() for part in (hand, held, found)):
        return out
    near_held = _grown(held, STRAP_REACH)
    for piece in beyond_hand(found, carried(parts), hand, parts[FIGURE]):
        if (piece & near_held).any():
            out |= piece
    return out


def by_hand(parts, still):
    """What is seen of that strap right beyond the hand (bool), where it comes out of it and goes behind the arm. It is
    short, bent and often found in one with a cuff, so it is told by the colours of the far end (`far_end`; without one
    there is none). `still` (PIL RGB): the picture."""
    out, far = np.zeros(parts[FIGURE].shape, bool), far_end(parts)
    if not far.any():
        return out
    px = np.asarray(still.convert("RGB"), np.int16)
    ours = px[far]
    ours = ours[:: max(1, len(ours) // 256)]
    ys, xs = np.nonzero(parts[STRAP] & ~carried(parts) & ~far)
    like = np.zeros(len(ys), bool)
    for start in range(0, len(ys), 65536):  # in parts: each pixel is held against every one of those colours
        of = slice(start, start + 65536)
        like[of] = np.abs(px[ys[of], xs[of], None] - ours).max(-1).min(-1) < STRAP_LIKE
    out[ys[like], xs[like]] = True
    count, labels, stats, _ = cv2.connectedComponentsWithStats(_opened(out, round(min(out.shape) * 0.0015) * 2 + 1).astype(np.uint8))
    near = np.unique(labels[_grown(_holding(parts[HAND], carried(parts)), ARM_REACH)])
    least = STRAP_LEAST * out.size
    return np.isin(labels, [piece for piece in near if piece and stats[piece, cv2.CC_STAT_AREA] >= least])


def feet_of(foot, pose):
    """The "foot" finds that are the figure's feet: with both ankles found in `pose`, those near an ankle, one each."""
    scale = scale_of(*pose)
    ankles = [pose[0][i] for i in ANKLES if pose[1][i] >= LEAST]
    if scale is None or len(ankles) < len(ANKLES):
        return foot
    out = np.zeros_like(foot)
    for blob in near(foot, ankles, FOOT_REACH * scale, alone=True)[0]:
        if blob is not None:
            out |= blob
    return out


def legs_under(torso, leg, foot):
    """Where the legs run from the trunk to the feet, as a mask: under a long skirt they are not seen, but they are
    in there. With both feet found, a tapered band from each hip to its foot (the skirt's own width says nothing
    about the legs'); otherwise everything between trunk and legs."""
    high, wide = torso.shape
    column = np.zeros((high, wide), np.uint8)
    count, _, stats, centres = cv2.connectedComponentsWithStats(foot.astype(np.uint8))
    feet = sorted(sorted(range(1, count), key=lambda i: -stats[i, cv2.CC_STAT_AREA])[:2], key=lambda i: centres[i][0])
    rows = np.flatnonzero(torso.any(1))
    if len(feet) == 2 and len(rows):
        low = max(0, rows[-1] - max(1, (rows[-1] - rows[0]) // 6))
        columns = np.flatnonzero(torso[low:rows[-1] + 1].any(0))
        middle, width = (columns[0] + columns[-1]) / 2, columns[-1] - columns[0] + 1
        for side, i in zip((-1, 1), feet):
            hip = (middle + side * width * 0.22, (low + rows[-1]) / 2)
            end = centres[i]
            for t in np.linspace(0, 1, 80):
                cv2.circle(column, (round(hip[0] + (end[0] - hip[0]) * t), round(hip[1] + (end[1] - hip[1]) * t)),
                           round(width * (0.5 - 0.2 * t) / 2), 1, -1)
        return column > 0
    points = cv2.findNonZero((torso | leg).astype(np.uint8))
    if points is not None:
        cv2.fillConvexPoly(column, cv2.convexHull(points), 1)
    return column > 0


def behind_of(layers, person):
    """What of `layers` is not the figure, laid together (PIL RGBA), or None when all of them are. `layers`: PIL RGBA of
    one size, each a slot of the picture alone and whole (also where a higher one covers it), from the lowest up;
    `person`: what the segmenter found as the person in the picture (bool array of that size). A layer is the figure's
    when the person covers at least `FIGURE_SHARE` of what the picture shows of it; any other is a prop, a glow, the
    scenery, and where the outfit hides it, its own pixels are what is behind the outfit."""
    alphas = [np.asarray(layer.getchannel("A"), np.float32) / 255 for layer in layers]
    above = np.ones(person.shape, np.float32)
    behind = None
    kept = []
    for layer, alpha in zip(reversed(layers), reversed(alphas)):
        shown = alpha * above
        above = above * (1 - alpha)
        if float(shown.sum()) > 0 and float(shown[person].sum()) < FIGURE_SHARE * float(shown.sum()):
            kept.append(layer)
    for layer in reversed(kept):
        behind = layer if behind is None else Image.alpha_composite(behind, layer)
    return behind


def outfit_zones(still, parts, behind=None, pose=None):
    """The zones for replacing the outfit in `still` (PIL RGB on a flat ground, whose colour is its corner's).
    `parts` maps each of `PHRASES` to what the segmenter found (bool arrays of the still's shape); `behind` (PIL RGBA
    of the still's size, or None) is what is known whole behind the figure, a prop's own layer; `pose` (points, scores
    of the 17 body keypoints, or None) is what the body is drawn from (`figure`). Returns (`ReferenceZones`, shares):
    the shares of the picture each zone takes. None when no outfit is found."""
    found = figure(still, parts, pose)
    return None if found is None else zones_of(still, *found, behind)


def figure(still, parts, pose=None):
    """(outfit, body) of the figure in `still` from what the segmenter found (`parts`), bool arrays: everything worn
    below the head, and where the body is under it. `pose` (points, scores of the 17 body keypoints, or None) draws the
    body (`body_outline`); without it, or without shoulders and hips in it, the body is what the segmenter finds as
    arms, legs and trunk, which follows the clothing. None when no outfit is found."""
    px = np.asarray(still.convert("RGB"))
    high, wide = px.shape[:2]
    ground = np.abs(px.astype(np.int16) - _corner(px)).sum(-1) < GROUND_NEAR
    if pose is not None and scale_of(*pose) is None:
        pose = None
    hands = hands_of(parts[HAND], parts[BODY[0]], pose)
    kept = hands | carried(parts, pose)
    for phrase in (*KEPT, *WORN):
        kept |= parts[phrase]
    outfit = parts[FIGURE] & ~kept & ~ground
    # The outfit's soft edges and thin fringes lie outside what the segmenter finds: widened over the ground and over
    # what is behind it, never over what is kept, which keeps its outline exactly.
    # (A rim the finds leave around the head and the hair is no outfit: only what survives an opening is widened.)
    k = round(min(high, wide) * RIM) // 2 * 2 + 1
    outfit = _opened(outfit, k)
    if not outfit.any():
        return None
    outfit = _grown(outfit, OUTFIT_GROW) & ~kept
    arm, leg, torso = (parts[name] for name in BODY)
    if pose is not None:
        # Below the ankles the keypoints say nothing: the feet are where they are found.
        feet = feet_of(parts[FOOT], pose)
        return outfit, _grown(outline((high, wide), *pose, hands, feet) | feet, POSE_GROW)
    column = legs_under(torso, leg, parts[FOOT])
    return outfit, _grown(arm | leg | torso | column | parts[FOOT], BODY_GROW)


def zones_of(still, outfit, body, behind=None):
    """The zones (`outfit_zones`) from the outfit and the body under it (bool arrays of the still's shape)."""
    px = np.asarray(still.convert("RGB"))
    high, wide = px.shape[:2]
    corner = _corner(px)
    ground = np.abs(px.astype(np.int16) - corner).sum(-1) < GROUND_NEAR
    beside = outfit & ~body
    known = np.zeros_like(outfit)
    if behind is not None:
        layer = np.asarray(behind.convert("RGBA").resize((wide, high)))
        known = beside & (layer[..., 3] > 127)
    # Beside the body, what is behind the outfit is whatever the outfit borders there.
    _, nearest = cv2.distanceTransformWithLabels(outfit.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    by_label = np.zeros(nearest.max() + 1, bool)
    by_label[nearest[~outfit]] = ground[~outfit]
    loose = _opened(beside & ~known & by_label[nearest], 9)
    hidden = outfit & body
    other = beside & ~known & ~loose
    # A thin strip left between the ground and a strand of hair is too small to hold anything but a stray mark.
    k = round(min(high, wide) * THIN) // 2 * 2 + 1
    _, labels = cv2.connectedComponents((other & ~_opened(other, k)).astype(np.uint8))
    beside_ground = _grown(loose, 0.006)
    thin = np.isin(labels, np.unique(labels[beside_ground & (labels > 0)])) & (labels > 0)
    loose, other = loose | thin, other & ~thin

    picture = px.copy()
    if other.any():
        flat = px.copy()
        flat[loose] = corner
        hole = _grown(outfit & ~loose, 0.006).astype(np.uint8) * 255  # the whole outfit: none of its colour spreads
        small = cv2.resize(flat, None, fx=SPREAD_SCALE, fy=SPREAD_SCALE, interpolation=cv2.INTER_AREA)
        small_hole = cv2.resize(hole, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
        spread = cv2.resize(cv2.inpaint(small, small_hole, 5, cv2.INPAINT_TELEA), (wide, high), interpolation=cv2.INTER_CUBIC)
        picture[other] = spread[other]
    if known.any():
        alpha = layer[..., 3:].astype(np.float32) / 255
        real = np.uint8(layer[..., :3] * alpha + corner.astype(np.float32) * (1 - alpha))
        picture[known] = real[known]

    def image(mask):
        return Image.fromarray(mask.astype(np.uint8) * 255) if mask.any() else None

    zones = ReferenceZones(hidden=image(hidden), ground=image(loose), first_step=image(other),
                           view=image(outfit & ~_grown(body, VIEW_GROW)), picture=Image.fromarray(picture))
    shares = {name: round(float(mask.mean()), 4)
              for name, mask in (("hidden", hidden), ("ground", loose), ("first_step", other), ("known", known))}
    return zones, shares
