"""The figure's own wings and tail in the base of a whole change of outfit (`outfit_base`): the original's back where it
shows them, and the root that the old clothes or a held thing hid laid in, to be drawn in a pass of its own (`plan`).
The base is drawn from what the original shows, so a tail that came out from under a coat would end in the air there.
Loads no model."""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from . import texts
from .outfit_zones import GROUND_NEAR, _corner
from .pose_change import figure_share

SHORT = 750           # the shapes below are in pixels of a drawing whose shorter side is this long
REACH = 0.10          # a cut nearer to the body than this (share of the height) is joined to it
LEAST = 0.002         # a root smaller than this share of the picture is a crumb
NEAREST = 0.03        # the root meets the body where it is nearest, this much further at the most (share of the height)
BETWEEN = 0.07        # what a held thing hid between two pieces is filled up to twice this wide (share of the height)
PIECE = 0.004         # each of the two at least this share of the picture
NEW_BODY = 60         # the body where the drawing differs from the original by this (sum of the channels) is newly drawn
BAND = 0.05           # how far into the shown part the pass goes on (share of the height), ever later
EDGE = 5              # a thin piece laid into the last drawing is drawn over with so much round it
ROOM = 30             # and the first guess of a root with so much
HOLLOW = 12           # hollows up to twice this wide in the edge the old clothes left it with are filled
CRUMB = 5             # and specks of this size beside that edge go
HELD = 0.8            # nothing is let go before this level: the laid root keeps its colours, and is no patch of its own
SAME_COLOUR = 10      # a thin piece is the wing's when its colour (Lab a, b) is this near
THIN_LEAST = 0.0003   # and it is at least this share of the picture
SEED_STEP = 1         # the pass takes the drawing's seed and this
WORDS = {"wings": "grownWings", "tail": "grownTail"}   # each with the text that names it to the model
CLOSE = "bat wing"    # what finds the thin pieces of a wing in a cut-out; "wings" and "tail" find none there
THIN = {"tail": "long thin tail"}   # what finds one that its name does not: a thin tail that ends in an arrow


@dataclass
class Root:
    """`picture` (RGB): the drawing with the original's wings and tail and the first guess of the root laid in;
    `weights` (float32, None when no root is missing): how long each place is held to it (`qwen_edit.edit`)."""
    picture: Image.Image
    weights: np.ndarray


def _disc(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _wider(mask, r):
    return cv2.dilate(np.uint8(mask), _disc(r)) > 0


def _opened(mask, r):
    return cv2.morphologyEx(np.uint8(mask), cv2.MORPH_OPEN, _disc(r)) > 0


def _closed(mask, r):
    """`mask` closed as if the picture went on beyond its edges."""
    around = cv2.copyMakeBorder(np.uint8(mask), r, r, r, r, cv2.BORDER_CONSTANT)
    return cv2.morphologyEx(around, cv2.MORPH_CLOSE, _disc(r))[r:-r, r:-r] > 0


def _far(mask):
    if not mask.any():
        return np.full(mask.shape, np.inf, np.float32)
    return cv2.distanceTransform(np.uint8(~mask), cv2.DIST_L2, 5)


def _nearest(px, mask):
    """`px` with every pixel in the colour of the nearest one of `mask`."""
    _, label = cv2.distanceTransformWithLabels(np.uint8(~mask), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    table = np.zeros((label.max() + 1, 3), px.dtype)
    table[label[mask]] = px[mask]
    return table[label]


def _pieces(mask, least=0):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(mask))
    return [labels == k for k in range(1, count) if stats[k, cv2.CC_STAT_AREA] >= least]


def close_box(figure, grown):
    """Where the thin pieces of a wing are looked for once more, drawn larger ((left, top, right, bottom)): the lower
    half of the `figure` (bool) without its wings, where a wing's end shows between and beside the legs."""
    rest = figure & ~grown
    pieces = _pieces(rest)
    if not pieces:
        return None
    ys, xs = np.nonzero(max(pieces, key=np.count_nonzero))
    left, right = np.percentile(xs, (2, 98))
    top, bottom = (ys.min() + ys.max()) / 2, ys.max()
    return tuple(int(v) for v in (left, top, right + 1, bottom + 1))


def thin_pieces(still, grown, found, held):
    """Of what was `found` in the cut-out (bool, the picture's size), the pieces in the wing's own colours (bool); of
    the wing's find beside a `held` thing they are all that can be trusted: returns (grown, thin)."""
    px = np.asarray(still.convert("RGB"))
    r = max(1, round(min(grown.shape) / SHORT))
    sure = cv2.erode(np.uint8(grown), _disc(2 * r)) > 0
    if not sure.any() or not found.any():
        return grown, np.zeros(grown.shape, bool)
    lab = cv2.medianBlur(cv2.cvtColor(px, cv2.COLOR_RGB2LAB), 3)[..., 1:].astype(np.float32)
    like = found & (np.linalg.norm(lab - np.median(lab[sure], 0), axis=2) < SAME_COLOUR)
    kept = _pieces(_closed(like, r), THIN_LEAST * grown.size)
    if not kept:
        return grown, np.zeros(grown.shape, bool)
    thin = np.any(kept, axis=0)
    return grown & ~_wider(held, 6 * r) | thin, thin


def found_on(picture, limbs, find):
    """Where `picture` has the `limbs` (of `WORDS`) of its figure, bool, by limb. `find(picture, phrases)`: where each of these is."""
    finds = find(picture, limbs)
    missed = {limb: THIN[limb] for limb in limbs if limb in THIN and not finds[limb].any()}
    if missed:
        again = find(picture, tuple(missed.values()))
        finds.update({limb: again[phrase] for limb, phrase in missed.items()})
    return {limb: finds[limb] for limb in limbs}


def held_only(held, finds):
    """What was found as `held` (bool) without its pieces that are mostly one of the `finds` (bool, by limb): a wing beside a
    rifle is found as both."""
    grown = np.any(list(finds.values()), axis=0)
    return np.any([np.zeros_like(held), *(piece for piece in _pieces(held) if 2 * (piece & grown).sum() <= piece.sum())], axis=0)


def grown_in(picture, person, finds, held, find):
    """All of the wings and the tail in `finds` (bool, by phrase) that the `person` in `picture` has, without what is
    `held`, and of it the pieces that were only found close, None when nobody looked: (grown, thin). `find(picture,
    phrase)`: where that is, bool."""
    grown = np.any(list(finds.values()), axis=0) & ~held
    if "wings" not in finds or not finds["wings"].any() or (box := close_box(person, grown)) is None:
        return grown, None
    left, top, right, bottom = box
    close = np.zeros(grown.shape, bool)
    close[top:bottom, left:right] = find(picture.crop(box), CLOSE)
    return thin_pieces(picture, grown, close, held)


def _laid(px, still, thin, body, r):
    """The original's `thin` pieces over the drawing `px`, with a soft edge of their own and colours from inside them, so
    that none of what lay beside them (a weapon, the ground) comes along."""
    inner = cv2.erode(np.uint8(thin), _disc(r)) > 0
    if not inner.any():
        inner = thin
    colour = _nearest(np.float32(still), inner)
    share = np.clip(cv2.GaussianBlur(np.float32(thin), (0, 0), r) * 2 - 0.5, 0, 1)
    line = np.clip(cv2.GaussianBlur(np.float32(share > 0.5), (0, 0), r) * 2 - 1, 0, 1)[..., None]
    share = (share * ~body)[..., None]
    out = np.float32(px)
    out[thin & ~body] = _corner(px)
    return np.uint8(np.clip(out + share * (colour * (0.35 + 0.65 * line) - out), 0, 255))


def _behind(px, seen, limb, grown, body, bare, colours, r):
    """`px` with the edges of the `limb` that were cut or guessed made good, and where they are (bool): the figure of the
    drawing `seen`, which has it as `grown`, keeps her soft outline over it, with none of the ground left between, and
    against the ground it has an outline of its own. `bare`: the ground that the old clothes were over, and the root."""
    place = _wider(limb & _wider(bare, r(3)), r(3))
    ground = _corner(seen).astype(np.float32)
    hers = ~grown & (figure_share(np.float32(seen), ground) > 0.2)
    solid = np.any([piece for piece in _pieces(_opened(hers, r(1))) if (piece & body).any()], axis=0)
    hers &= _wider(solid, r(1))   # not the crumbs between the two
    seen = np.where(hers[..., None], np.float32(seen), ground)
    whole = np.float32(limb | hers)
    share = np.clip(cv2.GaussianBlur(whole, (0, 0), r(1)) * 2 - 0.5, 0, 1)
    line = np.clip(cv2.GaussianBlur(np.float32(share > 0.5), (0, 0), r(1)) * 2 - 1, 0, 1)
    under = ((1 - figure_share(seen, ground)) * share)[..., None]
    laid = seen + under * (colours * (0.35 + 0.65 * line[..., None]) - ground)
    out = px.copy()
    out[place] = np.uint8(np.clip(laid, 0, 255))[place]
    return out, place


def plan(still, drawn, grown, drawn_grown, held, thin=None, armed=True, last=False, hair=None):
    """The `Root` of the base `drawn` (PIL) of `still`, None when there is nothing to put back. All masks bool, of the
    drawing's size: `grown`: the wings and the tail as found in the original; `drawn_grown`: as found in the drawing;
    `held`: what is held, in the original; `thin`: of `grown`, the pieces found close (`thin_pieces`); `armed`: whether
    the held thing is still in the drawing; `last`: whether nothing is drawn from it any more: then what it lacks of them
    is laid in like the thin pieces, all these are drawn over, as their edges are as rough as the finds, and a limb is
    joined to the body in one place, where it comes nearest to it; `hair`: her hair in the drawing, out of which none
    grows."""
    was = np.asarray(still.convert("RGB").resize(drawn.size, Image.LANCZOS)).copy()
    now = np.asarray(drawn.convert("RGB")).copy()
    shape = high, _ = grown.shape
    r = lambda n: max(1, round(n * min(shape) / SHORT))
    figure = lambda px: np.abs(px.astype(np.int16) - _corner(px)).sum(-1) >= GROUND_NEAR
    nothing = np.zeros(shape, bool)
    thin = nothing if thin is None else thin
    before = held if armed else nothing
    if not grown.any():
        return None
    rest = _opened(figure(now) & ~_wider(drawn_grown | before, r(3)), r(4))
    if not rest.any():
        return None
    body = max(_pieces(rest), key=np.count_nonzero)
    hidden = figure(was) & ~grown
    if last:
        thin = np.any([thin, *_pieces(grown & ~_wider(drawn_grown, r(3)) & ~body, THIN_LEAST * grown.size)], axis=0)

    core = ((cv2.erode(np.uint8(grown), _disc(r(2))) > 0) | thin) & ~body & ~before
    if not core.any():
        return None
    now[core & ~thin] = was[core & ~thin]
    if thin.any():
        now = _laid(now, was, thin, body, r(1))

    # What a held thing hid between two shown pieces is as wide as they are.
    labels = cv2.connectedComponents(np.uint8(_wider(core, r(3))))[1]
    joined = nothing.copy()
    for piece in _pieces(_closed(core, round(BETWEEN * high)) & hidden & ~core & held):
        ends = [k for k in np.unique(labels[_wider(piece, r(6))]) if k and (labels == k).sum() > PIECE * labels.size]
        if len(ends) > 1:
            joined |= piece

    # The cuts: where clothes or a held thing ended the wing in the original and the ground is now.
    solid = _opened(hidden, r(3))
    cut = grown & _wider(solid, r(4)) & _wider(~figure(now), r(5))
    touching, to_body = _wider(body, r(1 if last else 4)), _far(body if hair is None else body & ~hair)
    limbs = _pieces(_closed(core | joined if last else core, r(3)))
    reaches = np.any([limb for limb in limbs if thin.any() and (limb & touching & core).any()] or [nothing], axis=0)
    cut &= ~reaches
    for ends in (cut & _wider(limb, r(3)) for limb in limbs if last):
        if ends.any():
            cut &= ~ends | (to_body < to_body[ends].min() + NEAREST * high)
    region = _wider((_far(cut) + to_body < REACH * high) & hidden & ~figure(now), r(4))
    region &= (hidden | drawn_grown) & ~body & ~before & ~core
    region = _opened(_closed(region, r(6)), r(4)) & ~body & ~before & ~core
    beside = [_wider(mask, r(8)) for mask in (core & ~reaches, body)]
    least = (THIN_LEAST if last else LEAST) * region.size
    region = np.any([piece for piece in _pieces(region, least) if all((side & piece).any() for side in beside)] or [nothing], axis=0)

    # A first guess of the root: from the cut straight to the nearest of the new body, in the colours beside the cut.
    fill = nothing.copy()
    for place in _pieces(region) if last else [region] if region.any() else []:
        edge = core & _wider(place, r(7))
        apart = np.abs(now.astype(np.int16) - was).sum(2) > NEW_BODY
        side = body & _wider(place, r(5)) & _wider(cv2.erode(np.uint8(body & apart), _disc(r(6))), r(9))
        reach = _far(edge)
        if side.any():
            side &= reach < reach[side].min() + NEAREST * high
        ys, xs = np.nonzero((edge & ~reaches & (to_body < REACH * high)) | side)
        if len(xs):
            hull = np.zeros(shape, np.uint8)
            cv2.fillConvexPoly(hull, cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)), 1)
            fill |= (hull > 0) & ~body & ~core
    if last:   # where the two all but touch there is no room for a root: the limb goes on up to her
        bare = _opened(hidden & ~figure(now), r(2))
        between = _closed(core | body, r(8)) & _wider(core, r(8)) & (to_body < r(8)) & _wider(bare, r(8))
        fill |= (between | _closed(core | fill | drawn_grown, r(HOLLOW)) & bare) & ~figure(now)
        for hole in _pieces(~figure(now) & ~fill):   # what is left of the ground between her and it
            if hole.sum() < r(HOLLOW) ** 2 and (hole & _wider(fill, r(3))).any():
                fill |= hole
    if joined.any():
        fill |= joined
        fill = _closed(fill | core, r(8)) & _wider(fill, r(12))
    fill &= ~core & ~body & ~before
    if last:   # the model has all the ground there was of the coat to draw on, and grew a second wing on it
        region &= _wider(fill, r(ROOM))
    drawn_here = region | fill
    if last:
        drawn_here |= _wider(thin, r(EDGE)) & ~body & ~before
    if not drawn_here.any():
        return Root(Image.fromarray(now), None)
    inner = cv2.erode(np.uint8(core), _disc(r(4))) > 0
    colours = cv2.GaussianBlur(_nearest(now, inner if last and inner.any() else core), (0, 0), r(4))
    now[fill] = colours[fill]
    if last and fill.any():
        now, edges = _behind(now, np.asarray(drawn.convert("RGB")), core | fill | drawn_grown, drawn_grown, body, fill | bare, colours, r)
        drawn_here |= edges & ~body & ~before
        for crumb in _pieces(figure(now)):   # what of the drawing's own edges is on its own now
            if crumb.sum() < r(CRUMB) ** 2 and (crumb & _wider(edges, r(CRUMB))).any():
                now[_wider(crumb, 1)] = _corner(now)

    away = _far(drawn_here)
    inside = np.clip(1 - away / (BAND * high), 0, 1) * (grown | drawn_grown) * 0.9
    seam = (drawn_grown & ~core & (away < 0.12 * high)) * 0.6
    weights = np.maximum(np.maximum(inside, seam), drawn_here * HELD)
    weights = np.minimum(weights, HELD) * ~body * ~before
    return Root(Image.fromarray(now), weights.astype(np.float32))


def lost(still, changed, grown):
    """Where `changed`, which is `still` (both RGB, of one size) but for what was drawn anew, lacks something of the limbs that `still`
    shows (`grown`, bool) up to their very edge against the ground, bool: a sleeve drawn anew beside a wing took its tip along. Not
    where something else lay beside the limb."""
    was, now = (np.asarray(picture.convert("RGB")).astype(np.float32) for picture in (still, changed))
    r = lambda n: max(1, round(n * min(grown.shape) / SHORT))
    share, left = (figure_share(px, _corner(px).astype(np.float32)) for px in (was, now))
    others = _opened((share > 0.5) & ~grown, r(3))
    return _wider(grown, r(4)) & ~_wider(others, r(3)) & (share > left + 0.1)


def prompt(parts):
    """What the pass is told. `parts`: which of `WORDS` were found."""
    return texts.get("grownRoot", part=texts.get("grownAnd").join(texts.get(WORDS[part]) for part in parts))


__all__ = ["CLOSE", "Root", "SEED_STEP", "WORDS", "close_box", "found_on", "grown_in", "held_only", "lost", "plan", "prompt", "thin_pieces"]
