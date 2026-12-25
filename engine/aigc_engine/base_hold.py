"""What the base of a whole change of outfit (`outfit_base`) is drawn from, so that it has the figure's own build: the
picture with the measured body painted flat over the old clothes (`body_guide`), and how long each place of it is held
(`local_edit`). The body is held for the first step alone: that settles where it is and how wide, and leaves the model
all of the drawing. What must stay where it is (a hand, bare skin, the strap a held thing hangs from) is held longer.
Loads no model."""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from . import body_guide
from .outfit_zones import FOOT, GROUND_NEAR, HAND, WORN, _corner

BODY, HANDS, SHOWN, STRAP, STRAP_RING = 1, 5, 6, 7, 5  # the steps each of them is held for
LAID = 0.02          # skin let go less than this is the original's own, shown bare
INSIDE = 0.003       # shown skin is held this far inside its edge (shares of the drawing's shorter side, as all below)
HAND_GROW = 0.004    # hands with their outline
# A thin part is held together with what lies around it: a cell of the model with one free pixel is free, and a strap or
# a tail is hardly two cells wide.
STRAP_AROUND = 0.032
STRAP_NEAR = 0.032   # the ring round a strap is painted as body where the measured body is this near
GROWN_AROUND = 0.02
GROWN_APART = 0.007  # but not where the old clothes or the body are this near
TRUNK_CLOSED = 0.014
SUIT_OFF = 25        # (0..255) a trunk further from the suit's colour than this was left as the original bares it


@dataclass
class Start:
    """`image` (RGB, the drawing's size): what the base is drawn on; `weights` (float32 of its shape): how long each
    place is held to it, as `qwen_edit.edit` takes them in `hold`; `record`: what was measured (`body_guide.Guide`)."""
    image: Image.Image
    weights: np.ndarray
    record: dict


def _disc(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _wider(mask, r):
    return cv2.dilate(np.uint8(mask), _disc(max(1, r))) > 0


def level(steps, sigmas):
    """The weight that holds a place for the first `steps` steps of a drawing at the noise levels `sigmas`."""
    return np.float32((sigmas[steps - 1] + sigmas[steps]) / 2)


def start(still, finds, points, scores, sigmas, size, layers=None, strap=None, grown=None):
    """The `Start` of the base of `still` (PIL), None when the figure cannot be measured. `finds`: the segmenter's finds
    by phrase (bool, of the still's shape), `points`, `scores`: the body's keypoints; `sigmas`: the noise levels of the
    drawing's steps; `size`: (width, height) of the drawing; `layers`: the still's slots; `strap` (bool): what a held
    thing hangs from, by all its zones; `grown` (bool): the figure's own wings and tail."""
    made = body_guide.build(still, finds, points, scores, layers, size=size)
    if not made.record["guide"]:
        return None
    short, original = min(size), np.asarray(made.reference)
    ground = _corner(original)
    figure = np.abs(original.astype(np.int16) - ground).sum(-1) >= GROUND_NEAR
    nothing = np.zeros(figure.shape, bool)

    def sized(mask):
        return nothing if mask is None else cv2.resize(np.uint8(mask), size, interpolation=cv2.INTER_AREA) > 0

    def found(*phrases):
        return np.any([sized(made.parts.get(phrase)) for phrase in phrases], axis=0)

    def px(share):
        return max(1, round(short * share))

    image, weights = np.asarray(made.sized).copy(), made.weights.copy()
    body = cv2.resize(np.uint8(made.body) * 255, size, interpolation=cv2.INTER_LINEAR) > 127
    strap, grown = sized(strap), sized(grown)
    head = found("head", "hair", *WORN)
    hands = _wider(found(HAND) & _wider(body, px(STRAP_NEAR)), px(HAND_GROW))  # a lock of hair is found as a hand too
    shown = cv2.erode(np.uint8(found("skin") & body & (weights < LAID) & ~found("face")), _disc(px(INSIDE))) > 0

    # The trunk wears the opaque suit whatever the original leaves bare; a long skirt is found as trunk too.
    suit = body & (np.abs(image.astype(np.int16) - body_guide.SUIT).max(-1) < SUIT_OFF)
    rows = np.flatnonzero(suit.sum(1) > 0.01 * short)
    limbs = found("arm", "leg", HAND, FOOT)
    trunk = body & found("torso") & ~head & ~limbs & ~found("face")
    trunk = cv2.morphologyEx(np.uint8(trunk), cv2.MORPH_CLOSE, _disc(px(TRUNK_CLOSED))) > 0
    trunk[rows[-1] + 1 if rows.size else 0:] = False
    trunk &= body & ~head & ~limbs
    image[trunk & ~suit] = body_guide.SUIT
    shown &= ~trunk

    # The bulk of the old clothes beside the body is no body: a bow left there is drawn as a fuller trunk.
    beside = (weights >= 0.5) & ~body & ~strap & ~hands & ~shown & ~grown & ~head
    image[beside] = ground
    image[strap] = original[strap]
    image[grown & ~body] = original[grown & ~body]

    ring = nothing
    if strap.any():
        ring = _wider(strap, px(STRAP_AROUND))
        arms = body & (image.min(-1) > 200)
        bare = np.abs(image.astype(np.int16) - ground).sum(-1) < GROUND_NEAR
        fill = ring & bare & figure & _wider(body, px(STRAP_NEAR)) & ~strap & ~hands & ~grown
        if arms.any():
            image[fill] = np.median(image[arms], axis=0)

    if grown.any():
        old = figure & ~grown & (weights >= 0.5) | body
        weights[_wider(grown, px(GROWN_AROUND)) & ~_wider(old, px(GROWN_APART))] = 0
        weights[grown & ~body] = 0
    hold = np.maximum(np.where(body, np.minimum(weights, level(BODY, sigmas)), weights), level(BODY, sigmas))
    for mask, steps in ((ring, STRAP_RING), (hands, HANDS), (shown, SHOWN), (strap, STRAP)):
        hold[mask] = np.minimum(hold[mask], level(steps, sigmas))
    return Start(Image.fromarray(image), hold.astype(np.float32), made.record)


__all__ = ["Start", "level", "start"]
