"""What a MOSS edit is told, worked out before any model runs: which step a drawing starts at, how much each token of
the reference and of the words counts. Shared by both backends (`moss_edit`, `pytorch.moss_engine`)."""

from dataclasses import dataclass
from math import log

import numpy as np
from PIL import Image, ImageChops, ImageOps

from .moss_reference import ZONE_WEIGHT

# A final render starts from the draft at this step of the 4-step schedule (sigma 0.717): late enough to keep the
# draft's camera, place and pose, early enough to redraw faces, hair and cloth at full size.
DRAFT_START_STEP = 2


@dataclass
class EditConditioning:
    transformer: object
    positive: tuple
    negative: tuple | None


def zone_bias(mask, grid, weight=ZONE_WEIGHT):
    """The attention bias (log weight, one per token, row by row) that weighs the tokens of `grid` (columns, rows)
    under `mask` (greyscale, white = the zone) down to `weight`; a token partly under it by its share."""
    share = np.asarray(mask.convert("L").resize(grid, Image.Resampling.BOX), np.float32) / 255
    return np.log(1 - share * (1 - weight)).reshape(-1)


def view_grid(count, size):
    """The (columns, rows) of the text encoder's `count` picture tokens for a reference of `size` (width, height):
    the split of `count` whose shape is nearest the reference's."""
    wide, high = size
    rows = min((r for r in range(1, count + 1) if count % r == 0), key=lambda r: abs(log(r * r / count * wide / high)))
    return count // rows, rows


def zone_picture(reference, zones, size):
    """What the detail pass copies from: `zones.picture` (or the reference) with `zones.ground` painted the
    reference's ground colour (its corner pixel), at the reference's own size."""
    shown = reference.convert("RGB")
    if zones.picture is not None:
        shown = zones.picture.convert("RGB").resize(shown.size, Image.Resampling.LANCZOS)
    if zones.ground is not None:
        ground = zones.ground.convert("L").resize(shown.size, Image.Resampling.BILINEAR)
        shown = Image.composite(Image.new("RGB", shown.size, reference.convert("RGB").getpixel((min(2, reference.width - 1), min(2, reference.height - 1)))), shown, ground)
    return shown


def words_bias(seen, strength, zones, reference_size):
    """The attention bias of the words' tokens (float32, shaped like `seen`: true where a token shows the reference),
    None: none. `strength` weighs what is seen of the reference; `zones.view` a part of it on top."""
    if seen is None:
        return None
    if zones is not None and zones.view is not None:
        flags = seen.reshape(-1)
        bias = np.zeros(flags.shape, np.float32)
        bias[flags] = zone_bias(zones.view, view_grid(int(flags.sum()), reference_size)) + log(strength)
        return bias.reshape(seen.shape)
    return None if strength == 1.0 else np.where(seen, np.float32(log(strength)), np.float32(0))


def reference_biases(zones, size, rows, columns):
    """The attention bias of the reference's tokens (`rows`×`columns`, one after another) in the first step and in the
    later ones, for a picture of `size`; None: no part of the reference is treated apart in the detail pass."""
    if zones is None or (zones.hidden is None and zones.first_step is None):
        return None

    def fitted(mask):
        return ImageOps.fit(mask.convert("L"), tuple(size), Image.Resampling.BILINEAR)

    def bias(mask):
        return np.zeros(rows * columns, np.float32) if mask is None else zone_bias(mask, (columns, rows))

    hidden = None if zones.hidden is None else fitted(zones.hidden)
    later = hidden
    if zones.first_step is not None:
        # One mask for the later steps, never two biases added: a token half in each zone is wholly hidden then,
        # and two halves added would leave it a quarter of its weight.
        # (Joined before they are resized: resized apart, each fades to half along the seam and so does their join.)
        later = zones.first_step.convert("L") if zones.hidden is None else ImageChops.lighter(
            zones.hidden.convert("L"), zones.first_step.convert("L").resize(zones.hidden.size))
        later = fitted(later)
    return bias(hidden), bias(later)


def reference_bias(weights, step):
    """Attention bias on the reference at `step`: the step's weight, or the last one for later steps."""
    weight = weights[min(step, len(weights) - 1)]
    return 0.0 if weight >= 1.0 else log(weight)
