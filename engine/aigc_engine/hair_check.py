"""Did a whole-picture edit cut the character's hair short? Qwen takes hair that hangs over the old clothes away with
them: a floor-length tail comes back at the waist. The hair masks of the original and of the aligned drawing tell."""
import cv2
import numpy as np

# The lowest point of the hair in the drawing is this share of the figure's height above that of the original's hair.
DROP = 0.10
# ... and the drawing's hair covers less than this share of the original's: a hair that only moved keeps its area.
KEPT = 0.85
# Bits of hair mask smaller than this share of the picture (specks, a stray strand) do not count as the hair's end.
SPECK = 0.0003
# The part key of the warning the finished image carries (`warnings`, see `region_warning`).
PART = "hair"


def lowest(mask):
    """The lowest row of the hair that is more than a speck, or None without hair."""
    mask = mask.astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    least = SPECK * mask.size
    bottoms = [stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] for i in range(1, count)
               if stats[i, cv2.CC_STAT_AREA] >= least]
    return max(bottoms) if bottoms else None


def shortened(original, drawn, figure=None):
    """True when the hair in `drawn` (bool array, aligned to `original`) ends more than DROP of the figure's height
    above where it ends in `original`, and covers less than KEPT of its area. `figure`: the figure's mask (the
    people as in the original), its height the measure; the picture's height without it."""
    before = lowest(original)
    if before is None:
        return False
    after = lowest(drawn)
    height = original.shape[0]
    if figure is not None and figure.any():
        rows = np.flatnonzero(figure.any(axis=1))
        height = rows[-1] - rows[0] + 1
    short = after is None or before - after > DROP * height
    return bool(short and drawn.sum() < KEPT * original.sum())


def warning(original, drawn, figure=None):
    """The `region_changed` warning item for the hair when `shortened`, its boxes round the hair lost or added; else
    None."""
    if not shortened(original, drawn, figure):
        return None
    from .region_warning import boxes_between, region_changed

    return region_changed(PART, boxes_between(original, drawn))
