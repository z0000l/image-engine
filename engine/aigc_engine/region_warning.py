"""The structured warning an edit's image carries when a part of the picture changed beyond its original extent:
`{"kind": "region_changed", "part": "hair", "boxes": [[x0, y0, x1, y1], ...]}`, the boxes in the output image's pixels.
Any check that compares a part's mask before and after (hair, hands, face) builds its warning with `region_changed`."""
import cv2
import numpy as np

KIND = "region_changed"
# Differences smaller than this share of the picture (specks, a stray strand) are not a region of their own.
SPECK = 0.0005
# A box is this share of the picture's size larger on each side, so the mark sits round the difference, not on it.
PAD = 0.01
# At most this many boxes: the largest differences.
MOST = 4


def boxes_between(before, after, speck=SPECK, pad=PAD, most=MOST):
    """The boxes `[x0, y0, x1, y1]` round the places where the bool masks `before` and `after` (same shape) differ:
    where the part was lost or added. Nearby differences join into one box; the `most` largest are kept, left to right."""
    height, width = before.shape
    diff = (before != after).astype(np.uint8)
    reach = max(3, int(0.02 * max(height, width)))
    joined = cv2.dilate(diff, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    found = []
    for index in range(1, count):
        area = int(((labels == index) & (diff > 0)).sum())
        if area < speck * diff.size:
            continue
        x, y = stats[index, cv2.CC_STAT_LEFT], stats[index, cv2.CC_STAT_TOP]
        w, h = stats[index, cv2.CC_STAT_WIDTH], stats[index, cv2.CC_STAT_HEIGHT]
        found.append((area, [int(x), int(y), int(x + w), int(y + h)]))
    found.sort(key=lambda item: -item[0])
    margin = int(pad * max(height, width))
    boxes = [[max(0, x0 - margin), max(0, y0 - margin), min(width, x1 + margin), min(height, y1 + margin)]
             for _, (x0, y0, x1, y1) in found[:most]]
    return sorted(boxes)


def region_changed(part, boxes):
    """The warning item for `part` (a key such as "hair", "hand", "face") changed inside `boxes`."""
    return {"kind": KIND, "part": part, "boxes": [list(map(int, box)) for box in boxes]}
