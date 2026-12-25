"""A strap's find without what is not the strap: the segmenter hands back whatever touches a strap along with it (a tie
clip under it, a loop of the coat it runs through, a harness it crosses). A strap is one long band, so the find's longest
run is it, as wide as it is around each place, and what sticks out at its sides is another thing. No model here."""
import heapq

import cv2
import numpy as np

SEARCH_AREA = 12000  # the band's middle line is looked for on a copy of the find of at most this many pixels
STICKS_OUT = 0.6     # what reaches further out than this share of the band's half width there is no part of the band
CORE = 0.7           # this share of the band's half width is the band's in any case where a side piece is parted from it
JOINT = 1 / 3        # how far from a joint the line between band and side piece is looked for (shares of the half width)
AROUND = 2           # the band's width at a place is the usual one this many half widths to either side
_STEPS = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))


def _disc(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))


def _half_widths(mask):
    """How far each pixel of `mask` (bool) is from its edge; the picture's own edge is one too."""
    return cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]


def _walk(open_, cost, start):
    """The least cost from `start` to each pixel of `open_` (bool; infinite where there is no way) and the pixel each
    was reached from."""
    high, wide = open_.shape
    far = np.full(open_.shape, np.inf)
    back = {}
    far[start] = 0
    heap = [(0.0, start)]
    while heap:
        d, (y, x) = heapq.heappop(heap)
        if d > far[y, x]:
            continue
        for dy, dx in _STEPS:
            ny, nx = y + dy, x + dx
            if 0 <= ny < high and 0 <= nx < wide and open_[ny, nx]:
                n = d + (1.4142 if dy and dx else 1.0) * cost[ny, nx]
                if n < far[ny, nx]:
                    far[ny, nx] = n
                    back[ny, nx] = (y, x)
                    heapq.heappush(heap, (n, (ny, nx)))
    return far, back


def _furthest(far):
    return tuple(int(v) for v in np.unravel_index(int(np.where(np.isfinite(far), far, -1).argmax()), far.shape))


def filled(piece):
    """`piece` (bool, one connected find) with its pinholes closed: a hole smaller than the square of its half width. A
    ring or a loop stays open."""
    padded = np.pad(piece, 1)
    half = float(_half_widths(piece).max())
    _, labels, stats, _ = cv2.connectedComponentsWithStats((~padded).astype(np.uint8), connectivity=4)
    small = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] <= half * half)
    return (padded | np.isin(labels, small[small > 0]))[1:-1, 1:-1]


def middle_line(piece):
    """The middle line of the longest run through `piece` (bool, one connected find): its pixels (N, 2) as x, y."""
    ys, xs = np.nonzero(piece)
    x0, y0 = int(xs.min()), int(ys.min())
    cut = np.pad(piece[y0:ys.max() + 1, x0:xs.max() + 1], 1).astype(np.uint8)
    zoom = min(1.0, (SEARCH_AREA / int(cut.sum())) ** 0.5)
    small = cut
    if zoom < 1:
        # any pixel of the find in a cell opens it: a narrow place must not fall apart
        small = (cv2.resize(cut * 255, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
    wide = _half_widths(small > 0)
    start = tuple(int(v) for v in np.unravel_index(int(wide.argmax()), wide.shape))
    flat = np.ones(small.shape)
    one = _furthest(_walk(small > 0, flat, start)[0])
    other = _furthest(_walk(small > 0, flat, one)[0])
    # a step near the edge costs more than one in the middle
    _, back = _walk(small > 0, 1 + (float(wide.max()) / np.maximum(wide, 0.5)) ** 2, one)
    line = [other]
    while line[-1] != one:
        line.append(back[line[-1]])
    points = (np.array(line, np.float32)[:, ::-1] + 0.5) / zoom - 0.5 + np.float32([x0 - 1, y0 - 1])
    points = np.int32(np.rint(points)).clip(0, np.int32(piece.shape[::-1]) - 1)
    return points[piece[points[:, 1], points[:, 0]]]


def _parted(px, band, side, core, half):
    """`band` (bool) without what of it is `side`'s, a piece that joins it: the line between them is where the picture
    `px` (H, W, 3) has its edge near the joint. `core`: what is the band's in any case; `half`: its half width there."""
    k = max(1, round(half * JOINT))
    ys, xs = np.nonzero(side)
    pad = 3 * k + 3
    box = (slice(max(0, ys.min() - pad), ys.max() + pad + 1), slice(max(0, xs.min() - pad), xs.max() + pad + 1))
    one, its_band, its_core = side[box], band[box], core[box]
    joint = (cv2.dilate(one.astype(np.uint8), _disc(k)) > 0) & its_band & ~its_core
    unknown = joint | (one & (cv2.dilate(its_band.astype(np.uint8), _disc(k)) > 0))
    marks = np.where(unknown, 0, np.where(its_band, 1, np.where(one, 2, 3))).astype(np.int32)
    if not joint.any() or not (marks == 1).any() or not (marks == 2).any():
        return band
    cv2.watershed(np.ascontiguousarray(px[box], np.uint8), marks)
    out = band.copy()
    out[box] &= ~(joint & (marks == 2))
    return out


def band_of(piece, least=0.0, px=None):
    """The band of `piece` (bool array, one connected find of a strap): the find with its pinholes closed and without
    what sticks out at the sides of its longest run. A side piece at least `least` pixels long is a strap's as well (one
    that forks) and stays. `px` (the picture, H, W, 3), when given, says where a side piece ends and the band begins."""
    piece = filled(piece)
    line = middle_line(piece)
    if len(line) < 2:
        return piece
    xs, ys = line[:, 0], line[:, 1]
    half = _half_widths(piece)
    wide = half[ys, xs]
    # where something joins the band the find is wider than the band
    reach = max(1, round(AROUND * float(np.median(wide))))
    usual = np.array([np.median(wide[max(0, i - reach):i + reach + 1]) for i in range(len(wide))])
    calm = np.maximum(1, np.minimum(wide, usual))
    run, core = np.zeros(piece.shape, np.uint8), np.zeros(piece.shape, np.uint8)
    for x, y, r in zip(xs.tolist(), ys.tolist(), calm.tolist()):
        cv2.circle(run, (x, y), int(r), 1, -1)
        cv2.circle(core, (x, y), max(1, int(r * CORE)), 1, -1)
    # the line ends in one corner of the band's end: the rest of that end is the band's too
    ends = np.zeros(piece.shape, np.uint8)
    for i, near in ((0, slice(None, reach + 1)), (-1, slice(-reach - 1, None))):
        cv2.circle(ends, (int(xs[i]), int(ys[i])), max(1, round(2 * float(calm[near].max()))), 1, -1)
    apart = np.ones(piece.shape, np.uint8)
    apart[ys, xs] = 0
    away, nearest = cv2.distanceTransformWithLabels(apart, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    of = np.zeros(int(nearest.max()) + 1, np.float32)
    of[nearest[ys, xs]] = calm
    count, labels = cv2.connectedComponents((piece & ~(run > 0)).astype(np.uint8), connectivity=4)
    band = piece.copy()
    for label in range(1, count):
        side = labels == label
        there = of[nearest[side]]
        if float((away[side] - there).max()) <= STICKS_OUT * float(np.median(there)) or (side & (ends > 0)).any():
            continue
        if least and max(cv2.minAreaRect(cv2.findNonZero(side.astype(np.uint8)))[1]) >= least:
            continue
        band &= ~side
        if px is not None:
            band = _parted(px, band, side, core > 0, float(np.median(there)))
    return band


__all__ = ["band_of", "filled", "middle_line"]
