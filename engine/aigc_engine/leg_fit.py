"""Whole-outfit change, the base: the legs as thick as the original shows them. The Qwen editor draws the figure in
sportswear well, but its legs often come out thicker or thinner than the original's. Asking for the build in words
changes little, and painting it into the picture makes the drawing flat, so the drawing is kept and its legs are made a
little narrower or wider across their bones, as a liquify tool would. No model is loaded here.

Only what the original shows bare is measured: a leg under a skirt or in a boot is a guess, and a guess made legs spindly.
Both legs get the same change. Trunk, arms, feet, hair and things stay as drawn."""
import cv2
import numpy as np

from .body_outline import LEAST

SKIN = "skin"               # what the bare skin is found by
BONES = {"left thigh": (11, 13), "right thigh": (12, 14), "left calf": (13, 15), "right calf": (14, 16)}
ARMS = ((5, 7), (7, 9), (6, 8), (8, 10))
SURE = max(0.45, LEAST)     # a joint found less surely is not measured by
# how a leg's width runs along its bone, against its middle, at `SHARES`: medians of 42 official portraits
SHARES = (0.3, 0.4, 0.5, 0.6, 0.7)
SHAPE = {"thigh": (1.10, 1.07, 1.0, 0.93, 0.84), "calf": (1.10, 1.09, 1.0, 0.88, 0.77)}
LOOKS = np.linspace(0.25, 0.75, 21)  # where along the bone it is looked at: closely, for a strip between a skirt and a stocking
EVEN, PLACES = 0.15, 5      # a width this near the shape is the leg's; how many of those it must show at
WIDE = {"thigh": 0.22, "calf": 0.15}  # about how wide they are, as a share of the trunk's length
DARK, LINE = 160, 14        # an outline: darker than this (LAB, 0..255), or this much darker than what lies beside it
NEARLY, MOST = 0.05, 0.22   # a width this near is right; no leg is changed by more than this
BINS = 20


def _grown(mask, r):
    return cv2.dilate(np.uint8(mask), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0


def _lines(px):
    """The drawn outlines, where two legs touch too."""
    light = cv2.cvtColor(px, cv2.COLOR_RGB2LAB)[..., 0]
    k = max(5, round(max(px.shape[:2]) * 0.006) | 1)
    hat = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return (hat > LINE) | (light < DARK)


def _away(xx, yy, p, q):
    """How far each place is from the bone p-q (px), and where along it, from 0 to 1 (beyond its ends: outside that)."""
    way = q - p
    t = ((xx - p[0]) * way[0] + (yy - p[1]) * way[1]) / max(float(way @ way), 1.0)
    c = np.clip(t, 0, 1)
    return np.hypot(xx - p[0] - c * way[0], yy - p[1] - c * way[1]), t


def _across(free, a, b, trunk):
    """The width of the run of `free` across the bone a-b at each of `LOOKS`, None where there is none or it runs on."""
    along = b - a
    side, reach, out = np.array([-along[1], along[0]]) / max(float(np.linalg.norm(along)), 1e-6), int(trunk * 0.45), []
    height, width = free.shape
    for share in LOOKS:
        best = None
        for off in np.linspace(-0.08, 0.08, 9) * trunk:
            ends = []
            for way in (1, -1):
                at = np.rint(a + along * share + side * (off + way * np.arange(reach))[:, None]).astype(int)
                inside = (at[:, 0] >= 0) & (at[:, 0] < width) & (at[:, 1] >= 0) & (at[:, 1] < height)
                on = inside & free[np.clip(at[:, 1], 0, height - 1), np.clip(at[:, 0], 0, width - 1)]
                ends.append(reach if on.all() else int(np.argmin(on)))
            wide = sum(ends) - 1
            if max(ends) < reach and wide >= 0.05 * trunk and (best is None or wide > best):
                best = wide
        out.append(best)
    return out


def _level(kind, rows):
    """The leg's width at its middle by what `_across` saw; None when too little shows, or its widths do not run as a leg's
    do (a hem, a hand, the other leg beside it)."""
    said = [row / share for row, share in zip(rows, np.interp(LOOKS, SHARES, SHAPE[kind])) if row]
    if len(said) < PLACES:
        return None
    good = [v for v in said if abs(v / np.median(said) - 1) <= EVEN]
    return float(np.median(good)) if len(good) >= max(PLACES, 0.7 * len(said)) else None


def _along(free, points, bone, wide):
    """The leg's width in each of `BINS` equal pieces of its bone: the area of `free` up to `wide` from it, nearer to it than
    to the other bones, that hangs together with what lies on it."""
    a, b = (points[i] for i in BONES[bone])
    long = max(float(np.linalg.norm(b - a)), 1.0)
    yy, xx = np.mgrid[:free.shape[0], :free.shape[1]].astype(np.float32)
    far, t = _away(xx, yy, a, b)
    mine = free & (far <= wide) & (t >= 0) & (t < 1)
    for other, (i, j) in BONES.items():
        if other != bone:
            mine &= far <= _away(xx, yy, points[i], points[j])[0]
    count, labels = cv2.connectedComponents(np.uint8(mine), connectivity=4)
    on = np.bincount(labels[mine & (far <= 0.2 * wide)], minlength=count)
    mine &= np.isin(labels, np.flatnonzero(on > 0.02 * wide * long))
    return np.bincount((t[mine] * BINS).astype(int), minlength=BINS)[:BINS] / (long / BINS)


def _trunk(points):
    return float(np.linalg.norm(points[[5, 6]].mean(0) - points[[11, 12]].mean(0)))


def changes(still, skin, pose, drawn, drawn_skin, drawn_pose):
    """What to make the drawn legs' widths by: {"thigh": .., "calf": ..}, 1 for what is right, or not shown. `still`, `drawn`:
    RGB arrays of one size; `skin`, `drawn_skin`: the bare skin in each (bool); the poses: (points, scores), as `pose.Pose`
    gives them."""
    (points, scores), (now, sure) = ((np.asarray(p, np.float32), np.asarray(s)) for p, s in (pose, drawn_pose))
    out = dict.fromkeys(SHAPE, 1.0)
    trunk = _trunk(points)
    if min(*scores[[5, 6, 11, 12]], *sure[[11, 12]]) < SURE or trunk < 1:
        return out
    free, drawn_free = skin & ~_lines(still), drawn_skin & ~_lines(drawn)
    for kind in out:
        told = []
        for bone in (f"left {kind}", f"right {kind}"):
            a, b = BONES[bone]
            # not found, or seen end on
            if min(scores[a], scores[b], sure[a], sure[b]) < SURE or np.linalg.norm(points[b] - points[a]) < 0.25 * trunk:
                continue
            wide = _level(kind, _across(free, points[a], points[b], trunk))
            if wide is None:
                continue
            was, has = _along(free, points, bone, wide), _along(drawn_free, now, bone, 1.5 * wide)
            here = (was >= 0.6 * wide) & (has > 0.12 * wide)
            here[[0, 1, 2, -3, -2, -1]] = False
            if here.sum() >= 3:
                told.append(float(np.median(was[here] / has[here])))
        if told and (min(told) > 1 or max(told) < 1) and abs(np.mean(told) - 1) >= NEARLY:
            out[kind] = float(np.clip(np.mean(told), 1 - MOST, 1 + MOST))
    return out


def readable(pose, skin):
    """Whether a leg shows bare enough in the original to measure by (so the drawing need not be looked at if not)."""
    points, scores = pose
    for a, b in BONES.values():
        if min(scores[a], scores[b]) < SURE:
            continue
        spots = np.rint(points[a] + (points[b] - points[a]) * LOOKS[:, None]).astype(int)
        inside = (spots >= 0).all(1) & (spots[:, 0] < skin.shape[1]) & (spots[:, 1] < skin.shape[0])
        if skin[spots[inside, 1], spots[inside, 0]].sum() >= PLACES:
            return True
    return False


def _pull(shape, points, trunk, by):
    """Where each place of the new picture is taken from: (x, y) maps."""
    yy, xx = np.mgrid[:shape[0], :shape[1]].astype(np.float32)
    total, shift = np.zeros(shape, np.float32), np.zeros((*shape, 2), np.float32)
    knee = (by["thigh"] + by["calf"]) / 2
    for bone, (i, j) in BONES.items():
        kind = bone.split()[1]
        half = WIDE[kind] * trunk / 2
        far, t = _away(xx, yy, points[i], points[j])
        weight = 1 / (0.05 + (far / half) ** 2) ** 2
        level = (1, by[kind], by[kind], knee) if kind == "thigh" else (knee, by[kind], by[kind], 1)
        ratio = np.interp(np.clip(t, 0, 1), (0, 0.25, 0.75, 1), level).astype(np.float32)
        u = (points[j] - points[i]) / max(float(np.linalg.norm(points[j] - points[i])), 1.0)
        side = -(xx - points[i][0]) * u[1] + (yy - points[i][1]) * u[0]
        more = np.clip(side, -1.3 * half, 1.3 * half) * (1 / ratio - 1)
        shift += (weight * more)[..., None] * np.float32([-u[1], u[0]])
        total += weight
    middle = points[[5, 6]].mean(0), points[[11, 12]].mean(0)
    for p, q, half in ((points[11], points[12], 0.2 * trunk), (*middle, 0.2 * trunk),
                       *((points[i], points[j], 0.07 * trunk) for i, j in ARMS)):  # these stay
        total += 1 / (0.05 + (_away(xx, yy, p, q)[0] / half) ** 2) ** 2
    shift = cv2.GaussianBlur(shift / total[..., None], (0, 0), max(1.0, 0.012 * trunk))
    return xx + shift[..., 0], yy + shift[..., 1], np.hypot(shift[..., 0], shift[..., 1])


def reshaped(drawn, drawn_skin, drawn_pose, own, by):
    """`drawn` (RGB array) with its legs' widths changed `by` (`changes`). `own` (bool): the original's hair and things; where
    the drawing has no leg there they are not bent, and what a narrower leg bares is filled from beside it."""
    points = np.asarray(drawn_pose[0], np.float32)
    trunk, px = _trunk(points), drawn
    small = max(1, round(0.007 * trunk))
    border = np.concatenate([px[0], px[-1], px[:, 0], px[:, -1]]).astype(np.int16)
    ground = np.median(border, 0)
    plain = np.abs(px.astype(np.int16) - ground).max(-1) <= 40
    yy, xx = np.mgrid[:px.shape[0], :px.shape[1]].astype(np.float32)
    # the legs' skin, and the suit above it: the whole of what is bent
    legs, near = drawn_skin & ~plain, np.zeros(plain.shape, bool)
    for bone, (i, j) in BONES.items():
        near |= _away(xx, yy, points[i], points[j])[0] < 1.3 * WIDE[bone.split()[1]] * trunk
    lab = cv2.cvtColor(px, cv2.COLOR_RGB2LAB).astype(np.int16)
    suit = (abs(lab[..., 1] - 128) < 6) & (abs(lab[..., 2] - 128) < 6) & (lab[..., 0] > 70) & (lab[..., 0] < 175) & near
    suit = cv2.morphologyEx(np.uint8(suit), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    count, labels = cv2.connectedComponents(np.uint8(suit))
    middle = np.zeros(plain.shape, np.uint8)
    cv2.line(middle, *(tuple(int(v) for v in points[i]) for i in (11, 12)), 1, max(3, int(0.1 * trunk)))
    suit &= np.isin(labels, np.unique(labels[(middle > 0) & suit]))
    body = cv2.morphologyEx(np.uint8(legs | suit), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0
    # (a find of long hair takes in the leg before it)
    over = cv2.morphologyEx(np.uint8(legs), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    over[:int(points[[11, 12], 1].min())] = False
    own = own & ~_grown(over, max(2, 2 * small + 1))
    layer = _grown(body, max(2, small)) & (~plain | _grown(body, 1)) & ~own
    _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(~layer))
    layer |= np.isin(labels, np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < 0.01 * trunk ** 2))  # a small thing's place on a leg
    x, y, moved = _pull(plain.shape, points, trunk, by)
    new = cv2.remap(px.astype(np.float32), x, y, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    share = cv2.remap(cv2.GaussianBlur(np.float32(layer), (0, 0), 0.7), x, y, cv2.INTER_LINEAR)
    share[own & ~_grown(layer, 1)] = 0
    hole = _grown(layer, 3) & ~own
    moved = _grown(moved > 0.3, 2)
    # what stood behind the leg: the plain ground where that lies beside it, else what goes on from there
    behind = cv2.inpaint(px, np.uint8(hole & moved), 5, cv2.INPAINT_TELEA)
    ring, soft = _grown(hole, 6) & ~hole, 0.05 * trunk
    beside = cv2.GaussianBlur(np.float32(plain & ring), (0, 0), soft) / np.maximum(cv2.GaussianBlur(np.float32(ring), (0, 0), soft), 1e-6)
    behind[hole & (beside > 0.5)] = ground
    out = behind * (1 - share[..., None]) + new * share[..., None]
    changed = moved & (hole | (share > 0))
    return np.where(changed[..., None], np.uint8(np.clip(np.rint(out), 0, 255)), px)


__all__ = ["SKIN", "changes", "readable", "reshaped"]
