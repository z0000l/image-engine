"""Where a figure's body is under what it wears, drawn from the 17 body keypoints of a pose model (COCO order): the
limbs as tapered bands, the trunk as a polygon. What the segmenter finds as "arm" or "torso" follows the clothing (a
puff sleeve is found as the arm); the keypoints follow the joints.

Widths are shares of the trunk's length (shoulder line to hip line), measured on a hand-marked figure, times a build:
the arms close to their own width, so that sleeves and frills stay outside; trunk and legs wider, so that a new outfit
has room.
"""

import cv2
import numpy as np

LEAST = 0.3   # a keypoint less sure than this is not used
NOSE, EARS, SHOULDERS, ELBOWS, WRISTS = 0, (3, 4), (5, 6), (7, 8), (9, 10)
HIPS, KNEES, ANKLES = (11, 12), (13, 14), (15, 16)
# (width at the start, width at the end), shares of the figure's scale (`scale_of`)
UPPER_ARM, FOREARM, NECK, THIGH, CALF = (0.126, 0.104), (0.104, 0.075), (0.11, 0.126), (0.212, 0.138), (0.132, 0.078)
# The trunk's half widths: at the shoulders and at the waist as shares of the shoulder span, at the hips of the hip
# span (the hip joints lie inside the pelvis); the waist and the hips at these shares of the way down, the crotch past it.
SHOULDER_HALF, WAIST_HALF, HIP_HALF = 0.52, 0.31, 0.66
WAIST_AT, HIPS_AT, CROTCH_AT = 0.6, 0.92, 1.05
# A figure seen from the side has no shoulder span: the trunk is never narrower than its depth, these shares of the
# figure's scale (half widths at the shoulders and hips, and at the waist).
SIDE_HALF, SIDE_WAIST_HALF = 0.18, 0.14
# The shoulder span over the trunk's length on the hand-marked figure, seen from the front: a trunk leaning towards
# the viewer is shorter than that, and the limbs' widths then go by the shoulders.
SPAN_SHARE = 0.66
BUILD, ARMS = 1.3, 1.05
# A hand this near a wrist, a foot this near an ankle (from the keypoint to the nearest point of the find, shares of
# the figure's scale) belong to that limb.
HAND_REACH, FOOT_REACH = 0.3, 0.3


def _keys(points, scores):
    return np.asarray(points, np.float32).reshape(17, 2), np.asarray(scores, np.float32).reshape(17)


def trunk_length(points, scores):
    """The distance from the shoulder line to the hip line, or None when a shoulder or a hip is not found."""
    points, scores = _keys(points, scores)
    if not all(scores[i] >= LEAST for i in (*SHOULDERS, *HIPS)):  # (a NaN is not found either)
        return None
    length = float(np.linalg.norm(points[list(HIPS)].mean(0) - points[list(SHOULDERS)].mean(0)))
    return length if length >= 8 else None


def scale_of(points, scores):
    """The figure's scale, what the limbs' widths and the reaches are shares of: the trunk's length, or what the
    shoulder span says it is when the trunk is foreshortened. None when a shoulder or a hip is not found."""
    length = trunk_length(points, scores)
    if length is None:
        return None
    points, _ = _keys(points, scores)
    return max(length, float(np.linalg.norm(points[SHOULDERS[0]] - points[SHOULDERS[1]])) / SPAN_SHARE)


def near(mask, at, reach, alone=False):
    """For each of the points `at` (n, 2 as x, y; None for one not to match) the blob of `mask` (bool array) whose
    nearest pixel lies within `reach` of it, nearest pairs first: (blobs, centres), each of n entries, a bool array
    and its centre (x, y), or None. `alone`: a blob goes to one point only (two ankles never share a foot)."""
    count, labels, _, centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    pairs = []
    for label in range(1, count):
        ys, xs = np.nonzero(labels == label)
        spots = np.stack([xs, ys], 1).astype(np.float32)
        for index, point in enumerate(at):
            if point is not None:
                far = float(np.linalg.norm(spots - np.asarray(point, np.float32), axis=1).min())
                if far <= reach:
                    pairs.append((far, index, label))
    blobs, middles, taken = [None] * len(at), [None] * len(at), set()
    for _, index, label in sorted(pairs):
        if blobs[index] is None and not (alone and label in taken):
            blobs[index], middles[index] = labels == label, centres[label].astype(np.float32)
            taken.add(label)
    return blobs, middles


def outline(shape, points, scores, hands=None, feet=None, build=BUILD, arms=ARMS):
    """The body as a bool array of `shape` (rows, columns), or None when shoulders or hips are not found. `points`
    (17, 2) x, y and `scores` (17,) from the pose model; `hands`, `feet` (bool arrays, or None): the hands and feet as
    found in the picture. A wrist near a hand is moved to it (wrists are the least sure of the keypoints), and a leg
    goes on from its ankle to the foot near it (the ankle keypoint lies above a shoe)."""
    scale = scale_of(points, scores)
    if scale is None:
        return None
    points, scores = _keys(points, scores)
    ok = scores >= LEAST
    mask = np.zeros(shape, np.uint8)

    def band(a, b, widths, by):
        steps = max(2, int(np.ceil(float(np.linalg.norm(b - a)) / max(1.0, min(widths) * scale * by / 4))))
        for t in np.linspace(0, 1, steps + 1):
            x, y = a + (b - a) * t
            cv2.circle(mask, (round(float(x)), round(float(y))),
                       max(1, round((widths[0] + (widths[1] - widths[0]) * t) * scale * by / 2)), 1, -1)

    def found(at, mask, reach, alone):
        if mask is None:
            return [None] * len(at)
        return near(mask, [points[i] if ok[i] else None for i in at], reach * scale, alone)[1]

    for shoulder, elbow, wrist, hand in zip(SHOULDERS, ELBOWS, WRISTS, found(WRISTS, hands, HAND_REACH, False)):
        end = hand if hand is not None else points[wrist]
        if ok[shoulder] and ok[elbow]:
            band(points[shoulder], points[elbow], UPPER_ARM, arms)
            if ok[wrist]:
                band(points[elbow], end, FOREARM, arms)
        elif ok[shoulder] and ok[wrist]:  # the elbow under a cape: the arm still joins its hand to its shoulder
            band(points[shoulder], end, (UPPER_ARM[0], FOREARM[1]), arms)
    top, bottom = points[list(SHOULDERS)].mean(0), points[list(HIPS)].mean(0)
    # The neck runs from between the ears; from the nose when an ear is not seen (the nose lies before the neck in
    # a face seen from the side).
    if ok[EARS[0]] and ok[EARS[1]]:
        band(points[list(EARS)].mean(0), top, NECK, arms)
    elif ok[NOSE]:
        band(points[NOSE], top, NECK, arms)
    for hip, knee, ankle, foot in zip(HIPS, KNEES, ANKLES, found(ANKLES, feet, FOOT_REACH, True)):
        if ok[knee]:
            band(points[hip], points[knee], THIGH, build)
            if ok[ankle]:
                band(points[knee], points[ankle], CALF, build)
        elif ok[ankle]:
            band(points[hip], points[ankle], (THIGH[0], CALF[1]), build)
        if foot is not None:
            band(points[ankle], foot, (CALF[1], CALF[1]), build)
    down = bottom - top
    span = float(np.linalg.norm(points[SHOULDERS[0]] - points[SHOULDERS[1]]))
    hips = float(np.linalg.norm(points[HIPS[0]] - points[HIPS[1]]))
    # Widths are laid square to the trunk's axis, not along the shoulder line: with one shoulder raised the hips
    # would otherwise shear away from their joints.
    square = np.array([-down[1], down[0]], np.float32) / max(float(np.linalg.norm(down)), 1e-6)

    def at(share, half):
        centre = top + down * share
        return [centre - square * half * build, centre + square * half * build]

    (a, b), (c, d), (e, f) = (at(0, max(SHOULDER_HALF * span, SIDE_HALF * scale)),
                              at(WAIST_AT, max(WAIST_HALF * span, SIDE_WAIST_HALF * scale)),
                              at(HIPS_AT, max(HIP_HALF * hips, SIDE_HALF * scale)))
    polygon = np.array([a, b, d, f, top + down * CROTCH_AT, e, c], np.float32)
    cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 1)
    return mask > 0
