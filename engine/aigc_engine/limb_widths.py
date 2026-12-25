"""Widths of bare limbs across their bones, by the face's own skin colour."""
import cv2
import numpy as np

BONES = {"upper arm L": (5, 7), "upper arm R": (6, 8), "forearm L": (7, 9), "forearm R": (8, 10),
         "thigh L": (11, 13), "thigh R": (12, 14), "calf L": (13, 15), "calf R": (14, 16)}
SHARES = (0.3, 0.4, 0.5, 0.6, 0.7)
SURE = 0.45
WALL = 160  # an outline is darker than this (LAB, 0 to 255), skin in the shade is not
WARM = 0.8  # the share of a run that is skin
LINE = 14   # an outline is this much darker than what lies beside it
# how a limb's width runs along its bone, against its middle, at `SHARES`
SHAPE = {"upper arm": (1.01, 1.0, 1.0, 0.99, 0.95), "forearm": (1.17, 1.10, 1.0, 0.92, 0.83),
         "thigh": (1.10, 1.07, 1.0, 0.93, 0.84), "calf": (1.10, 1.09, 1.0, 0.88, 0.77)}  # medians of 42 official stills
EVEN, PLACES_LEAST = 0.15, 3  # a width this near the kind's shape is the limb's; the places it must show at


LEG_TRUNK = 0.605  # a trunk's length against a leg's, hip to knee to ankle: the median of the stills


def leg_length(points, scores):
    """The longer leg, hip to knee to ankle (a leg seen at an angle is shorter), None when no leg's joints are sure."""
    points = np.asarray(points, np.float32)
    long = [float(np.linalg.norm(points[a] - points[k]) + np.linalg.norm(points[k] - points[h]))
            for h, k, a in ((11, 13, 15), (12, 14, 16)) if min(scores[h], scores[k], scores[a]) >= SURE]
    return max(long, default=None)





def skin(pixels, points=None):
    """Lit or shaded skin: this art's skin is nearly white (chroma about 4) but always a little warm, where white cloth
    has no colour in the light and turns blue in the shade."""
    lab = cv2.cvtColor(cv2.GaussianBlur(pixels, (3, 3), 0), cv2.COLOR_RGB2LAB).astype(np.int16)
    light, red, yellow = lab[..., 0], lab[..., 1] - 128, lab[..., 2] - 128
    return (light > WALL) & (red >= 0) & (yellow >= 1) & (red + yellow >= 3) & (red < 36) & (yellow < 26)


def walls(pixels):
    """The drawn outlines, a limb's edges where two limbs touch: darker than what lies on both their sides."""
    light = cv2.cvtColor(pixels, cv2.COLOR_RGB2LAB)[..., 0]
    k = max(5, round(max(pixels.shape[:2]) * 0.006) | 1)
    hat = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return (hat > LINE) | (light < WALL)


def across(free, a, b, trunk, gap=0, warm=None, shares=None):
    """At each of `shares` (`SHARES`) along the bone a to b the run of `free` across it: (width, how far its middle lies off the
    bone along the side), None where there is none or it runs on. The widest of those near the bone counts (a crease
    or a fold's line may split it). `warm`: only runs that lie on it for `WARM` of their length."""
    along = b - a
    side = np.array([-along[1], along[0]], np.float32) / max(float(np.linalg.norm(along)), 1e-6)
    out, reach = [], int(trunk * 0.45)
    for share in SHARES if shares is None else shares:
        middle, best = a + along * share, None
        for off in np.linspace(-0.08, 0.08, 9) * trunk:
            ends, on = [], []
            for way in (1, -1):
                last, miss = 0, 0
                for step in range(reach):
                    x, y = np.round(middle + side * (off + way * step)).astype(int)
                    here = 0 <= y < free.shape[0] and 0 <= x < free.shape[1] and free[y, x]
                    if here:
                        last, miss = step, 0
                        on.append(True if warm is None else bool(warm[y, x]))
                    else:
                        miss += 1
                        if miss > gap:
                            break
                ends.append(last)
            width = ends[0] + ends[1] + 1
            if max(ends) >= reach - 1 or width < 0.05 * trunk or np.mean(on) < WARM:
                continue
            if best is None or width > best[0]:
                best = (float(width), float(off + (ends[0] - ends[1]) / 2))
        out.append(best)
    return out


def level(kind, rows):
    """(the limb's width at its middle, the places it was told from) by what `across` saw, None when too little of the
    limb shows or the widths do not run as a limb of the kind does (a hem, a hand, a second limb beside it)."""
    said = [(row[0] / share, i) for i, (row, share) in enumerate(zip(rows, SHAPE[kind])) if row]
    if len(said) < PLACES_LEAST:
        return None
    middle = float(np.median([v for v, _ in said]))
    good = [(v, i) for v, i in said if abs(v / middle - 1) <= EVEN]
    if len(good) < max(PLACES_LEAST, 0.7 * len(said)):
        return None
    return float(np.median([v for v, _ in good])), [i for _, i in good]


def limbs(pixels, body, points, scores, bare=None):
    """The limbs that show bare and their widths. `bare`: the skin a segmenter found (bool array of the picture's
    shape); without it, by colour. "width" is the width at the bone's middle (None: not seen), "at" the widths and
    offsets at `SHARES` it was told from."""
    line = walls(pixels)
    if bare is None:
        warm, free = skin(pixels, points) & body, body & ~line
    else:
        warm, free = None, bare & body & ~line
    trunk = float(np.linalg.norm(points[[5, 6]].mean(0) - points[[11, 12]].mean(0)))
    out = {"scores": scores.round(2).tolist(), "points": points.round(1).tolist(), "trunk": round(trunk, 1),
           "shoulders": round(float(np.linalg.norm(points[5] - points[6])), 1),
           "eyes": round(float(np.linalg.norm(points[1] - points[2])), 1), "limbs": {}}
    for bone, (a, b) in BONES.items():
        length = float(np.linalg.norm(points[b] - points[a]))
        if min(scores[a], scores[b]) < SURE or length < 0.25 * trunk:  # not found, or seen end on
            continue
        rows = across(free, points[a], points[b], trunk, 0, warm)
        said = level(bone[:-2], rows)
        out["limbs"][bone] = {"length": round(length, 1), "skin": [None if r is None else int(r[0]) for r in rows],
                              "at": [None if said is None or i not in said[1] else [round(v, 1) for v in rows[i]]
                                     for i in range(len(SHARES))],
                              "width": None if said is None else said[0]}
    return out
