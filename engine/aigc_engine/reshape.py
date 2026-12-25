"""Height, in editing a picture: no edit model changes a person's height, so the person is stretched or squeezed vertically.

The feet stay where they are, the head moves without changing shape, the legs take 70% of the change and the torso
30%. Where a shorter person no longer covers the old one, the background is filled from around it; that band is
returned so an edit model can redraw only it."""

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .matte import BAND, refine

# Largest change of height, as a share of the person's height from the top of the head to the feet.
LIMIT = 0.15
LEGS = 0.7
# Chest smaller (−1…−3): no edit model makes a breast smaller (measured), so it is pulled in like a liquify tool would,
# by these shares within a circle about each breast.
CHEST = {1: 0.15, 2: 0.3, 3: 0.45}


@dataclass
class Reshaped:
    image: Image.Image
    bare: Image.Image | None  # L: 255 where the old person showed and the background was filled in; None when taller


def _row(joints, *names, pick=np.mean):
    rows = [joints[name][1] for name in names if name in joints]
    if not rows:
        raise ValueError(f"The person's {' or '.join(names)} was not found.")
    return float(pick(rows))


def smaller_chest(pixels, joints, level):
    """`pixels` with the breasts of the person facing the camera pulled in by `level` (1…3). Where they are is told
    from the shoulders: below them by about half their width, either side of the middle."""
    left, right = joints.get("left_shoulder_1_joint"), joints.get("right_shoulder_1_joint")
    if not left or not right:
        raise ValueError("The person's shoulders were not found.")
    span = abs(left[0] - right[0])
    if span < 8:
        raise ValueError("The person is not facing the camera.")
    mx, my = (left[0] + right[0]) / 2, (left[1] + right[1]) / 2
    reach, pull = 0.5 * span, CHEST[level]
    height, width = pixels.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    map_x, map_y = xx.copy(), yy.copy()
    for cx, cy in ((mx - 0.23 * span, my + 0.55 * span), (mx + 0.23 * span, my + 0.55 * span)):
        dx, dy = xx - cx, yy - cy
        d = np.sqrt(dx * dx + dy * dy) / reach
        f = np.where(d < 1, (1 - d * d) ** 2, 0).astype(np.float32) * pull
        map_x += dx * f
        map_y += dy * f
    return cv2.remap(pixels, map_x, map_y, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)


def body_skin(pixels, skin, face, match=True, shift=0.0):
    """Body skin tone: `pixels` with the skin outside the face (`skin` minus `face`, L masks the picture's size) brought
    to the face's tone (`match`), then all the skin, the face's too, `shift` (−5…5) lighter or darker, so the whole
    person stays one tone. Medians, so eyes and lips barely count.

    Only skin changes: the masks' outline is put on the picture's own edge first (`matte.refine`), and a pixel on it
    changes by its share of skin. Either change is a curve, not an offset: what is much darker or much lighter than
    the skin changes less (`_lift`). An offset through the mask, feathered across its outline, lifted the dark
    background beside the skin as much as the skin: a light line along an arm."""
    height, width = pixels.shape[:2]
    skin = np.asarray(skin.convert("L").resize((width, height), Image.BILINEAR)) > 127
    face = np.asarray(face.convert("L").resize((width, height), Image.BILINEAR)) > 127
    side = max(3, int(round(0.02 * max(width, height))) | 1)
    near_face = cv2.dilate(face.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))) > 0
    body = skin & ~near_face
    if body.sum() < 64:
        raise ValueError("No skin was found outside the face.")
    if not match and not shift:
        return pixels
    source = face & skin
    if match:
        if source.sum() < 64:
            source = face
        if source.sum() < 64:
            raise ValueError("No face was found.")
        core = cv2.erode(source.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        source = core if core.sum() >= 64 else source
    # Worked out in the box around the skin only: a person is a part of a large photo.
    band = max(3, round(BAND * max(width, height)))
    x, y, w, h = cv2.boundingRect((skin | face).astype(np.uint8))
    box = (slice(max(0, y - 2 * band), y + h + 2 * band), slice(max(0, x - 2 * band), x + w + 2 * band))
    own, skin, face, near_face, body, source = (a[box] for a in (pixels, skin, face, near_face, body, source))
    lab = cv2.cvtColor(own.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)  # L 0…100
    lightness = lab[..., 0].copy()
    on_skin = refine(skin | face, own, band)
    changed = np.zeros(skin.shape, bool)
    if match:
        # The body ends at the face without an edge in the picture to end on: feathered there.
        on_body = on_skin * cv2.GaussianBlur((~near_face).astype(np.float32), (0, 0), max(1.5, side / 6))
        # Lightness all the way; colour half way, since blush and make-up redden a face's median. What is not of
        # the skin's lightness gets less of both (`_lift`): a black strap across a tanned shoulder stays black.
        have = float(np.median(lightness[body]))
        part = _lift(lightness, have, 1.0) * on_body
        for c, weight in ((0, 1.0), (1, 0.5), (2, 0.5)):
            lab[..., c] += weight * float(np.median(lab[..., c][source]) - np.median(lab[..., c][body])) * part
        changed |= on_body > 0
    if shift:
        # The face too: its lips and eyes go a little lighter or darker with it, as they would in another light.
        lab[..., 0] += _lift(lab[..., 0], float(np.median(lab[..., 0][skin | face])), shift * 3.0) * on_skin
        changed |= on_skin > 0
    np.clip(lab[..., 0], 0, 100, out=lab[..., 0])
    np.clip(lab[..., 1:], -127, 127, out=lab[..., 1:])
    recoloured = np.rint(np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1) * 255).astype(np.uint8)
    out = pixels.copy()
    out[box] = np.where(changed[..., None], recoloured, own)  # where nothing was asked, the picture's own bytes
    return out


def _lift(lightness, middle, by):
    """How much lighter (L* units, darker when negative) each place of `lightness` (L*, 0…100) becomes when skin of
    lightness `middle` becomes `by` lighter: all of `by` around `middle`, less the darker a place is and none at
    black, less the lighter it is and none at white. As a curve in a photo editor moves the midtones and holds the
    black and the white point: what is nearly black (a strand of hair across the skin, the background in an edge
    pixel) stays so, and what is nearly white (a strap, a highlight, a white wall) does not go grey when the skin
    goes darker."""
    low = 0.6 * min(max(middle, 30.0), 75.0)
    high = 100.0 - 0.4 * (100.0 - min(max(middle, 30.0), 90.0))
    return by * np.clip(np.minimum(lightness / low, (100.0 - lightness) / (100.0 - high)), 0, 1)


def attached(person, pieces, neck, top, foot):
    """The parts of `pieces` (L masks, 0…1 floats) that go with the head: each blob above the neck that sits over the
    head's columns and no more than a fifth of the person's height above its top, such as a halo."""
    head = person[: int(neck)] > 0.5
    columns = np.where(head.any(axis=0))[0]
    out = np.zeros_like(person)
    if not len(columns):
        return out
    left, right = columns.min(), columns.max()
    reach = top - 0.2 * (foot - top)
    for piece in pieces:
        count, labels, stats, _ = cv2.connectedComponentsWithStats((piece > 0.5).astype(np.uint8))
        for i in range(1, count):
            x, y, w, h = stats[i, :4]
            if y + h <= neck and y >= reach and x <= right and x + w - 1 >= left:
                out = np.maximum(out, np.where(labels == i, piece, 0))
    if out.any():
        # A halo glows: its glow, which the mask leaves out, goes with it, or it stays behind as a blur.
        side = max(9, int(round(0.03 * max(person.shape))) | 1)
        out = cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side)))
        out[int(neck):] = 0
    return out


def reshape(image, mask, joints, scale, chest=0, skin=None, pieces=(), fill=None):
    """`image` with the person in `mask` (L, 255 on the person) `scale` taller (> 0) or shorter (< 0), with the
    breasts `chest` levels smaller (0…3), and with the body's skin recoloured by `skin` (`body_skin`'s arguments).
    `pieces` (L masks) may hold things that go with the head, such as a halo: those that do move with it (`attached`).
    `fill(pixels, mask)` fills the place a shorter person left (LaMa, `aigc_engine.lama`); without it, a smooth fill
    that the edit model is asked to repair.

    `joints` maps Vision body-pose joint names to [x, y] in the image's pixels, y from the top."""
    if not -LIMIT <= scale <= LIMIT:
        raise ValueError(f"Expected a scale from {-LIMIT} to {LIMIT}.")
    if chest not in (0, *CHEST):
        raise ValueError("Expected a chest level from 0 to 3.")
    pixels = np.asarray(image.convert("RGB"))
    if skin is not None:
        pixels = body_skin(pixels, **skin)
    if chest:
        pixels = smaller_chest(pixels, joints, chest)
    if scale == 0:
        return Reshaped(Image.fromarray(pixels), None)
    height, width = pixels.shape[:2]
    person = np.asarray(mask.convert("L").resize((width, height), Image.BILINEAR), dtype=np.float32) / 255
    rows = np.where(person.max(axis=1) > 0.5)[0]
    if not len(rows):
        raise ValueError("No person was found.")
    neck = _row(joints, "neck_1_joint")
    hip = _row(joints, "left_upLeg_joint", "right_upLeg_joint", "root")
    foot = _row(joints, "left_foot_joint", "right_foot_joint", pick=max)
    top = float(rows.min())
    if not top < neck < hip < foot:
        raise ValueError("The person is not standing upright.")
    for piece in pieces:
        found = np.asarray(piece.convert("L").resize((width, height), Image.BILINEAR), dtype=np.float32) / 255
        person = np.maximum(person, attached(person, [found], neck, top, foot))
    change = scale * (foot - top)
    source = np.array([0, neck, hip, foot, height], np.float32)
    target = np.array([-change, neck - change, hip - LEGS * change, foot, height], np.float32)
    if not (np.diff(target) > 0).all():
        raise ValueError("The person is not standing upright.")
    # For each output row, the row it comes from.
    from_row = np.interp(np.arange(height, dtype=np.float32), target, source).astype(np.float32)
    map_y = np.repeat(from_row[:, None], width, axis=1)
    map_x = np.repeat(np.arange(width, dtype=np.float32)[None, :], height, axis=0)
    moved = cv2.remap(pixels, map_x, map_y, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    moved_person = cv2.remap(person, map_x, map_y, cv2.INTER_LINEAR, borderValue=0)
    alpha = cv2.GaussianBlur(np.clip(moved_person, 0, 1), (0, 0), 1.5)[..., None]
    if change >= 0:
        background, bare = pixels, None
    else:
        # Loose strands of hair are faint in the person mask: everything the mask touches at all, and a margin of
        # about 1.5% of the picture around it, counts as the old person, so no ghost of the old hair stays behind.
        side = max(9, int(round(0.015 * max(width, height))) | 1)
        grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
        # The background is filled from around the whole old person, so none of the person bleeds into the fill.
        old = cv2.dilate((person > 0.05).astype(np.uint8) * 255, grow)
        background = (fill(np.ascontiguousarray(pixels), old) if fill is not None
                      else cv2.inpaint(np.ascontiguousarray(pixels), old, 9, cv2.INPAINT_TELEA))
        uncovered = cv2.dilate(((old > 0) & (moved_person < 0.7)).astype(np.uint8) * 255, grow)
        bare = Image.fromarray(uncovered)
    out = (moved * alpha + background * (1 - alpha)).round().astype(np.uint8)
    return Reshaped(Image.fromarray(out), bare)



# A part of the person mask counts as a person of its own from this share of the largest one's area; smaller parts
# (a hand, a bag strap cut off by the mask) go with the person whose box they are in.
OWN = 0.15


def people(mask):
    """Each person in `mask` (H, W floats 0..1, everyone in one mask) as their own mask of the same shape, the largest
    first: the mask's separate parts, each small part joined to the person whose box (grown by a tenth) holds it. People
    who touch stay one. However the picture is laid out (one photo, a collage, a poster), this tells them apart."""
    count, labels, stats, centres = cv2.connectedComponentsWithStats((mask > 0.5).astype(np.uint8), connectivity=8)
    if count <= 1:
        return []
    areas = stats[1:, cv2.CC_STAT_AREA]
    big = [i + 1 for i in np.argsort(-areas) if areas[i] >= OWN * areas.max()]
    owner = {i: i for i in big}
    for i in range(1, count):
        if i in owner:
            continue
        cx, cy = centres[i]
        for j in big:
            x, y, w, h = stats[j, :4]
            if x - 0.1 * w <= cx <= x + 1.1 * w and y - 0.1 * h <= cy <= y + 1.1 * h:
                owner[i] = j
                break
    # Soft edges (loose hair) go with the part they fringe.
    near = cv2.dilate(labels.astype(np.uint16), np.ones((5, 5), np.uint8)) if count < 65536 else labels
    out = []
    for j in big:
        parts = [i for i, o in owner.items() if o == j]
        own = np.isin(labels, parts) | ((labels == 0) & np.isin(near, parts))
        out.append(np.where(own, mask, 0).astype(np.float32))
    return out


def _box(person, width, height, grow=0.25):
    """The box (left, top, right, bottom) around `person`, grown by `grow` of its size each way (more above, where a
    taller head goes), within the picture."""
    rows, cols = np.where(person > 0.5)
    top, bottom, left, right = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    w, h = right - left, bottom - top
    return (max(0, int(left - grow * w)), max(0, int(top - (grow + LIMIT) * h)), min(width, int(right + grow * w)),
            min(height, int(bottom + 0.1 * h)))


def _own_joints(joints, person, box):
    """The joints of `person` (the box's floats 0..1) in the box's pixels: `joints` where their neck is on this person
    and their hips and a foot are in the box; else placed by the person's outline as the app does for a picture without
    a pose: the feet at its bottom, the neck a fifth and the hips half of the way down."""
    left, top, right, bottom = box
    on = person > 0.5
    reach = cv2.dilate(on.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0

    def at(*names):
        for name in names:
            if name in joints:
                x, y = joints[name][0] - left, joints[name][1] - top
                if 0 <= x < right - left and 0 <= y < bottom - top:
                    return int(x), int(y)
        return None

    neck = at("neck_1_joint")
    if neck and reach[neck[1], neck[0]] and at("left_upLeg_joint", "right_upLeg_joint", "root") and at(
            "left_foot_joint", "right_foot_joint"):
        return {name: [p[0] - left, p[1] - top, *p[2:]] for name, p in joints.items()}
    rows = np.where(on.any(axis=1))[0]
    first, last = float(rows[0]), float(rows[-1])
    x, span = float(np.where(on)[1].mean()), last - first
    return {"neck_1_joint": [x, first + 0.2 * span], "root": [x, first + 0.5 * span], "left_foot_joint": [x, last]}


def reshape_each(image, mask, joints, scale, chest=0, skin=None, pieces=(), fill=None):
    """`reshape` of each person in `mask` on their own (`people`), each by their own joints (`_own_joints`) within a box
    around them: reshaped as one, several people (a collage of photos of the same person, a group apart) would all be
    stretched by one person's joints and by the height from the top one's head to the lowest one's feet, leaving their
    old outlines behind. One person is reshaped as before."""
    image = image.convert("RGB")
    width, height = image.size
    person = np.asarray(mask.convert("L").resize(image.size, Image.BILINEAR), dtype=np.float32) / 255
    found = people(person)
    if len(found) <= 1:
        return reshape(image, mask, joints, scale, chest, skin, pieces, fill)
    out = image
    bare = np.zeros((height, width), np.uint8)
    shoulders = ("left_shoulder_1_joint", "right_shoulder_1_joint")
    as_array = lambda m: np.asarray(m.convert("L").resize(image.size, Image.BILINEAR))
    skin_masks = skin and (as_array(skin["skin"]), as_array(skin["face"]))
    piece_masks = [as_array(p) for p in pieces]
    done, failures = False, []
    for own_person in found:
        box = _box(own_person, width, height)
        left, top, right, bottom = box
        crop = own_person[top:bottom, left:right]
        own = _own_joints(joints, crop, box)
        own_chest = chest if all(name in own and 0 <= own[name][1] < bottom - top and 0 <= own[name][0] < right - left
                                 for name in shoulders) else 0
        own_skin = None
        if skin_masks:
            # Only this person's skin: a neighbour in the box is recoloured by their own face.
            near = cv2.dilate((crop > 0.05).astype(np.uint8), np.ones((15, 15), np.uint8))
            body, face = (m[top:bottom, left:right] * near for m in skin_masks)
            if np.count_nonzero(face > 127) >= 64:
                own_skin = dict(skin, skin=Image.fromarray(body), face=Image.fromarray(face))
        if not (scale or own_chest or own_skin):
            continue
        try:
            result = reshape(out.crop(box), Image.fromarray((crop * 255).round().astype(np.uint8)), own, scale,
                             own_chest, own_skin, [Image.fromarray(p[top:bottom, left:right]) for p in piece_masks],
                             fill)
        except ValueError as exc:
            failures.append(exc)
            continue
        out = out.copy()
        out.paste(result.image, box[:2])
        if result.bare is not None:
            bare[top:bottom, left:right] = np.maximum(bare[top:bottom, left:right], np.asarray(result.bare))
        done = True
    if not done:
        raise failures[0] if failures else ValueError("No person was found.")
    return Reshaped(out, Image.fromarray(bare) if scale < 0 else None)
