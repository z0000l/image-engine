"""Change of pose, clothes, hair on one picture: the pose, the clothes and the hair of a figure on a flat ground drawn
anew, each by words of its own, one after another. Whatever none of them touches keeps the picture's very pixels.

The pose comes first (`pose_change`), so that clothes and hair are drawn with the arms where they will be. A pose that moves
more than the arms means that all of the picture is drawn again: then the clothes and the hair are changed on the picture as
it was, and that is drawn whole at the end.

Asked for a new picture (`portrait`), all of it is drawn at once by the words together, the face too: one drawing, no draft
and nothing laid back.

A long skirt or a cloak hides how she is built, and in other clothes she came out slimmer than she is. No words change that;
then she is drawn in a plain suit first (`_in_plain`), as she stands there, and the new clothes or the new picture from that,
her body held to it where the pose allows.

A client may lay pictures of its own over the face, the expressions of a game: `cover` is where they lie, `moves` where they
differ from each other. They go on lying there, so what was changed under them is told (`Changed.over`); hair before what
moves changes only its colour, by a table the client can apply to each of them (`Changed.tint`)."""

import re
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from . import grown_root, hair_clothes, pose_change, texts
from .figure_parts import BESIDE_LEAST, ON_HEAD, OWN, PHRASES, Figure, nearest, palette
from .hair_clothes import GLOVES, HEADWEAR, MOST, SECOND

PARTS = ("pose", "clothes", "hair")
# The drawings each takes at least: a draft and a place of it, one of all the clothes, a draft and one of all the hair.
LEAST = dict(pose=2, clothes=1, hair=2)
# So many drafts of a pose are made at most, when none of them is fit to go on from.
DRAFTS = 3
# Some of a skirt left on her by the segmenter's words for it, as a share of her: on eight drawings of her in the suit alone they
# found nothing, on seven that kept some of the skirt 0.22 and more.
LEFT, LEFT_MOST = ("skirt", "cloth"), 0.05
# The height of a standing figure of scale 1, for one whose joints are not found.
STANDING = 2300
# Her thighs and calves, between the joints. When less than this of them shows, what she wears hides how she is built: 0.18 under a
# skirt to the ankles, 0.67 to 0.99 on seven other pictures, in coats too.
LEGS, LEGS_SHOWN = ((11, 13), (13, 15), (12, 14), (14, 16)), 0.35
# `Changed.over`: other hair or clothes before the client's pictures, and such where an old arm was taken off them.
OTHER, OTHER_FOR_ARM = 255, 160
# `_frame`: a figure that stands is so many times as tall as her bones are long together (from between her eyes to between her
# shoulders, the trunk, a thigh and a calf), 1.19 to 1.35 on 40 pictures, and fills this much of the picture's height; one that is
# within this of the right height stays as it is.
TALL, FILLS, AS_HIGH = 1.26, 0.93, 1.1
# `_head`: what is looked at round her eyes, in lengths from there to between her shoulders: beside them, above and below.
HEAD_ROOM = 1.3, 1.5, 1.1
# `_as_built`: trunk, thigh and calf that are all larger for her head than they were, by this much and more together; no more than the
# second is put right. What lies above the first of these heights, in lengths from her eyes to between her shoulders, is her
# head; what lies below the second, from the shoulders on, her body.
LARGER, LARGER_MOST = 1.07, 1.3
CHIN, NECK = 0.55, 0.25
# `_face_place`: a face found on fewer pixels tells nothing; one that is so much larger or smaller, by its sides, is not the same
# thing; and one within this of the other's size is as large.
FACE_LEAST, FACE_APART, FACE_ALIKE = 400, 2.0, 1.12
# `_loose`: wings or a tail that hang in the air: a piece of the drawing of this share of it or more, mostly found as such, and most of it
# where the picture has them; a neck of so many pixels to each side of its middle, in a drawing of 750 across, joins nothing. `_joined`: what is drawn of a picture to join them, with so much of its height round the place, and how
# softly that is laid back, in pixels of a drawing.
LOOSE, MOSTLY, THREAD = 0.001, 0.5, 2
AROUND, SOFT = 0.12, 3
# How she holds her legs, in the languages a pose is likely written in.
# Chinese, Japanese, Korean, Thai, Vietnamese, English: sit, kneel, squat, lie, lean, ride, float, fly (but not a blown
# kiss), jump, run, kick, stand, legs, knees, feet.
POSTURE = re.compile(r"[\u5750\u8dea\u8e72\u8eba\u8db4\u5367\u81e5\u501a\u9760\u9a91\u9a0e\u98d8\u98c4\u6d6e\u8df3\u8dc3\u8e8d\u8dd1\u5954\u8d70\u8e22\u7ad9\u7acb\u817f\u811a\u8173\u819d\u8db3\u5ea7\u5bdd]|[\u98de\u98db](?!\u543b)|\u3059\u308f|\u3057\u3083\u304c|\uc549|\ubb34\ub98e|\ucabc\uadf8|\ub215|\ub204\uc6cc|\uc5ce\ub4dc|\uae30\ub300|\ub0a0\uc544|\uc810\ud504|\ub6f0|\ub2ec\ub9ac|\uac77|\uc11c\uc11c|\uc11c \uc788|\ub2e4\ub9ac|"
                     r"\u0e19\u0e31\u0e48\u0e07|\u0e04\u0e38\u0e01\u0e40\u0e02\u0e48\u0e32|\u0e19\u0e2d\u0e19|\u0e22\u0e37\u0e19|\u0e01\u0e23\u0e30\u0e42\u0e14\u0e14|\u0e27\u0e34\u0e48\u0e07|\u0e40\u0e14\u0e34\u0e19|\u0e1a\u0e34\u0e19|\u0e25\u0e2d\u0e22|\u0e1e\u0e34\u0e07|\u0e02\u0e35\u0e48|\u0e02\u0e32|\u0e40\u0e17\u0e49\u0e32|\b(?:ngồi|quỳ|nằm|đứng|nhảy|chạy|đi|bay|dựa|cưỡi|chân|"
                     r"(?:sitt?|kneel|squatt?|crouch|lean|float|jump|walk|stand|kick)(?:s|ing)?|(?:ly|rid|fly|runn)ing|lies?|rides?|fl(?:y|ies)|runs?|"
                     r"seated|legs?|knees?|foot|feet)\b", re.IGNORECASE)
# Of these, the ones by which she sits or lies, and by which she is on her feet.
# Sit, kneel, squat, lie, ride.
SEATED = re.compile(r"[\u5750\u8dea\u8e72\u8eba\u8db4\u5367\u81e5\u9a91\u9a0e]|\u3059\u308f|\u3057\u3083\u304c|\uc549|\ubb34\ub98e|\ucabc\uadf8|\ub215|\ub204\uc6cc|\uc5ce\ub4dc|\u0e19\u0e31\u0e48\u0e07|\u0e04\u0e38\u0e01\u0e40\u0e02\u0e48\u0e32|\u0e19\u0e2d\u0e19|\u0e02\u0e35\u0e48|\b(?:ngồi|quỳ|nằm|cưỡi|"
                    r"(?:sitt?|kneel|squatt?|crouch)(?:s|ing)?|(?:ly|rid)ing|lies?|rides?|seated)\b", re.IGNORECASE)
# Stand, walk, run, jump.
UPRIGHT = re.compile(r"[\u7ad9\u7acb\u8d70\u8dd1\u8df3]|\uc11c\uc11c|\uc11c \uc788|\uac77|\ub2ec\ub9ac|\ub6f0|\u0e22\u0e37\u0e19|\u0e40\u0e14\u0e34\u0e19|\u0e27\u0e34\u0e48\u0e07|\u0e01\u0e23\u0e30\u0e42\u0e14\u0e14|\b(?:đứng|đi|chạy|nhảy|(?:stand|walk|jump)(?:s|ing)?|runs?|"
                     r"running)\b", re.IGNORECASE)
# What grows on her, by the last word of its name ("demon horns", "fox tail"), and how the user may speak of it.
# Each with its Chinese, Japanese and Korean names. The Chinese word for "horn" also means "angle" and "corner", and the
# one for "ear" begins "earring", "headphones", "beside the ear" and the like: the look-arounds leave those out.
GROWN = {word: re.compile(named, re.IGNORECASE) for word, named in dict(
    horns=r"\bhorns?\b|(?<![\u76f4\u4e09\u516b\u5634\u773c\u6b7b\u89c6\u8863\u88d9\u8896\u5899\u8857\u68f1])\u89d2(?![\u5ea6\u843d\u5dfe\u8272])|\ubfd4|\u30c4\u30ce", wings=r"\bwings?\b|\u7fc5\u8180|\u7ffc|\ub0a0\uac1c|\u7fbd\u6839",
    tail=r"(?<!pony )(?<!twin )(?<!side )\btails?\b|\u5c3e\u5df4|\uaf2c\ub9ac|\u3057\u3063\u307d|\u5c3b\u5c3e",
    ears=r"\bears?\b|(?<!\u9732\u51fa)\u8033(?![\u73af\u6a5f\u673a\u9489\u9970\u98fe\u5760\u7f69\u9ea6\u585e\u5939\u540e\u5f8c\u8fb9\u4fa7\u9645\u65c1\u5782])|\uadc0(?!\uac78\uc774)").items()}


@dataclass
class Tools:
    """What a change works with."""

    # draw(number, count, prompt, picture, weights=None, extra=(), size=None): the drawing `number` of `count`, an image. `weights`:
    # how early each place of it is let go, a picture (L) of the drawing's size; None to draw all of it, at `size` or about a
    # megapixel. `extra`: a further picture the model sees. `another`: whether it is drawn from another seed, once more.
    draw: object
    find: object        # find(image, phrases): {phrase: where it is, bool}
    release: object     # release(): lets go of what `find` has loaded, which takes the room of what draws
    joints: object      # joints(image): (points, scores), or None


@dataclass
class Changed:
    image: Image.Image
    told: dict = field(default_factory=dict)    # by part, what was done
    over: Image.Image = None                    # on `cover`, L: OTHER, OTHER_FOR_ARM, `pose_change.ARM_BEFORE` and `ARM_OFF`
    tint: Image.Image = None                    # hair that changed only its colour (`told["hair"]["table"]`), L
    before: Image.Image = None                  # the picture before all of it was drawn again, when parts were changed on it first


def change(still, words, tools, cover=None, moves=None, body=""):
    """`still` with the parts `words` names ({part: what the user wrote}) changed; `cover` and `moves` are bool masks; `body` names
    what grows on her."""
    still = pose_change.on_even_ground(still)
    done, parts, made = Changed(still), [part for part in PARTS if part in words], 0

    def counted(rest):
        """`tools.draw` for one part, whose drawings come after `made` others and before at least `rest`."""
        most = [0]

        def draw(number, count, *args, **asked):
            most[0] = max(most[0], number)
            return tools.draw(made + number, made + count + rest, *args, **asked)
        return draw, most

    draft, whole = None, False
    for place, part in enumerate(parts):
        draw, most = counted(sum(LEAST[later] for later in parts[place + 1:]) + (whole and len(parts) > 1))
        if part == "pose":
            plan, draft = _moved(still, words[part], tools, draw, cover)
            whole = plan is None
            if plan is not None:
                done.image, done.over = plan.image, plan.over
                done.told[part] = dict(whole=False, arms=[side for side, on in zip(("left", "right"), plan.arms) if on], places=len(plan.places))
        else:
            plan = _made_anew(part, done.image, words[part], tools, draw, moves, _grows(words, body))
            done.told[part] = dict(whole=plan is None)
            if plan is None:
                done.image = pose_change.at_size(still, draw(1, 1, hair_clothes.whole_instruction(part, words[part]), done.image))
            else:
                done.image = plan.image
                if cover is not None:
                    there = plan.changed & (True if moves is None else ~moves)
                    _lay_over(done, (there if plan.steady is None else there | plan.steady) & cover)
                if part == "hair":
                    done.told[part]["table"] = None if plan.table is None else np.rint(plan.table).astype(int).tolist()
                    done.tint = plan.tint
        made += most[0]
    if whole:
        done.told = dict(pose=dict(whole=True), **done.told)
        if done.image is still:
            done.image = draft
        else:
            done.before = done.image
            draw, most = counted(0)
            done.image, *_ = _draft(done.before, words["pose"], tools, draw, 1)
            made += most[0]
    if limbs := _limbs(words, body):
        joined = _joined(still, done.image, limbs, tools, counted(0)[0])
        if joined is not None:
            done.image, there = joined
            if cover is not None:
                _lay_over(done, there & cover & (True if moves is None else ~moves))
    return done


def _limbs(words, body):
    """Which of `grown_root.WORDS` she has by `body`, the `words` not speaking of them."""
    names = [name.split()[-1].lower() for name in _grows(words, body)]
    return [limb for limb in grown_root.WORDS if limb in names]


def _joined(still, image, limbs, tools, draw):
    """`image`, a change of `still`, with her wings or her tail joined to her by one drawing more of only that place, and where it is
    (bool); None when they do not end in the air, or still do then. The old sleeve or coat was over where they grow out of her: beside
    what has changed, and what the picture still has as it was is not drawn again."""
    small = image.convert("RGB").resize(_size(image, MOST), Image.LANCZOS)
    try:
        loose = _loose(still, small, limbs, tools)
    finally:
        tools.release()
    if loose is None:
        return None
    said, shown, weights, grown, ends = loose
    # At the picture's own size, which has its very pixels but for what was laid in.
    laid = np.abs(np.asarray(shown).astype(np.int16) - np.asarray(small)).max(-1) > 0
    laid = np.asarray(Image.fromarray(np.uint8(laid) * 255).resize(image.size, Image.BILINEAR)).astype(np.float32)[..., None] / 255
    pixels = np.asarray(image.convert("RGB")).astype(np.float32)
    shown = pixels + laid * (np.asarray(shown.resize(image.size, Image.LANCZOS)) - pixels)
    back = grown_root.lost(still, image, grown)
    shown[back] = np.asarray(still.convert("RGB"))[back]
    changed = np.abs(np.asarray(still.convert("RGB")).astype(np.int16) - np.uint8(np.rint(pixels))).max(-1) > 3
    shown = Image.fromarray(np.uint8(np.rint(shown)))
    beside = cv2.distanceTransform(np.uint8(~changed), cv2.DIST_L2, 5) < grown_root.BAND * image.height
    weights = Image.fromarray(np.asarray(weights.resize(image.size, Image.BILINEAR)) * np.uint8(beside))
    there, most = np.asarray(weights) > 0, np.asarray(shown).copy()
    most[there] = 255 - pose_change.ground_of(pixels)
    if not there.any() or ends(Image.fromarray(most).resize(small.size, Image.LANCZOS)):   # whatever is drawn there
        return None
    ys, xs = np.nonzero(there)
    room = round(AROUND * image.height)
    box = max(0, xs.min() - room), max(0, ys.min() - room), min(image.width, xs.max() + room), min(image.height, ys.max() + room)
    box = tuple(int(side) for side in box)
    size = _size(shown.crop(box), pose_change.PIXELS)
    drawing = draw(1, 1, said, shown.crop(box).resize(size, Image.LANCZOS), weights.crop(box).resize(size, Image.BILINEAR))
    drawing = _on_ground(pose_change.enlarged(drawing.convert("RGB"), (box[2] - box[0], box[3] - box[1])), pose_change.ground_of(pixels))
    soft = cv2.GaussianBlur(np.float32(cv2.dilate(np.uint8(there), np.ones((3, 3)), iterations=SOFT)), (0, 0), SOFT)[..., None]
    out = np.asarray(shown).astype(np.float32)
    at = np.s_[box[1]:box[3], box[0]:box[2]]
    out[at] += soft[at] * (drawing - out[at])
    out = Image.fromarray(np.uint8(np.clip(np.rint(out), 0, 255)))
    return None if ends(out.resize(small.size, Image.LANCZOS)) else (out, soft[..., 0] > 0)


def _on_ground(picture, ground):
    """The pixels of `picture` with its ground, which a drawing never quite meets, turned into `ground`."""
    pixels = np.asarray(picture).astype(np.float32)
    off = ground - pose_change.ground_of(pixels)
    return pixels + (1 - pose_change.figure_share(pixels, ground - off))[..., None] * off


def portrait(still, words, tools, body=""):
    """A new picture of the character of `still` as all the `words` say, her face drawn too; `body` names what grows on her.
    `told["face"]`: how the picture is laid so that her face is where `still` has it (`_face_place`)."""
    joints, pose = tools.joints(still), words.get("pose", "")
    try:
        sat = "pose" in words and _sits_on_her_weapon(still, joints, tools)
        plain = "clothes" in words and _hides_her(still, joints, tools)
    finally:
        tools.release()
    stands = pose and not SEATED.search(pose) and (sat or UPRIGHT.search(pose) or not _off_her_feet(joints))
    frame = stands and _frame(still, joints) or (0, 0, *still.size)
    seen, size = _framed(still, frame), None
    size = _size(seen, MOST)
    suited, _, made = _in_plain(still, tools.draw, tools) if plain else (None, None, 0)
    # What the frame cuts off of a weapon she is to hold is shown beside it.
    cut = seen is not still and pose_change.ARMED.search(" ".join(words.values()))
    said, shown, held = portrait_instruction(words, body, sat, suited is not None, bool(cut)), seen, None
    if suited is not None:
        try:
            shown, held = _over_her(_framed(suited, frame).resize(size, Image.LANCZOS), words, tools, not _off_her_feet(joints), _grows(words, body))
        finally:
            tools.release()
    image = tools.draw(made + 1, made + 1, said, shown, held, [still] if cut else (), size=size)
    if limbs := _limbs(words, body):
        try:
            loose = _loose(seen, image, limbs, tools)
        finally:
            tools.release()
        if loose is not None:
            image = tools.draw(made + 2, made + 2, *loose[:3])
    drawn = pose_change.at_size(seen, image)
    try:
        heads = [_head(picture, tools) for picture in (still, drawn)]
        if stands and _off_her_feet(joints):
            drawn, frame, heads[1] = _as_built(drawn, frame, joints, tools.joints(drawn), heads)
        image, by, at = _back(still, drawn, frame)
        if heads[1] is not None:
            heads[1] = heads[1][0] * by + at, heads[1][1] * by
        place = _face_place(still, image, tools, heads)
    finally:
        tools.release()
    return Changed(image, dict({part: dict(whole=True) for part in PARTS if part in words}, face=place))


def _frame(still, joints):
    """The part of `still` that a picture of her standing takes up: left, top, right, bottom, which may lie outside it. The model
    keeps the size of her head and lets the figure fill the height: one who sits below her upright rifle came out a quarter too
    tall. None when `still` is about that high, or her `joints` do not tell."""
    if joints is None or min(joints[1][i] for i in (1, 2, *range(5, 7), *range(11, 17))) < pose_change.SURE / 2:
        return None
    points = joints[0]
    eyes, shoulders, hips = (points[list(pair)].mean(0) for pair in ((1, 2), pose_change.SHOULDERS, pose_change.HIPS))
    neck, trunk = float(np.linalg.norm(eyes - shoulders)), float(np.linalg.norm(shoulders - hips))
    crown, sole = _ends(still, eyes, points[[15, 16]], neck)
    if _off_her_feet(joints):   # a bone that points at whoever looks is short: the longer one of the two tells
        thigh, calf = (max(float(np.linalg.norm(points[a] - points[b])) for a, b in LEGS[first::2]) for first in (0, 1))
        height = TALL * (neck + trunk + thigh + calf) / FILLS
    else:
        height = (sole - crown) / FILLS
    if 1 / AS_HIGH < still.height / height < AS_HIGH:
        return None
    top = crown - (1 - FILLS) / 2 * height
    return 0, round(top), still.width, round(top + height)


def _ends(picture, eyes, ankles, neck):
    """The highest and the lowest row of her in `picture`, with what she wears on her head and feet, by the point between her `eyes`
    and her `ankles`; `neck`: how far the first is from her shoulders."""
    pixels = np.asarray(picture.convert("RGB")).astype(np.float32)
    ground, low = pose_change.ground_of(pixels), int(np.clip(ankles[:, 1].max(), 1, picture.height - 1))

    def shown(rows, left, right):
        return pose_change.figure_share(pixels[rows, max(0, round(left)):round(right)], ground) > 0.5

    y = int(np.clip(eyes[1], 1, picture.height - 1))
    empty = np.nonzero(shown(np.s_[:y], eyes[0] - neck / 2, eyes[0] + neck / 2).mean(1) < 0.12)[0]
    feet = np.nonzero(shown(np.s_[low:low + round(neck)], ankles[:, 0].min() - neck * 0.4, ankles[:, 0].max() + neck * 0.4).any(1))[0]
    return int(empty[-1]) + 1 if len(empty) else 0, low + (int(feet[-1]) if len(feet) else 0)


def _framed(picture, frame):
    """The `frame` of `picture`, on its ground where that lies outside it."""
    left, top, right, bottom = frame
    if (left, top, right, bottom) == (0, 0, *picture.size):
        return picture
    out = Image.new("RGB", (right - left, bottom - top), _ground(picture))
    out.paste(picture.convert("RGB"), (-left, -top))
    return out


def _as_built(picture, frame, was, now, heads):
    """The `picture` drawn of a `frame` of the still, with her head as large for her body as she has it there; with it the frame it
    then takes up, and her head in it (`_head`). `was`, `now`: the joints of the two, `heads` the same of `_head`. One who sat came
    out with the head of a figure a fifth taller. Her body stays as drawn: her head grows, and her neck between the two."""
    if None in heads or now is None or min(now[1][i] for i in (1, 2, *range(5, 7), *range(11, 17))) < pose_change.SURE / 2:
        return picture, frame, heads[1]

    def bones(points):
        shoulders, hips = (points[list(pair)].mean(0) for pair in (pose_change.SHOULDERS, pose_change.HIPS))
        return np.array([np.linalg.norm(shoulders - hips),
                         *(max(np.linalg.norm(points[a] - points[b]) for a, b in LEGS[first::2]) for first in (0, 1))])

    (at, large), long, before = heads[1], bones(now[0]) * heads[0][1] / heads[1][1], bones(was[0])
    by = min(LARGER_MOST, float(long.sum() / before.sum()))
    if by < LARGER or (long < before).any():
        return picture, frame, heads[1]
    pixels = np.asarray(picture.convert("RGB"))
    eyes, shoulders = (now[0][list(pair)].mean(0) for pair in ((1, 2), pose_change.SHOULDERS))
    neck = float(np.linalg.norm(eyes - shoulders))
    chin, low = eyes[1] + CHIN * neck, shoulders[1] + NECK * neck
    # Of each row: how much larger it gets, where it goes (those below stay), and what stays in its place there.
    rows = np.arange(picture.height)
    larger = 1 + (by - 1) * (0.5 + 0.5 * np.cos(np.pi * np.clip((rows - chin) / (low - chin), 0, 1)))
    goes = picture.height - np.cumsum(larger[::-1])[::-1]
    middle = np.interp(rows, (eyes[1], shoulders[1]), (eyes[0], shoulders[0]))
    # Room for all of it, with as much ground round it as there was.
    ground = pose_change.ground_of(pixels)
    ys, xs = np.nonzero(pose_change._opened(pose_change.figure_share(pixels.astype(np.float32), ground) > 0.5, 2)[:round(low)])
    out = middle[ys] + (xs - middle[ys]) * larger[ys]
    rim = np.minimum(0.2 * neck, (ys.min(), xs.min(), picture.width - 1 - xs.max()))
    above = max(0, int(np.ceil(rim[0] - goes[ys.min()])))
    beside = max(0, *(int(np.ceil(lack)) for lack in (rim[1] - out.min(), rim[2] + out.max() + 1 - picture.width)))
    came = np.interp(np.arange(-above, picture.height), goes, rows)
    x, factor = (np.interp(came, rows, each)[:, None] for each in (middle, larger))
    done = cv2.remap(pixels, (x + (np.arange(-beside, picture.width + beside) - x) / factor).astype(np.float32),
                     np.repeat(came[:, None], picture.width + 2 * beside, 1).astype(np.float32), cv2.INTER_LANCZOS4,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=_ground(picture))
    x, factor, y = (float(np.interp(at[1], rows, each)) for each in (middle, larger, goes))
    head = np.array([x + (at[0] - x) * factor + beside, y + above]), large * by
    return Image.fromarray(done), (frame[0] - beside, frame[1] - above, frame[2] + beside, frame[3]), head


def _back(still, picture, frame):
    """The `picture` of a `frame` of `still` on a ground as large as `still`: at its place there, moved or made smaller as far as it
    takes to show all of it; with it how much smaller, and where its corner lies."""
    if picture.size == still.size:
        return picture, 1.0, (0, 0)
    by = min(1.0, still.width / picture.width, still.height / picture.height)
    size = round(picture.width * by), round(picture.height * by)
    out, at = Image.new("RGB", still.size, _ground(picture)), ((still.width - size[0]) // 2, min(max(0, frame[1]), still.height - size[1]))
    out.paste(picture if by == 1 else picture.resize(size, Image.LANCZOS), at)
    return out, by, at


def _ground(picture):
    return tuple(int(v) for v in np.clip(np.rint(pose_change.ground_of(np.asarray(picture.convert("RGB")))), 0, 255))


def _size(picture, most):
    """The size of a drawing of all of `picture` with at most so many pixels, sides multiples of 32."""
    by = min(1.0, (most / (picture.width * picture.height)) ** 0.5)
    return tuple(max(256, int(side * by / 32) * 32) for side in picture.size)


def _raised(figure, moves):
    """Where the client's other pictures raise or lower her ears (`moves`, bool: the patches at them that are not at her face), or
    None. With other hair round them the ears stay as this picture shows them in all of those, too: what they uncover there is
    her old hair."""
    ears, face = pose_change._grown(figure.found(ON_HEAD), figure.px(4)), figure.found("face")
    places = pose_change._blobs(pose_change._closed(moves, figure.px(4))) if ears.any() else []
    steady = [place for place in places if (place & ears).any() and not (place & face).any()]
    return np.any(steady, axis=0) if steady else None


def _own(picture, figure, grown, tools):
    """Where the `picture` of a `figure` shows what is `grown` on her: her wings and her tail to their thin ends, all else as it is
    called."""
    limbs = [limb for limb in grown_root.WORDS if any(name.split()[-1].lower() == limb for name in grown)]
    others = tuple(name for name in grown if name.split()[-1].lower() not in limbs)
    own = np.any([np.zeros_like(figure.on), *(tools.find(picture, others) if others else {}).values()], axis=0)
    if limbs:
        finds = grown_root.found_on(picture, limbs, tools.find)
        own |= grown_root.grown_in(picture, figure.found("person"), finds, grown_root.held_only(figure.found("weapon"), finds),
                                   lambda part, phrase: tools.find(part, (phrase,))[phrase])[0]
    return own


def _in_plain(still, draw, tools):
    """`still` with her in a plain suit instead of what she wears, at the size of `still`; what of it is her but her legs; and how
    many drawings that took. The first step is held to the picture, so that she stands as broad and with her feet where they
    are; at a megapixel that held her less, and her thighs came out a seventh slimmer. It may leave some of a wide skirt on her:
    then she is drawn from another seed with nothing held, and when some is left again there is no such picture, None."""
    size, ground = _size(still, MOST), pose_change.ground_of(np.asarray(still))
    shown = still.convert("RGB").resize(size, Image.LANCZOS)
    for made, first in ((1, SECOND), (2, 1)):
        held = Image.new("L", size, round(255 * first))
        plain = draw(made, made + 1, hair_clothes.plain_instruction(), shown, held, another=made > 1).convert("RGB")
        # Its ground is a little off that of `still`: laid on that, it would show the model where the old clothes were.
        plain = Image.fromarray(np.uint8(np.clip(np.rint(_on_ground(pose_change.enlarged(plain, still.size), ground)), 0, 255)))
        try:
            found = tools.find(plain, ("person", "leg", *LEFT))
        finally:
            tools.release()
        if np.any([found[name] for name in LEFT], axis=0).sum() <= LEFT_MOST * found["person"].sum():
            return plain, found["person"] & ~found["leg"], made
    return None, None, made


def _grows(words, body):
    """What grows on her by `body` (`demon horns, wings`) and stays as it is: the `words` do not speak of it."""
    asked, names = " ".join(words.values()), (each.strip() for each in body.split(","))
    return tuple(name for name in names if name and not (GROWN.get(name.split()[-1].lower()) or re.compile("(?!)")).search(asked))


def _over_her(suited, words, tools, stands, grown=()):
    """What a new picture is drawn over when `suited` shows her in a plain suit, and the weights: her face and trunk are held to it
    for the first step, and what is `grown` on her; what the `words` name is free, and so are her legs, which showed through the
    slits of a long skirt when they were held. None for the weights when she does not stand, or the words say how she holds her
    legs: then nothing is held. What stands beside her is taken out unless a weapon is asked for, or it would stay with her
    body."""
    phrases = ("person", "face", "hair", "arm", "hand", "leg", "bag") + pose_change.WEAPONS + grown
    figure = Figure(np.asarray(suited).astype(np.float32), tools.find(suited, phrases), suited.height / STANDING)
    her, pose = figure.found("person", "face", "hair", *grown), words.get("pose", "")
    if not stands or not her.any():
        return suited, None
    if pose and not pose_change.ARMED.search(" ".join(words.values())):
        before = pose_change._closed(her, figure.px(45))   # what she carries is mostly there
        around = [piece for piece in pose_change._blobs(figure.on & ~pose_change._grown(her, figure.px(6)), figure.area(400))
                  if (piece & before).sum() < piece.sum() / 4]
        large = [piece for piece in around if piece.sum() > figure.area(BESIDE_LEAST)]
        if large:   # with the bits of it that show on her other side; her own thin locks are there too
            its, hers = palette(figure.lab, np.any(large, axis=0)), palette(figure.lab, her)
            gone = [piece for piece in around if nearest(figure.lab[piece], its).mean() < nearest(figure.lab[piece], hers).mean()]
            picture = np.asarray(suited).copy()
            picture[pose_change._grown(np.any(gone, axis=0), figure.px(8)) & ~her] = np.uint8(np.rint(figure.ground))
            suited = Image.fromarray(picture)
    if POSTURE.search(pose):
        return suited, None
    free = [figure.found("bag", "leg"), *([figure.found("hair")] if "hair" in words else []),
            *([pose_change._grown(figure.found("arm", "hand", *pose_change.WEAPONS), figure.px(24))] if pose else [])]
    held = figure.found("person") & ~np.any(free, axis=0) | figure.found("face", *grown)
    return suited, Image.fromarray(np.where(held, round(255 * SECOND), 255).astype(np.uint8))


def _loose(picture, drawn, limbs, tools):
    """What to draw when her wings or her tail (`limbs`) end in the air in the new picture `drawn` of `picture`: the words, `drawn` with
    what `picture` shows of them laid in, the weights by which that and the root it lacks are drawn (`grown_root.plan`), where `picture`
    has them (bool), and what tells whether they still end there in a picture made of `drawn`. What she wore or held there hid how
    they grow out of her, and the model copied only what it saw. None when they are joined to her, or are not where they were."""
    found = tools.find(drawn, ("face", "hair", "weapon")) | grown_root.found_on(drawn, limbs, tools.find)
    neck = max(1, round(THREAD * min(drawn.size) / grown_root.SHORT))
    apart = _in_the_air(drawn, limbs, found, neck)
    if not apart:
        return None
    limbs = [limb for limb in limbs if any(limb == its for _, its in apart)]
    was, hers = tools.find(picture, ("face", "person", "weapon")), grown_root.found_on(picture, limbs, tools.find)
    held = grown_root.held_only(was["weapon"], hers)
    grown, thin = grown_root.grown_in(picture, was["person"], hers, held, lambda part, phrase: tools.find(part, (phrase,))[phrase])

    def sized(mask):
        return None if mask is None else np.asarray(Image.fromarray(np.uint8(mask) * 255).resize(drawn.size, Image.BILINEAR)) > 127

    lost, shows, grown = np.any([piece for piece, _ in apart], axis=0), grown, sized(grown)
    before = [sized(piece) for piece, _ in _in_the_air(picture, limbs, was | hers)]   # as she is: some float beside her
    if (lost & grown).sum() < MOSTLY * lost.sum() or before and (lost & np.any(before, axis=0)).sum() > MOSTLY * lost.sum():
        return None
    held = sized(held)
    root = grown_root.plan(picture, drawn, grown, np.any([found[limb] for limb in limbs], axis=0), held, sized(thin),
                           armed=(held & found["weapon"]).sum() > MOSTLY * held.sum(), last=True, hair=found["hair"])
    if root is None or root.weights is None:
        return None

    def ends(joined):
        left = np.any([np.zeros_like(lost), *(piece for piece, _ in _in_the_air(joined, limbs, found, neck))], axis=0)
        return (left & lost).sum() > MOSTLY * lost.sum()

    return grown_root.prompt(limbs), root.picture, Image.fromarray(np.uint8(np.rint(255 * root.weights))), shows, ends


def _in_the_air(picture, limbs, found, neck=0):
    """The pieces of the figure in `picture` that are mostly one of her `limbs` and are not joined to the piece with her face, or by no
    more than a `neck` so many pixels to each side of its middle, each with the name of that; none when no face is found."""
    pixels = np.asarray(picture.convert("RGB")).astype(np.float32)
    figure = pose_change._shrunk(pose_change.figure_share(pixels, pose_change.ground_of(pixels)) > 0.5, neck)
    pieces = pose_change._blobs(figure, LOOSE * picture.width * picture.height)
    hers = max(range(len(pieces)), key=lambda i: (pieces[i] & found["face"]).sum(), default=None)
    if hers is None or not (pieces[hers] & found["face"]).any():
        return []
    return [(piece, limb) for i, piece in enumerate(pieces) for limb in limbs if i != hers and (piece & found[limb]).sum() > MOSTLY * piece.sum()]


def _hides_her(still, joints, tools):
    """Whether what she wears hides how she is built: too little of her legs shows."""
    if joints is None or min(joints[1][11:17]) < pose_change.SURE / 2:
        return False
    points = np.concatenate([joints[0][a] + (joints[0][b] - joints[0][a]) * np.linspace(0.05, 0.95, 40)[:, None] for a, b in LEGS])
    x, y = np.rint(points).astype(int).T
    if min(x.min(), y.min()) < 0 or x.max() >= still.width or y.max() >= still.height:   # the picture ends above them
        return False
    return tools.find(still, ("leg",))["leg"][y, x].mean() < LEGS_SHOWN


def _sits_on_her_weapon(still, joints, tools):
    if not _off_her_feet(joints):   # no need to look for it
        return False
    weapon = np.any(list(tools.find(still, pose_change.WEAPONS).values()), axis=0)
    return pose_change.sits_on(weapon, *joints, pose_change.scale(*joints))


def _off_her_feet(joints):
    """Whether a figure with these `joints` sits, kneels or the like: a knee hardly lower than its hip."""
    scale = None if joints is None else pose_change.scale(*joints)
    if scale is None:
        return False
    width, height = np.maximum(np.ceil(joints[0].max(0)), 0).astype(int) + 1
    return pose_change.sits_on(np.ones((height, width), bool), *joints, scale)


def portrait_instruction(words, body="", sat=False, plain=False, apart=False):
    """What the model is told for a new picture: the `words` of the parts, and of the rest what stays hers. The horns or wings
    of `body` are named, or it takes them for something she wears; where `body` has none nothing of the kind is, as told to
    keep her "horns or animal ears if she has any" it gives her some. The user's own words on them count for more. A weapon no
    word asks for is said to be gone: one that stands behind her is not held, and half of it stayed. `sat`: whether she sits on
    it in the picture; without it, and with no word on how she holds her legs, she went on sitting in the air. `plain`: whether
    the picture shows her in a plain suit (`_in_plain`). `apart`: whether a second picture shows her weapon."""
    asked = " ".join(words.values())
    said = [texts.get(name, words=words[part].strip().rstrip('.\u3002')) for part, name in
            (("hair", "portraitHair"), ("clothes", "portraitClothes"), ("pose", "portraitPose")) if part in words]
    if "clothes" in words:
        bare = [texts.get(name) for name, asked in (("wordHeadwear", HEADWEAR), ("wordGloves", GLOVES))
                if not asked.search(words["clothes"])]
        said.append(texts.get("portraitSuitGone" if plain else "portraitOldGone",
                              bare=texts.get("portraitBare", items=texts.get("joinAndNo").join(bare)) if bare else ""))
    if "pose" in words:
        said.append(texts.get("portraitHoldsOnly"))
        if not pose_change.ARMED.search(asked):
            said.append(texts.get("portraitWeaponGone"))
        elif pose_change.GUN.search(asked):
            said.append(texts.get("poseHerGun", which=texts.get("wordImage2" if apart else "wordPicture")))
        if sat and not POSTURE.search(words["pose"]):
            said.append(texts.get("portraitStands"))
    kept = [texts.get(name) for part, name in (("hair", "keptHair"), ("clothes", "keptClothes"), ("pose", "keptPose"))
            if part not in words]
    grown = _grows(words, body)
    own = texts.get("portraitOwn", grown=texts.get("joinCommaHer").join(grown)) if grown else ""
    return texts.sentences(
        texts.get("portraitStart"), *said,
        texts.get("portraitSame", kept="".join(texts.get("listComma") + what for what in kept), own=own + " " if own else ""),
        texts.get("portraitGrows", grown=texts.get("joinAndHer").join(grown)) if grown else "",
        texts.get("portraitBuilt") if plain else "",
        texts.get("portraitDraw"))


def _face_place(was, now, tools, heads):
    """How the picture `now` is laid so that her face is where `was` has it: `scale` and then `x` and `y` in pixels, a point p
    going to scale * p + (x, y). None when either shows no face. By her eyes and her chin (`heads`: `_head` of the two), or where
    they do not tell by how much of a face shows: with another fringe that was off by up to four tenths."""
    if None in heads:
        faces = [max(pose_change._blobs(tools.find(picture, ("face",))["face"], FACE_LEAST), key=np.count_nonzero, default=None)
                 for picture in (was, now)]
        if any(face is None for face in faces):
            return None
        heads = [(np.argwhere(face).mean(0)[::-1], np.count_nonzero(face) ** 0.5) for face in faces]
    (at, large), (there, now_large) = heads
    scale = float(large / now_large)
    if not 1 / FACE_APART <= scale <= FACE_APART:
        return None
    if 1 / FACE_ALIKE < scale < FACE_ALIKE:
        scale = 1.0
    x, y = at - scale * there
    return dict(scale=round(scale, 4), x=round(float(x), 1), y=round(float(y), 1))


def _head(picture, tools):
    """The point between her eyes in `picture`, and how large her head is: the mean of how far the eyes are from one another and
    above her chin, which no hair changes. None when not both are found."""
    joints = tools.joints(picture)
    if joints is None or min(joints[1][i] for i in (1, 2, *pose_change.SHOULDERS)) < pose_change.SURE / 2:
        return None
    eyes = joints[0][[1, 2]].mean(0)
    room = np.array(HEAD_ROOM) * float(np.linalg.norm(eyes - joints[0][list(pose_change.SHOULDERS)].mean(0)))
    low, high = np.maximum(eyes - room[[0, 1]], 0).astype(int), np.minimum(eyes + room[[0, 2]], picture.size).astype(int)
    if min(high - low) < 32:
        return None
    found = tools.find(picture.crop((*low, *high)), ("face", "eye"))
    face = max(pose_change._blobs(found["face"], FACE_LEAST), key=np.count_nonzero, default=None)
    two = sorted(pose_change._blobs(found["eye"], FACE_LEAST / 10), key=np.count_nonzero)[-2:]
    if face is None or len(two) < 2:
        return None
    left, right = sorted((np.argwhere(eye).mean(0)[::-1] for eye in two), key=lambda point: point[0])
    across, middle = right - left, (left + right) / 2
    apart = float(np.linalg.norm(across))
    chin = float(np.percentile((np.argwhere(face)[:, ::-1] - middle) @ np.array([-across[1], across[0]]), 99.5)) / max(apart, 1e-6)
    wide = float(np.ptp(np.nonzero(face)[1]))
    if not 0.2 * wide < apart < 0.8 * wide or chin <= 0:
        return None
    return middle + low, (apart * chin) ** 0.5


def _lay_over(done, new):
    """Adds the places `new`, which show other hair or clothes, to what lies in front of the client's pictures. An arm there
    stays one, in another sleeve."""
    if new.any():
        earlier = np.zeros(new.shape, np.uint8) if done.over is None else np.asarray(done.over)
        other = np.where(earlier == pose_change.ARM_OFF, OTHER_FOR_ARM, OTHER)
        done.over = Image.fromarray(np.where(new & (earlier != pose_change.ARM_BEFORE), other, earlier).astype(np.uint8))


def _draft(picture, words, tools, draw, count, before=0, parts=None):
    """The `picture` drawn whole with another pose, laid on it by the head where that can be told; the joints of the two (None
    where that cannot be), and the scale. `before`: how many were drawn already, none any good; `parts`: what is found on the picture."""
    was = tools.joints(picture)
    tools.release()
    scale = None if was is None else pose_change.scale(*was)
    unseen = (False, False) if parts is None or scale is None else pose_change.unseen_hands(parts, *was, scale)
    said = pose_change.draft_instruction(words, was, parts is not None and pose_change.gloved(parts), unseen)
    draft = pose_change.at_size(picture, draw(1 + before, count, said, picture, another=before))
    laid = None if scale is None else pose_change.aligned(picture, draft, *was)
    return laid or draft, was, None if laid is None else tools.joints(laid), scale


def _moved(still, words, tools, draw, cover):
    """The arms as the `words` say: a `pose_change.Plan` with everything drawn, and the draft. None for the plan when more
    than the arms changed in the draft, or nothing can be told by it. An `unfit` draft is made anew, DRAFTS of them at most,
    the first being taken when none is better: what is drawn after it goes by it."""
    plan, draft, parts = _planned(still, words, tools, draw, cover)
    drafts = 1
    while plan is not None and plan.unfit(words) and drafts < DRAFTS:
        other, laid, _ = _planned(still, words, tools, draw, cover, drafts, parts)
        drafts += 1
        if other is not None and not other.unfit(words):
            plan, draft = other, laid
    if plan is None:
        return None, draft
    drawings = [draw(number, drafts + len(plan.places), pose_change.place_instruction(
                         words, place.stays, place.gone, place.flat, place.armed, place.carried, place.bare,
                         pose_change.gloved(parts)),
                     place.start, place.weights, () if place.bare else [place.design])
                for number, place in enumerate(plan.places, drafts + 1)]
    try:
        for index, drawing in enumerate(drawings):
            plan.put(index, drawing, tools.find(drawing, pose_change.DRAWN_PHRASES))
    finally:
        tools.release()
    return plan, draft


def _planned(still, words, tools, draw, cover, before=0, parts=None):
    """A draft and the `pose_change.Plan` by it, nothing drawn yet; with it the draft, laid on `still`, and what `tools.find`
    finds on `still` (`parts`, known when other drafts were made `before`). An arm that the words leave where it is and the
    draft left out is the picture's own."""
    if parts is None:
        try:
            parts = tools.find(still, pose_change.ARM_PHRASES + pose_change.PROP_PHRASES + pose_change.GLOVE_PHRASES)
        finally:
            tools.release()
    draft, was, now, scale = _draft(still, words, tools, draw, 2 + before, before, parts)
    if now is None:
        return None, draft, parts
    laid = pose_change.registered(still, draft, was, now, scale)
    now = tools.joints(laid) or now
    arms = pose_change.moved(still, laid, was, now, scale)
    if arms is None or not any(arms):
        return None, draft, parts
    armed = bool(pose_change.ARMED.search(words))
    try:
        parts_now = tools.find(laid, pose_change.ARM_PHRASES + tuple(phrase for phrase in pose_change.WEAPONS if parts[phrase].any()))
    finally:
        tools.release()
    unseen = [pose_change.unseen_hands(*found, scale) for found in ((parts, *was), (parts_now, *now))]
    own = pose_change.left_out(words, *unseen)
    if own is not None:
        laid, apart, parts_now, now = pose_change.with_own_arm(still, laid, parts, parts_now, was, now, own, scale)
        arms, unseen[1] = tuple(on and arm != own for arm, on in enumerate(arms)), pose_change.unseen_hands(parts_now, *now, scale)
    plan = pose_change.plan(still, laid, parts if own is None else apart, parts_now, was, now, arms, scale, cover, armed)
    if plan is not None:
        plan.lacks = pose_change.lacks_a_hand(words, *unseen)
    return plan, draft, parts


def _made_anew(part, picture, words, tools, draw, moves, grown=()):
    """Other clothes or other hair: a `hair_clothes.Plan` with everything drawn, None when the picture shows none to change. `grown`:
    what grows on her and is no part of her clothes or her hair."""
    joints = tools.joints(picture)
    pixels = np.asarray(picture.convert("RGB")).astype(np.float32)
    scale = None if joints is None else pose_change.scale(*joints)
    if scale is None:
        _, top, _, bottom = pose_change.figure_box(pixels) or (0, 0, 0, STANDING)
        scale = min(1.6, max(0.6, (bottom - top) / STANDING))
    try:
        figure = Figure(pixels, tools.find(picture, PHRASES), scale)
        if part == "clothes" and grown:
            figure.finds[OWN] = _own(picture, figure, grown, tools)
        elif grown:
            limbs = tuple(name for name in grown if name.split()[-1].lower() in grown_root.WORDS)
            if limbs:
                figure.grows(_own(picture, figure, limbs, tools))
            if ears := tuple(name for name in grown if name not in limbs):
                figure.has_on_head(_own(picture, figure, ears, tools))
        hidden = part == "clothes" and figure.found("clothes").any() and _hides_her(picture, joints, tools)
    finally:
        tools.release()
    plain, body, made = _in_plain(picture, draw, tools) if hidden else (None, None, 0)
    asked = {} if plain is None else dict(plain=plain, body=body)
    steady = None if part != "hair" or moves is None else _raised(figure, moves)

    def planned():
        return getattr(hair_clothes, part)(figure, words, moves if steady is None else moves & ~steady, grown=grown, **asked)

    plan = planned()
    if plan is None:
        return None
    count = 1 + plan.drafted + made
    if plan.drafted:
        first = plan.first
        shown, weights = first.start(draft=True)
        draft = draw(1, count, plan.instruction(words, draft=True), shown, weights)
        try:
            draft, there = first.placed(draft, tools.find(draft, hair_clothes.DRAFT_PHRASES))
        finally:
            tools.release()
        plan = (planned() if first.settled(draft) else None) or plan
        plan.coloured(draft, there)
    plan.steady = steady
    shown, weights = plan.start()
    drawing = draw(count, count, plan.instruction(words), shown, weights)
    try:
        plan.put(drawing, tools.find(drawing, hair_clothes.DRAWN_PHRASES[part]))
    finally:
        tools.release()
    return plan
