"""Pose change: the arms of a figure on a flat ground drawn in another pose; whatever the pose does not touch keeps the
picture's own pixels.

Asked for another pose, an edit model draws the whole picture anew. The pose comes out right; the badge on a sleeve, a
print, lace and the line work do not, and pasted back there is no telling a sleeve that moved from one drawn a little
differently. So that drawing is only the draft:

1. It is laid on the picture by the head (`aligned`), then all of the body but the arms on the picture's (`registered`):
   what differs now is what the pose changed. The joints of both say which arm moved, and whether more than the arms did,
   if the picture shows that too (`moved`).
2. What may be drawn again (`plan`): where an arm was, where it is now, and what a hand that went away held. All else is
   held to the picture, also the part of an old sleeve that the draft shows unchanged (`_stays`) and a hand that stayed.
3. What it is drawn from (`_place`): the draft, wherever the old arm was and the new one is, let go for the last three
   steps. It says where the arm goes and what the old one hid; drawn from nothing there, the arm broke at the borders of
   the held places and a collar the old hand had hidden stayed away. Beside both the picture shows already what belongs
   there (the collar between the old fingers): that is let go only for the last step, to join the rest. Only what the
   draft left hanging in the air is painted over in flat colours, so that no line of it is left to copy. Each place is
   drawn by itself at about a megapixel; the untouched crop is shown beside it for the design of sleeve, cuff and glove.
4. Put back (`Plan.put`): the new arm and the place the old one left come from the drawing, the rest from the picture. The
   border is laid where the two agree (`_seam`). Where the new arm's outline was drawn thinner than the picture's own
   line, it gets that line's weight (`_inked`).

Lengths and areas below are in pixels of a figure of `scale` 1 (a shoulder span of some 300 px, an official still of
1281 px) and go with the figure's own scale."""

import re
from dataclasses import dataclass, field
from math import ceil, sqrt

import cv2
import numpy as np
from PIL import Image

from . import texts
from .body_outline import ANKLES, ELBOWS, HIPS, KNEES, LEAST, SHOULDERS, WRISTS, trunk_length
from .paste_back import seen_box
from .upscale import enlarged

LUMA = np.float32([0.299, 0.587, 0.114])

# What the segmenter is asked for: on the picture, on the draft, on the drawing of a place.
ARM_PHRASES = ("arm", "hand", "sleeve")
WEAPONS = ("gun", "weapon")
PROP_PHRASES = (*WEAPONS, "strap", "bag")
GLOVE_PHRASES = ("glove", "skin")
DRAWN_PHRASES = ("arm", "hand", "glove", "sleeve")

# `scale`: the geometric mean of shoulder span and trunk of a figure of scale 1; from the side the span counts as at least
# this share of the trunk.
UNIT, SIDE_SPAN = 400.0, 0.4
# `aligned`: features are matched around the head, this many times the distance from ear to ear (or nose to shoulders);
# at least so many must agree on one move, and the move must be a small one.
HEAD, FEATURES, MATCHES, AGREE = 1.4, 6000, 800, 40
MOST_SCALE, MOST_TURN = 0.08, 4.0
# `registered`: a feature is matched with those within DRIFT of its place, and the shifts are read in cells of CELL. A cell
# of fewer than CELL_LEAST matches, or whose matches lie more than CELL_SPREAD about their middle, says nothing. An arm is
# taken ARM_WIDE wide, with a hand that reaches HAND_FAR from the wrist.
DRIFT, CELL, CELL_LEAST, CELL_SPREAD = 90, 48, 6, 6
ARM_WIDE, HAND_FAR = 130, 110
# `moved`: an arm moved when its elbow or wrist did by SHIFT. Any other joint moving by BODY means that the pose is not one
# of the arms alone, if the pictures differ on CHANGED of a bone that ends there, taken BONE wide where it was and is.
SHIFT, BODY = 36, 70
BONE, CHANGED = 100, 0.3
BONES = ((SHOULDERS, HIPS), *(((a,), (b,)) for ends in ((HIPS, KNEES), (KNEES, ANKLES)) for a, b in zip(*ends)))
# `sits_on`: a thigh that goes down by less than this share of the trunk is raised (of figures that stand by 0.55 and more).
RAISED = 0.4
# `_told`: a joint found less surely than this may sit on the other arm (hands before a chest are taken for each other).
SURE = 0.5
# `_arm`: what is found as arm, hand or sleeve belongs to an arm within REACH of its bones, a piece of it touching them
# within TOUCH.
REACH, TOUCH = 135, 52
# `Hands`: two hands are one that did not move when they overlap by this share and their lines are so much alike; of pairs
# at one place, those of one hand were alike by 0.57 and more, a hand and the other one that took its place by up to 0.25.
OVERLAP, ALIKE = 0.35, 0.4
# and a hand is no smaller than this (6700 to 12000 on pictures); less is a finger of one behind what it held.
HAND_LEAST = 5000
# `unseen_hands`: a hand is looked for so near where it should be, a little beyond the wrist, and is there when this much of one is
# found: 1900 and more on 46 of them, nothing on the four that were left out. A wrist may be misread: as much as HAND_ELSEWHERE of
# one that is not the other wrist's is seen too.
HAND_NEAR, HAND_SEEN, HAND_ELSEWHERE = 110, 800, 2500
# `gloved`: at least this much of her hands is found as glove, and at most this much as skin. (A white glove is found as skin
# too, and so is the glove without fingers: they are not told apart from one another.)
GLOVED, BARE_SKIN = 0.9, 0.1
# The noise levels what is drawn from the draft is let go at, for the last three of the eight steps, and what the picture
# shows as it should be, for the last one.
START, LAST = 0.88, 0.5
# Which way a strap runs is told from so much of its end, and what it lies off in the draft looked for so far on both sides; between two
# ends that point at one another (cosine) it is moved, with so much round it. It is the draft's for up to so far from the arm, looked at
# in such steps: to where it lies on the picture's (so far off at most) and runs along it (so much further off on its way). There the
# draft has a strap at all where its colours are off by less than this (the sum of the three).
STRAP_NEAR, STRAP_OFF, STRAP_BENT, STRAP_ROOM = 120, 45, 0.8, 90
STRAP_FAR, STRAP_STEP, STRAP_ON, STRAP_ALONG, STRAP_LIKE = 240, 20, 4, 0.075, 75
# A new arm may lie so far beside what stays of the old one; it is moved to meet that, less and less over so much of its length.
ARM_OFF_BY, ARM_ROOM = 9, 130
# A place is drawn at about this many pixels, at most this much larger than it is.
PIXELS, MOST_LARGER, GRID = 1.12e6, 1.6, 32
LEAST_PIXELS, LEAST_SIDE = 512 * 512, 256
# A ground that a model drew shows this much of a figure at the most (`figure_share`) and is this near its one colour, on so much of a
# border so wide (a share of the picture's shorter side).
GROUND_OFF, GROUND_NEAR, GROUND_MOST, GROUND_RING = 0.1, 32, 0.98, 0.02
# `Plan.over`: an arm before the places kept, and an old one taken off them.
ARM_BEFORE, ARM_OFF = 224, 128

# What the draft and each place are told is in `texts.json`.
# `poseBothArms`, `poseOneArm`: what the draft is told of her two arms, the words saying so little of them: told of one the
# model left the other out; told of both it left one where it was, on her weapon; told of hands on her hips it put one into an
# open pocket (told that none is in one, it did so still, the word alone may put it there; told of whole hands, in none of
# three); and told of hands behind her back it drew no arm at all beside her body.
# `poseMovedHand...`: of the moved hand, one in sight, one that the words put out of it in part, and one behind her back, of
# which it drew a few fingers at her hip when it was told to draw it.


# Words for left and right, for a gun, and for any weapon, in the languages a pose is likely written in.
def _arm_words(han, ko, th, en, vi):
    # "left"/"right" (`han` for Chinese and Japanese, then Korean, Thai, English, Vietnamese) before hand, arm, wrist,
    # elbow, fist or palm; not "on the left-hand side".
    return re.compile(rf"{han}\u306e?(?:\u624b(?!\u624b?[\u8fb9\u908a\u4fa7\u5074])|[\u81c2\u8155\u8098\u62f3\u638c]|\u80f3[\u818a\u81c2])|{ko}\ucabd?\s?(?:\uc190|\ud314|\uc8fc\uba39)|(?:\u0e21\u0e37\u0e2d|\u0e41\u0e02\u0e19)(?:\u0e02\u0e49\u0e32\u0e07)?{th}|"
                      rf"\b{en}[- ](?:hand|arm|fist|elbow|wrist|palm)s?\b(?![- ]side)|\btay {vi}\b", re.IGNORECASE)


# Her own left and right arm by name, the two together, and the one of them that is not named; hands behind her back, in a pocket,
# and whatever else puts one out of sight. OWN_ARMS: left, then right.
OWN_ARMS = _arm_words("\u5de6", "\uc67c", "\u0e0b\u0e49\u0e32\u0e22", "left", "trái"), _arm_words("\u53f3", "\uc624\ub978", "\u0e02\u0e27\u0e32", "right", "phải")
# Both or two hands, arms, wrists, elbows, fists.
TWO_ARMS = re.compile(r"(?:[\u53cc\u96d9\u4e24\u5169][\u53ea\u96bb\u6761\u689d]?|\u5de6\u53f3\u306e?)(?:\u624b|[\u81c2\u8155\u8098\u62f3\u638c]|\u80f3[\u818a\u81c2])|\u4e21(?:\u624b|\u8155|\u8098|\u62f3)|(?:\uc591|\ub450)\s?(?:\uc190|\ud314|\uc8fc\uba39)|"
                      r"(?:\u0e17\u0e31\u0e49\u0e07\u0e2a\u0e2d\u0e07|\u0e2a\u0e2d\u0e07)(?:\u0e02\u0e49\u0e32\u0e07)?(?:\u0e21\u0e37\u0e2d|\u0e41\u0e02\u0e19)|(?:\u0e21\u0e37\u0e2d|\u0e41\u0e02\u0e19)\u0e17\u0e31\u0e49\u0e07\u0e2a\u0e2d\u0e07|\b(?:hands|arms|fists|elbows)\b|\b(?:hai|đôi) (?:cánh |bàn )?tay\b",
                      re.IGNORECASE)
# The other (opposite, remaining) hand or arm.
OTHER_ARM = re.compile(r"\u53e6\u5916?\u4e00?[\u53ea\u96bb\u6761\u689d]?(?:\u624b|[\u81c2\u8155\u8098\u62f3\u638c]|\u80f3[\u818a\u81c2])|(?:\u3082\u3046(?:\u7247\u65b9|\u4e00\u65b9)|\u53cd\u5bfe(?:\u5074)?)\u306e?(?:\u624b|\u8155)|"
                       r"(?:\ub2e4\ub978|\ubc18\ub300)\s?(?:\ucabd|\ud3b8)?\s?(?:\uc190|\ud314)|(?:\u0e21\u0e37\u0e2d|\u0e41\u0e02\u0e19)?\u0e2d\u0e35\u0e01\u0e02\u0e49\u0e32\u0e07|\b(?:other|opposite) (?:hand|arm)\b|"
                       r"\btay (?:kia|còn lại)\b", re.IGNORECASE)
# Behind the back.
BEHIND = re.compile(r"\u80cc[\u5728\u5230\u7740]|\u80cc\u624b|[\u8eab\u80cc][\u540e\u5f8c]|\u80cc\u4e2d|\u5f8c\u308d\u624b|\ub4b7\uc9d0|(?:\ub4f1|\ud5c8\ub9ac)\s?\ub4a4|\u0e44\u0e1e\u0e25\u0e48\u0e2b\u0e25\u0e31\u0e07|\u0e02\u0e49\u0e32\u0e07\u0e2b\u0e25\u0e31\u0e07|\bbehind (?:(?:her|the|my|your|his) )?back\b|"
                    r"\bsau lưng\b", re.IGNORECASE)
# Any hand or arm.
A_HAND = re.compile(r"[\u624b\u81c2\u8155]|\u80f3[\u818a\u81c2]|\uc190|\ud314|\ub4b7\uc9d0|\u0e21\u0e37\u0e2d|\u0e41\u0e02\u0e19|\u0e44\u0e1e\u0e25\u0e48|\b(?:hands?|arms?|tay)\b", re.IGNORECASE)
# Where one clause ends: punctuation, "and", "while".
CLAUSES = re.compile(r"[\uff0c,\u3002\uff0e.\uff1b;\u3001\uff01!\n]|\b(?:and|while|và)\b|\uadf8\ub9ac\uace0|\u0e41\u0e25\u0e30", re.IGNORECASE)
# In a pocket, or tucked away.
POCKET = re.compile(r"\u53e3\u888b|[\u8863\u88e4\u8932\u63d2]\u515c|\u63e3|\u30dd\u30b1\u30c3\u30c8|\uc8fc\uba38\ub2c8|\u0e01\u0e23\u0e30\u0e40\u0e1b\u0e4b\u0e32|\b(?:pockets?|túi)\b", re.IGNORECASE)
# Out of sight: the two above, behind the head, hidden, behind.
HIDES = re.compile(rf"{BEHIND.pattern}|{POCKET.pattern}|[\u8111\u8166\u5934\u982d][\u540e\u5f8c]|\u85cf|\u5f8c\u308d|\u96a0|\ub4a4|\uc228\uae30|\u0e0b\u0e48\u0e2d\u0e19|\b(?:behind|hid(?:e|es|den|ing)|giấu)\b",
                   re.IGNORECASE)
# Left or right.
SIDED = re.compile(r"[\u5de6\u53f3]|\uc67c|\uc624\ub978|\u0e0b\u0e49\u0e32\u0e22|\u0e02\u0e27\u0e32|\b(?:left|right|trái|phải)\b", re.IGNORECASE)
# Gun, rifle, pistol, cannon, weapon.
GUN = re.compile(r"[\u67aa\u69cd\u9283\u70ae\u7832]|\u6b66\u5668|\u30e9\u30a4\u30d5\u30eb|\u30d4\u30b9\u30c8\u30eb|\ucd1d|\ubb34\uae30|\ub77c\uc774\ud50c|\u0e1b\u0e37\u0e19|\u0e2d\u0e32\u0e27\u0e38\u0e18|súng|vũ khí|"
                 r"\b(?:gun|rifle|pistol|handgun|shotgun|revolver|weapon|launcher|cannon)s?\b", re.IGNORECASE)
# A gun, or a knife, sword or shield.
ARMED = re.compile(GUN.pattern + r"|[\u5200\u5251\u528d\u5263\u76fe]|\ubc29\ud328|\b(?:sword|blade|shield)s?\b", re.IGNORECASE)


def gloved(parts):
    """Whether her hands wear gloves that show nothing of them, by what is found on the picture (`parts`, bool masks by phrase).
    A model that is not told so draws a pointing hand in a black glove with bare fingers. Only then are gloves spoken of: told
    of "the gloves that they wear" it gave bare hands some."""
    hand = parts["hand"]
    whole = max(1, hand.sum())
    return (hand & parts["glove"]).sum() >= GLOVED * whole and (hand & parts["skin"]).sum() <= BARE_SKIN * whole


def arms_named(pose):
    """Which of her arms (left, right) a `pose` moves by its words: both where it speaks of the two, or of one and of the other;
    neither where it leaves that open ("wave")."""
    named = tuple(bool(words.search(pose)) for words in OWN_ARMS)
    return (True, True) if TWO_ARMS.search(pose) or any(named) and OTHER_ARM.search(pose) else named


def arms_behind(pose):
    """Which of her arms (left, right) the words of a `pose` put behind her back, told clause by clause: she may look behind her too."""
    behind = [False, False]
    for clause in CLAUSES.split(pose):
        if BEHIND.search(clause) and A_HAND.search(clause):
            named = arms_named(clause)
            behind = [was or now or not any(named) for was, now in zip(behind, named)]
    return tuple(behind)


def unseen_hands(parts, points, scores, u):
    """Whether her left and her right hand are not to be seen, by the joints of a picture and what is found on it: nothing is found
    where the hand should be, nor is there one that is not the other's."""
    blobs = [(blob, *np.nonzero(blob)) for blob in _blobs(parts["hand"], 300 * u * u)]
    near = [[blob for blob, ys, xs in blobs if (np.hypot(xs - x, ys - y) < HAND_NEAR * u).sum() >= HAND_SEEN * u * u]
            for x, y in (points[wrist] + (points[wrist] - points[elbow]) * 0.25 for elbow, wrist in zip(ELBOWS, WRISTS))]
    apart = [blob for blob, *_ in blobs if blob.sum() >= HAND_ELSEWHERE * u * u]
    return tuple(not own and not any(all(blob is not hand for hand in other) for blob in apart)
                 for own, other in zip(near, reversed(near)))


def left_out(pose, unseen, unseen_now):
    """The arm (0 left, 1 right) that a `pose` of the other one leaves where it is, and that the draft left out though the picture
    shows it (`unseen_hands` of both); None when there is none. Not for a pose with her weapon, which both may have held."""
    named = arms_named(pose)
    if sum(named) != 1 or ARMED.search(pose):
        return None
    arm = named.index(False)
    return arm if unseen_now[arm] and not unseen[arm] else None


def lacks_a_hand(pose, unseen, unseen_now):
    """Whether the draft for a `pose` does not show a hand (`unseen_hands`) that it should: one the picture shows, or that the words
    move, but for those that they put out of sight."""
    named, hides = arms_named(pose), HIDES.search(pose)
    return any(now and (named[arm] or not was) and not (hides and (named[arm] or not any(named)))
               for arm, (was, now) in enumerate(zip(unseen, unseen_now)))


def draft_instruction(pose, joints=None, gloved=False, unseen=(False, False)):
    """What the edit model is told for the draft; `pose` in the user's own words, `joints` (points, scores) the picture's;
    `gloved`: whether her gloves cover her hands whole; `unseen`: whether the picture does not show her left and her right hand."""
    hers = texts.get("poseHerGun", which=texts.get("wordPicture")) if GUN.search(pose) else ""
    return texts.sentences(texts.get("poseChange", pose=_said(pose)), _sides(pose, joints), *_two_arms(pose, unseen), hers,
                           texts.get("poseInside"), _keep(gloved))


def _keep(gloved):
    gloves = texts.get("poseGloves") if gloved else ""
    return texts.get("poseKeep", gloves=" " + gloves if gloves else "")


def _two_arms(pose, unseen):
    """What becomes of each of her arms for a `pose` that names one of them, both or none."""
    names, named = (texts.get("wordLeft"), texts.get("wordRight")), arms_named(pose)
    if sum(named) == 1:
        arm = named.index(True)
        said = [texts.get("poseOneArm", moving=names[arm], still=names[1 - arm],
                          hand="" if unseen[1 - arm] else texts.get("poseWithHand"))]
    else:
        said = [texts.get("poseBothArms"), texts.get("poseBothMove") if all(named) and not ARMED.search(pose) else ""]
    behind = arms_behind(pose)
    if any(behind):
        said.append(texts.get("poseBehindBoth") if all(behind) else texts.get("poseBehindOne", arm=names[behind.index(True)]))
    if not HIDES.search(pose):
        said += [texts.get("poseComesOut", arm=name) for name, moves, hidden in zip(names, named, unseen) if moves and hidden]
        said.append(texts.get("poseSeenBoth" if all(named) else "poseSeenMoved"))
    return said


def _sides(pose, joints):
    """Where in the picture each of her arms is, for a `pose` that names one: told only "her right hand", the model takes
    now hers, now the one on the right of the picture. Nothing for a figure seen from the side."""
    if joints is None or not SIDED.search(pose):
        return ""
    (left, right), sure = (joints[0][i][0] for i in SHOULDERS), min(joints[1][i] for i in SHOULDERS)
    if sure < LEAST or abs(left - right) < SIDE_SPAN / 2 * (trunk_length(*joints) or 0):
        return ""
    hers = [texts.get(name) for name in (("wordLeft", "wordRight") if right < left else ("wordRight", "wordLeft"))]
    return texts.get("poseSides", rightside=hers[0], leftside=hers[1])


def place_instruction(pose, stays="", gone=False, flat=False, armed=False, carried=False, bare=False, gloved=False):
    """What it is told for one place: `stays`, a hand that stays where it is ("hand", or "gun" when it holds one), None
    without; `gone`, whether what a hand held goes with it; `flat`, whether something is painted over in flat colours;
    `armed`, whether a moved hand holds her weapon; `carried`, whether it stays without a hand, as she sits on it; `bare`,
    whether no arm is here any more: told of a pose, and shown the old hand, the model draws that hand again; `gloved` as for
    the draft."""
    held = []
    if stays:
        held.append(texts.get("poseGunHandStays" if stays == "gun" else "poseHandStays"))
    if carried:
        held.append(texts.get("poseWeaponStays"))
    elif armed and not bare:
        held.append(texts.get("poseHerGun", which=texts.get("wordImage2")) if GUN.search(pose) else "")
        held.append(texts.get("poseWeaponMoved") if gone else "")
    elif gone:
        held.append(texts.get("poseHandEmptied" if stays or armed else "poseHoldsNothing"))
    held = texts.sentences(*held)
    rough = texts.get("poseFlat", weapon=texts.get("wordWeaponFirst") if carried else "") if flat else ""
    if bare:
        return texts.get("poseBare", held=held + " " if held else "", rough=" " + rough if rough else "")
    named, behind = arms_named(pose), arms_behind(pose)
    away = any(behind) and all(back or not moves for back, moves in zip(behind, named))
    moved = "poseMovedHandHidden" if away else "poseMovedHandPart" if HIDES.search(pose) else "poseMovedHand"
    return texts.sentences(texts.get("poseChange", pose=_said(pose)), held, _keep(gloved), rough,
                           texts.get("poseDesign", weapon=texts.get("wordWeaponAlso") if armed else ""), texts.get(moved),
                           texts.get("poseSketch"))


def _said(words):
    words = words.strip()
    return words if words[-1:] in ".!?\u3002\uff01\uff1f" else words + "."   # also the Chinese and Japanese . ! ?


# --- masks -------------------------------------------------------------------------------------------------------------

def _disc(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)


def _grown(mask, radius):
    return cv2.dilate(mask.astype(np.uint8), _disc(radius)) > 0 if radius > 0 else mask


def _shrunk(mask, radius):
    return cv2.erode(mask.astype(np.uint8), _disc(radius), borderValue=1) > 0 if radius > 0 else mask


def _opened(mask, radius):
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, _disc(radius)) > 0


def _closed(mask, radius):
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, _disc(radius)) > 0


def _blobs(mask, least=1):
    """The connected pieces of `mask` of `least` pixels or more, each a bool array."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return [labels == i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= least]


def _union(masks, shape):
    out = np.zeros(shape, bool)
    for mask in masks:
        out |= mask
    return out


def _soft(a, sigma):
    return cv2.GaussianBlur(a.astype(np.float32), (0, 0), sigma)


def _apart(a, b, sigma):
    """How far two pictures (H, W, 3) differ at a look `sigma` wide, the largest channel."""
    return np.abs(_soft(a, sigma) - _soft(b, sigma)).max(-1)


def _ink(picture, u):
    """The dark lines of a `picture` (H, W, 3), as a bool mask."""
    return cv2.morphologyEx((picture @ LUMA).astype(np.float32), cv2.MORPH_BLACKHAT, _disc(max(2, round(4 * u)))) > 14


def _with_line(picture, mask, u):
    """`mask` with the line drawn round it, where there is one."""
    near = _grown(mask, max(1, round(5 * u))) & ~mask
    line = _union([blob for blob in _blobs(near & _ink(picture, u)) if (blob & _grown(mask, 2)).any()], mask.shape)
    return _closed(mask | line, 2)


def _lines(picture, u):
    """The line work of a `picture` (H, W, 3), light and dark about its surroundings."""
    grey = picture @ LUMA
    return _soft(grey, 1.6 * u) - _soft(grey, 8 * u)


def ground_of(picture):
    """The flat colour the figure in `picture` (H, W, 3) stands on, as its border shows."""
    edge = np.concatenate([picture[0], picture[-1], picture[:, 0], picture[:, -1]])
    return np.median(edge, axis=0).astype(np.float32)


def _bare(pixels, share, ground):
    """Where `pixels` are the `ground`, or a little off from it (bool). (A green ribbon is none of the figure by its hue alone.)"""
    return (share <= GROUND_OFF) & (np.abs(pixels - ground).max(-1) <= GROUND_NEAR)


def has_ground(picture):
    """Whether the figure in `picture` (RGB) stands on one colour, if it is a little off from place to place, as a model draws it."""
    pixels = np.asarray(picture.convert("RGB")).astype(np.float32)
    ground, n = ground_of(pixels), max(2, round(GROUND_RING * min(pixels.shape[:2])))
    ring = np.concatenate([side.reshape(-1, 3) for side in (pixels[:n], pixels[-n:], pixels[n:-n, :n], pixels[n:-n, -n:])])
    return bool(_bare(ring, figure_share(ring, ground), ground).mean() >= GROUND_MOST)


def on_even_ground(picture):
    """`picture` (RGB) with its ground in the one colour of its border. What was drawn on a ground a little off showed in it as a
    patch, and what was taken off it left its outline there."""
    pixels = np.asarray(picture.convert("RGB")).astype(np.float32)
    ground = ground_of(pixels)
    share, off = figure_share(pixels, ground), pixels - ground
    bare = _bare(pixels, share, ground)
    if not (np.abs(off).max(-1)[bare] > 1).mean() > 0.1:   # even, but for the soft edge of the figure
        return picture
    # A soft edge has as much of it in it as there is ground in it, by what the ground is off beside it.
    beside = _soft(np.where(bare[..., None], off, 0), 3) / np.maximum(_soft(bare, 3), 1e-3)[..., None]
    out = pixels - np.clip(1 - share, 0, 1)[..., None] * beside
    out[_shrunk(bare, 2)] = ground
    return Image.fromarray(np.uint8(np.clip(np.rint(out), 0, 255)))


def _key(ground):
    """Which channels of a `ground` that is a key colour (a pure hue) are its high ones, and by how much; None for any
    other colour."""
    high = ground > (ground.max() + ground.min()) / 2
    level = ground[high].min() - ground[~high].max() if high.any() and not high.all() else 0
    return (high, level) if level > 100 else None


def figure_share(picture, ground):
    """How much of the figure each pixel of `picture` (H, W, 3 float32) shows, 0 to 1. On a key colour by how much of that
    hue is in it, soft edges and all; on any other by how far it is from it."""
    key = _key(ground)
    if key is None:
        return np.clip(np.abs(picture - ground).max(-1) / 60, 0, 1)
    high, level = key
    return np.clip(1 - (picture[..., high].min(-1) - picture[..., ~high].max(-1)) / level, 0, 1)


def figure_box(picture):
    """The box (left, top, right, bottom) of the figure in `picture` (H, W, 3 uint8) on its flat ground, or None."""
    on = np.abs(picture.astype(np.float32) - ground_of(picture)).max(-1) > 40
    count, _, stats, _ = cv2.connectedComponentsWithStats(on.astype(np.uint8))
    if count < 2:
        return None
    ys, xs = np.nonzero(on)
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


# --- the figure --------------------------------------------------------------------------------------------------------

def scale(points, scores):
    """The figure's scale (see above) from its 17 body keypoints, or None when a shoulder or a hip is not found."""
    trunk = trunk_length(points, scores)
    if trunk is None:
        return None
    span = float(np.linalg.norm(points[SHOULDERS[0]] - points[SHOULDERS[1]]))
    return sqrt(max(span, SIDE_SPAN * trunk) * trunk) / UNIT


def sits_on(things, points, scores, u):
    """Whether a figure is off her feet, a knee hardly lower than its hip, with `things` (bool) at her thighs."""
    trunk, thighs = trunk_length(points, scores), [(a, b) for a, b in zip(HIPS, KNEES) if min(scores[a], scores[b]) >= SURE]
    if trunk is None or not any(points[b][1] - points[a][1] < RAISED * trunk for a, b in thighs):
        return False
    lines = np.zeros(things.shape, np.uint8)
    for a, b in thighs:
        cv2.line(lines, *(tuple(int(round(float(v))) for v in points[i]) for i in (a, b)), 1, max(1, round(2 * BONE * u)))
    return bool((things & (lines > 0)).sum() > 300 * u * u)


def at_size(picture, draft):
    """`draft`, the edit model's drawing of all of `picture`, at the picture's size, where the model saw it."""
    left, top, right, bottom = seen_box(picture.size, draft.size)
    ground = np.clip(np.rint(ground_of(np.asarray(draft.convert("RGB")))), 0, 255)
    out = Image.new("RGB", picture.size, tuple(int(v) for v in ground))
    out.paste(enlarged(draft.convert("RGB"), (right - left, bottom - top)), (left, top))
    return out


def aligned(picture, draft, points, scores):
    """`draft` (`at_size`) laid on `picture` by the head: the model draws the whole a little zoomed and shifted, and the
    body is what changed. `points`, `scores`: the picture's joints. None when the two heads do not match (the draft
    turned it, or drew another figure)."""
    was, now = np.asarray(picture.convert("RGB")), np.asarray(draft)
    seen = [i for i in range(5) if scores[i] >= LEAST]
    if len(seen) < 2:
        return None
    middle = points[seen].mean(0)
    reach = HEAD * float(np.linalg.norm(points[3] - points[4])) if min(scores[3], scores[4]) >= LEAST else 0.0
    reach = max(reach, float(np.linalg.norm(points[list(SHOULDERS)].mean(0) - middle)))

    def features(pixels, radius):
        head = np.zeros(pixels.shape[:2], np.uint8)
        cv2.circle(head, tuple(int(round(float(v))) for v in middle), int(radius), 255, -1)
        return cv2.ORB_create(FEATURES).detectAndCompute(cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY), head)

    (to, to_said), (at, at_said) = features(was, reach), features(now, 1.15 * reach)
    if to_said is None or at_said is None:
        return None
    pairs = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(at_said, to_said), key=lambda m: m.distance)[:MATCHES]
    if len(pairs) < AGREE:
        return None
    cv2.setRNGSeed(1)
    matrix, agree = cv2.estimateAffinePartial2D(np.float32([at[m.queryIdx].pt for m in pairs]),
                                                np.float32([to[m.trainIdx].pt for m in pairs]),
                                                method=cv2.RANSAC, ransacReprojThreshold=3)
    if matrix is None or int(agree.sum()) < AGREE:
        return None
    zoom, turn = float(np.hypot(matrix[0, 0], matrix[1, 0])), float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))
    if abs(zoom - 1) > MOST_SCALE or abs(turn) > MOST_TURN:
        return None
    ground = tuple(float(v) for v in ground_of(was))
    return Image.fromarray(cv2.warpAffine(now, matrix, picture.size, flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT,
                                          borderValue=ground))


def _off_the_arms(shape, was, now, u):
    """Where in a picture of `shape` (height, width) neither set of joints ((points, scores) each) has an arm, bool."""
    away = np.ones(shape, np.uint8)
    for points, _ in (was, now):
        for arm in zip(SHOULDERS, ELBOWS, WRISTS):
            shoulder, elbow, wrist = (tuple(int(v) for v in points[i]) for i in arm)
            for start, end in ((shoulder, elbow), (elbow, wrist)):
                cv2.line(away, start, end, 0, round(ARM_WIDE * u))
            cv2.circle(away, wrist, round(HAND_FAR * u), 0, -1)
    return away > 0


def registered(picture, draft, was, now, u):
    """`draft` (`aligned`) with the rest of the body laid on the picture's as well as the head: further down the model lets it
    drift by some pixels, and a bag no hand holds any more by far more. Every pixel is taken from where a smooth field of
    shifts says; it is read where both show the same, never at the arms (`was`, `now`: the joints of both)."""
    a, b = (np.asarray(p.convert("RGB")) for p in (picture, draft))
    (height, width), ground = a.shape[:2], ground_of(a)
    away = np.uint8(_off_the_arms((height, width), was, now, u)) * 255
    on = np.uint8(figure_share(a.astype(np.float32), ground) > 0.5) * away
    find = cv2.ORB_create(2 * FEATURES, fastThreshold=8).detectAndCompute
    (at, said), (at_now, said_now) = (find(cv2.cvtColor(p, cv2.COLOR_RGB2GRAY), mask) for p, mask in ((a, on), (b, away)))
    if said is None or said_now is None:
        return draft
    at, at_now = (np.float32([point.pt for point in found]) for found in (at, at_now))
    places, shifts = [], []
    for likely in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(said, said_now, k=6):
        near = [m for m in likely if np.hypot(*(at_now[m.trainIdx] - at[m.queryIdx])) < DRIFT * u]
        if near and near[0].distance < 40 and (len(near) < 2 or near[0].distance < 0.85 * near[1].distance):
            places.append(at[near[0].queryIdx])
            shifts.append(at_now[near[0].trainIdx] - places[-1])
    if not places:
        return draft
    cells, shifts = (np.array(places) // (CELL * u)).astype(int), np.array(shifts)
    shape = ceil(height / (CELL * u)), ceil(width / (CELL * u))
    field, sure = np.zeros((*shape, 2), np.float32), np.zeros(shape, np.float32)
    for x, y in np.unique(cells, axis=0):
        here = shifts[(cells == (x, y)).all(1)]
        middle = np.median(here, axis=0)
        if len(here) >= CELL_LEAST and np.median(np.abs(here - middle).max(1)) < CELL_SPREAD * u:
            field[y, x], sure[y, x] = middle, min(len(here), 30) / 30
    # What the cells round it say, and where none does what those further off say.
    near, far = ((_soft(field * sure[..., None], sigma), _soft(sure, sigma)) for sigma in (1, 5))
    weight = near[1] + 0.03 * far[1]
    if weight.max() < 1e-4:
        return draft
    field = (near[0] + 0.03 * far[0]) / np.maximum(weight, 1e-6)[..., None]
    dx, dy = (cv2.resize(field[..., i], (width, height), interpolation=cv2.INTER_CUBIC) for i in (0, 1))
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    return Image.fromarray(cv2.remap(b, xx + dx, yy + dy, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=tuple(float(v) for v in ground)))


def moved(picture, draft, was, now, u):
    """Which arms (left, right: the figure's own) moved between `picture` and `draft` (`registered`), whose joints are `was`
    and `now` ((points, scores) each), or None when the rest of the body did too: the pose is then more than its arms. A
    joint alone may be misread, at a knee under a skirt or before a wing as large as she is."""
    (before, sure), (after, sure_now) = was, now
    shift = np.linalg.norm(np.asarray(before) - np.asarray(after), axis=1)
    said = {i for i in (*SHOULDERS, *HIPS, *KNEES, *ANKLES) if shift[i] > BODY * u and min(sure[i], sure_now[i]) >= LEAST}
    if said and _bones_differ(picture, draft, was, now, [bone for bone in BONES if said & {*bone[0], *bone[1]}], u):
        return None
    return tuple(bool(max(shift[elbow], shift[wrist]) > SHIFT * u) for elbow, wrist in zip(ELBOWS, WRISTS))


def with_own_arm(picture, draft, parts, parts_now, was, now, arm, u):
    """The `draft` with the `arm` (0 left, 1 right) that it left out as the `picture` has it, but for where the draft shows the
    other one in front of it: (draft, parts, parts_now, now) as `plan` takes them. In both pictures what is found of that arm is
    cut from what is found of the other: its hand may hold it, the two found as one."""
    off, al = (np.asarray(p.convert("RGB")).copy() for p in (picture, draft))
    shape = off.shape[:2]
    changed = _apart(off.astype(np.float32), al.astype(np.float32), 3 * u) > 22
    (points, sure), (points_now, sure_now) = ((np.array(p, np.float32), np.array(s)) for p, s in (was, now))
    other = _arm(parts_now, points_now, (arm == 1, arm == 0), _blobs(parts_now["hand"], 300 * u * u), [], changed, u)
    # A hand is of the arm it goes on from.
    away = [np.minimum(_from_bone(shape, points[s], points[e]), _from_bone(shape, points[e], points[w] + (points[w] - points[e]) * 0.4))
            for s, e, w in zip(SHOULDERS, ELBOWS, WRISTS)]
    its = away[arm] <= away[1 - arm]
    own = _arm(parts, points, (arm == 0, arm == 1), [], [], changed, u) | parts["hand"] & (away[arm] <= REACH * u)
    own = _grown(own & its, round(5 * u)) & its & ~_grown(other, round(5 * u))
    al[own] = off[own]
    joints = [ends[arm] for ends in (ELBOWS, WRISTS)]
    points_now[joints], sure_now[joints] = points[joints], sure[joints]
    seam = _grown(own, 2) & ~own
    parts, parts_now = ({phrase: mask & ~seam if phrase in ARM_PHRASES else mask for phrase, mask in found.items()} for found in (
        parts, {phrase: np.where(own, parts[phrase], mask) for phrase, mask in parts_now.items()}))
    return Image.fromarray(al), parts, parts_now, (points_now, sure_now)


def _bones_differ(picture, draft, was, now, bones, u):
    """Whether the pictures differ on one of the `bones` (of BONES), away from the arms."""
    a, b = (np.asarray(p.convert("RGB")).astype(np.float32) for p in (picture, draft))
    ground = ground_of(a)
    seen = ((figure_share(a, ground) > 0.5) | (figure_share(b, ground) > 0.5)) & _off_the_arms(a.shape[:2], was, now, u)
    differs = _apart(a, b, 3 * u) > 40
    for bone in bones:
        on = np.zeros(seen.shape, np.uint8)
        for points, _ in (was, now):
            start, end = (tuple(int(v) for v in np.mean([points[i] for i in side], axis=0)) for side in bone)
            cv2.line(on, start, end, 1, round((2 if len(bone[0]) > 1 else 1) * BONE * u))
        on = (on > 0) & seen
        if on.sum() > 400 * u * u and differs[on].mean() > CHANGED:
            return True
    return False


def _look_alike(picture, draft, on, u):
    """How alike the lines of both are where `on` (bool), -1 to 1, allowed to sit a few pixels off."""
    ys, xs = np.nonzero(on)
    rim = round(30 * u)
    box = np.s_[max(0, ys.min() - rim):ys.max() + rim, max(0, xs.min() - rim):xs.max() + rim]
    on, was, now = on[box], _lines(picture[box], u), _lines(draft[box], u)
    best, steps = -1.0, round(8 * u / 3)
    for dy in range(-steps, steps + 1):
        for dx in range(-steps, steps + 1):
            there = cv2.warpAffine(now, np.float32([[1, 0, 3 * dx], [0, 1, 3 * dy]]), now.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
            best = max(best, float((was * there)[on].sum() / np.sqrt((was[on] ** 2).sum() * (there[on] ** 2).sum() + 1)))
    return best


def _far(blobs, points, scores, u):
    """For each of `blobs`, whether it is far from both wrists of a figure and from the hands that are not: nothing there is a
    hand, but a finger apart from its hand is. None where a wrist is unsure and it is not at the other."""
    sure = [points[i] for i in WRISTS if scores[i] >= SURE]
    spots = [np.nonzero(blob) for blob in blobs]
    far = [all(np.hypot(xs - x, ys - y).min() > REACH * u for x, y in sure) for ys, xs in spots]
    if len(sure) < 2:
        return [None if off else False for off in far]
    hands = [_grown(blob, round(20 * u)) for blob, off in zip(blobs, far) if not off]
    return [off and not any((blob & hand).any() for hand in hands) for blob, off in zip(blobs, far)]


def _at_both(came, hands, points, scores, u):
    """Whether at both wrists of a figure the nearest of its `hands` is one of those that `came`; True where they are unsure."""
    if min(scores[i] for i in WRISTS) < SURE:
        return True
    away = [[np.hypot(np.nonzero(hand)[1] - points[i][0], np.nonzero(hand)[0] - points[i][1]).min() for hand in hands]
            for i in WRISTS]
    return all(any(hands[int(np.argmin(line))] is hand for hand in came) for line in away)


def _same_place(a, b):
    return (a & b).sum() > OVERLAP * (a | b).sum()


class Hands:
    """The hands of both pictures, matched by place and look. `stay`: those of the picture that are where they were, or
    where nothing changed; `gone`: its others, `left` those of them where little changed though two others came; `came`: the
    draft's that were not there before, `same` those that were (lists of bool); `third`: whether the draft shows one of `left`
    still, whole. `found`, `found_now`: what is found as hands in each, `was`, `now`: the joints."""

    def __init__(self, found, found_now, was, now, picture, draft, changed, u):
        all_was, all_now = (_blobs(masks, 300 * u * u) for masks in (found, found_now))
        far, far_now = _far(all_was, *was, u), _far(all_now, *now, u)

        def hands(blobs, far, others, far_others):   # where the wrists are unsure, those of the other picture tell
            return [blob for blob, off in zip(blobs, far) if not (off if off is not None else any(
                other_off and _same_place(blob, other) for other, other_off in zip(others, far_others)))]

        points_now, was, now = now, hands(all_was, far, all_now, far_now), hands(all_now, far_now, all_was, far)
        pairs = [(i, j) for i, a in enumerate(was) for j, b in enumerate(now)
                 if _same_place(a, b) and _look_alike(picture, draft, a | b, u) > ALIKE]
        self.came = [b for j, b in enumerate(now) if all(j != k for _, k in pairs) and changed[b].mean() >= 0.5]
        self.matched = [a for i, a in enumerate(was) if any(i == k for k, _ in pairs)]
        self.stay = self.matched + [a for i, a in enumerate(was) if all(i != k for k, _ in pairs) and changed[a].mean() < 0.5]
        self.left = []
        # She has just two: when two came, none stayed. One hand can come in pieces, and a pattern on her sleeve look like one:
        # each of the two is at its own wrist.
        came = _union(self.came, changed.shape)
        if len(_blobs(_closed(came, round(12 * u)), 300 * u * u)) >= 2 and _at_both(self.came, now, *points_now, u):
            self.left, self.matched, self.stay = [a for a in self.stay if not (a & came).any()], [], []
        self.third = any(_same_place(a, b) and b.sum() > HAND_LEAST * u * u for a in self.left for b in all_now)
        self.gone = [a for a in was if not any(a is b for b in self.stay)]
        self.same = [b for b in now if not any(b is c for c in self.came)]


def _told(hands, was, now, which, u):
    """`which` arms moved, told by their hands (`Hands`) where the joints are unsure: a hand that is where it was did not
    move. With it the points of both pictures, an arm that stayed having in both those of the surer one."""
    (points, sure), (points_now, sure_now) = ((np.array(p, np.float32), np.asarray(s)) for p, s in (was, now))
    shift = np.linalg.norm(points - points_now, axis=1)
    out = []
    for on, elbow, wrist in zip(which, ELBOWS, WRISTS):
        certain = {i: min(sure[i], sure_now[i]) >= SURE for i in (elbow, wrist)}
        if on and not certain[wrist] and shift[elbow] <= (SHIFT if certain[elbow] else BODY) * u:
            x, y = points_now[wrist]
            same, came = (min([np.hypot(np.nonzero(b)[1] - x, np.nonzero(b)[0] - y).min() for b in found], default=np.inf)
                          for found in (hands.same, hands.came))
            on = not (hands.matched and same < min(came, TOUCH * u))
        if not on:
            for i in (elbow, wrist):
                points[i] = points_now[i] = points_now[i] if sure_now[i] > sure[i] else points[i]
        out.append(bool(on))
    return tuple(out), points, points_now


def _arm(parts, points, which, moved, stayed, changed, u):
    """The arms of `which` (left, right) in one picture, bool: what is found there as arm, hand and sleeve near their bones,
    nearer than to the other arm's, and the hands that `moved` with the sleeves and arms they come out of, wherever the
    bones are said to be; where a hand that `stayed` touches one too, only a sleeve that `changed` for the most part, or the
    pieces that did; what `changed` between two pieces along a bone (a band round the sleeve, which is no sleeve by its
    name), but no weapon that runs across in front of it; holes filled."""
    found = parts["arm"] | parts["hand"] | parts["sleeve"]
    shape = found.shape
    far = [np.minimum(_from_bone(shape, points[s], points[e]), _from_bone(shape, points[e], points[w]))
           for s, e, w in zip(SHOULDERS, ELBOWS, WRISTS)]
    out = np.zeros(shape, bool)
    for own, other, on in ((far[0], far[1], which[0]), (far[1], far[0], which[1])):
        if on:
            for blob in _blobs(found & (own <= other) & (own <= REACH * u), 200 * u * u):
                if own[blob].min() < TOUCH * u:
                    out |= blob
    out |= _union(moved, shape)
    moved, stayed = (_grown(_union(hands, shape), round(8 * u)) for hands in (moved, stayed))
    for phrase in ("sleeve", "arm"):
        for blob in _blobs(parts[phrase], 200 * u * u):
            if (blob & moved).sum() > 30 * u * u:
                if (blob & stayed).sum() > 30 * u * u and (phrase == "arm" or changed[blob].mean() < 0.5):
                    pieces = _blobs(_opened(blob & changed, round(5 * u)), 200 * u * u)
                    blob = _union([piece for piece in pieces if (piece & moved).any()], shape)
                out |= blob
    before = _closed(_union([parts[phrase] for phrase in WEAPONS if phrase in parts], shape), round(3 * u))
    for s, e, w, on in zip(SHOULDERS, ELBOWS, WRISTS, which):
        for a, b in ((s, e), (e, w)) if on else ():
            gap = _gap(out, points[a], points[b], u) & ~before
            if gap.sum() > 200 * u * u and changed[gap].mean() > 0.5:
                out |= gap | (_opened(_grown(gap, round(40 * u)) & changed, round(3 * u)) & ~before)
    outer, _ = cv2.findContours(_closed(out, round(4 * u)).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros(shape, np.uint8)
    cv2.drawContours(filled, outer, -1, 1, -1)
    return filled > 0


def _from_bone(shape, a, b):
    """How far each pixel is from the bone from `a` to `b`."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    along = b - a
    t = np.clip(((xx - a[0]) * along[0] + (yy - a[1]) * along[1]) / max(float(along @ along), 1e-6), 0, 1)
    return np.hypot(xx - a[0] - t * along[0], yy - a[1] - t * along[1])


def _gap(mask, a, b, u):
    """Where `mask` has nothing across the bone from `a` to `b` though it has before and after: that stretch, as wide as the
    mask is at its two ends."""
    length = max(1.0, float(np.hypot(*(b - a))))
    x, y = (b - a) / length
    yy, xx = np.mgrid[0:mask.shape[0], 0:mask.shape[1]].astype(np.float32)
    along, across = (xx - a[0]) * x + (yy - a[1]) * y, (yy - a[1]) * x - (xx - a[0]) * y
    near = (along >= 0) & (along < length) & (np.abs(across) < ARM_WIDE * u)
    here = np.zeros(mask.shape, bool)
    if not (mask & near).any():
        return here
    step, ends = max(1, round(3 * u)), 7   # bins along the bone, and how many of them tell how wide an end is
    cell = (along / step).astype(int)
    low, high = np.full(int(length / step) + 1, np.inf), np.full(int(length / step) + 1, -np.inf)
    np.minimum.at(low, cell[mask & near], across[mask & near])
    np.maximum.at(high, cell[mask & near], across[mask & near])
    has = np.nonzero(high - low > 20 * u)[0]
    if len(has):
        empty = np.setdiff1d(np.arange(has[0], has[-1]), has)
        for edge, widest in ((low, np.min), (high, np.max)):
            edge[:] = np.interp(np.arange(len(edge)), has, [widest(edge[max(0, i - ends):i + ends + 1]) for i in has])
        here[near] = np.isin(cell[near], empty) & (across[near] >= low[cell[near]]) & (across[near] <= high[cell[near]])
    return here


def _stays(picture, draft, old, u, least=2500):
    """The part of the `old` arm that did not move: where the draft shows the same lines in the same colours, allowed to
    sit a few pixels off (an upper sleeve that only gets a hand in front of it)."""
    out = np.zeros(old.shape, bool)
    ys, xs = np.nonzero(old)
    if not len(ys):
        return out
    rim = round(40 * u)
    box = np.s_[max(0, ys.min() - rim):ys.max() + rim, max(0, xs.min() - rim):xs.max() + rim]
    was, now = (_lines(p[box], u) for p in (picture, draft))
    tone, tone_now = (_soft(p[box], 6 * u) for p in (picture, draft))
    wide = 11 * u
    power = _soft(was * was, wide)
    like = np.full(was.shape, -1, np.float32)
    steps = round(8 * u / 3)
    for dy in range(-steps, steps + 1):
        for dx in range(-steps, steps + 1):
            there, tone_there = (cv2.warpAffine(a, np.float32([[1, 0, 3 * dx], [0, 1, 3 * dy]]), now.shape[::-1],
                                                borderMode=cv2.BORDER_REPLICATE) for a in (now, tone_now))
            match = _soft(was * there, wide) / np.sqrt((power + 4) * (_soft(there * there, wide) + 4))
            # Lines alone are not enough: a bare bit of sleeve between two things that stayed has theirs.
            like = np.maximum(like, np.where(np.abs(tone - tone_there).max(-1) < 30, match, -1))
    same = (like > 0.55) & (np.sqrt(power) > 3) & old[box]   # as good as the same, and lines to tell it by
    same = _opened(_closed(same, round(5 * u)), round(9 * u)) & old[box]
    out[box] = _union(_blobs(same, least * u * u), same.shape)
    return out


# --- what may be drawn again -------------------------------------------------------------------------------------------

def _behind(things, body, u):
    """Of `things` (bool) those that go on in a line behind the `body` (bool, without the arms), as what she sits or leans on
    does, or what hangs on her back."""
    pieces, found = _blobs(things, round(2000 * u * u)), np.zeros_like(things)
    rows, columns = np.indices(things.shape, np.float32)
    for piece in pieces:
        ys, xs = np.nonzero(piece)
        middle = xs.mean(), ys.mean()
        spread, ways = np.linalg.eigh(np.cov(np.stack([xs, ys])))
        if spread[1] < 9 * spread[0]:   # not long
            continue
        x, y = ways[:, 1]
        along, across = (columns - middle[0]) * x + (rows - middle[1]) * y, np.abs((rows - middle[1]) * x - (columns - middle[0]) * y)
        strip = across < max(10 * u, 1.2 * sqrt(spread[0]))
        for ahead in (along, -along):
            end = ahead[piece].max()
            other = things & ~piece & strip & (ahead > end)
            if other.sum() < 1500 * u * u:
                continue
            between = strip & ~things & (ahead > end) & (ahead < np.quantile(ahead[other], 0.05))
            if between.any() and np.ptp(ahead[between]) > 30 * u and body[between].mean() > 0.6:
                found |= piece | _union([blob for blob in pieces if (blob & other).any()], things.shape)
    return found


def _arms_met(off, al, stays, new, u):
    """The draft `al` and its `new` arm (bool) with that arm moved to meet what `stays` (bool) of the old one in the picture `off`: it
    may lie a few pixels beside it, and the arm came out with a step where the one ends and the other begins. Further on, and beside
    the arm, the draft lies as it was. Also where it was moved (bool)."""
    goes_on = _opened(new & ~stays, max(1, round(9 * u)))
    shift = np.zeros((*new.shape, 2), np.float32)
    steps = np.arange(-round(ARM_OFF_BY * u), round(ARM_OFF_BY * u) + 1)
    ways = np.stack(np.meshgrid(steps, steps), -1).reshape(-1, 2).astype(np.float32)
    ways = ways[np.hypot(*ways.T) <= ARM_OFF_BY * u]
    for ending in _blobs(stays & _grown(goes_on, max(2, round(12 * u))), 60 * u * u):
        far = cv2.distanceTransform((~ending).astype(np.uint8), cv2.DIST_L2, 5)
        seen = np.argwhere(_grown(stays & (far < 45 * u), round(5 * u)) & ~_grown(goes_on, 1))[:, ::-1].astype(np.float32)
        if len(seen) < 300 * u * u:
            continue
        seen = seen[::len(seen) // 3000 + 1]
        at = seen[None] + ways[:, None]
        there = cv2.remap(al, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        wrong = np.abs(there - off[seen[:, 1].astype(int), seen[:, 0].astype(int)][None]).sum(-1).mean(1) + 0.1 * np.hypot(*ways.T) / u
        best, still = int(wrong.argmin()), int(np.abs(ways).sum(1).argmin())
        if wrong[best] < 0.8 * wrong[still]:
            near = np.clip(1 - far / (ARM_ROOM * u), 0, 1)
            near = near * near * (3 - 2 * near)
            shift = np.where((near > np.hypot(*shift.transpose(2, 0, 1)) / max(1e-3, np.hypot(*ways[best])))[..., None], near[..., None] * ways[best], shift)
    if not shift.any():
        return al, new, np.zeros_like(new)
    beside = cv2.distanceTransform((~new).astype(np.uint8), cv2.DIST_L2, 5)
    shift *= np.clip(1.5 - beside / (24 * u), 0, 1)[..., None]
    yy, xx = np.mgrid[0:new.shape[0], 0:new.shape[1]].astype(np.float32)
    at = xx + shift[..., 0], yy + shift[..., 1]
    moved = cv2.remap(new.astype(np.uint8), *at, cv2.INTER_NEAREST) > 0
    return cv2.remap(al, *at, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE), new | moved, np.hypot(*shift.transpose(2, 0, 1)) > 1


def _straps_met(off, al, straps, hid, new, u):
    """The draft `al` with each of the `straps` (bool, in the picture `off`) that went on behind the old arm (`hid`, bool) moved to
    meet both its ends, and where the draft's strap is taken beyond them, too (bool). Drawn anew, it lies a little beside them and
    runs another way: laid in between, it came out with a step or a fold at each. Along the strap the two come together; up to
    there it is the draft's. How far that lies off is told across the strap, by what the picture has of it right there. `new`
    (bool): the new arm, which stays."""
    reach, (yy, xx) = STRAP_NEAR * u, np.mgrid[0:hid.shape[0], 0:hid.shape[1]].astype(np.float32)
    ends, close, on_it = [], _grown(hid, max(1, round(5 * u))), np.zeros_like(hid)
    steps = np.arange(-round(STRAP_OFF * u), round(STRAP_OFF * u) + 1)

    def lies_off(part, across):
        """How far across the strap the draft has what the picture shows round this `part` of it; None for hardly any of it, NaN
        where the draft has nothing like it."""
        seen = np.argwhere(_grown(part, round(12 * u)) & ~close & ~_grown(new, round(8 * u)))[:, ::-1].astype(np.float32)
        if len(seen) < 0.4 * part.sum():
            return None
        seen = seen[::len(seen) // 6000 + 1]
        at = seen[None] + steps[:, None, None] * across
        there = cv2.remap(al, at[..., 0].astype(np.float32), at[..., 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        wrong = np.abs(there - off[seen[:, 1].astype(int), seen[:, 0].astype(int)][None]).sum(-1).mean(1) + 0.02 * np.abs(steps) / u
        best = int(wrong.argmin())
        return float(steps[best]) if wrong[best] < max(STRAP_LIKE, 0.6 * wrong[len(steps) // 2]) else np.nan

    for piece in _blobs(straps & ~close, 200 * u * u):
        for end in _blobs(piece & _grown(close, max(2, round(8 * u))), 30 * u * u):
            y, x = np.argwhere(end).mean(0)
            near = piece & (np.hypot(xx - x, yy - y) < reach)
            points = np.argwhere(near)[:, ::-1].astype(np.float32)
            size, along = np.linalg.eigh(np.cov(points.T))
            along = along[:, 1] * np.sign(along[:, 1] @ (np.float32([x, y]) - points.mean(0)) or 1)      # towards the arm
            if size[1] < 4 * size[0]:
                continue                                                   # no longer than wide: a buckle, a corner
            across = np.float32([-along[1], along[0]])
            back, aside = (x - xx) * along[0] + (y - yy) * along[1], (xx - x) * across[0] + (yy - y) * across[1]
            offs = []
            for far in range(0, STRAP_FAR + 1, STRAP_STEP):                # window by window away from the arm
                part = piece & (np.abs(back - far * u) < 0.7 * STRAP_STEP * u)
                offs.append(lies_off(part, across) if part.sum() > 100 * u * u else None)
                if offs[-1] is None or np.isnan(offs[-1]):
                    break
            if offs[0] is None:
                continue
            met = next((i for i in range(len(offs) - 1) if offs[i + 1] is not None and abs(offs[i]) <= STRAP_ON * u
                        and abs(offs[i + 1] - offs[i]) <= STRAP_ALONG * STRAP_STEP * u), 0)
            place = piece & (back > -STRAP_STEP * u) & (back < met * STRAP_STEP * u)
            if met and place.any():
                # all that lies between the one strap and the other, with their edges
                low, high = np.quantile(aside[place], (0.02, 0.98))
                lies = np.interp(back, np.arange(met + 1) * STRAP_STEP * u, offs[:met + 1])
                on_it |= ((aside > low + np.minimum(lies, 0) - 5 * u) & (aside < high + np.maximum(lies, 0) + 5 * u)
                          & (back > -2 * STRAP_STEP * u) & (back < met * STRAP_STEP * u) & ~close)
            much = offs[met] if not np.isnan(offs[met]) else 0
            ends.append((np.float32([x, y]), along, met * STRAP_STEP * u, much * across))
    shift, much = np.zeros((*hid.shape, 2), np.float32), np.zeros(hid.shape, np.float32)
    for i, (a, out, far_a, off_a) in enumerate(ends):
        for b, back, far_b, off_b in ends[i + 1:]:
            line, long = b - a, float(np.linalg.norm(b - a))
            if long < 1 or min(line @ out, -line @ back) < STRAP_BENT * long or not (off_a.any() or off_b.any()):
                continue
            a, b = a - far_a * out, b - far_b * back                       # from where the picture's goes on to where it does
            line, long = b - a, float(np.linalg.norm(b - a))
            on = np.clip(((xx - a[0]) * line[0] + (yy - a[1]) * line[1]) / long ** 2, 0, 1)
            aside = np.hypot(xx - a[0] - on * line[0], yy - a[1] - on * line[1])
            here = np.clip((STRAP_ROOM * u - aside) / (0.5 * STRAP_ROOM * u), 0, 1)
            on = on * on * (3 - 2 * on)                                    # at each end it goes on the way it came
            shift += here[..., None] * (off_a + on[..., None] * (off_b - off_a))
            much += here
    on_it &= ~_grown(new, round(6 * u))
    if not much.any():
        return al, on_it
    shift *= (_soft(~_grown(new, round(6 * u)), 3) / np.maximum(much, 1))[..., None]
    return cv2.remap(al, xx + shift[..., 0], yy + shift[..., 1], cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE), on_it


@dataclass
class Place:
    """One place drawn by itself. `box`: of the picture; `size`: the drawing's; `weights`: how early each pixel of the
    drawing is let go (L: 255 from the first step, 0 never); `start`: what it is drawn from; `design`: the crop as it was,
    and the old arm where it reached further."""

    box: tuple
    size: tuple
    weights: Image.Image
    start: Image.Image
    design: Image.Image
    stays: str = ""
    gone: bool = False
    armed: bool = False
    flat: bool = False
    carried: bool = False
    bare: bool = False


@dataclass
class Plan:
    before: np.ndarray              # H, W, 3 float32: the original
    was: np.ndarray                 # what fell away on bare ground already gone
    picture: np.ndarray             # and with the drawings put in so far
    draft: np.ndarray               # the draft, laid on it
    ground: np.ndarray
    u: float
    old: np.ndarray                 # the moved arms as they were, bool
    new: np.ndarray                 # and as the draft shows them
    stays: np.ndarray               # the parts of the old arms that did not move
    whole: np.ndarray               # and the pieces of them that something only passes in front of
    prop: np.ndarray                # what the hands that went away held
    hangs: np.ndarray               # and where the draft shows it still
    brought: np.ndarray             # what the hands that came bring
    straps: np.ndarray              # the straps of the picture
    strap: np.ndarray               # one beside an old arm that is the draft's up to where both run together
    bent: np.ndarray                # where the draft was moved to meet the picture: there it is unlike what lies beside it
    settled: np.ndarray             # where the picture shows already what belongs there
    kept: np.ndarray                # what the caller wants kept (a face), where anything drawn is told apart in `laid`:
    laid: np.ndarray                # 2 in front of it (the new arm), 1 where the old arm was taken off it, uint8
    arms: tuple = (False, False)
    third: bool = False             # whether the draft shows a third hand, one that should have gone
    lacks: bool = False             # whether it shows one hand too few (`lacks_a_hand`)
    clings: bool = False            # whether a hand is still on her weapon, where it was
    places: list = field(default_factory=list)

    def put(self, index, drawn, parts):
        """The drawing of place `index` put into `picture`; `parts`: what the segmenter finds on it (DRAWN_PHRASES)."""
        _put(self, self.places[index], drawn, parts)

    def unfit(self, pose):
        """Whether the draft is none to go on from: a third hand, one too few, or one still on her weapon though the words of the
        `pose` move both and do not speak of it."""
        return self.third or self.lacks or self.clings and all(arms_named(pose)) and not ARMED.search(pose)

    @property
    def image(self):
        return Image.fromarray(np.uint8(np.clip(np.rint(self.picture), 0, 255)))

    @property
    def over(self):
        """What was drawn on the kept places, as a mask (L): ARM_BEFORE where an arm lies in front of them, ARM_OFF where the old
        one was taken off them. None when nothing was."""
        laid = np.where(self.kept, self.laid, 0)
        return Image.fromarray(np.uint8([0, ARM_OFF, ARM_BEFORE])[laid]) if laid.any() else None


def plan(picture, draft, parts, parts_now, was, now, which, u, keep=None, armed=False):
    """What is drawn again of `picture` (RGB) for the pose of `draft` (`aligned`), or None when nothing of the arms changed.
    `parts`, `parts_now`: bool masks by phrase on the picture (ARM_PHRASES, PROP_PHRASES) and on the draft (ARM_PHRASES, and
    WEAPONS where the picture has one); `was`, `now`: the joints of both, (points, scores); `which`: the arms that moved by
    these (`moved`); `keep` (bool): places never drawn except where an arm was or comes in front of them (a face); `armed`:
    whether the pose is one with her weapon (ARMED)."""
    off, al = (np.asarray(p.convert("RGB")).astype(np.float32) for p in (picture, draft))
    shape = off.shape[:2]
    height, width = shape
    ground = ground_of(off)
    kept = np.zeros(shape, bool) if keep is None else keep
    keep = _closed(kept, round(18 * u))

    def r(n):
        return max(1, round(n * u))

    def px(n):
        return n * u * u

    changed = _apart(off, al, 3 * u) > 22
    hands = Hands(parts["hand"], parts_now["hand"], was, now, off, al, changed, u)
    which, points, points_now = _told(hands, was, now, which, u)
    old = _arm(parts, points, which, hands.gone, hands.stay, changed, u)
    new = _arm(parts_now, points_now, which, hands.came, hands.same, changed, u)
    if not old.any() and not new.any():
        return None
    difference = _apart(off, al, 6 * u)

    # What stays of the old arm; a separate piece of it (an upper sleeve) that a hand only passes in front of stays whole.
    stays = _stays(off, al, old, u)
    whole = np.zeros(shape, bool)
    for piece in _blobs(_opened(old, r(6)), px(1500)):
        seen = piece & ~(new & ~_grown(stays, r(6)))
        other = _opened(seen & ~_grown(stays, r(4)), r(9))
        if (piece & stays).sum() > px(1500) and other.sum() < 0.12 * seen.sum():
            whole |= _grown(piece, r(4)) & (old | _grown(stays, 2))
    whole &= ~_grown(_opened(new & ~_grown(stays, r(6)) & (difference > 25), r(6)), r(2))   # what is in front of it
    # An arm whose hand the draft shows still, as a third, went all the same: that the rest of it is there tells nothing.
    for piece in _blobs(old) if hands.left else ():
        if any((piece & hand).any() for hand in hands.left):
            stays &= ~piece
            whole &= ~_grown(piece, r(5))

    # A hand that stays is held, but for where the new arm comes in front of it. Of an old arm beside it no more than the
    # line between them.
    matched = _union(hands.matched, shape)
    hand = _grown(matched, r(5)) | _grown(_union(hands.stay, shape) & ~matched, r(5)) & ~_grown(new, r(8))
    hand &= ~(_grown(old, r(6)) & ~_with_line(off, hand & _union(hands.stay, shape), u))

    # What a hand that went away held goes with it, unless one that stays holds it too: her weapon (on both sides of her, if it
    # goes on behind her, but not where she sits on it or has it on her back and the draft leaves it there); anything else of
    # which the draft shows only the bare ground behind; a strap, but for one that only runs behind the hand.
    figure, bare_now = figure_share(off, ground), _opened(figure_share(al, ground) < 0.15, r(3))   # no speck of its colour
    hers = _closed(_union([parts[phrase] for phrase in WEAPONS], shape), r(3))
    body = (figure > 0.5) & ~_union([parts[phrase] for phrase in (*WEAPONS, *ARM_PHRASES)], shape)
    behind = np.zeros(shape, bool) if armed else _behind(hers, body, u)
    carried = behind.any() and (difference[behind & ~_grown(old | new, r(6))] < 25).mean() > 0.6
    gone, came = (_grown(_union(found, shape), r(8)) for found in (hands.gone, hands.came))
    dropped, unarmed = np.zeros(shape, bool), False
    # and so does a third hand that the draft left where one was
    prop = _union(hands.left, shape)
    things = [(phrase, blob | behind if phrase != "strap" and (blob & behind).any() else blob)
              for phrase in (*WEAPONS, "strap") if phrase == "strap" or not carried
              for blob in _blobs(_closed(parts[phrase], r(3)), px(400))]
    things += [("", blob) for blob in _blobs(_opened((figure > 0.5) & bare_now & ~_grown(old, r(3)), r(5)), px(400))]
    round_gone = _grown(gone, r(6))   # what is found without a name starts beside the arm
    things = [(phrase, blob) for phrase, blob in things
              if (blob & (gone if phrase else round_gone)).sum() > px(150) and (blob & hand).sum() <= px(150)]
    # The hand cuts what it holds into pieces: a weapon is as large as all of them.
    large = {phrase: sum(blob.sum() for other, blob in things if other == phrase) > px(5000) for phrase in WEAPONS}
    for phrase, blob in things:
        if (difference[blob] > 25).mean() > 0.6 if phrase == "strap" else not phrase or large[phrase]:
            prop |= blob
            if phrase != "strap":
                dropped |= blob
                unarmed |= phrase in WEAPONS
    # The draft may leave the weapon that went hanging in the air, there or beside it: it is no new arm, nor did what it hides
    # of the old sleeve stay. For a pose with the weapon it is where the draft shows it in her hand. (One that stays as another
    # thing goes is drawn from the draft: taken for hanging, too, its edge was painted over in torn patches.)
    stays = _union(_blobs(stays & ~_grown(prop, r(5)), px(2500)), shape)
    whole &= ~_grown(prop, r(5))
    by_prop = _grown(prop, r(8))
    weapon = _closed(_union([parts_now[phrase] for phrase in WEAPONS if phrase in parts_now], shape), r(3))
    hangs = weapon_new = np.zeros(shape, bool)
    if armed:
        weapon_new = _union([blob for blob in _blobs(weapon & (difference >= 16) & ~hand, px(400))
                             if (blob & came).sum() > px(150)], shape)
    else:
        hangs = _grown(_stays(off, al, by_prop, u, 200), r(6)) & by_prop
        if unarmed:
            hangs |= _grown(weapon, r(4)) & ~_grown(hand, r(8))
    new = (new & ~by_prop) | _opened(new & by_prop & ~hangs & (difference >= 16), r(6))
    # What a hand that came brings: all that is new beside it, a finger the masks missed or a thing the pose puts there,
    # but no weapon the pose does not speak of.
    brought, unsaid = weapon_new, np.zeros(shape, bool) if armed else _grown(weapon, r(4))
    for blob in _blobs(_opened((difference > 40) & ~_grown(old | new | prop, r(4)) & ~unsaid, r(5)), px(200)):
        if (blob & _grown(came, r(6))).sum() > px(100):
            brought = brought | _grown(blob, r(8)) & changed & ~unsaid
    new |= brought
    arms = (old | new) & ~stays
    # Away from all that stays or comes, where the draft shows bare ground, or only that weapon, they are gone without a
    # drawing, and with them the loose bits round them (drops, splinters).
    goes = _grown(old & ~stays & ~whole | prop, r(6))
    rest = (figure > 0.02) & ~goes
    for blob in _blobs(rest & _grown(goes, r(120))):
        if blob.sum() < px(1500) and bare_now[blob].mean() > 0.5 and not (_grown(blob, 1) & rest & ~blob).any():
            goes |= _grown(blob, r(3))
    far = goes & ~_grown(rest & ~goes | new, r(16))
    clear = far & bare_now
    there = far & ~clear
    # That weapon hangs in the air where the nearest beside it is this ground; before her body it does not.
    _, nearest = cv2.distanceTransformWithLabels(there.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    on_ground = np.zeros(nearest.max() + 1, bool)
    on_ground[nearest[~there]] = bare_now[~there]
    clear |= _opened(there & hangs & on_ground[nearest], r(4))
    for blob in _blobs(far & ~clear, 1):   # and small remains and smudges of the draft on it
        rim = _grown(blob, 2) & ~blob & far
        if blob.sum() < px(1500) and rim.any() and clear[rim].mean() > 0.6:
            clear |= blob
    untouched = off.copy()
    off[clear] = ground
    arms &= ~clear
    difference = _apart(off, al, 6 * u)

    # The place: what changed strongly at the arms, less strongly beside that, and a new arm where none was, unless the
    # picture there is the old one (a mask that ran over the chest).
    strong = np.zeros(shape, bool)
    by_arms = _grown(arms, r(10))
    for blob in _blobs(_opened(difference > 40, r(5)), px(500)):
        if ((blob & by_arms).sum() > max(px(300), 0.3 * blob.sum()) and (blob & (difference > 80)).sum() > px(200)):
            strong |= blob
    fresh = _union([blob for blob in _blobs(_opened(new & ~_grown(old, 2), r(5)), px(200))
                    if (difference[blob] > 25).mean() > 0.5], shape)
    # (and a hand that came, though the sleeve found round it is as large as a coat, most of which did not change)
    fresh |= _opened(_union(hands.came, shape) & new & ~_grown(old, 2) & (difference > 25), r(5))
    strong &= ~stays
    fresh &= ~stays
    place = _opened(strong | fresh | ((difference > 16) & _grown(arms, r(4)) & _grown(strong | fresh, r(40))), r(6)) | strong
    place = _closed(place, r(16))
    for hole in _blobs(~place):
        if hole.sum() < px(9000):
            place |= hole
    place = _union(_blobs(place, px(2500)), shape) & _grown(arms, r(22))
    # A strap the new arm crosses is free beside it: in front or behind, the drawing decides for all of it.
    # So is one that went on behind the old arm: its two ends seldom meet there.
    went = _grown(old & ~stays & ~whole, r(6))
    al, new, bent = _arms_met(untouched, al, stays, new, u)
    al, strap = _straps_met(untouched, al, parts["strap"], old & ~stays & ~whole, new, u)
    strap &= ~(keep | hand)
    bent |= strap
    crossed = strap | _union([blob & _grown(new | went, r(60)) for blob in _blobs(
        _closed(parts["strap"] | (parts["bag"] & _grown(new, r(60))), r(3)), px(200)) if (blob & (new | went)).sum() > px(100)], shape)
    other = strong & (_apart(off, al, 2 * u) > 40)
    settled = _opened(~(_grown(old & ~stays & ~whole | prop, r(4)) | _grown(other, r(3)) | _grown(crossed, r(5))
                        | _grown(new & ~stays, r(16))), r(3))
    # What goes and is not cleared, as it lies close to what stays, is drawn however narrow it is: the edge of an old sleeve stayed
    # beside her weapon, a change too small for a place.
    remains = _union(_blobs(_opened(goes & ~clear & bare_now & (figure > 0.5), r(2)), px(60)), shape)
    place = (place | crossed | remains) & ~stays & ~clear
    if not place.any():
        return None
    low = int(np.nonzero(place)[0].max())   # how far down the arms reach
    place |= _grown(prop, 3) & ~clear

    # Free: the place with room round it, all of an arm that moves (cut by a held place it breaks there), and the bare
    # ground beside it; no thin held tongue between two free places.
    bare = figure_share(off, ground) < 0.02
    beside = cv2.distanceTransform((~place).astype(np.uint8), cv2.DIST_L2, 5) < 70 * u
    row = np.arange(height)[:, None]
    arm = place & arms
    for _ in range(4):
        arm = _grown(arm, r(18)) & arms & ~_grown(hand, r(20))
    free = _grown(place, r(18)) | _grown(arm, r(40)) | (bare & beside & (row < low - r(10)))
    free = ~_opened(~free, r(30))
    # What is held whatever lies round it: a hand that stays and the weapon in it, and what is to be kept; but not where an
    # arm was in front of it, or comes there.
    over = _opened(new & keep & (difference > 25), r(6))
    weapons = [blob for phrase in ("gun", "weapon") for blob in _blobs(_closed(parts[phrase], r(3)) & ~prop, px(200))]
    holding = _union([blob for blob in weapons if carried or (blob & _grown(hand, r(8))).sum() > px(60)], shape)
    held = (keep & ~_grown(old | over, r(10)) | hand
            | holding & ~_grown(_opened((old | new) & ~hand, r(6)), r(6)))
    free &= ~held
    free &= ~(stays & ~_grown(arms & ~(old & ~new), r(12)) & ~_grown(prop, 3))

    # A place with nothing of her beside it and no new arm in it is the ground: drawn, the model would fill it with anything.
    for blob in _blobs(free, px(6000)):
        if (blob & new).sum() < px(200) and ((figure_share(off, ground) > 0.3) & ~goes & _grown(blob, r(12))).sum() < px(300):
            off[blob & goes] = ground
            place &= ~blob
            free &= ~blob

    laid = (np.abs(off - untouched).max(-1) > 12).astype(np.uint8)
    found = Plan(untouched, off, off.copy(), al, ground, u, old, new, stays, whole, prop, hangs, brought, parts["strap"], strap, bent,
                 settled, kept, laid, which, hands.third, clings=bool((holding & _grown(hand, r(8))).sum() > px(150)))
    for blob in sorted(_blobs(free, px(6000)), key=lambda b: np.nonzero(b)[1].mean()):
        if (blob & place).sum() > px(2500) or (blob & remains).sum() > px(400):
            made = _place(found, blob, place, held)
            left, top, right, bottom = made.box
            at = np.s_[top:bottom, left:right]
            seen = _union([blob for blob in _blobs(hand, px(300)) if blob[at].sum() > 0.5 * blob.sum()], shape)
            if seen.any():
                made.stays = "gun" if (holding & _grown(seen, r(6))).sum() > px(150) else "hand"
            made.gone, made.armed = bool((blob & dropped).any()), bool((blob & weapon_new).any())
            made.carried = bool(carried and (blob & _grown(hers, r(20))).any())
            made.bare = bool(not made.stays and (blob & new).sum() < px(200))
            found.places.append(made)
    return found if found.places else None


def _place(found, free, place, held):
    """The `free` blob (bool) as a `Place`: its box, how early what is let go (never what is `held`), and what it is drawn
    from."""
    u, (height, width) = found.u, free.shape
    ys, xs = np.nonzero(free)
    wide, high = np.ptp(xs) + 1, np.ptp(ys) + 1
    rim = min(170 * u, max(90 * u, 0.3 * max(wide, high)))
    box = [max(0, xs.min() - rim), max(0, ys.min() - rim), min(width, xs.max() + rim), min(height, ys.max() + rim)]
    for a, limit in ((0, width), (1, height)):   # no narrower than four fifths of its other side
        lack = 0.8 * (box[3 - a] - box[1 - a]) - (box[a + 2] - box[a])
        if lack > 0:
            box[a], box[a + 2] = max(0, box[a] - lack / 2), min(limit, box[a + 2] + lack / 2)
    left, top, right, bottom = box = tuple(int(round(v)) for v in box)
    wide, high = right - left, bottom - top
    larger = max(min(MOST_LARGER, sqrt(PIXELS / (wide * high))), sqrt(1.05 * LEAST_PIXELS / (wide * high)))
    size = tuple(max(LEAST_SIDE, round(v * larger / GRID) * GRID) for v in (wide, high))

    def crop(a):
        return a[top:bottom, left:right]

    def drawn(a, how=cv2.INTER_AREA):
        return cv2.resize(crop(a).astype(np.float32), size, interpolation=how)

    # Let go from the first step inside, later the further out, never on what is held.
    away = np.clip(1 - cv2.distanceTransform((~free).astype(np.uint8), cv2.DIST_L2, 5) / (26 * u), 0, 1)
    weights = away * away * (3 - 2 * away)
    weights[held] = 0
    weights = np.where(drawn(free) >= 0.5, 1, np.minimum(drawn(weights), 0.99)).astype(np.float32)

    # The draft where the old arm was, with what its hand held, and where the new one is.
    let = np.zeros(free.shape, np.float32)
    let[top:bottom, left:right] = cv2.resize(weights, (wide, high))
    own = found.stays | found.whole
    was_there = _grown((found.old & ~own) | found.prop, round(5 * u)) & ~(own & ~_grown(found.prop, round(5 * u)))
    own &= ~(found.whole & found.new & ~found.stays)
    arm = place & found.new
    for _ in range(4):
        arm = _grown(arm, round(18 * u)) & found.new & ~own
    sketch = (was_there | found.strap | (_grown(arm, 2) & ~own)) & (let > 0.5)
    # What is left between the two and looks otherwise in the draft (a band round the sleeve, half of it under the new one) is
    # the draft's, too, whole: half and half its pattern is a jumble.
    rest, other = _closed(sketch, round(50 * u)) & ~sketch & (let > 0.5) & ~own, _apart(found.draft, found.was, 6 * u) > 25
    for blob in _blobs(rest, 60 * u * u):
        if (blob & other).sum() > 0.3 * blob.sum():
            sketch |= blob
    q = (_soft(sketch, 1.2) * np.clip(2 * let - 1, 0, 1))[..., None]
    start = found.was * (1 - q) + found.draft * q
    # Along its edge the draft counts only where it goes on with what lies outside. Where it has that further off (a
    # collar between the fingers, a strap), the edge takes the colours from there and none of the draft's lines.
    rim = (_grown(was_there, round(10 * u)) & ~_grown(was_there, 2) & ~_grown(found.new, 2) & ~found.bent).astype(np.float32)
    seen_there = _soft(rim, 8 * u)
    unlike = _soft(np.minimum(_apart(found.draft, found.was, 1.5), 80) * rim, 8 * u) / np.maximum(seen_there, 1e-3)
    unfit = was_there & ~_shrunk(was_there, round(14 * u)) & (seen_there > 0.02) & (unlike > 35) & (let > 0.5)
    start = _painted(start, _union(_blobs(_opened(unfit, round(3 * u)), 200 * u * u), unfit.shape), u, inside=was_there)
    weights = np.minimum(weights, np.where(drawn(found.settled) >= 0.5, LAST, START))
    # What hangs there still, painted over; nothing painted lies under the soft border.
    hangs = found.hangs & was_there & (let > 0.98)
    if hangs.any():
        start = _painted(start, hangs, u)
        patch = drawn(hangs, cv2.INTER_NEAREST) > 0
        weights = np.maximum(weights, np.where(_grown(patch, 8), 1, _soft(_grown(patch, 12), 4) * 0.98))
    weights[drawn(held) >= 0.5] = 0   # whatever lies beside it

    def image(a, box):
        left, top, right, bottom = box
        return Image.fromarray(np.uint8(np.clip(np.rint(a[top:bottom, left:right]), 0, 255)))

    ys, xs = np.nonzero(found.old & ~own)
    seen = box
    if len(ys):
        rim = round(30 * u)
        seen = (max(0, min(left, int(xs.min()) - rim)), max(0, min(top, int(ys.min()) - rim)),
                min(width, max(right, int(xs.max()) + rim)), min(height, max(bottom, int(ys.max()) + rim)))
    return Place(box, size, Image.fromarray(np.uint8(np.rint(weights * 255))), image(start, box), image(found.before, seen),
                 flat=bool(hangs.any()))


def _painted(picture, gone, u, colours=6, inside=None):
    """`picture` with `gone` painted in flat pieces: every pixel the main colour of the nearest place round it that is no
    line (and not `inside`), so that nothing of what was there is left to copy."""
    out = picture.copy()
    if not gone.any():
        return out
    ring = _grown(gone, round(14 * u)) & ~_grown(gone, 2) & ~_grown(_ink(picture, u), 1)
    if inside is not None:
        ring &= ~_grown(inside, 2)
    if ring.sum() < colours:
        return out
    cv2.setRNGSeed(1)
    _, labels, centres = cv2.kmeans(picture[ring].astype(np.float32), colours, None, (3, 40, 0.5), 4, cv2.KMEANS_PP_CENTERS)
    _, nearest = cv2.distanceTransformWithLabels((~ring).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    at = np.zeros(nearest.max() + 1, np.int32)
    at[nearest[ring]] = labels[:, 0]
    pieces = np.stack([_soft(at[nearest] == i, 9 * u) for i in range(colours)]).argmax(0)
    q = _soft(gone, 1.2)[..., None]
    q[gone] = 1
    return out * (1 - q) + centres[pieces] * q


# --- put back ----------------------------------------------------------------------------------------------------------

def _put(found, place, drawn, parts):
    left, top, right, bottom = place.box
    at, size, u = np.s_[top:bottom, left:right], (right - left, bottom - top), found.u
    o, ground = found.was[at], found.ground   # (another place's drawing may already be in `picture`)
    weights = cv2.resize(np.asarray(place.weights, np.float32) / 255, size, interpolation=cv2.INTER_LINEAR)
    old, prop, stays, whole, brought = (m[at] for m in (found.old, found.prop, found.stays, found.whole, found.brought))
    masks = {name: cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0 for name, mask in parts.items()}
    d, share = _in_place(np.asarray(drawn.convert("RGB")).astype(np.float32), o, weights, ground, size, u)
    specks = _specks(share, (old | prop) & ~brought, u)
    d[specks], share[specks] = ground, 0
    torn = _torn(share, masks["sleeve"], masks["hand"] | masks["glove"], u)
    if torn.any():
        d = cv2.inpaint(np.uint8(d), np.uint8(torn), 3, cv2.INPAINT_TELEA).astype(np.float32)
        share[torn] = 1

    # The new arm. What is found as a sleeve also covers the old sleeve that stays and a shawl beside it: there it counts
    # only where the drawing shows something else than the picture.
    other = _opened(_apart(d, o, 2) > 22, 3)
    arm = _closed(masks["arm"] | masks["hand"] | masks["glove"]
                  | (masks["sleeve"] & ~stays & ~whole & _grown(other, 3)), round(4 * u))
    arm = _union([blob for blob in _blobs(arm) if (blob & (weights > 0.5)).sum() > 400 * u * u], arm.shape)
    d = _inked(d, arm, share, found)
    # The drawing has a strap a little beside the picture's too: it is taken to where both run together, and meets it there.
    d, strap = _straps_met(o, d, found.straps[at], old & ~stays & ~whole, arm, u)
    strap = (strap if strap.any() else found.strap[at]) & (weights > 0.1)

    away, same = _left(found, at, d, o, arm, weights, old | prop | brought)
    settled = _shrunk(found.settled[at] & (_apart(d, o, 2) < 25), 4)   # clear of whatever else was drawn there
    keep = (stays | (whole & ~_grown(arm, 6)) | settled) & ~_grown(arm, 3)
    ours = ((_grown(arm, 3) & (weights > 0.1)) | _shrunk(away, 3)) & ~keep | (strap & ~(stays | whole))
    theirs = (_shrunk(weights < 0.02, 3) | keep | _shrunk(same, 5) | (_shrunk(same, 2) & ~_grown(arm, 8))) & ~ours
    theirs &= ~_grown(arm, 3) | (weights < 0.02)
    q = _soft(_seam(o, d, theirs, ours), 0.8)[..., None]
    q[weights < 0.004] = 0   # never let go: its own pixels
    found.picture[at] = d * q + found.picture[at] * (1 - q)
    if found.kept[at].any():
        _told_apart(found, at, arm, masks, old | prop)


def _told_apart(found, at, arm, masks, gone):
    """Marks in `found.laid` which of what is drawn anew lies in front of the kept places: the new arm to its outline, not
    what shows between its fingers."""
    u = found.u
    new = np.abs(found.picture[at] - found.before[at]).max(-1)
    hand, round_hands = masks["hand"] | masks["glove"], np.zeros(arm.shape, np.uint8)
    for blob in _blobs(hand & arm, 100 * u * u):
        cv2.fillConvexPoly(round_hands, cv2.convexHull(np.argwhere(blob)[:, ::-1].astype(np.int32)), 1)
    # The mask of a whole arm does not tell fingers apart, those of a hand and a sleeve do.
    shape = arm & (hand | masks["sleeve"] | (round_hands == 0))
    edge = max(1, round(2 * u))
    front = _closed(_shrunk(shape, edge) | (_grown(shape, edge) & (new > 24)), 1)
    front |= _closed(_grown(found.brought[at], round(4 * u)) & (new > 24), round(3 * u))
    behind = _closed(_grown(gone, round(3 * u)) & (new > 12), 2)
    found.laid[at] = np.maximum(found.laid[at], np.where(front, 2, behind).astype(np.uint8))


def _in_place(drawn, o, weights, ground, size, u):
    """The drawing (float32) at the size of its box, in the picture's colours: its ground made the picture's, and the
    offset read where it was held to a plain place taken off. With it how much of the figure each pixel shows."""
    figure = figure_share(o, ground)
    bare = cv2.resize(_shrunk(figure < 0.02, 15).astype(np.uint8), drawn.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    bare &= np.abs(drawn - ground).max(-1) < 40   # and still is
    its_ground = np.median(drawn[bare], axis=0) if bare.sum() > 200 else ground
    d = np.asarray(Image.fromarray(np.uint8(drawn)).resize(size, Image.Resampling.LANCZOS)).astype(np.float32)
    plain = _shrunk((weights == 0) & (figure > 0.98), 3) & (np.abs(o - _soft(o, 2)).max(-1) < 3)
    offset = np.median((o - d)[plain], axis=0) if plain.sum() > 200 else np.zeros(3, np.float32)
    share = np.clip((figure_share(d, its_ground) - 0.04) / 0.92, 0, 1)
    # Smudges the model leaves on the ground where something was: faint, and not the soft edge of anything solid (far from it,
    # or too broad for one). Only a key colour tells them from pale cloth.
    if _key(ground):
        faint, away = share < 0.35, cv2.distanceTransform((share < 0.6).astype(np.uint8), cv2.DIST_L2, 5)
        share[(faint & (away > np.where(figure < 0.02, 3, 10) * max(u, 0.7))) | _opened(faint & (share > 0), max(2, round(1.5 * u)))] = 0
    a = share[..., None]
    d = np.clip(d + (1 - a) * (ground - its_ground) + a * offset, 0, 255).astype(np.float32)
    d[share == 0] = ground
    return d, share


def _specks(share, gone, u, most=1500):
    """The loose specks of a drawing (`share`: how much of the figure each pixel shows) where something is `gone`: rests of it."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats((share > 0).astype(np.uint8))
    there = np.bincount(labels[_grown(gone, round(6 * u))], minlength=count) > 0
    there &= stats[:, cv2.CC_STAT_AREA] < most * u * u
    there[0] = False
    return there[labels]


def _torn(share, sleeve, hand, u):
    """Where the ground of a drawing (`share`: how much of the figure each pixel shows) shows through a hole that the `sleeve` and the
    `hand` in it close in, with the soft edge of that: the two were drawn apart. A gap that opens to a side is none."""
    out, solid = np.zeros(share.shape, bool), share > 0.5
    sleeve, hand = sleeve & solid, hand & solid
    if sleeve.any() and hand.any():
        for blob in _blobs(_closed(sleeve | hand, round(8 * u)) & ~solid, 15 * u * u):
            rim = _grown(blob, round(4 * u)) & ~blob
            if solid[rim].mean() > 0.9 and min(sleeve[rim].mean(), hand[rim].mean()) > 0.2:
                out |= _grown(blob, max(1, round(1.5 * u)))
    return out


def _left(found, at, d, o, arm, weights, core):
    """Of the place the old arm and its prop were, and what a new hand brings is (`core`): where something else is now
    (`away`: the drawing's), and where both show the `same` (a piece of the old sleeve that stayed: the picture's)."""
    u = found.u
    ld, lo = d @ LUMA, o @ LUMA
    # Beside the new arm only what is not the arm is compared: the old sleeve it passes in front of stays the old sleeve.
    see = (~_grown(arm, 2)).astype(np.float32)
    near = _grown(arm, round(18 * u)) & ~_grown(arm, 2)

    def look(a, sigma, only):
        return _soft(a * see, sigma) / np.maximum(_soft(see, sigma), 0.05) if only else _soft(a, sigma)

    def compared(only):
        vd, vo = ld - look(ld, 12, only), lo - look(lo, 12, only)
        if only:
            vd, vo = vd * see, vo * see
        power, own = look(vd * vd, 6, only), look(vo * vo, 6, only)
        like = look(vd * vo, 6, only) / np.sqrt(power * own + 16)
        off = np.sqrt(look(((d - o) ** 2).mean(-1), 4, only))
        broad = np.stack([look(d[..., i] - o[..., i], 5, only) for i in range(3)], -1)
        return like, off, np.abs(broad).max(-1) > 25, own

    like, off, broad, lines = compared(False)
    beside = compared(True)
    like, off, broad = (np.where(near, b, a) for a, b in zip((like, off, broad), beside))

    # What the masks of the old arm missed: draft and drawing, made apart, show the same other thing there than the picture
    # does. One of them alone is the model's own slip.
    draft = found.draft[at]
    to_draft, to_drawn, between = _apart(draft, o, 2), _apart(d, o, 2), _apart(draft, d, 2)
    missed = ((to_draft > 25) & (to_drawn > 25) & (between < 0.5 * np.minimum(to_draft, to_drawn))
              & ~_grown(arm, 3) & _grown(core, round(40 * u)))
    first = _grown(core, round(4 * u))
    count, labels = cv2.connectedComponents((_opened(missed, 1) | first).astype(np.uint8))
    old = np.isin(labels, np.unique(labels[first])) & (labels > 0) & (weights > 0.25)

    same = ~broad & ((like > 0.5) | (off < 4))
    same = _opened(same | ~old, round(14 * u)) & old
    same = _union([blob for blob in _blobs(same, 2500 * u * u)
                   if (like[blob] > 0.5).mean() > 0.3 and lines[blob].mean() > 9], same.shape)
    away = old & ~same
    # A small piece that differs with nothing round it but the same old sleeve, or the new arm: the model's slip.
    for blob in _blobs(away & ~_grown(arm, 3), 30):
        if blob.sum() >= 4000 * u * u:
            continue
        rim = _grown(blob, 2) & ~blob & (weights > 0.25)
        by_same, by_arm = ((rim & m).sum() / max(rim.sum(), 1) for m in (same, _grown(arm, 3)))
        thick = cv2.distanceTransform(blob.astype(np.uint8), cv2.DIST_L2, 3).max()
        if thick < 16 * u and by_same > 0.35 and by_same + by_arm > 0.6:
            away, same = away & ~blob, same | blob
    return away, same


def _cut(cost, ours, theirs):
    """The cheapest border between `ours` (always the drawing's) and `theirs` (never), as what is the drawing's; `cost`,
    0 to 1, for each pixel it passes. A graph cut."""
    picture = np.zeros((*cost.shape, 3), np.float32)
    picture[..., 0] = np.sqrt(np.clip(cost, 0, 1) * 900)
    masks = [cv2.UMat(np.uint8(m) * 255) for m in (~ours, ~theirs)]
    cut = cv2.detail_GraphCutSeamFinder("COST_COLOR").find([picture, np.zeros_like(picture)], [(0, 0), (0, 0)], masks)
    cut = (cut if cut is not None else masks)[1]
    return (cut.get() if isinstance(cut, cv2.UMat) else cut) > 0


def _seam(o, d, theirs, ours, reach=8, far=60):
    """What is taken from the drawing `d`: `ours` and as much round it as the two pictures need to meet. The border stays
    within `reach` of it, and goes further out only where no way that close joins them."""
    apart = _apart(d, o, 1)
    near = cv2.distanceTransform((~ours).astype(np.uint8), cv2.DIST_L2, 5)
    cost = 0.02 + 0.9 * np.clip(apart / 50, 0, 1) ** 2
    band = near <= reach
    for _ in range(4):
        taken = _cut(cost, ours, theirs | ~band)
        rim = _grown(taken, 1) & ~taken
        bad = rim & (apart > 25) & ~_grown(theirs, 2)
        wider = band | (_grown(bad, far // 2) & (near <= far))
        if bad.sum() < 12 or (wider == band).all():
            break
        band = wider
    return taken


# --- the line ----------------------------------------------------------------------------------------------------------

STEP = 0.25


def _round(values, sure, width=21):
    """`values` along a closed contour smoothed, only the `sure` ones counting."""
    q = np.hanning(width + 2)
    q /= q.sum()
    count = len(values)

    def soft(a):
        return np.convolve(np.tile(a, 3), q, "same")[count:2 * count]

    return soft(np.where(sure, values, 0)) / np.maximum(soft(sure.astype(float)), 1e-3)


def _middle(values, reach):
    return np.array([np.median(np.take(values, range(i - reach, i + reach + 1), mode="wrap")) for i in range(len(values))])


def _outline(picture, share, ground, mask, search=2.75):
    """The line along the edge of `mask` in a `picture` whose `ground` shows by 1 - `share`: for each contour a dict of
    arrays, a value for each of its points. `at`: the point on the line itself; `inner`, `outer`, `ink`: the colours on both
    sides and of the line; `level`: how dark it gets, `depth`: below its lighter side, `width`; `edge`: whether two
    different things meet there; `bare`: with no line drawn between them; `free`: with the ground on one side, which runs
    into the line and its colour."""
    # A key colour runs into the line beside it and changes how dark it looks: BESIDE for it.
    picture = picture + (1 - share)[..., None] * (BESIDE - ground)
    light = (picture @ LUMA).astype(np.float32)
    height, width = light.shape
    soft = _soft(mask, 1.5)
    gx, gy = cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)
    found = []
    for contour in cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]:
        count = len(contour)
        if count < 60:
            continue
        spots = contour[:, 0, :].astype(np.float32)
        xs, ys = spots.astype(int).T
        out = -np.stack([gx[ys, xs], gy[ys, xs]], 1)
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)

        def across(offsets, spots=spots, out=out):
            x, y = (spots[:, None, i] + out[:, None, i] * offsets for i in (0, 1))
            return cv2.remap(light, x.astype(np.float32), y.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

        def colour(offset, of=picture, spots=spots, out=out):
            x, y = ((spots[:, i] + out[:, i] * offset)[:, None].astype(np.float32) for i in (0, 1))
            return cv2.remap(of, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]

        reach = np.arange(-8, 8.01, STEP, np.float32)
        profile = across(np.broadcast_to(reach, (count, len(reach))))
        line = reach[np.where(np.abs(reach) <= search, profile, 1e9).argmin(1)]
        steady = _middle(line, 7)
        line = np.where(np.abs(line - steady) < 1.1, line, steady)
        slope = np.abs(profile[:, 4:] - profile[:, :-4])
        border = reach[2:-2][np.where(np.abs(reach[2:-2]) <= search, slope, -1).argmax(1)]
        border = _middle(border, 9)

        near = np.arange(-3, 3.01, STEP, np.float32)
        close = across(line[:, None] + near)
        base = np.minimum(close[:, :3].mean(1), close[:, -3:].mean(1))
        depth = np.maximum(base - close[:, len(near) // 2 - 2:len(near) // 2 + 3].min(1), 0)
        ink = np.maximum(base[:, None] - close, 0).sum(1) * STEP
        level = base - depth
        inner, outer, middle = colour(line - 4.5), colour(line + 4.5), colour(line)
        inside = (xs > 6) & (ys > 6) & (xs < width - 7) & (ys < height - 7)
        # Light on both sides and no line for a stretch: the line goes just inside the border of the two.
        bare = np.tile(inside & (depth <= 50) & (base > 150), 3).astype(np.uint8)[None]
        bare = cv2.morphologyEx(bare, cv2.MORPH_OPEN, np.ones((1, 15), np.uint8))[0, count:2 * count] > 0
        line = np.where(bare, border - 0.65, line)
        around = np.convolve(np.tile(bare, 3).astype(float), np.ones(25), "same")[count:2 * count] > 0.5
        line = np.where(around, _round(line, np.ones(count, bool), 19), line).astype(np.float32)
        inner = np.where(bare[:, None], colour(line - 4.5), inner)
        outer = np.where(bare[:, None], colour(line + 4.5), outer)
        differ = np.abs(inner - outer).max(1) > 40
        bare &= differ
        found.append(dict(at=spots + out * line[:, None], inner=inner, outer=outer, ink=middle, level=level, depth=depth,
                          width=ink / np.maximum(depth, 1), edge=(inside & differ & (depth > 12)) | bare, bare=bare,
                          free=np.minimum(colour(line - 4.5, share), colour(line + 4.5, share)) < 0.9))
    return found


def _alike(colours, colour):
    """Whether `colours` (n, 3) are the same stuff as `colour`, lit or shaded; skin is not white cloth."""
    return ((np.abs(colours - colour).max(-1) < 45)
            & (np.abs((colours[..., 0] - colours[..., 2]) - (colour[0] - colour[2])) < 14))


BESIDE = np.float32([255, 190, 120])   # stands for the ground beside a figure: unlike cloth, skin and hair


def _inked(d, arm, share, found):
    """The drawing `d` with the weight of the picture's own line along the new `arm`'s outline where it was drawn thinner:
    a stroke as wide and dark as that line laid on the drawn one in its own hue, nowhere darker or wider than the picture's."""
    own = _outline(found.before, np.clip((figure_share(found.before, found.ground) - 0.04) / 0.92, 0, 1), found.ground,
                   found.old & ~_grown(found.prop, 3))
    if not own or not arm.any():
        return d
    own = {key: np.concatenate([line[key] for line in own]) for key in own[0]}
    height, width = arm.shape
    fine = 4
    cover = np.zeros((height * fine, width * fine), np.float32)
    tint, count = np.zeros((height, width, 3), np.float32), np.zeros((height, width), np.float32)
    for line in _outline(d, share, found.ground, arm):
        points = len(line["at"])
        lack, wide, level, known = (np.zeros(points, kind) for kind in (float, float, float, bool))
        hue, hued = line["ink"].copy(), ~line["bare"] & ~line["free"]
        kinds = []
        for j in np.nonzero(line["edge"] & ((line["inner"] @ LUMA) > 150))[0]:
            kind = next((k for k in kinds if _alike(line["inner"][j], k["colour"])), None)
            if kind is None:
                kind = _line_of(own, line["inner"][j])
                kinds.append(kind)
            if "level" not in kind:
                continue
            base = min(line["inner"][j] @ LUMA, line["outer"][j] @ LUMA)
            have = 0 if line["bare"][j] else line["depth"][j] * line["width"][j]
            want = max(base - kind["level"], 0) * kind["width"]
            known[j], wide[j], level[j] = True, kind["width"], kind["level"]
            if not hued[j] and "ink" in kind:
                hue[j], hued[j] = kind["ink"], True
            lack[j] = np.clip((want - have) / max(want, 1) * 1.6, 0, 1)
        if known.sum() < 25:
            continue
        every = np.ones(points, bool)
        strength = _round(lack, known) * np.clip(_round(known.astype(float), every, 15) * 1.6 - 0.6, 0, 1)
        wide = _round(wide, known)
        hued &= known
        hue[known & ~hued] = np.median(hue[hued], axis=0) if hued.sum() >= 10 else 1
        colour = hue / np.maximum(hue @ LUMA, 1e-3)[:, None] * level[:, None]
        colour = np.stack([_round(colour[:, i], known) for i in range(3)], 1)
        at = np.stack([_round(line["at"][:, i], every, 5) for i in (0, 1)], 1)
        for j in range(points):
            ahead = at[(j + 1) % points]
            if strength[j] <= 0.03 or np.abs(at[j] - ahead).max() >= 3:
                continue
            x, y = np.rint(at[j]).astype(int)
            y0, y1, x0, x1 = max(y - 4, 0), min(y + 5, height), max(x - 4, 0), min(x + 5, width)
            if y0 >= y1 or x0 >= x1:
                continue
            ends = np.rint(((np.stack([at[j], ahead]) + 0.5 - (x0, y0)) * fine - 0.5) * 16).astype(int)
            dab = np.zeros(((y1 - y0) * fine, (x1 - x0) * fine), np.uint8)
            cv2.line(dab, tuple(int(v) for v in ends[0]), tuple(int(v) for v in ends[1]), 255,
                     max(1, int(round(wide[j] * fine))), cv2.LINE_AA, 4)
            under = cover[y0 * fine:y1 * fine, x0 * fine:x1 * fine]
            np.maximum(under, dab.astype(np.float32) / 255 * strength[j], out=under)
            tint[y0:y1, x0:x1] += colour[j]
            count[y0:y1, x0:x1] += 1
    cover = cv2.resize(cover, (width, height), interpolation=cv2.INTER_AREA)[..., None]
    laid = d * (1 - cover) + tint / np.maximum(count, 1)[..., None] * cover
    return np.where((laid @ LUMA)[..., None] < (d @ LUMA)[..., None], laid, d)


def _line_of(own, colour):
    """The line the picture draws round what looks like `colour`: `level`, `width`, and `ink`, its colour, where that shows
    away from the ground; only the `colour` when it shows too little of it."""
    near = own["edge"] & _alike(own["inner"], colour) & ((own["outer"] @ LUMA) > 90)
    kind = dict(colour=colour)
    if near.sum() >= 25:
        level = float(np.median(own["level"][near]))
        ink = own["ink"][near & ~own["free"]]
        ink = ink[np.abs(ink @ LUMA - level) < 20]
        kind.update(level=level, width=float(np.median(own["width"][near])))
        if len(ink) >= 10:
            kind["ink"] = np.median(ink, axis=0)
    return kind
