import json
import tempfile
import unittest
from pathlib import Path
from queue import Queue
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from aigc_engine import pose_change
from aigc_engine.pose import Pose
from worker import BadRequest, Worker, parse_request

GROUND = (0, 177, 64)
SLEEVE, HAND = (240, 240, 245), (214, 140, 90)
SIZE = (560, 760)
# The joints of a figure of scale 0.5, arms hanging, and the left arm raised.
JOINTS = np.float32([(280, 110), (292, 98), (268, 98), (312, 104), (248, 104), (355, 200), (205, 200), (385, 300), (175, 300),
                     (390, 400), (170, 400), (320, 467), (240, 467), (318, 560), (242, 560), (318, 660), (242, 660)])
RAISED = JOINTS.copy()
RAISED[[7, 9]] = (440, 260), (440, 150)
SURE = np.full(17, 0.9, np.float32)


# Both hands at the belly, on a rifle; then the left arm raised and the right one as it was.
HOLDING = JOINTS.copy()
HOLDING[[7, 8, 9, 10]] = (385, 300), (175, 290), (330, 385), (225, 360)
RIFLE = (150, 338), (420, 412)
LET_GO = HOLDING.copy()
LET_GO[[7, 9]] = RAISED[[7, 9]]


def figure(joints=JOINTS, gun=None, seed=3, rifle=False, arms=(True, True)):
    """A figure drawn with these joints, `gun` in the hand at that joint or a `rifle` under the hands, and only the `arms`
    (left, right) that can be seen: (picture, masks by phrase)."""
    picture = np.empty((SIZE[1], SIZE[0], 3), np.uint8)
    picture[:] = GROUND
    masks = {phrase: np.zeros(picture.shape[:2], np.uint8)
             for phrase in (*pose_change.ARM_PHRASES, *pose_change.PROP_PHRASES, "glove")}
    for hip, knee, ankle in ((11, 13, 15), (12, 14, 16)):
        cv2.polylines(picture, [joints[[hip, knee, ankle]].astype(int)], False, (90, 60, 60), 44)
    cv2.rectangle(picture, (212, 190), (348, 480), (60, 60, 80), 3)
    cv2.rectangle(picture, (214, 192), (346, 478), (150, 180, 220), -1)
    for y in range(210, 470, 24):
        cv2.line(picture, (214, y), (346, y), (90, 110, 160), 2)
    cv2.circle(picture, (280, 110), 66, (250, 225, 210), -1)
    spots = np.random.default_rng(seed)
    for _ in range(260):
        x, y = spots.integers(-52, 52, 2)
        if x * x + y * y < 52 * 52:
            cv2.circle(picture, (280 + int(x), 110 + int(y)), int(spots.integers(2, 6)),
                       tuple(int(v) for v in spots.integers(0, 255, 3)), -1)
    if gun is not None:
        x, y = joints[gun].astype(int)
        cv2.rectangle(picture, (x - 9, y - 40), (x + 9, 740), (40, 40, 50), -1)
        cv2.rectangle(masks["gun"], (x - 9, y - 40), (x + 9, 740), 1, -1)
    if rifle:
        cv2.line(picture, *RIFLE, (40, 40, 50), 20)
        cv2.line(masks["gun"], *RIFLE, 1, 20)
    for (shoulder, elbow, wrist), seen in zip(((5, 7, 9), (6, 8, 10)), arms):
        if not seen:
            continue
        line = [joints[[shoulder, elbow, wrist]].astype(int)]
        cv2.polylines(picture, line, False, (70, 60, 70), 46)
        cv2.polylines(picture, line, False, SLEEVE, 40)
        cv2.polylines(masks["arm"], line, False, 1, 46)
        cv2.polylines(masks["sleeve"], line, False, 1, 46)
        hand = tuple(int(v) for v in joints[wrist])
        cv2.circle(picture, hand, 22, (90, 50, 50), -1)
        cv2.circle(picture, hand, 19, HAND, -1)
        cv2.circle(masks["hand"], hand, 22, 1, -1)
    return Image.fromarray(picture), {phrase: mask > 0 for phrase, mask in masks.items()}


def _disc(at, radius):
    yy, xx = np.mgrid[0:SIZE[1], 0:SIZE[0]]
    return np.hypot(xx - at[0], yy - at[1]) < radius


def difference(a, b):
    return np.abs(np.asarray(a).astype(int) - np.asarray(b).astype(int)).max(-1)


def let_go(plan):
    """How early each pixel of the picture is let go, all places of `plan` together (0 to 255)."""
    out = np.zeros(SIZE[::-1], np.uint8)
    for place in plan.places:
        left, top, right, bottom = place.box
        weights = cv2.resize(np.asarray(place.weights), (right - left, bottom - top), interpolation=cv2.INTER_NEAREST)
        out[top:bottom, left:right] = np.maximum(out[top:bottom, left:right], weights)
    return out


def tinted(picture):
    """As models draw: a little off in colour everywhere."""
    return Image.fromarray(np.uint8(np.clip(np.asarray(picture).astype(int) - 12, 0, 255)))


class PoseChangeTests(unittest.TestCase):
    scale = 0.5

    @classmethod
    def setUpClass(cls):
        cls.was, cls.parts = figure()
        cls.now, cls.parts_now = figure(RAISED)

    def planned(self, was=None, parts=None, now=None, parts_now=None, which=(True, False), **more):
        return pose_change.plan(was or self.was, now or self.now, parts or self.parts, parts_now or self.parts_now,
                                (JOINTS, SURE), (RAISED, SURE), which, self.scale, **more)

    def drawing(self, place, of):
        """What a model would draw of the picture `of` for `place`, and what is found on it."""
        picture, masks = of
        crop = picture.crop(place.box).resize(place.size, Image.LANCZOS)
        left, top, right, bottom = place.box
        found = {phrase: cv2.resize(masks[phrase][top:bottom, left:right].astype(np.uint8), place.size,
                                    interpolation=cv2.INTER_NEAREST) > 0 for phrase in pose_change.DRAWN_PHRASES}
        return crop, found

    def test_the_scale_is_the_figures_own(self):
        self.assertAlmostEqual(pose_change.scale(JOINTS, SURE), 0.5, places=2)
        self.assertAlmostEqual(pose_change.scale(JOINTS * 2, SURE), 1.0, places=2)
        unsure = SURE.copy()
        unsure[11] = 0.1
        self.assertIsNone(pose_change.scale(JOINTS, unsure))
        side = JOINTS.copy()
        side[5:7, 0] = 281, 279   # seen from the side: its trunk still says how large it is
        self.assertGreater(pose_change.scale(side, SURE), 0.35)

    def test_a_draft_is_laid_on_the_picture_by_the_head(self):
        width, height = SIZE
        shifted = cv2.warpAffine(np.asarray(self.now), np.float32([[1.02, 0, 7], [0, 1.02, -9]]), SIZE, borderValue=GROUND)
        drawn = Image.fromarray(shifted).resize((width // 4 * 3, height // 4 * 3), Image.LANCZOS)   # smaller, as drawn
        drawn = pose_change.at_size(self.was, drawn)
        self.assertEqual(drawn.size, SIZE)
        laid = pose_change.aligned(self.was, drawn, JOINTS, SURE)
        self.assertEqual(laid.size, SIZE)
        self.assertGreater(difference(self.now, shifted)[60:480].mean(), 3 * difference(self.now, laid)[60:480].mean())
        other, _ = figure(RAISED, seed=8)   # another head
        self.assertIsNone(pose_change.aligned(self.was, other, JOINTS, SURE))

    def test_a_side_that_is_named_is_said_as_the_picture_shows_it(self):
        said = "Her right arm is the one on the left side of the picture, her left arm the one on the right side."
        for words in ("\u62ac\u8d77\u53f3\u624b\u6325\u624b", "raises her left hand", "\u53f3\u624b\u3092\u4e0a\u3052\u3066"):
            self.assertIn(said, pose_change.draft_instruction(words, (JOINTS, SURE)), words)
        behind = JOINTS * (-1, 1) + (560, 0)   # seen from behind
        self.assertIn("Her right arm is the one on the right side", pose_change.draft_instruction("\u62ac\u8d77\u53f3\u624b", (behind, SURE)))
        for words, joints in (("\u53cc\u624b\u53c9\u8170", (JOINTS, SURE)), ("brightly waves", (JOINTS, SURE)), ("\u62ac\u8d77\u53f3\u624b", None)):
            self.assertNotIn("side of the picture", pose_change.draft_instruction(words, joints), words)
        self.assertIn("\u53cc\u624b\u53c9\u8170. ", pose_change.draft_instruction("\u53cc\u624b\u53c9\u8170"))

    def test_a_draft_is_laid_on_the_whole_body(self):
        spots, (width, height) = np.random.default_rng(5), SIZE
        places = [(int(x), int(y), int(r), tuple(int(v) for v in spots.integers(0, 255, 3)))
                  for x, y, r in zip(spots.integers(220, 340, 420), spots.integers(196, 650, 420), spots.integers(2, 6, 420))]
        pictures = []
        for picture in (self.was, self.now):
            picture = np.asarray(picture).copy()
            for x, y, r, colour in places:
                if np.abs(picture[y, x].astype(int) - GROUND).max() > 50:
                    cv2.circle(picture, (x, y), r, colour, -1)
            pictures.append(picture)
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        lower = np.clip((yy - 200) / 200, 0, 1)   # the further down, the more it drifts
        drifted = cv2.remap(pictures[1], xx + 9 * lower, yy - 12 * lower, cv2.INTER_LINEAR, borderValue=GROUND)
        was = Image.fromarray(pictures[0])
        laid = pose_change.registered(was, Image.fromarray(drifted), (JOINTS, SURE), (RAISED, SURE), 0.5)
        body = np.zeros(SIZE[::-1], bool)
        body[420:640, 225:335] = True
        self.assertLess(difference(laid, pictures[1])[body].mean(), 0.35 * difference(drifted, pictures[1])[body].mean())
        hand = np.abs(np.asarray(laid).astype(int) - HAND).max(-1) < 12
        hand[200:] = False
        ys, xs = np.nonzero(hand & _disc(RAISED[9], 40))
        self.assertLess(np.hypot(xs.mean() - RAISED[9][0], ys.mean() - RAISED[9][1]), 5)   # the raised hand is still there
        plain = Image.new("RGB", SIZE, GROUND)
        self.assertEqual(difference(pose_change.registered(was, plain, (JOINTS, SURE), (RAISED, SURE), 0.5), plain).max(), 0)

    def moved(self, now, joints, sure=SURE):
        return pose_change.moved(self.was, now, (JOINTS, SURE), (joints, sure), 0.5)

    def test_which_arm_moved(self):
        self.assertEqual(self.moved(self.now, RAISED), (True, False))
        self.assertEqual(self.moved(self.was, JOINTS + 4), (False, False))
        for joint, to in ((13, (60, -40)), (15, (90, -20)), (16, (-70, -60))):
            bent = RAISED.copy()
            bent[joint] += to
            self.assertIsNone(self.moved(figure(bent)[0], bent), joint)
            unseen = SURE.copy()
            unseen[joint] = 0.1   # a knee nobody sees says nothing
            self.assertEqual(self.moved(figure(bent)[0], bent, unseen), (True, False), joint)

    def test_a_joint_that_is_misread_moves_nothing(self):
        for joints, to in (((13,), (60, -40)), ((15, 16), (150, -90)), ((11, 13, 15), (-60, 0)), ((5, 6), (0, 45))):
            misread = RAISED.copy()
            misread[list(joints)] += to
            self.assertEqual(self.moved(self.now, misread), (True, False), joints)
        turned = RAISED.copy()   # a trunk seen from its side is no such thing
        turned[5] -= (45, 0)
        side = np.asarray(self.now).copy()
        side[192:478, 214:290] = (60, 60, 80)
        self.assertIsNone(self.moved(Image.fromarray(side), turned))

    def test_only_the_arm_that_moved_is_drawn_again(self):
        plan = self.planned()
        self.assertEqual(len(plan.places), 1)
        place = plan.places[0]
        left, top, right, bottom = place.box
        whole = let_go(plan)
        for x, y in ((440, 150), (440, 260), (370, 250)):   # where the arm is, and where it was before the body
            self.assertGreater(whole[y, x], 200, (x, y))
        self.assertLessEqual(whole.max(), round(255 * pose_change.START))   # from the draft: never from nothing
        for x, y in ((390, 400), (385, 300)):   # where it hung with only the ground behind it: gone without a drawing
            self.assertTrue((plan.picture[y, x] == plan.ground).all(), (x, y))
        for x, y in ((175, 300), (170, 400), (280, 110), (280, 300), (318, 600)):   # the other arm, face, chest, leg
            self.assertEqual(whole[y, x], 0, (x, y))
        self.assertEqual({v % 32 for v in place.size}, {0})
        self.assertGreaterEqual(place.size[0] * place.size[1], pose_change.LEAST_PIXELS)
        # It is drawn from the draft where the arm is and where it was, and the picture with the old arm beside it.
        for x, y in ((440, 150), (440, 230), (386, 330)):
            self.assertLess(difference(place.start, self.now.crop(place.box))[y - top, x - left], 12, (x, y))
        self.assertGreater(difference(place.start, self.was.crop(place.box))[330 - top, 386 - left], 60)
        self.assertFalse(place.flat)
        self.assertGreater(place.design.height, bottom - top)   # the old hand hung lower than the place reaches
        self.assertLess(np.abs(np.asarray(place.design).astype(int) - HAND).max(-1).min(), 3)
        self.assertEqual((place.stays, place.gone, place.armed), ("", False, False))

    def test_what_is_kept_is_let_go_only_for_an_arm_in_front_of_it(self):
        keep = np.zeros(SIZE[::-1], bool)
        keep[80:320, 400:540] = True   # right where the raised arm comes
        weights = let_go(self.planned(keep=keep))
        self.assertGreater(weights[pose_change._shrunk(self.parts_now["arm"] & keep, 3)].min(), 200)
        beside = keep & ~pose_change._grown(self.parts_now["arm"] | self.parts_now["hand"] | self.parts["arm"], 9)
        self.assertEqual(weights[pose_change._shrunk(beside, 3)].max(), 0)

    def test_what_the_picture_shows_already_is_let_go_last_and_stays(self):
        plan = self.planned()
        weights, before = let_go(plan), plan.image
        body = np.zeros(weights.shape, bool)
        body[200:300, 216:344] = True   # the chest beside the old arm, which the draft shows as it was
        late = body & (weights == round(255 * pose_change.LAST))
        self.assertGreater(late.sum(), 1500)
        crop, found = self.drawing(plan.places[0], (self.now, self.parts_now))
        plan.put(0, tinted(crop), found)
        self.assertEqual(difference(plan.image, before)[pose_change._shrunk(late, 5)].max(), 0)

    def test_a_draft_that_does_not_go_on_with_the_picture_gives_no_edge(self):
        strap = np.zeros(SIZE[::-1], bool)
        strap[330:440, 336:380] = True           # the draft has a strap here; beside the arm the picture shows none
        drawn = np.asarray(self.now).copy()
        drawn[strap] = 200, 30, 40
        for now, seen in ((self.now, False), (Image.fromarray(drawn), True)):
            plan = self.planned(now=now)
            start = np.asarray(plan.picture).copy()
            for place in plan.places:
                left, top, right, bottom = place.box
                start[top:bottom, left:right] = np.asarray(place.start.resize((right - left, bottom - top)))
            edge = plan.old & strap & pose_change._grown(~plan.old, 4)
            self.assertGreater(edge.sum(), 150)
            red = start.astype(int)[edge]
            self.assertLess((red[:, 0] - red[:, 1]).max(), 90, seen)   # 170 as drafted

    def test_a_strap_behind_the_old_arm_is_drawn_on_between_its_ends(self):
        strap = np.zeros(SIZE[::-1], np.uint8)
        cv2.line(strap, (232, 340), (470, 400), 1, 14)
        pictures, seen = [], []
        for picture, parts in ((self.was, self.parts), (self.now, self.parts_now)):
            seen.append((strap > 0) & ~parts["arm"] & ~parts["hand"])
            pixels = np.asarray(picture).copy()
            pixels[seen[-1]] = 90, 40, 40
            pictures.append(Image.fromarray(pixels))
        near = seen[0] & pose_change._grown(self.parts["arm"], 12) & ~pose_change._grown(self.parts["arm"], 6)
        far = seen[0] & ~pose_change._grown(self.parts["arm"], 60)
        self.assertGreater(min(near.sum(), far.sum()), 100)
        free, held = (let_go(self.planned(was=pictures[0], now=pictures[1], parts=dict(self.parts, strap=found)))
                      for found in (seen[0], np.zeros_like(near)))
        self.assertGreaterEqual(free[near].min(), round(255 * pose_change.START))
        self.assertLess(held[near].min(), round(255 * pose_change.START))
        self.assertLessEqual(free[far].max(), round(255 * pose_change.LAST))

    def test_a_strap_drawn_beside_the_pictures_goes_over_into_it(self):
        def strapped(picture, parts, *points):
            strap = np.zeros(SIZE[::-1], np.uint8)
            cv2.polylines(strap, [np.int32(points)], False, 1, 14)
            seen, pixels = (strap > 0) & ~parts["arm"] & ~parts["hand"], np.asarray(picture).copy()
            pixels[seen] = 90, 40, 40
            return Image.fromarray(pixels), seen

        ends = (190, 330), (520, 412)
        was, seen = strapped(self.was, self.parts, *ends)
        now, _ = strapped(self.now, self.parts_now, *ends)
        drawn, _ = strapped(self.now, self.parts_now, ends[0], (300, 358), (386, 390), (440, 393), ends[1])     # at the arm 11 lower
        plan = self.planned(was=was, now=now, parts=dict(self.parts, strap=seen))
        plan.put(0, *self.drawing(plan.places[0], (drawn, self.parts_now)))
        on = np.abs(np.asarray(plan.image).astype(int) - (90, 40, 40)).max(-1) < 25
        upper, wide = on[300:430].argmax(0)[230:480], on[300:430].sum(0)[230:480]
        self.assertLess(np.abs(np.diff(upper)).max(), 4)
        self.assertGreater(wide.min(), 9)
        self.assertLess(wide.max(), 20)

    def test_a_strap_drawn_beside_its_ends_is_moved_to_meet_them(self):
        def strap(*points):
            on = np.zeros((700, 600), np.uint8)
            cv2.polylines(on, [np.int32(points)], False, 1, 30, cv2.LINE_AA)
            return on > 0

        def painted(on):
            return cv2.GaussianBlur(np.where(on[..., None], np.float32([40, 34, 38]), np.float32([120, 220, 230])), (0, 0), 1)

        hid, none = np.zeros((700, 600), bool), np.zeros((700, 600), bool)
        hid[250:430] = True
        was, drawn = strap((420, 60), (200, 640)), strap((420, 60), (330, 280), (178, 640))
        off, al = painted(was), painted(drawn)
        met, taken = pose_change._straps_met(off, al, was & ~hid, hid, none, 1.0)
        behind = pose_change._shrunk(hid, 8)
        on = np.abs(met - (40, 34, 38)).max(-1) < 60
        self.assertLess((drawn & was & behind).sum() / (was & behind).sum(), 0.75)
        self.assertGreater((on & was & behind).sum() / (was & behind).sum(), 0.9)
        self.assertLess((on & behind & ~pose_change._grown(was, 6)).sum(), 60)
        self.assertLess(np.abs(met - al)[:, :120].max(), 1)                          # and the rest stays as it was drawn
        self.assertFalse((taken & hid).any())
        self.assertIs(pose_change._straps_met(off, off, was & ~hid, hid, none, 1.0)[0], off)
        apart = strap((420, 60), (340, 240)) | strap((420, 440), (500, 640))          # two that do not point at one another
        self.assertIs(pose_change._straps_met(painted(apart), al, apart & ~hid, hid, none, 1.0)[0], al)

    def test_a_strap_that_runs_another_way_in_the_drawing_is_taken_to_where_both_run_together(self):
        def strap(*points):
            on = np.zeros((700, 600), np.uint8)
            cv2.polylines(on, [np.int32(points)], False, 1, 30, cv2.LINE_AA)
            return on > 0

        def painted(on):
            return cv2.GaussianBlur(np.where(on[..., None], np.float32([40, 34, 38]), np.float32([120, 220, 230])), (0, 0), 1)

        hid, none = np.zeros((700, 600), bool), np.zeros((700, 600), bool)
        hid[:200] = True
        was, drawn = strap((300, 0), (300, 700)), strap((250, 0), (300, 420), (300, 700))     # 26 beside it at the arm, on it from 420 on
        met, taken = pose_change._straps_met(painted(was), painted(drawn), was & ~hid, hid, none, 1.0)
        rows = np.indices(hid.shape)[0]
        self.assertLess(np.abs(met - painted(drawn)).max(), 1)                        # it lies as it was drawn
        self.assertGreater(taken[((was | drawn) & (rows > 215) & (rows < 350))].mean(), 0.97)
        self.assertFalse(taken[rows > 460].any())
        self.assertFalse(taken[:, :200].any() or taken[:, 360:].any())
        beside = np.where(taken[..., None], met, painted(was))                        # no step on the whole way
        left = [int(np.argmax(np.abs(row - (40, 34, 38)).max(-1) < 90)) for row in beside[210:690]]
        self.assertLess(np.abs(np.diff(left)).max(), 6)
        # A strap that nowhere comes back to the old one is not taken: it is moved over the hidden part, or left.
        self.assertFalse(pose_change._straps_met(painted(was), painted(strap((250, 0), (250, 700))), was & ~hid, hid, none, 1.0)[1].any())

    def test_a_new_arm_that_lies_beside_what_stays_of_the_old_one_is_moved_to_meet_it(self):
        def painted(on):
            return cv2.GaussianBlur(np.where(on[..., None], np.float32([250, 226, 212]), np.float32([60, 90, 140])), (0, 0), 1)

        shape = 500, 400
        old, draft, stays = np.zeros(shape, bool), np.zeros(shape, bool), np.zeros(shape, bool)
        old[40:300, 160:220] = True                                                   # bent away further down in the new pose
        draft[40:480, 166:226] = True
        stays[40:180, 160:220] = True
        new = draft & ~stays
        new[:180] = False
        al, now, bent = pose_change._arms_met(painted(old), painted(draft), stays, new, 1.0)

        def left(picture, row):
            return int(np.argmax(picture[row, :, 0] > 155))

        self.assertEqual(left(painted(draft), 185) - left(painted(old), 170), 6)
        self.assertLessEqual(abs(left(al, 185) - left(painted(old), 170)), 1)
        self.assertEqual(left(al, 400), left(painted(draft), 400))                    # further on it lies as it was drawn
        self.assertLess(np.abs(np.diff([left(al, row) for row in range(182, 470)])).max(), 2)
        self.assertTrue(now[185:200, 162:218].all())
        self.assertTrue(bent[185:200, 162:218].all() and not bent[400:].any() and not bent[:, 300:].any())
        same, as_it_was, none = pose_change._arms_met(painted(old), painted(old), stays, new, 1.0)
        self.assertTrue(as_it_was is new and not none.any())

    def test_a_ground_a_little_off_is_made_even_and_the_figure_left_alone(self):
        self.assertTrue(pose_change.has_ground(self.was))
        self.assertIs(pose_change.on_even_ground(self.was), self.was)
        figure = np.asarray(self.was).astype(np.float32)
        cv2.circle(figure, (280, 110), 58, (250, 225, 210), -1)                  # no spots in the very colour of the ground
        figure[300:340, 240:320] = 0, 90, 40                                     # but a ribbon in its hue
        on = np.any(figure != GROUND, axis=-1)
        edge = cv2.GaussianBlur(np.float32(on), (0, 0), 0.8)[..., None]
        off = cv2.GaussianBlur(np.random.default_rng(5).normal(0, 1, figure.shape).astype(np.float32), (0, 0), 25)
        off *= 8 / np.abs(off).max()
        filled = np.float32(cv2.inpaint(np.uint8(figure), np.uint8(~on), 3, cv2.INPAINT_TELEA))
        even, uneven = (Image.fromarray(np.uint8(np.clip(np.rint(edge * filled + (1 - edge) * (np.float32(GROUND) + more)), 0, 255)))
                        for more in (0, off))
        self.assertTrue(pose_change.has_ground(uneven))
        done = pose_change.on_even_ground(uneven)
        self.assertGreater(difference(uneven, even).max(), 6)
        soft = (edge[..., 0] > 0.02) & (edge[..., 0] < 0.98)
        self.assertLess(difference(done, even)[soft].mean(), 0.7 * difference(uneven, even)[soft].mean())
        ground, = np.unique(np.asarray(done)[~pose_change._grown(on, 6)], axis=0)   # one colour
        self.assertLess(np.abs(ground.astype(int) - GROUND).max(), 4)
        self.assertEqual(difference(done, uneven)[pose_change._shrunk(on, 6)].max(), 0)
        room = np.asarray(uneven).copy()
        room[:, :60] = 90, 70, 60                                                # and a room is no ground
        self.assertFalse(pose_change.has_ground(Image.fromarray(room)))

    def test_nothing_to_draw(self):
        self.assertIsNone(self.planned(now=self.was, parts_now=self.parts, which=(False, False)))
        self.assertIsNone(self.planned(now=self.was, parts_now=self.parts))   # said to have moved, and drawn as it was

    def test_what_the_hand_held_goes_with_it(self):
        before_her = HOLDING.copy()
        before_her[[7, 9]] = (385, 300), (320, 400)
        was, parts = figure(before_her, gun=9)   # down before her leg
        hanging = np.asarray(self.now).copy()    # the draft left the gun hanging in the air
        hanging[parts["gun"]] = np.asarray(was)[parts["gun"]]
        keep = np.zeros(SIZE[::-1], bool)
        keep[560:600, 333:346] = True            # and something to be kept right beside it
        plan = pose_change.plan(was, Image.fromarray(hanging), parts, self.parts_now, (before_her, SURE), (RAISED, SURE),
                                (True, True), 0.5, keep)
        self.assertTrue(plan.prop[600, 320])
        place = next(place for place in plan.places if place.box[1] < 560 < place.box[3])
        self.assertTrue(place.gone and place.flat)
        self.assertEqual(place.stays, "")
        left, top, _, _ = place.box
        self.assertGreater(difference(place.start, was.crop(place.box))[560 - top, 320 - left], 25)
        weights = let_go(plan)
        self.assertEqual(weights[560, 320], 255)   # painted over, and drawn from nothing
        self.assertEqual(weights[pose_change._shrunk(keep, 2)].max(), 0)

    def test_a_weapon_the_hand_cuts_in_pieces_goes_whole(self):
        was, parts = figure(gun=9)
        parts["gun"] &= ~parts["hand"]
        plan = self.planned(was=was, parts=parts)
        self.assertTrue(plan.prop[600, 390])
        self.assertTrue(plan.prop[366, 390])   # its short end above the hand
        parts["gun"][430:] = False             # so little of it is no weapon
        self.assertFalse(self.planned(was=was, parts=parts).prop[366, 390])

    def test_where_an_arm_only_goes_no_hand_is_shown_or_spoken_of(self):
        low = JOINTS.copy()
        low[[7, 9]] = (420, 330), (318, 600)   # the left hand before her shin, the forearm before the ground
        was, parts = figure(low)
        plan = pose_change.plan(was, self.now, parts, self.parts_now, (low, SURE), (RAISED, SURE), (True, False), 0.5)
        self.assertEqual(len(plan.places), 2)
        for place in plan.places:
            left, top, right, bottom = place.box
            self.assertEqual(place.bare, top <= 600 < bottom)
            if place.bare:
                self.assertLess(difference(place.start, self.now.crop(place.box))[600 - top, 318 - left], 12)
        told = pose_change.place_instruction("\u62ac\u8d77\u5de6\u624b\u6325\u624b", gone=True, bare=True)
        for words in ("\u6325\u624b", "Image 2", "pose"):
            self.assertNotIn(words, told)
        self.assertIn("No arm, hand", told)
        self.assertIn("What she held is gone", told)
        self.assertIn("Her weapon stays", pose_change.place_instruction("x", carried=True, bare=True))

    def test_a_band_round_a_sleeve_is_never_half_the_old_one(self):
        """The segmenter calls it no sleeve: it lies between the sleeve that goes and the lower part of the new one."""
        def banded(joints, at):
            picture, parts = figure(joints)
            picture, below = np.asarray(picture).copy(), np.mgrid[0:SIZE[1], 0:SIZE[0]][0] - at
            band = parts["sleeve"] & (np.abs(below) < 27)
            band[:, :280] = False
            picture[band] = np.uint8([(200, 20, 30), (40, 30, 90), (240, 200, 60)])[np.clip((below + 27) // 18, 0, 2)][band]
            return Image.fromarray(picture), {**parts, "sleeve": parts["sleeve"] & ~band, "arm": parts["arm"] & ~band}, band

        lower = JOINTS.copy()
        lower[9] = 450, 390                    # only the forearm turns, and the band is drawn higher
        was, parts, band = banded(JOINTS, 262)
        now, parts_now, _ = banded(lower, 244)
        plan = pose_change.plan(was, now, parts, parts_now, (JOINTS, SURE), (lower, SURE), (True, False), 0.5)
        weights, unlike = let_go(plan), np.zeros(SIZE[::-1])
        for place in plan.places:
            left, top, right, bottom = place.box
            unlike[top:bottom, left:right] = difference(place.start, now.crop(place.box))
        drawn = pose_change._shrunk(band, 4) & (weights > 200)
        self.assertGreater(drawn.sum() / band.sum(), 0.5)
        self.assertLess((unlike[drawn] > 40).mean(), 0.1)

    def test_what_has_only_the_ground_behind_it_goes_without_a_drawing(self):
        was, parts = figure(gun=9)
        hanging = np.asarray(self.now).copy()
        hanging[parts["gun"]] = np.asarray(was)[parts["gun"]]
        plan = self.planned(was=was, parts=parts, now=Image.fromarray(hanging))
        self.assertEqual(np.abs(plan.picture[parts["gun"]] - plan.ground).max(), 0)
        self.assertLess(max(place.box[3] for place in plan.places), 560)
        # Anything else the hand held, which nobody looks for by name, and the drops beside it: gone from the draft too.
        cone = np.asarray(self.was).copy()
        cv2.circle(cone, (420, 440), 34, (220, 60, 90), -1)
        cv2.circle(cone, (470, 470), 3, (220, 60, 90), -1)
        plan = self.planned(was=Image.fromarray(cone))
        self.assertTrue(plan.prop[440, 425])
        for x, y in ((425, 440), (440, 455), (470, 470)):
            self.assertTrue((plan.picture[y, x] == plan.ground).all(), (x, y))
        still = np.asarray(self.now).copy()   # the draft has it too: it was no part of what the hand held
        cv2.circle(still, (420, 440), 34, (220, 60, 90), -1)
        self.assertFalse(self.planned(was=Image.fromarray(cone), now=Image.fromarray(still)).prop.any())

    def test_a_narrow_rest_of_the_old_arm_beside_what_stays_is_drawn(self):
        """Along a thing that stays the old sleeve is not cleared: a strip of it, too small a change for a place, stayed."""
        without, parts_now = figure(arms=(False, True))
        was, now = np.asarray(self.was).copy(), np.asarray(without).copy()
        post, arm = np.zeros(SIZE[::-1], bool), self.parts["arm"] | self.parts["hand"]
        post[322:366, 409:440] = True
        was[post & ~arm] = now[post] = 40, 90, 140
        plan = pose_change.plan(Image.fromarray(was), Image.fromarray(now), self.parts, parts_now, (JOINTS, SURE), (JOINTS, SURE), (True, False), 0.5)
        beside = arm & ~post & pose_change._grown(post, 6)
        self.assertGreater(beside.sum(), 150)
        self.assertFalse((beside & (difference(plan.picture, plan.ground) > 12) & (let_go(plan) == 0)).any())

    def test_a_weapon_that_goes_on_behind_her_stays(self):
        """She sits or leans on it: the hand that was on it goes, the weapon does not."""
        leaning = JOINTS.copy()
        leaning[[8, 10]] = (120, 260), (120, 150)   # the right arm is up in both
        raised = leaning.copy()
        raised[[7, 9]] = RAISED[[7, 9]]
        rifle = np.zeros(SIZE[::-1], np.uint8)
        cv2.line(rifle, (50, 420), (530, 385), 1, 24)

        def on_it(joints):
            picture, parts = figure(joints)
            picture = np.asarray(picture).copy()
            seen = (rifle > 0) & (picture == GROUND).all(-1)
            picture[seen], parts["gun"] = (40, 40, 50), seen
            return Image.fromarray(picture), parts

        (was, parts), (now, parts_now) = on_it(leaning), on_it(raised)
        plan = pose_change.plan(was, now, parts, parts_now, (leaning, SURE), (raised, SURE), (True, False), 0.5)
        self.assertFalse(plan.prop.any())
        away = parts["gun"] & ~pose_change._grown(plan.old | plan.new, 8)
        self.assertLess(difference(plan.picture, was)[away].max(), 2)
        self.assertEqual(let_go(plan)[pose_change._shrunk(away, 2)].max(), 0)
        self.assertTrue(any(place.carried for place in plan.places))
        self.assertFalse(any(place.gone for place in plan.places))
        # Another thing that hand held goes; where the hand was on the weapon it is drawn from the draft, and not painted over.
        with_cone = np.asarray(was).copy()
        cone = _disc((415, 442), 34) & (rifle == 0) & ~parts["hand"]
        with_cone[cone] = (220, 60, 90)
        plan = pose_change.plan(Image.fromarray(with_cone), now, parts, parts_now, (leaning, SURE), (raised, SURE), (True, False), 0.5)
        self.assertTrue(plan.prop[455, 420])
        self.assertFalse(plan.hangs[_disc((385, 395), 9)].any())
        place, = (place for place in plan.places if place.box[1] < 395 < place.box[3])
        self.assertLess(difference(place.start, now.crop(place.box))[_disc((385, 395), 9)[place.box[1]:place.box[3], place.box[0]:place.box[2]]].max(), 3)
        # Where the draft leaves it out she no longer has it, on neither side.
        without, _ = figure(raised)
        plan = pose_change.plan(was, without, parts, self.parts_now, (leaning, SURE), (raised, SURE), (True, False), 0.5)
        self.assertTrue(plan.prop[393, 440] and plan.prop[415, 120])
        self.assertTrue((plan.picture[415, 120] == plan.ground).all())
        self.assertFalse(any(place.carried for place in plan.places))

    def test_what_goes_on_behind_her(self):
        body = np.zeros((300, 400), bool)
        body[40:280, 150:250] = True

        def behind(*pieces):
            things = np.zeros(body.shape, bool)
            for top, bottom, left, right in pieces:
                things[top:bottom, left:right] = True
            return things, pose_change._behind(things, body, 0.5)

        things, found = behind((140, 160, 20, 150), (140, 160, 250, 380), (20, 30, 260, 390))
        self.assertTrue(found[150, 60] and found[150, 300])
        self.assertFalse(found[25, 300])                                        # another one is none of it
        self.assertFalse(behind((140, 180, 90, 150), (140, 180, 250, 310))[1].any())   # two bags are no long thing
        self.assertFalse(behind((60, 80, 20, 150), (200, 220, 250, 380))[1].any())      # nor are two in different lines one
        body[:] = False
        self.assertFalse(behind((140, 160, 20, 150), (140, 160, 250, 380))[1].any())    # and with nothing before the gap

    def test_a_place_of_bare_ground_is_not_drawn(self):
        was, parts = figure(gun=9)
        smudged = np.asarray(self.now).copy()   # the draft has something else where the gun's end was
        cv2.rectangle(smudged, (366, 590), (414, 735), (200, 120, 60), -1)
        plan = self.planned(was=was, parts=parts, now=Image.fromarray(smudged))
        self.assertTrue(plan.prop[660, 390])
        self.assertTrue((plan.picture[660, 390] == plan.ground).all())
        self.assertEqual(let_go(plan)[600:730, 370:410].max(), 0)

    def test_what_hangs_before_her_is_drawn_and_not_cleared(self):
        both = RAISED.copy()
        both[[8, 10]] = (120, 260), (120, 150)
        was, parts = figure(HOLDING, rifle=True)
        now, parts_now = figure(both, rifle=True)   # the draft leaves the rifle hanging in the air
        plan = pose_change.plan(was, now, parts, parts_now, (HOLDING, SURE), (both, SURE), (True, True), 0.5)
        self.assertTrue(plan.prop[374, 280] and plan.prop[341, 160])
        self.assertTrue((plan.was[341, 160] == plan.ground).all())       # beside her it is gone
        self.assertGreater(np.abs(plan.was[360:390, 230:330] - plan.ground).max(-1).min(), 40)   # not a hole in her dress
        self.assertGreater(let_go(plan)[366:382, 240:320].min(), 200)

    def test_of_a_sleeve_that_goes_nothing_stays_round_the_other_hand(self):
        near = HOLDING.copy()
        near[[7, 9]] = (360, 290), (235, 410)   # the sleeve passes right behind the hand that stays
        raised = near.copy()
        raised[[7, 9]] = RAISED[[7, 9]]

        def large(joints):
            picture, masks = figure(joints)
            picture = cv2.resize(np.asarray(picture), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            masks = {name: cv2.resize(mask.astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
                     for name, mask in masks.items()}
            cv2.circle(picture, (450, 720), 50, SLEEVE, -1)
            cv2.circle(picture, (450, 720), 46, (90, 50, 50), -1)
            cv2.circle(picture, (450, 720), 44, HAND, -1)
            cv2.circle(masks["hand"], (450, 720), 50, 0, -1)
            cv2.circle(masks["hand"], (450, 720), 44, 1, -1)
            return Image.fromarray(picture), {name: mask > 0 for name, mask in masks.items()}

        (was, parts), (now, parts_now) = large(near), large(raised)
        plan = pose_change.plan(was, now, parts, parts_now, (2 * near, SURE), (2 * raised, SURE), (True, False), 1.0)
        weights = np.zeros(was.size[::-1], np.uint8)
        for place in plan.places:
            left, top, right, bottom = place.box
            weights[top:bottom, left:right] = cv2.resize(np.asarray(place.weights), (right - left, bottom - top),
                                                         interpolation=cv2.INTER_NEAREST)
        out = np.float32([0.692, 0.721])   # towards the sleeve
        inside, line, beyond = (tuple(np.rint(np.float32([450, 720]) + r * out).astype(int))[::-1] for r in (40, 45, 49))
        self.assertTrue(plan.old[beyond])
        self.assertEqual((weights[inside], weights[line]), (0, 0))
        self.assertGreater(weights[beyond], 0)
        held = pose_change._with_line(np.asarray(was).astype(np.float32), parts["hand"], 1.0)
        self.assertEqual((held[inside], held[line], held[beyond]), (True, True, False))

    def test_a_small_thing_before_her_leaves_no_hole(self):
        was, parts = figure(HOLDING)
        x, y = HOLDING[9].astype(int)
        held = np.zeros(SIZE[::-1], np.uint8)
        cv2.rectangle(held, (x - 5, y + 10), (x + 4, y + 45), 1, -1)   # by a thin end it hangs before her dress
        cv2.rectangle(held, (x - 6, y + 45), (x + 6, y + 140), 1, -1)
        held = (held > 0) & ~parts["hand"]
        picture = np.asarray(was).copy()
        picture[held] = (40, 40, 50)
        now, parts_now = figure(LET_GO)
        plan = pose_change.plan(Image.fromarray(picture), now, dict(parts, gun=held), parts_now,
                                (HOLDING, SURE), (LET_GO, SURE), (True, True), 0.5)
        self.assertTrue(plan.prop[y + 90, x])
        self.assertGreater(np.abs(plan.was[held] - plan.ground).max(-1).min(), 40)
        self.assertGreater(let_go(plan)[held].min(), 200)

    def test_a_pose_with_her_weapon_brings_it(self):
        aiming = RAISED.copy()
        was, parts = figure(gun=9)
        now, parts_now = figure(aiming)
        drawn, found = np.asarray(now).copy(), dict(parts_now, gun=np.zeros(SIZE[::-1], np.uint8))
        for picture, colour in ((drawn, (40, 40, 50)), (found["gun"], 1)):
            cv2.rectangle(picture, (450, 60), (468, 170), colour, -1)
        found["gun"] = found["gun"] > 0
        now = Image.fromarray(drawn)
        for armed in (False, True):
            plan = self.planned(was=was, parts=parts, now=now, parts_now=found, armed=armed)
            self.assertEqual((bool(plan.new[80, 459]), plan.places[0].armed), (armed, armed))
            self.assertTrue(plan.prop[600, 390])   # the old one goes either way
        crop, masks = self.drawing(plan.places[0], (now, found))
        plan.put(0, crop, masks)
        self.assertLess(difference(plan.image, now)[70:165, 453:466].mean(), 8)
        for words, armed in (("\u53cc\u624b\u4e3e\u67aa\u7784\u51c6", True), ("raises her rifle", True), ("\u9283\u3092\u69cb\u3048\u308b", True), ("\u62ac\u8d77\u53f3\u624b\u6325\u624b", False),
                             ("she begun to wave", False)):
            self.assertEqual(bool(pose_change.ARMED.search(words)), armed, words)

    def test_a_sleeve_between_two_things_that_stayed_did_not_stay_itself(self):
        was = np.full((400, 300, 3), 200, np.float32)
        was[:, 120:180] = (240, 240, 245)   # the sleeve, bare, between two outlines
        for x in (118, 180):
            was[:, x:x + 3] = 20
        strip = np.zeros(was.shape[:2], bool)
        strip[40:360, 121:180] = True
        now = was.copy()
        now[:, 121:180] = (240, 165, 185)   # hair is there now
        self.assertFalse(pose_change._stays(was, now, strip, 1.0).any())
        self.assertGreater(pose_change._stays(was, was + 4, strip, 1.0)[strip].mean(), 0.5)

    def test_a_hand_that_stays_keeps_what_it_holds(self):
        was, parts = figure(gun=10)
        now, parts_now = figure(RAISED, gun=10)
        plan = self.planned(was=was, parts=parts, now=now, parts_now=parts_now)
        self.assertFalse(plan.prop.any())
        self.assertFalse(plan.places[0].gone)
        self.assertEqual(difference(plan.image, was)[parts["gun"] | _disc(JOINTS[10], 22)].max(), 0)

    def test_the_drawing_is_put_back_at_the_arm_alone(self):
        plan = self.planned()
        crop, found = self.drawing(plan.places[0], (self.now, self.parts_now))
        before = plan.image
        plan.put(0, tinted(crop), found)
        self.assertEqual(difference(plan.image, before)[let_go(plan) == 0].max(), 0)   # never let go: its own pixels
        wild, held = np.asarray(crop).copy(), np.asarray(plan.places[0].weights) == 0   # whatever a model draws there
        wild[held] = 255 - wild[held]
        again = self.planned()
        again.put(0, Image.fromarray(wild), found)
        self.assertEqual(difference(again.image, before)[pose_change._shrunk(let_go(again) == 0, 1)].max(), 0)
        off_target, off_original = difference(plan.image, self.now), difference(plan.image, self.was)
        arm = pose_change._grown(self.parts["arm"] & ~self.parts_now["arm"] | self.parts_now["arm"], 6)
        arm[:, :300] = False
        self.assertLess(off_target[arm].mean(), 4)       # the arm is where the draft put it, and gone from where it was
        self.assertEqual(off_original[~pose_change._grown(arm, 34)].max(), 0)   # everything else to the pixel
        self.assertGreater(off_original[150, 440], 60)

    def test_what_comes_with_a_hand_and_no_mask_found(self):
        finger = np.asarray(self.now).copy()
        cv2.rectangle(finger, (434, 62), (446, 132), HAND, -1)
        crossing = JOINTS.copy()
        crossing[[7, 9]] = (400, 300), (300, 330)   # a book held before the chest
        book, parts_now = figure(crossing)
        book = np.asarray(book).copy()
        cv2.rectangle(book, (226, 260), (282, 350), (170, 40, 60), -1)
        for now, joints, masks, at in ((finger, RAISED, self.parts_now, np.s_[64:128, 436:445]),
                                       (book, crossing, parts_now, np.s_[264:346, 230:278])):
            now = Image.fromarray(now)
            plan = pose_change.plan(self.was, now, self.parts, masks, (JOINTS, SURE), (joints, SURE), (True, False), 0.5)
            crop, found = self.drawing(plan.places[0], (now, masks))
            plan.put(0, tinted(crop), found)
            self.assertLess(difference(plan.image, now)[at].mean(), 20)
        short = np.asarray(self.now).copy()   # one the draft did not have, where the drawing was free to put it
        cv2.rectangle(short, (434, 108), (446, 132), HAND, -1)
        plan = self.planned()
        crop, found = self.drawing(plan.places[0], (Image.fromarray(short), self.parts_now))
        plan.put(0, tinted(crop), found)
        self.assertLess(difference(plan.image, short)[110:128, 436:445].mean(), 20)

    def test_what_is_drawn_on_the_face_is_told_apart(self):
        face, covering = _disc(JOINTS[0], 60), JOINTS.copy()
        covering[[7, 9]] = (400, 260), (296, 150)
        was = np.asarray(self.was).copy()
        cv2.circle(was, (290, 110), 40, (250, 225, 210), -1)
        now, parts_now = figure(covering)
        now, hand, arm = np.asarray(now).copy(), *(parts_now[name].astype(np.uint8) for name in ("hand", "arm"))
        beside = _disc((290, 110), 41) & ~pose_change._grown(arm > 0, 2) & ~pose_change._grown(hand > 0, 2)
        now[beside] = was[beside]
        cv2.rectangle(was, (282, 96), (290, 112), HAND, -1)   # skin where a finger's skin will be
        for x in (280, 304):
            cv2.rectangle(now, (x, 80), (x + 12, 150), (90, 50, 50), -1)
            cv2.rectangle(now, (x + 2, 82), (x + 10, 150), HAND, -1)
            cv2.rectangle(hand, (x, 80), (x + 12, 150), 1, -1)
        cv2.rectangle(arm, (280, 80), (316, 150), 1, -1)   # found as an arm: fingers and what is between them
        parts_now = dict(parts_now, hand=hand > 0, arm=arm > 0)
        was, now = Image.fromarray(was), Image.fromarray(now)
        plan = pose_change.plan(was, now, self.parts, parts_now, (JOINTS, SURE), (covering, SURE), (True, False), 0.5,
                                keep=face)
        self.assertIsNone(plan.over)
        crop, found = self.drawing(plan.places[0], (now, parts_now))
        plan.put(0, tinted(crop), found)
        over = np.asarray(plan.over)
        for x in (280, 304):
            self.assertGreater((over[84:140, x + 1:x + 11] == pose_change.ARM_BEFORE).mean(), 0.99, x)
        self.assertEqual(over[82:124, 295:301].max(), 0)   # between them the face shows, with whatever expression it has
        self.assertEqual(over[~pose_change._grown((hand > 0) | parts_now["sleeve"], 4)].max(), 0)

        away = pose_change.plan(now, was, parts_now, self.parts, (covering, SURE), (JOINTS, SURE), (True, False), 0.5,
                                keep=face)
        for index, place in enumerate(away.places):
            away.put(index, *self.drawing(place, (was, self.parts)))
        over = np.asarray(away.over)
        self.assertEqual({over.max(), over[132:150, 290:300].min()}, {pose_change.ARM_OFF})   # where the hand was taken off it
        self.assertEqual(over[~face].max(), 0)

    def test_an_arm_that_comes_from_nowhere_is_put_in(self):
        was, parts = figure(arms=(False, True))   # it was behind her back: no old arm anywhere
        plan = self.planned(was=was, parts=parts)
        plan.put(0, *self.drawing(plan.places[0], (self.now, self.parts_now)))
        for x, y in ((440, 150), (440, 230)):
            self.assertLess(difference(plan.image, self.now)[y, x], 30, (x, y))

    def test_a_hand_that_is_where_it_was_tells_an_arm_whose_joints_are_unsure(self):
        was, parts = figure(HOLDING, rifle=True)
        now, parts_now = figure(LET_GO, rifle=True)
        points, scores = HOLDING.copy(), SURE.copy()
        points[10], scores[[8, 10]] = HOLDING[9], (0.45, 0.35)   # the right wrist taken for the left one
        which = pose_change.moved(was, now, (points, scores), (LET_GO, SURE), 0.5)
        self.assertEqual(which, (True, True))
        plan = pose_change.plan(was, now, parts, parts_now, (points, scores), (LET_GO, SURE), which, 0.5)
        self.assertEqual(plan.arms, (True, False))
        told, *both = pose_change._told(self.hands(was, now, parts, parts_now, (points, scores), (LET_GO, SURE)),
                                        (points, scores), (LET_GO, SURE), which, 0.5)
        self.assertEqual(told, (True, False))
        for of_picture in both:   # an arm that stayed is in both pictures where the surer one has it
            np.testing.assert_array_equal(of_picture[[8, 10]], LET_GO[[8, 10]])
        self.assertFalse(plan.old[_disc((172, 260), 12)].any())   # nothing of the right sleeve
        weights = let_go(plan)
        self.assertEqual(weights[_disc(HOLDING[10], 20) | _disc((180, 260), 12)].max(), 0)
        raised = LET_GO.copy()
        raised[10] = 130, 150   # the same, and the right hand did go up
        now, parts_now = figure(raised, rifle=True)
        plan = pose_change.plan(was, now, parts, parts_now, (points, scores), (raised, SURE), (True, True), 0.5)
        self.assertEqual(plan.arms, (True, True))

    def hands(self, was, now, parts, parts_now, joints, joints_now):
        off, al = (np.asarray(picture).astype(np.float32) for picture in (was, now))
        return pose_change.Hands(parts["hand"], parts_now["hand"], joints, joints_now, off, al,
                                 pose_change._apart(off, al, 1.5) > 22, 0.5)

    def test_the_other_hand_in_its_place_is_not_the_same_hand(self):
        at, disc = (225, 360), _disc((225, 360), 22)
        yy, xx = np.mgrid[0:SIZE[1], 0:SIZE[0]]
        pictures = []
        for stripes in (yy // 6 % 2, (yy + 3) // 6 % 2, xx // 6 % 2):   # the hand, a little lower, and another one there
            picture = np.asarray(self.was).copy()
            picture[disc] = np.where(stripes[..., None], HAND, (120, 60, 50))[disc]
            pictures.append(Image.fromarray(picture))
        there = dict(hand=disc)
        joints = JOINTS.copy()
        joints[10] = at
        for now, stays in ((pictures[1], True), (pictures[2], False)):
            hands = self.hands(pictures[0], now, there, there, (joints, SURE), (joints, SURE))
            self.assertEqual((len(hands.matched), len(hands.gone), len(hands.came)), (1, 0, 0) if stays else (0, 1, 1))

    def test_what_is_far_from_both_wrists_is_no_hand(self):
        parts, parts_now = (dict(found, hand=found["hand"] | _disc((60, 690), 30)) for found in (self.parts, self.parts_now))
        lost = SURE.copy()
        lost[[9, 10]] = 0.3   # the picture's wrists are unsure: the draft tells what the thing down there is
        for scores in (SURE, lost):
            hands = self.hands(self.was, self.now, parts, parts_now, (JOINTS, scores), (RAISED, SURE))
            for kind in ("matched", "stay", "gone", "came", "same"):
                self.assertFalse(any(blob[690, 60] for blob in getattr(hands, kind)), kind)
            self.assertEqual((len(hands.gone), len(hands.came), len(hands.stay)), (1, 1, 1))

    def test_a_finger_apart_from_its_hand_is_of_it(self):
        def box(top, bottom, left=160):
            mask = np.zeros(SIZE[::-1], bool)
            mask[top:bottom, left:left + 20] = True
            return mask

        # The finger is further from the wrist than a hand reaches, on the other side of what she holds.
        hand, finger, other = box(336, 420), box(290, 330), box(290, 330, 90)
        self.assertEqual(pose_change._far([finger, hand, other], JOINTS, SURE, 0.5), [False, False, True])
        self.assertEqual(pose_change._far([finger, other], JOINTS, SURE, 0.5), [True, True])
        self.assertEqual(pose_change._far([finger, hand], JOINTS, np.full(17, 0.3), 0.5), [None, None])
        left = SURE.copy()
        left[9] = 0.3   # one wrist is unsure: a hand at the other is one all the same
        self.assertEqual(pose_change._far([hand, other], JOINTS, left, 0.5), [False, None])

    def test_letters_on_a_sleeve_are_no_second_hand(self):
        letters = dict(self.parts_now, hand=self.parts_now["hand"] | _disc((440, 205), 14))
        hands = self.hands(self.was, self.now, self.parts, letters, (JOINTS, SURE), (RAISED, SURE))
        self.assertEqual((len(hands.came), len(hands.stay), len(hands.left), hands.third), (2, 1, 0, False))

    def test_a_band_round_the_sleeve_goes_with_it(self):
        band = cv2.boxPoints(((370, 250), (30, 62), 73)).astype(int)
        (was, parts), on = figure(), np.zeros(SIZE[::-1], np.uint8)
        was = np.asarray(was).copy()
        cv2.fillPoly(was, [band], (170, 30, 40))
        cv2.fillPoly(on, [band], 1)   # wider than the sleeve, and no sleeve by its name
        parts = {phrase: mask & (on == 0) for phrase, mask in parts.items()}
        plan = self.planned(was=Image.fromarray(was), parts=parts)
        self.assertGreater(plan.old[on > 0].mean(), 0.95)
        place, = plan.places
        left, top, right, bottom = place.box
        there = cv2.resize(on[top:bottom, left:right], place.start.size, interpolation=cv2.INTER_NEAREST) > 0
        self.assertGreater(np.abs(np.asarray(place.start).astype(int) - (170, 30, 40)).max(-1)[there].min(), 60)   # nothing to copy
        self.assertFalse(plan.old[:, :300].any())

    def test_a_weapon_across_the_old_arm_is_not_of_it(self):
        line, on = ((300, 268), (450, 226)), np.zeros(SIZE[::-1], np.uint8)
        cv2.line(on, *line, 1, 34)
        pictures = []
        for (picture, masks), grey in ((figure(), 60), (figure(RAISED), 110)):   # drawn a little otherwise in the draft
            picture = np.asarray(picture).copy()
            cv2.line(picture, *line, (grey, grey, grey + 10), 34)
            masks = {phrase: mask & (on == 0) for phrase, mask in masks.items()}
            pictures.append((Image.fromarray(picture), dict(masks, gun=on > 0)))
        (was, parts), (now, parts_now) = pictures
        plan = self.planned(was, parts, now, parts_now)
        self.assertGreater(plan.old[parts["arm"] & (np.arange(SIZE[0]) > 300)].mean(), 0.9)
        self.assertLess(plan.old[on > 0].mean(), 0.1)
        whole = pose_change._shrunk(on > 0, 3)
        self.assertEqual(np.abs(plan.picture - np.asarray(was))[whole].max(), 0)   # it goes on through where the arm was

    def test_a_loose_speck_where_the_old_arm_was_is_wiped(self):
        plan = self.planned()
        place, = plan.places
        drawn = np.asarray(self.now).copy()
        cv2.circle(drawn, (376, 274), 7, (150, 150, 120), -1)   # a rest of the old arm
        plan.put(0, *self.drawing(place, (Image.fromarray(drawn), self.parts_now)))
        self.assertLess(difference(plan.image, Image.new("RGB", SIZE, GROUND))[_disc((376, 274), 9)].max(), 3)
        share = np.zeros((60, 60), np.float32)
        share[5:10, 5:10] = share[30:35, 30:35] = share[45:, 10:] = 1
        gone = np.zeros(share.shape, bool)
        gone[25:, 25:] = True
        wiped = pose_change._specks(share, gone, 0.5)
        self.assertEqual((wiped[5:10, 5:10].any(), wiped[30:35, 30:35].all(), wiped[45:].any()), (False, True, False))

    def test_a_hole_between_her_sleeve_and_her_hand_is_closed(self):
        share, sleeve, hand = (np.zeros((200, 200), kind) for kind in (np.float32, bool, bool))
        sleeve[20:90, 60:140], hand[90:150, 70:130] = True, True
        share[sleeve | hand] = 1
        share[84:94, 90:110] = 0
        torn = pose_change._torn(share, sleeve, hand, 1)
        self.assertTrue(torn[84:94, 90:110].all())
        self.assertLess(torn.sum(), 14 * 24)
        # What opens to a side, what lies between her fingers, and a hand in no sleeve's reach are left as they are.
        open_wide, fingers, apart = share.copy(), share.copy(), share.copy()
        open_wide[84:94, 90:] = 0
        fingers[84:94, 90:110], fingers[120:140, 95:101] = 1, 0
        apart[80:104, :] = 0
        for other in (open_wide, fingers, apart):
            self.assertFalse(pose_change._torn(other, sleeve, hand, 1).any())
        self.assertFalse(pose_change._torn(share, np.zeros(share.shape, bool), hand, 1).any())

    def test_she_has_only_two_hands(self):
        both = RAISED.copy()
        both[[8, 10]] = (120, 260), (120, 150)
        now, parts_now = figure(both)
        third = np.asarray(now).copy()   # and the draft left a hand where the right one was
        old_hand = _disc(JOINTS[10], 22)
        third[old_hand] = np.asarray(self.was)[old_hand]
        parts_now["hand"] = parts_now["hand"] | old_hand
        plan = pose_change.plan(self.was, Image.fromarray(third), self.parts, parts_now, (JOINTS, SURE), (both, SURE),
                                (True, True), 0.5)
        self.assertGreater(plan.old[old_hand].mean(), 0.95)
        self.assertEqual(np.abs(plan.picture[old_hand] - plan.ground).max(), 0)
        self.assertEqual([place.stays for place in plan.places], [""] * len(plan.places))
        self.assertTrue(plan.third)
        self.assertFalse(self.planned().third)
        # Where it left all of the old arm, none of that is taken for one that stayed.
        old_arm = self.parts["arm"] & (np.arange(SIZE[0]) < 200) & (np.arange(SIZE[1])[:, None] > 280)
        third[old_arm] = np.asarray(self.was)[old_arm]
        parts_now = {phrase: mask | (old_arm if phrase in ("arm", "sleeve") else False) for phrase, mask in parts_now.items()}
        plan = pose_change.plan(self.was, Image.fromarray(third), self.parts, parts_now, (JOINTS, SURE), (both, SURE),
                                (True, True), 0.5)
        self.assertTrue(plan.third)
        self.assertFalse((plan.stays | plan.whole)[old_arm].any())

    def test_what_she_sits_on(self):
        standing, sitting, rifle = JOINTS.copy(), JOINTS.copy(), np.zeros(SIZE[::-1], bool)
        standing[[13, 14], 1] = sitting[14, 1] = 640
        sitting[13] = 420, 440
        rifle[470:490, 150:420] = True
        self.assertTrue(pose_change.sits_on(rifle, sitting, SURE, 0.5))
        self.assertFalse(pose_change.sits_on(rifle, standing, SURE, 0.5))                    # it only passes behind her
        self.assertFalse(pose_change.sits_on(np.roll(rifle, -300, 0), sitting, SURE, 0.5))   # it is elsewhere
        unsure = SURE.copy()
        unsure[13] = 0.3
        self.assertFalse(pose_change.sits_on(rifle, sitting, unsure, 0.5))

    def test_a_hand_that_stays_is_held_however_near_the_old_arm_was(self):
        clasped, apart = HOLDING.copy(), LET_GO.copy()
        clasped[9] = 276, 368
        (was, parts), (now, parts_now) = figure(clasped), figure(apart)
        plan = pose_change.plan(was, now, parts, parts_now, (clasped, SURE), (apart, SURE), (True, False), 0.5)
        self.assertEqual(plan.places[0].stays, "hand")
        self.assertEqual(let_go(plan)[_disc(HOLDING[10], 20)].max(), 0)
        crop, found = self.drawing(plan.places[0], (now, parts_now))
        plan.put(0, tinted(crop), found)
        self.assertEqual(difference(plan.image, was)[_disc(HOLDING[10], 20)].max(), 0)

    def test_a_sleeve_both_hands_touch_goes_with_the_one_that_went(self):
        folded, apart = HOLDING.copy(), LET_GO.copy()
        folded[[7, 9]] = (262, 352), (300, 250)   # the left elbow over the right hand
        (was, parts), (now, parts_now) = figure(folded), figure(apart)
        points, scores = folded.copy(), SURE.copy()
        points[[7, 9]], scores[[7, 9]] = JOINTS[[7, 9]], 0.4   # looked for where it hangs
        plan = pose_change.plan(was, now, parts, parts_now, (points, scores), (apart, SURE), (True, False), 0.5)
        forearm = np.zeros(SIZE[::-1], np.uint8)
        cv2.line(forearm, (266, 340), (292, 270), 1, 24)
        self.assertGreater(plan.old[forearm > 0].mean(), 0.95)
        self.assertFalse(plan.old[_disc((182, 255), 12)].any())   # nothing of the right sleeve
        alone = figure(folded, arms=(True, False))[1]["sleeve"]   # found apart from the right one
        parts = dict(parts, sleeve=alone, arm=alone)
        behind = np.asarray(now).copy()   # and whole, where something as white as it is behind it
        cv2.line(behind, (246, 293), (312, 317), SLEEVE, 16)
        plan = pose_change.plan(was, Image.fromarray(behind), parts, parts_now, (points, scores), (apart, SURE), (True, False), 0.5)
        self.assertGreater(plan.old[forearm > 0].mean(), 0.95)

    def test_a_hand_that_came_is_drawn_whatever_the_sleeve_is_taken_for(self):
        """Her hand comes to her belly, a little darker than that, with a cuff between of its colour: as the sleeve was found as
        large as the coat, which did not change, the hand was left out."""
        folded, body = JOINTS.copy(), (150, 180, 220)
        folded[9] = 290, 360
        now, parts_now = figure(folded)
        now, coat = np.asarray(now).copy(), np.zeros(SIZE[::-1], bool)
        coat[192:479, 214:347] = True
        now[parts_now["arm"] & _disc((290, 360), 50) & coat] = body
        now[parts_now["hand"]] = tuple(value - 50 for value in body)
        plan = pose_change.plan(self.was, Image.fromarray(now), self.parts, dict(parts_now, sleeve=parts_now["sleeve"] | coat),
                                (JOINTS, SURE), (folded, SURE), (True, False), 0.5)
        middle = _disc((290, 360), 14)
        self.assertGreater(let_go(plan)[middle].min(), 200)
        place = max(plan.places, key=lambda place: place.box[3] - place.box[1])
        left, top, right, bottom = place.box
        self.assertLess(difference(place.start, Image.fromarray(now).crop(place.box))[middle[top:bottom, left:right]].max(), 3)

    def test_a_sleeve_goes_with_its_hand_wherever_the_joints_are_said_to_be(self):
        points, scores = JOINTS.copy(), SURE.copy()
        points[[7, 9]], scores[[7, 9]] = ((250, 320), (290, 380)), 0.4   # the left arm looked for on the belly
        plan = pose_change.plan(self.was, self.now, self.parts, self.parts_now, (points, scores), (RAISED, SURE), (True, False), 0.5)
        self.assertGreater(plan.old[self.parts["arm"] & (np.mgrid[0:SIZE[1], 0:SIZE[0]][1] > 340)].mean(), 0.95)
        self.assertFalse(plan.old[:, :230].any())

    def test_a_weapon_in_both_hands_stays_in_the_one_that_stays(self):
        was, parts = figure(HOLDING, rifle=True)
        now, parts_now = figure(LET_GO, rifle=True)
        plan = pose_change.plan(was, now, parts, parts_now, (HOLDING, SURE), (LET_GO, SURE), (True, False), 0.5)
        self.assertFalse(plan.prop.any())
        place = plan.places[0]
        self.assertEqual((place.stays, place.gone, place.carried), ("gun", False, False))
        left, top, right, bottom = place.box
        weights = cv2.resize(np.asarray(place.weights), (right - left, bottom - top), interpolation=cv2.INTER_NEAREST)
        self.assertEqual(weights[360 - top, 235 - left:280 - left].max(), 0)   # held, however near the old arm is
        rifle = parts["gun"] & ~pose_change._grown(parts["arm"] | parts["hand"] | parts_now["arm"], 8)
        self.assertEqual(let_go(plan)[pose_change._shrunk(rifle, 2)].max(), 0)
        plan.put(0, *self.drawing(place, (now, parts_now)))
        off = difference(plan.image, was)
        rifle = parts["gun"] & ~pose_change._grown(parts["arm"] | parts["hand"], 8)
        self.assertEqual(off[rifle].max(), 0)                      # the rifle where it could be seen
        self.assertEqual(off[_disc(HOLDING[10], 20)].max(), 0)     # and the hand that holds it
        self.assertLess(difference(plan.image, now)[_disc(HOLDING[9], 14)].mean(), 12)   # what the other hand hid of it

    def test_what_is_kept_stays_to_the_pixel(self):
        keep = np.zeros(SIZE[::-1], bool)
        keep[60:160, 230:330] = True    # the face
        keep[330:380, 412:430] = True   # and something right beside the old arm
        plan = self.planned(keep=keep)
        crop, found = self.drawing(plan.places[0], (self.now, self.parts_now))
        plan.put(0, tinted(crop), found)
        held = keep & ~pose_change._grown(plan.old, 5)
        self.assertGreater(held[330:380].sum(), 300)
        self.assertEqual(difference(plan.image, self.was)[held].max(), 0)

    def test_the_sketch_shows_a_hand_whole_in_front_of_a_sleeve_that_stays(self):
        crossing = JOINTS.copy()
        crossing[[8, 10]] = (185, 300), (364, 250)   # the right hand in front of the left upper sleeve
        now, parts_now = figure(crossing)
        plan = pose_change.plan(self.was, now, self.parts, parts_now, (JOINTS, SURE), (crossing, SURE), (True, True), 0.5)
        place = next(p for p in plan.places if p.box[0] < 364 < p.box[2])
        left, top, _, _ = place.box
        start = np.asarray(place.start).astype(int)
        for x, y in ((364, 250), (354, 242), (374, 258)):
            self.assertLess(np.abs(start[y - top, x - left] - HAND).max(), 40, (x, y))
        plan.put(plan.places.index(place), *self.drawing(place, (now, parts_now)))
        self.assertLess(difference(plan.image, now)[_disc((364, 250), 14)].mean(), 12)

    def test_the_ground_is_known_behind_a_large_new_arm(self):
        was = np.empty((400, 300, 3), np.float32)
        was[:] = GROUND
        was[:, :40] = 150, 180, 220
        drawn = was.copy()
        drawn[:, 90:280] = SLEEVE   # most of what was bare ground
        done, share = pose_change._in_place(drawn, was, np.ones(was.shape[:2], np.float32), np.float32(GROUND), (300, 400), 0.5)
        self.assertLess(np.abs(done[200, 180] - SLEEVE).max(), 6)
        self.assertEqual(share[200, 180], 1)
        pale = np.full((200, 200, 3), 220, np.float32)   # on a grey ground a pale sleeve is no smudge
        sleeve = pale.copy()
        sleeve[50:150, 50:150] = 238
        done, _ = pose_change._in_place(sleeve, pale, np.ones(pale.shape[:2], np.float32), np.float32([220] * 3), (200, 200), 0.5)
        self.assertGreater(done[100, 100].min(), 230)

    def test_a_broad_haze_beside_the_figure_is_wiped_and_a_soft_edge_stays(self):
        was = np.full((200, 300, 3), GROUND, np.float32)
        was[:, 110:] = 120
        share = np.zeros((200, 300), np.float32)
        share[:, 150:] = 1
        share[:, 147:150] = 0.2, 0.5, 0.8
        share[60:80, 125:147] = 0.25
        drawn = share[..., None] * 120 + (1 - share)[..., None] * np.float32(GROUND)
        done, now = pose_change._in_place(drawn, was, np.ones(was.shape[:2], np.float32), np.float32(GROUND), (300, 200), 1)
        self.assertLess(now[60:80, 125:145].max(), 0.01)
        self.assertLess(np.abs(done[60:80, 125:145] - GROUND).max(), 2)
        self.assertGreater(now[120:, 148].min(), 0.4)
        self.assertGreater(now[120:, 147].min(), 0.1)

    def test_smudges_on_the_ground_are_wiped(self):
        was = np.asarray(self.was).astype(np.float32)
        drawn = was.copy()
        drawn[150:170, 480:500] = drawn[150:170, 480:500] * 0.88 + 0.12 * 235   # faint, on bare ground
        done, share = pose_change._in_place(drawn, was, np.ones(was.shape[:2], np.float32), np.float32(GROUND), SIZE, 0.5)
        self.assertEqual(np.abs(done[145:175, 475:505] - GROUND).max(), 0)
        self.assertEqual(share[145:175, 475:505].max(), 0)
        self.assertLess(np.abs(done - was)[200:].max(), 2)   # nothing of the figure goes with it

    def test_a_thin_outline_gets_the_pictures_own_line_weight(self):
        plan = self.planned()
        plan.was[pose_change._grown(plan.old, 4)] = plan.ground   # it is read off the arm that is gone
        crop, found = self.drawing(plan.places[0], (self.now, self.parts_now))
        left, top, right, bottom = plan.places[0].box
        arm = self.parts_now["arm"][top:bottom, left:right]
        rim = pose_change._grown(arm, 1) & ~pose_change._shrunk(arm, 5) & ~pose_change._grown(self.parts_now["hand"], 6)[
            top:bottom, left:right]
        pale = np.asarray(crop.resize((right - left, bottom - top), Image.LANCZOS)).astype(np.float32)
        line = rim & (pale.max(-1) < 160) & (np.abs(pale - GROUND).max(-1) > 50)
        pale[line] = pale[line] * 0.4 + 145   # the same outline, half as dark
        share = np.float32(np.abs(pale - GROUND).max(-1) > 50)
        inked = pose_change._inked(pale, arm, share, plan)
        self.assertLessEqual((inked @ pose_change.LUMA - pale @ pose_change.LUMA).max(), 1e-2)   # it only ever darkens
        self.assertLess(inked[line].mean(), pale[line].mean() - 20)
        picture = Image.fromarray(np.uint8(pale)).resize(plan.places[0].size, Image.LANCZOS)
        plan.put(0, picture, found)
        at = np.asarray(plan.image).astype(int)[top:bottom, left:right][line & (share > 0)]
        self.assertLess(at.mean(), pale[line & (share > 0)].mean() - 20)

    def test_a_line_laid_on_a_drawn_one_keeps_its_hue(self):
        def block(picture, line, thick):
            """A pale thing with that `line` round it, and where it is."""
            cv2.rectangle(picture, (60, 50), (120, 200), line, -1)
            cv2.rectangle(picture, (60 + thick, 50 + thick), (120 - thick, 200 - thick), (250, 240, 235), -1)
            on = np.zeros(picture.shape[:2], bool)
            on[50:201, 60:121] = True
            return on

        before = np.full((250, 200, 3), GROUND, np.uint8)
        old = block(before, (70, 70, 70), 2)
        drawn = np.full((250, 200, 3), (253, 154, 146), np.uint8)   # before a mouth: near the colour that stands for the ground
        arm = block(drawn, (165, 95, 80), 1)
        found = SimpleNamespace(before=before.astype(np.float32), ground=np.float32(GROUND), old=old, prop=np.zeros_like(old))
        inked = pose_change._inked(drawn.astype(np.float32), arm, np.ones(arm.shape, np.float32), found)
        line = inked[80:170, 60]
        self.assertLess((line @ pose_change.LUMA).mean(), 120)
        self.assertGreater((line[:, 0] - line[:, 2]).mean(), 30)

    def test_what_the_model_is_told(self):
        draft = pose_change.draft_instruction("\u62ac\u8d77\u53f3\u624b\u6325\u624b ")
        self.assertIn("\u62ac\u8d77\u53f3\u624b\u6325\u624b.", draft)
        plain = pose_change.place_instruction("\u5979\u6325\u624b\u3002")
        self.assertIn("\u5979\u6325\u624b\u3002 Keep her head", plain)
        self.assertIn("Image 2", plain)
        self.assertNotIn("gun", plain)
        self.assertIn("stays exactly where it is", pose_change.place_instruction("x", "hand"))
        self.assertIn("on the gun", pose_change.place_instruction("x", "gun"))
        for pose, words in (("\u62ac\u8d77\u53f3\u624b", "whole and outside her clothes"), ("\u5de6\u624b\u53c9\u8170\uff0c\u53f3\u624b\u80cc\u5728\u8eab\u540e", "what shows of the moved hand"),
                            ("\u53cc\u624b\u63d2\u8fdb\u53e3\u888b", "what shows of the moved hand"), ("\u53cc\u624b\u80cc\u5728\u8eab\u540e", "no hand, glove or finger shows")):
            told = pose_change.place_instruction(pose)
            self.assertIn(words, told, pose)
            self.assertEqual(told.count("moved hand"), 1, pose)
        self.assertIn("holds nothing", pose_change.place_instruction("x", gone=True))
        for said in (draft, plain):
            self.assertIn("the sleeves they wear in the picture, and", said)
            self.assertNotIn("the gloves they wear", said)
        for said in (pose_change.draft_instruction("x", gloved=True), pose_change.place_instruction("x", gloved=True)):
            self.assertIn("in the picture and her hands the gloves they wear there, which cover her hands whole", said)
        self.assertNotIn("gun", draft)
        self.assertIn("the very one the picture shows", pose_change.draft_instruction("\u53cc\u624b\u4e3e\u67aa\u7784\u51c6"))
        aims = pose_change.place_instruction("\u53cc\u624b\u4e3e\u67aa\u7784\u51c6", gone=True, armed=True)   # it is in her hands, not gone
        self.assertIn("the very one image 2 shows", aims)
        self.assertIn("no longer where it was", aims)
        self.assertNotIn("is empty", aims)
        self.assertNotIn("holds nothing", aims)
        self.assertNotIn("gun", pose_change.place_instruction("\u6325\u5251", armed=True))
        self.assertNotIn("image 2", pose_change.place_instruction("\u53cc\u624b\u4e3e\u67aa\u7784\u51c6", gone=True, armed=True, bare=True))
        carried = pose_change.place_instruction("x", gone=True, carried=True)
        self.assertIn("Her weapon stays exactly where it is", carried)
        self.assertNotIn("is gone", carried)
        for bare in (False, True):
            for more, words in ((dict(carried=True), "her weapon, clothes and hair"), ({}, "her clothes and hair")):
                self.assertIn(words, pose_change.place_instruction("x", flat=True, bare=bare, **more))
                self.assertNotIn(words, pose_change.place_instruction("x", bare=bare, **more))

    def test_gloves_that_cover_her_hands(self):
        hand = _disc(JOINTS[9], 22) | _disc(JOINTS[10], 22)
        none, fingers = np.zeros(hand.shape, bool), hand & (np.arange(SIZE[1])[:, None] > JOINTS[9][1])
        for glove, skin, whole in ((hand, none, True), (none, hand, False), (hand, hand, False), (hand, fingers, False),
                                   (hand & ~fingers, none, False)):
            self.assertEqual(pose_change.gloved(dict(hand=hand, glove=glove, skin=skin)), whole)
        self.assertFalse(pose_change.gloved(dict(hand=none, glove=none, skin=none)))

    def test_how_much_of_the_figure_a_pixel_shows(self):
        row = np.float32([[GROUND, (240, 240, 240), (120, 208, 152)]])
        share = pose_change.figure_share(row, np.float32(GROUND))[0]
        self.assertEqual((share[0], share[1]), (0, 1))
        self.assertAlmostEqual(float(share[2]), 0.5, delta=0.15)
        grey = pose_change.figure_share(np.float32([[(200, 200, 200), (20, 20, 20)]]), np.float32((200, 200, 200)))[0]
        self.assertEqual((grey[0], grey[1]), (0, 1))


class Backend:
    """Draws the draft as `draft` (of several each in turn), and a place as the sketch it is given."""

    def __init__(self, *draft):
        self.draft, self.asked, self.seeds = list(draft), [], []

    def load(self, variant):
        pass

    def unload(self):
        pass

    def generate(self, variant, args, seed, progress, check_cancelled):
        self.asked.append(args)
        self.seeds.append(seed)
        for step in (1, 2):
            progress(step, 2, 0.5)
            check_cancelled()
        size = args["width"], args["height"]
        if "_let_go" in args:
            with Image.open(args["reference"]["path"]) as start:
                image = start.convert("RGB").resize(size, Image.LANCZOS)
        else:
            image = (self.draft.pop(0) if len(self.draft) > 1 else self.draft[0]).resize(size, Image.LANCZOS)
        return SimpleNamespace(image=image, steps=2, guidance=1.0, negative_prompt="", let_go=None, drawn=None)


class Segmenter:
    """Finds sleeves and hands by their colour; `glove`: that of her gloves."""

    glove = 1, 2, 3

    def __init__(self, directory=None):
        pass

    def mask(self, image, phrase):
        colour = {"arm": SLEEVE, "sleeve": SLEEVE, "hand": HAND, "glove": self.glove}.get(phrase, (1, 2, 3))
        on = np.abs(np.asarray(image.convert("RGB")).astype(int) - colour).max(-1) < 14
        on = pose_change._grown(pose_change._opened(on, 3), 4)
        return Image.fromarray(np.uint8(on) * 255)


class Joints(Pose):
    """The joints as drawn: an arm raised when there is a hand up there; then `misread`, a knee elsewhere."""

    misread = False

    def __init__(self, path):
        pass

    def keypoints(self, image, box):
        left, right = (np.abs(np.asarray(image.convert("RGB")).astype(int)[150, x] - HAND).max() < 30 for x in (440, 120))
        if not left:
            return JOINTS, SURE
        found = RAISED.copy()
        if right:
            found[[8, 10]] = (120, 260), (120, 150)
        found[13] += (80 * self.misread, 0)
        return found, SURE


class PosedTests(unittest.TestCase):
    """The whole job through the worker."""

    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in ("sam3", "pose"):
            (self.folder / name).mkdir()
        (self.folder / "sam3/config.json").write_text("{}")
        (self.folder / "pose/joints.onnx").write_bytes(b"")
        for target, new in (("worker.SEGMENT_MODEL", self.folder / "sam3"), ("worker.POSE_MODEL", self.folder / "pose/joints.onnx"),
                            ("aigc_engine.segment.Segmenter", Segmenter), ("aigc_engine.pose.Pose", Joints)):
            self.enterContext(patch(target, new))
        self.enterContext(patch("aigc_engine.upscale.present", return_value=False))
        self.enterContext(patch("worker.qwen_edit.present", return_value=True))
        self.was, _ = figure()
        self.now, _ = figure(RAISED)
        self.still = self.folder / "still.png"
        self.was.save(self.still)

    def run_job(self, *draft, **more):
        backend, queue, events = Backend(*draft), Queue(), []
        worker = Worker(backend, queue.put)
        thread = Thread(target=worker.run, daemon=True)
        thread.start()
        request = dict(cmd="generate", id="a", model="moss", quality=False, prompt="", width=None, height=None, count=1,
                       seed=7, steps=None, output_dir=str(self.folder / "out"), edit_model="qwen",
                       change=dict(pose="\u62ac\u8d77\u53f3\u624b\u6325\u624b"), reference=dict(path=str(self.still), edit_lora="edit"))
        request.update(more)
        worker.receive(json.dumps(request))
        while not events or events[-1]["event"] not in ("done", "error"):
            events.append(queue.get(timeout=30))
        worker.receive(json.dumps(dict(cmd="shutdown", id="z")))
        thread.join(5)
        return backend, events

    def named(self, events, name):
        return [event for event in events if event["event"] == name]

    def test_one_request_moves_the_arm_and_nothing_else(self):
        backend, events = self.run_job(self.now)
        self.assertEqual(self.named(events, "error"), [])
        event, = self.named(events, "image")
        self.assertEqual(event["change"], dict(pose=dict(whole=False, arms=["left"], places=1)))
        with Image.open(event["path"]) as image:
            done = image.convert("RGB")
        self.assertEqual(done.size, SIZE)
        off = difference(done, self.was)
        self.assertGreater(off[150, 440], 60)                    # the hand is up there
        self.assertGreater(off[400, 390], 60)                    # and no longer down here
        self.assertEqual(off[:, :300].max(), 0)                  # the other arm, the face: the picture's own
        self.assertEqual(off[500:].max(), 0)
        draft, place = backend.asked
        self.assertIn("\u62ac\u8d77\u53f3\u624b\u6325\u624b", draft["prompt"])
        self.assertIn("Her right arm is the one on the left side", draft["prompt"])
        self.assertNotIn("let_go", draft)
        self.assertIn("Image 2", place["prompt"])
        self.assertEqual(place["_let_go"].size, (place["width"], place["height"]))
        self.assertEqual(len(place["reference"]["extra"]), 1)
        self.assertFalse(Path(place["reference"]["path"]).exists())   # nothing left behind
        steps = [(e["step"], e["steps"], e["part"], e["parts"]) for e in self.named(events, "progress")]
        self.assertEqual(steps, [(1, 4, 1, 2), (2, 4, 1, 2), (3, 4, 2, 2), (4, 4, 2, 2)])

    def test_gloves_are_told_of_where_they_cover_her_hands(self):
        for colour in (Segmenter.glove, HAND):
            with patch.object(Segmenter, "glove", colour):
                backend, _ = self.run_job(self.now)
            self.assertEqual(["cover her hands whole" in asked["prompt"] for asked in backend.asked], [colour == HAND] * 2)

    def test_a_draft_with_a_third_hand_is_drawn_once_more(self):
        both = RAISED.copy()
        both[[8, 10]] = (120, 260), (120, 150)
        now, _ = figure(both)
        third, old_hand = np.asarray(now).copy(), _disc(JOINTS[10], 22)
        third[old_hand] = np.asarray(self.was)[old_hand]
        third = Image.fromarray(third)
        for again, seeds in ((now, [7, 1007]), (third, [7, 1007, 2007])):   # never a better one: the first is taken, that hand painted over
            backend, events = self.run_job(third, again)
            self.assertEqual(self.named(events, "error"), [])
            event, = self.named(events, "image")
            self.assertEqual((event["change"]["pose"]["arms"], event["seed"]), (["left", "right"], 7))
            drafts = ["_let_go" not in asked for asked in backend.asked]
            self.assertEqual(drafts, [True] * len(seeds) + [False] * event["change"]["pose"]["places"])
            self.assertEqual(backend.seeds, seeds + [7] * event["change"]["pose"]["places"])
            parts = [(e["part"], e["parts"]) for e in self.named(events, "progress")]
            self.assertEqual(parts[:4], [(1, 2)] * 2 + [(2, 3)] * 2)
            self.assertEqual(parts[-1], (len(backend.asked),) * 2)
            with Image.open(event["path"]) as image:
                done = np.asarray(image.convert("RGB")).astype(int)
            for x, y in ((440, 150), (120, 150)):
                self.assertLess(np.abs(done[y, x] - HAND).max(), 30)
            self.assertGreater(np.abs(done[400, 170] - HAND).max(), 60)

    def test_a_draft_without_one_of_her_hands_is_drawn_once_more(self):
        raised, one = self.now, figure(RAISED, arms=(True, False))[0]
        for draft, pose, again in ((one, "\u53cc\u624b\u6bd4\u5fc3", True), (raised, "\u53cc\u624b\u6bd4\u5fc3", False), (one, "\u5de6\u624b\u6325\u624b\uff0c\u53f3\u624b\u80cc\u5728\u8eab\u540e", False)):
            backend, events = self.run_job(draft, *([raised] if again else []), change=dict(pose=pose))
            self.assertEqual(self.named(events, "error"), [])
            self.assertEqual(sum("_let_go" not in asked for asked in backend.asked), 1 + again, pose)
        unseen = pose_change.unseen_hands(figure(RAISED, arms=(False, True))[1], RAISED, SURE, 0.5)
        self.assertEqual(unseen, (True, False))
        misread = RAISED.copy()
        misread[[8, 10]] = (180, 420), (180, 560)                                  # her right arm down there, by the joints alone
        self.assertEqual(pose_change.unseen_hands(self.parts_of(RAISED), misread, SURE, 0.5), (False, False))
        lacks = pose_change.lacks_a_hand
        self.assertFalse(lacks("\u62ac\u8d77\u53f3\u624b", (True, False), (True, False)))         # the picture does not show it, and it stays
        self.assertFalse(lacks("\u6325\u624b", (True, False), (True, False)))
        self.assertTrue(lacks("\u62ac\u8d77\u5de6\u624b", (True, False), (True, False)))          # it is the one to be raised
        self.assertTrue(lacks("\u53cc\u624b\u53c9\u8170", (True, False), (True, False)))
        self.assertTrue(lacks("\u53f3\u624b\u80cc\u5728\u8eab\u540e", (False, False), (True, True)))      # nothing puts the left one out of sight
        self.assertFalse(lacks("\u53f3\u624b\u80cc\u5728\u8eab\u540e", (False, False), (False, True)))

    def test_the_arm_a_draft_leaves_out_unasked_is_the_pictures_own(self):
        backend, events = self.run_job(figure(RAISED, arms=(True, False))[0], change=dict(pose="\u62ac\u8d77\u5de6\u624b\u6325\u624b"))
        event, = self.named(events, "image")
        self.assertEqual(event["change"], dict(pose=dict(whole=False, arms=["left"], places=1)))
        self.assertEqual(sum("_let_go" not in asked for asked in backend.asked), 1)
        with Image.open(event["path"]) as image:
            off = difference(image.convert("RGB"), self.was)
        self.assertEqual(off[:, :300].max(), 0)
        self.assertGreater(off[150, 440], 60)

        seen, gone = (False, False), (True, False)
        left_out = pose_change.left_out
        self.assertEqual(left_out("\u62ac\u8d77\u53f3\u624b", seen, gone), 0)
        self.assertEqual([left_out("\u62ac\u8d77\u5de6\u624b", seen, gone), left_out("\u53cc\u624b\u53c9\u8170", seen, gone), left_out("\u6325\u624b", seen, gone),
                          left_out("\u53f3\u624b\u4e3e\u67aa", seen, gone), left_out("\u62ac\u8d77\u53f3\u624b", gone, gone)], [None] * 5)

    def test_an_arm_that_held_the_other_is_told_from_it(self):
        crossed, away = JOINTS.copy(), JOINTS.copy()
        crossed[[7, 8, 9, 10]] = (385, 320), (150, 330), (232, 292), (212, 258)    # her left hand on her right one
        away[[8, 10]] = (120, 260), (120, 150)
        was, parts = figure(crossed)
        now, parts_now = figure(away, arms=(False, True))
        self.assertEqual(len(pose_change._blobs(parts["hand"])), 1)
        laid, apart, found, (points, _) = pose_change.with_own_arm(was, now, parts, parts_now, (crossed, SURE), (away, SURE), 0, 0.5)
        self.assertEqual([len(pose_change._blobs(masks["hand"], 200)) for masks in (apart, found)], [2, 2])
        np.testing.assert_array_equal(points[[7, 9]], crossed[[7, 9]])
        np.testing.assert_array_equal(points[[8, 10]], away[[8, 10]])
        off, kept = (difference(laid, picture) for picture in (now, was))
        for x, y in ((240, 296), (310, 307), (385, 316)):                         # her left arm lies there again
            self.assertLess(kept[y, x], 10, (x, y))
        for x, y in ((160, 318), (185, 284), (200, 245), (120, 150)):             # and nothing of where the right one was
            self.assertLess(off[y, x], 10, (x, y))

    def parts_of(self, joints):
        return figure(joints)[1]

    def test_a_hand_still_on_her_weapon_is_no_way_to_go_on(self):
        was, parts = figure(HOLDING, rifle=True)
        now, parts_now = figure(LET_GO, rifle=True)
        plan = pose_change.plan(was, now, parts, parts_now, (HOLDING, SURE), (LET_GO, SURE), (True, False), 0.5)
        self.assertEqual([plan.unfit(pose) for pose in ("\u53cc\u624b\u53c9\u8170", "\u5de6\u624b\u6325\u624b\uff0c\u53e6\u4e00\u53ea\u624b\u53c9\u8170", "\u62ac\u8d77\u5de6\u624b", "\u6325\u624b", "\u53cc\u624b\u4e3e\u67aa")],
                         [True, True, False, False, False])

    def test_which_arms_the_words_move(self):
        left, right, both, none = (True, False), (False, True), (True, True), (False, False)
        for pose, named in (("\u4f38\u51fa\u53f3\u624b\u6307\u5411\u524d\u65b9", right), ("raise her left hand", left), ("\uc67c\uc190\uc744 \ub4e4\ub2e4", left), ("\u53f3\u624b\u6307\u5411\u5de6\u8fb9", right),
                            ("\u53f3\u624b\u653e\u5728\u5de6\u624b\u8fb9\u7684\u684c\u4e0a", right), ("\u53cc\u624b\u53c9\u8170", both), ("\u5de6\u624b\u53c9\u8170\uff0c\u53f3\u624b\u6325\u624b", both), ("\u5de6\u53f3\u624b\u5404\u62ff\u4e00\u675f\u82b1", both), ("\u53f3\u624b\u6258\u7740\u53e6\u4e00\u53ea\u624b\u7684\u624b\u8098", both),
                            ("\u4e21\u624b\u3092\u4e0a\u3052\u308b", both), ("hands on her hips", both), ("\uc591\uc190\uc744 \ud5c8\ub9ac\uc5d0", both), ("hai tay chống hông", both),
                            ("\u6325\u624b", none), ("\u770b\u5411\u5de6\u8fb9", none), ("on the left side", none), ("wave with one hand", none)):
            self.assertEqual(pose_change.arms_named(pose), named, pose)
        for pose, behind in (("\u53cc\u624b\u80cc\u5728\u8eab\u540e", both), ("\u5de6\u624b\u53c9\u8170\uff0c\u53f3\u624b\u80cc\u5728\u8eab\u540e", right), ("\u56de\u5934\u770b\u5411\u8eab\u540e\uff0c\u53f3\u624b\u6325\u624b", none), ("hands behind her back", both),
                             ("\u53cc\u624b\u62b1\u5728\u8111\u540e", none), ("\u624b\u3092\u5f8c\u308d\u624b\u306b\u7d44\u3080", both), ("\u53cc\u624b\u53c9\u8170", none)):
            self.assertEqual(pose_change.arms_behind(pose), behind, pose)

    def test_what_the_draft_is_told_of_both_arms(self):
        def said(pose, *unseen):
            return pose_change.draft_instruction(pose, unseen=unseen or (False, False))

        self.assertIn("Only her right arm moves. Her left arm stays just where the picture has it, whole, with its hand. ", said("\u62ac\u8d77\u53f3\u624b"))
        self.assertIn("Her left arm stays just where the picture has it, whole. ", said("\u62ac\u8d77\u53f3\u624b", True, False))   # in her pocket
        for pose in ("\u53cc\u624b\u53c9\u8170", "\u5de6\u624b\u53c9\u8170\uff0c\u53f3\u624b\u6325\u624b", "\u770b\u5411\u5de6\u8fb9"):
            self.assertIn("Both of her arms are in the picture", said(pose), pose)
            self.assertNotIn("Only her", said(pose), pose)
        both = "neither stays where the picture has it"
        self.assertEqual([both in said(pose) for pose in ("\u53cc\u624b\u53c9\u8170", "\u770b\u5411\u5de6\u8fb9", "\u62ac\u8d77\u53f3\u624b", "\u53cc\u624b\u4e3e\u67aa\u7784\u51c6")], [True, False, False, False])
        self.assertIn("Her left hand, which the picture does not show, comes into view.", said("\u53cc\u624b\u53c9\u8170", True, False))
        for pose, *unseen in (("\u53cc\u624b\u53c9\u8170",), ("\u53cc\u624b\u63d2\u8fdb\u53e3\u888b", True, False), ("\u62ac\u8d77\u53f3\u624b", True, False), ("\u6325\u624b", True, False)):
            self.assertNotIn("comes into view", said(pose, *unseen), pose)
        for pose, whole in (("\u53cc\u624b\u53c9\u8170", "Both of her hands are"), ("\u62ac\u8d77\u53f3\u624b", "A hand that moves is"), ("\u6325\u624b", "A hand that moves is"),
                            ("\u53cc\u624b\u63d2\u8fdb\u53e3\u888b", None), ("\u53cc\u624b\u80cc\u5728\u8eab\u540e", None)):
            self.assertEqual([words in said(pose) for words in ("Both of her hands are seen whole", "A hand that moves is seen whole")],
                             [whole == words for words in ("Both of her hands are", "A hand that moves is")], pose)
            self.assertNotIn("pocket", said(pose), pose)   # the word alone puts a hand into one
        self.assertIn("Her upper arms go down both sides of her body", said("\u53cc\u624b\u80cc\u5728\u8eab\u540e"))
        self.assertIn("Her right upper arm goes down beside her body", said("\u5de6\u624b\u53c9\u8170\uff0c\u53f3\u624b\u80cc\u5728\u8eab\u540e"))
        self.assertNotIn("upper arm", said("\u56de\u5934\u770b\u5411\u8eab\u540e\uff0c\u53f3\u624b\u6325\u624b"))

    def test_a_knee_misread_on_the_draft_leaves_the_legs_as_they_are(self):
        with patch.object(Joints, "misread", True):
            _, events = self.run_job(self.now)
        event, = self.named(events, "image")
        self.assertEqual(event["change"], dict(pose=dict(whole=False, arms=["left"], places=1)))

    def test_a_leg_that_moved_too_makes_it_a_drawing_of_everything(self):
        bent = RAISED.copy()
        bent[13] += (80, 0)
        with patch.object(Joints, "misread", True):
            backend, events = self.run_job(figure(bent)[0])
        event, = self.named(events, "image")
        self.assertEqual(event["change"], dict(pose=dict(whole=True)))
        self.assertEqual(len(backend.asked), 1)

    def test_a_draft_that_changed_more_comes_back_whole(self):
        other, _ = figure(RAISED, seed=8)   # another head: nothing says where the drawing lies
        backend, events = self.run_job(other)
        event, = self.named(events, "image")
        self.assertEqual(event["change"], dict(pose=dict(whole=True)))
        self.assertEqual((event["width"], event["height"]), SIZE)
        self.assertEqual(len(backend.asked), 1)

    def test_what_is_refused(self):
        def bad(**more):
            fields = dict(cmd="generate", id="a", model="moss", quality=False, prompt="x", width=None, height=None, count=1,
                          seed=7, steps=None, output_dir=str(self.folder), edit_model="qwen", change=dict(pose="x"),
                          reference=dict(path=str(self.still), edit_lora="edit"))
            fields.update(more)
            return parse_request({key: value for key, value in fields.items() if value is not ...})

        self.assertEqual(bad().args["change"], dict(pose="x"))
        full = dict(clothes="x", hair="x", cover="/x/face.png", moves="/x/moves.png")
        self.assertEqual(bad(change=full).args["change"], full)
        for new in (dict(pose="x", whole=True), dict(pose="x", whole=True, body="demon horns, wings"), dict(clothes="x", body="wings")):
            self.assertEqual(bad(change=new).args["change"], new)
        for more in (dict(change=True), dict(change=dict(cover="/x/face.png")), dict(change=dict(pose=" ")), dict(change=dict(pose="x", cover="face.png")),
                     dict(change=dict(pose="x", other="/x")), dict(edit_model=...), dict(paste_back=True),
                     dict(change=dict(whole=True)), dict(change=dict(pose="x", whole=False)),
                     dict(change=dict(pose="x", whole=True, moves="/x/moves.png")),
                     dict(change=dict(pose="x", body=" ")), dict(change=dict(pose="x", body=True)), dict(change=dict(whole=True, body="wings")),
                     dict(let_go=True, width=704, height=704), dict(full_size=True),
                     dict(reference=dict(path=str(self.still), edit_lora="edit", extra=[str(self.still)]))):
            with self.subTest(more), self.assertRaises(BadRequest):
                bad(**more)
        keep = self.folder / "keep.png"
        Image.new("L", (9, 9)).save(keep)
        _, events = self.run_job(self.now, change=dict(pose="x", cover=str(keep)))
        self.assertEqual(self.named(events, "error")[0]["type"], "bad_request")
        Image.fromarray(np.random.default_rng(1).integers(0, 255, (96, 96, 3), np.uint8)).save(self.still)
        _, events = self.run_job(self.now)   # a figure in a scene
        self.assertEqual(self.named(events, "error")[0]["type"], "bad_request")


if __name__ == "__main__":
    unittest.main()
