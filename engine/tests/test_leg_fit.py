import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aigc_engine import leg_fit

GREEN, SKIN, LINE, GREY = (0, 170, 60), (252, 236, 228), (60, 40, 40), (128, 128, 128)
POINTS = np.zeros((17, 2), np.float32)
POINTS[:5] = (200, 60)
POINTS[5:11] = [(240, 130), (160, 130), (250, 190), (150, 190), (250, 240), (150, 240)]
POINTS[11:] = [(230, 290), (170, 290), (230, 420), (170, 420), (230, 550), (170, 550)]
POSE = POINTS, np.ones(17, np.float32)


def figure(thigh, calf, skirt=0):
    """A figure whose legs are `thigh` and `calf` wide at the bones' middle: (picture, bare skin). `skirt`: down to this row."""
    px = np.full((620, 400, 3), GREEN, np.uint8)
    skin = np.zeros(px.shape[:2], np.uint8)
    shares = (0, *leg_fit.SHARES, 1)
    for bone, (a, b) in leg_fit.BONES.items():
        kind = bone.split()[1]
        level = leg_fit.SHAPE[kind]
        for y in range(int(POINTS[a][1]), int(POINTS[b][1])):
            t = (y - POINTS[a][1]) / (POINTS[b][1] - POINTS[a][1])
            half = np.interp(t, shares, (level[0], *level, level[-1])) * (thigh if kind == "thigh" else calf) / 2
            x = POINTS[a][0]
            skin[y, round(x - half):round(x + half)] = 1
    rim = cv2.dilate(skin, np.ones((3, 3), np.uint8)) - skin
    px[skin > 0], px[rim > 0] = SKIN, LINE
    px[120:300, 150:250] = GREY
    skin[120:300, 150:250] = 0
    if skirt:
        px[280:skirt, 120:280] = (40, 40, 90)
        skin[280:skirt, 120:280] = 0
    return px, skin > 0


class LegFitTest(unittest.TestCase):
    def test_a_leg_drawn_too_thick_is_told_and_made_narrower(self):
        still, skin = figure(40, 30)
        drawn, bare = figure(48, 30)
        by = leg_fit.changes(still, skin, POSE, drawn, bare, POSE)
        self.assertAlmostEqual(by["thigh"], 40 / 48, delta=0.04)
        self.assertEqual(by["calf"], 1.0)
        out = leg_fit.reshaped(drawn, bare, POSE, np.zeros(bare.shape, bool), by)
        row = np.abs(out[355].astype(int) - SKIN).sum(-1) < 60
        self.assertAlmostEqual(row.sum() / 2, 40, delta=4)
        # the ground where the leg was, the trunk and the feet as drawn
        self.assertLess(np.abs(out[355, 255].astype(int) - GREEN).sum(), 30)
        np.testing.assert_array_equal(out[100:250], drawn[100:250])

    def test_a_thinner_one_is_made_wider(self):
        still, skin = figure(46, 30)
        drawn, bare = figure(40, 30)
        self.assertGreater(leg_fit.changes(still, skin, POSE, drawn, bare, POSE)["thigh"], 1.08)

    def test_no_more_than_the_most(self):
        by = leg_fit.changes(*figure(30, 30), POSE, *figure(56, 30), POSE)
        self.assertEqual(by["thigh"], 1 - leg_fit.MOST)

    def test_a_leg_under_a_skirt_is_left_alone(self):
        still, skin = figure(40, 30, skirt=415)
        drawn, bare = figure(56, 30)
        self.assertEqual(leg_fit.changes(still, skin, POSE, drawn, bare, POSE), {"thigh": 1.0, "calf": 1.0})

    def test_joints_that_are_not_found_change_nothing(self):
        unsure = POINTS, np.zeros(17, np.float32)
        self.assertEqual(set(leg_fit.changes(*figure(40, 30), unsure, *figure(56, 30), POSE).values()), {1.0})
        self.assertFalse(leg_fit.readable(unsure, figure(40, 30)[1]))

    def test_readable_only_with_bare_skin_on_a_leg(self):
        self.assertTrue(leg_fit.readable(POSE, figure(40, 30)[1]))
        self.assertFalse(leg_fit.readable(POSE, np.zeros((620, 400), bool)))


if __name__ == "__main__":
    unittest.main()
