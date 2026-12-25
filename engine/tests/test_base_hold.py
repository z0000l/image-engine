import unittest

import cv2
import numpy as np
from PIL import Image

from aigc_engine import base_hold, body_guide, qwen_levels

GROUND, SKIN, COAT = (0, 180, 60), (250, 232, 224), (60, 60, 90)
SIGMAS = qwen_levels.sigmas(8)


def _drawn(shape, *polygons, wide=0):
    mask = np.zeros(shape, np.uint8)
    for points in polygons:
        if wide:
            cv2.polylines(mask, [np.int32(points)], False, 1, wide)
        else:
            cv2.fillPoly(mask, [np.int32(points)], 1)
    return mask > 0


class BaseHoldTests(unittest.TestCase):
    """A figure in a wide coat that leaves the calves and the forearms bare, with a tail beside it."""
    shape = (1000, 700)

    def setUp(self):
        shape = self.shape
        points = [(350, 120), (360, 110), (340, 110), (370, 115), (330, 115), (410, 220), (290, 220), (450, 340), (250, 340),
                  (470, 450), (230, 450), (385, 480), (315, 480), (390, 680), (310, 680), (392, 870), (308, 870)]
        self.points, self.scores = np.float32(points), np.full(17, 0.9, np.float32)
        head = np.zeros(shape, np.uint8)
        cv2.circle(head, (350, 120), 60, 1, -1)
        limbs = _drawn(shape, points[7:11:2], points[8:11:2], points[13::2], points[14::2], wide=36)
        coat = _drawn(shape, [(290, 190), (410, 190), (560, 700), (140, 700)])
        hands = np.zeros(shape, np.uint8)
        for x in (472, 228):
            cv2.ellipse(hands, (x, 462), (16, 24), 0, 0, 360, 1, -1)
        hands = hands > 0
        feet = _drawn(shape, [(370, 860), (415, 860), (415, 900), (370, 900)], [(285, 860), (330, 860), (330, 900), (285, 900)])
        self.tail = _drawn(shape, [(560, 640), (640, 560), (660, 420)], wide=8)
        self.strap = _drawn(shape, [(330, 230), (380, 420)], wide=8)
        skin = (limbs & ~coat) | hands | feet
        figure = (head > 0) | coat | skin | self.tail
        px = np.full((*shape, 3), GROUND, np.uint8)
        px[coat], px[skin], px[head > 0], px[self.tail], px[self.strap] = COAT, SKIN, SKIN, (120, 30, 30), (200, 160, 40)
        self.still, self.coat, self.hands = Image.fromarray(px), coat, hands
        self.finds = {"person": figure, "head": head > 0, "face": head > 0, "hair": np.zeros(shape, bool), "hand": hands, "foot": feet,
                      "arm": limbs & (np.arange(shape[0])[:, None] < 500), "leg": limbs & (np.arange(shape[0])[:, None] > 500),
                      "torso": coat, "skin": skin | (head > 0), "tail": self.tail}

    def start(self, **more):
        return base_hold.start(self.still, self.finds, self.points, self.scores, SIGMAS, self.shape[::-1], **more)

    def test_the_body_is_held_for_one_step_and_the_old_clothes_beside_it_are_ground(self):
        made = self.start()
        px, body = np.asarray(made.image), body_guide.build(self.still, self.finds, self.points, self.scores, size=self.shape[::-1]).body
        self.assertEqual(made.weights.dtype, np.float32)
        self.assertLess(made.weights[300, 350], SIGMAS[0])
        self.assertGreater(made.weights[300, 350], SIGMAS[1])
        self.assertTrue(body[300, 350] and not body[650, 180])
        self.assertLess(np.abs(px[300, 350].astype(int) - 128).max(), 40)
        self.assertEqual(tuple(px[650, 180]), GROUND)
        self.assertEqual(made.weights[650, 180], 1)

    def test_a_hand_and_a_strap_with_what_lies_around_it_are_held_longer(self):
        made = self.start(strap=self.strap)
        weights, px = made.weights, np.asarray(made.image)
        self.assertAlmostEqual(weights[325, 355], base_hold.level(base_hold.STRAP, SIGMAS), 5)
        self.assertEqual(tuple(px[325, 355]), (200, 160, 40))
        self.assertAlmostEqual(weights[325, 370], base_hold.level(base_hold.STRAP_RING, SIGMAS), 5)
        self.assertAlmostEqual(weights[460, 472], base_hold.level(base_hold.HANDS, SIGMAS), 5)

    def test_a_tail_is_held_together_with_the_ground_beside_it(self):
        weights = self.start(grown=self.tail).weights
        for x in (650, 662, 670):  # beside it, on it, beside it
            self.assertLess(weights[430, x], 1)

    def test_a_figure_without_joints_has_no_start(self):
        self.scores[:] = 0
        self.assertIsNone(self.start())

    def test_levels_fall_with_the_steps(self):
        self.assertEqual([base_hold.level(k, SIGMAS) < base_hold.level(k - 1, SIGMAS) for k in range(2, 9)], [True] * 7)


if __name__ == "__main__":
    unittest.main()
