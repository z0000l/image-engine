import unittest

import numpy as np
from aigc_engine.pose import Pose, cut


class Reader(Pose):
    """Reads a figure well where she fills the cut, badly where she is small in it."""

    def __init__(self, sure=0.4):
        self.asked, self.sure = [], sure

    def keypoints(self, image, box):
        self.asked.append(box)
        near = len(self.asked) > 1
        points = np.float32([(100 + 5 * i, 50 + 25 * i) for i in range(17)]) + (0 if near else 9)
        return points, np.full(17, 0.8 if near else self.sure, np.float32)


class CloserTests(unittest.TestCase):
    def test_a_figure_small_in_her_box_is_looked_for_again(self):
        reader = Reader()
        points, scores = reader.closer(None, (0, 0, 900, 500))
        first, near = reader.asked
        self.assertEqual(first, (0, 0, 900, 500))
        self.assertLess(cut(near)[1][1], 0.8 * cut(first)[1][1])
        self.assertTrue(near[0] < 109 and near[1] < 59 and near[2] > 189 and near[3] > 459)   # all joints, with a rim
        self.assertEqual(tuple(points[0]), (100, 50))
        self.assertGreater(scores.min(), 0.7)

    def test_a_figure_that_fills_it_is_not(self):
        reader = Reader()
        reader.closer(None, (90, 40, 260, 480))
        self.assertEqual(len(reader.asked), 1)

    def test_the_surer_of_the_two_counts(self):
        points, scores = Reader(sure=0.9).closer(None, (0, 0, 900, 500))
        self.assertEqual(tuple(points[0]), (109, 59))
        self.assertGreater(scores.min(), 0.85)

    def test_too_few_joints_give_no_box(self):
        reader = Reader(sure=0.1)
        reader.closer(None, (0, 0, 900, 500))
        self.assertEqual(len(reader.asked), 1)


if __name__ == "__main__":
    unittest.main()
