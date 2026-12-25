import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aigc_engine import hair_check as hc


def hair(height, rows, width=400, left=100, right=130):
    mask = np.zeros((height, width), bool)
    mask[rows[0]:rows[1], left:right] = True
    return mask


class ShortenedTest(unittest.TestCase):
    def test_floor_length_hair_cut_to_the_waist_is_flagged(self):
        original = hair(1000, (100, 900))
        drawn = hair(1000, (100, 500))
        self.assertTrue(hc.shortened(original, drawn))

    def test_a_cut_of_less_than_a_tenth_of_the_figure_is_not(self):
        figure = hair(1000, (50, 950), 400, 50, 350)
        original = hair(1000, (100, 900))
        self.assertFalse(hc.shortened(original, hair(1000, (100, 820)), figure))
        self.assertTrue(hc.shortened(original, hair(1000, (100, 760)), figure))

    def test_the_figure_height_is_the_measure_when_given(self):
        original = hair(1000, (100, 400))
        figure = hair(1000, (50, 450), 400, 50, 350)  # a figure of 400 rows in a picture of 1000
        self.assertTrue(hc.shortened(original, hair(1000, (100, 340)), figure))
        self.assertFalse(hc.shortened(original, hair(1000, (100, 340))))

    def test_hair_that_moved_or_grew_is_not_flagged(self):
        original = hair(1000, (100, 900))
        self.assertFalse(hc.shortened(original, hair(1000, (100, 900), left=110, right=140)))
        self.assertFalse(hc.shortened(original, hair(1000, (100, 950), left=90, right=150)))

    def test_hair_as_wide_but_shorter_is_flagged_only_when_its_area_shrank_too(self):
        original = hair(1000, (100, 900))
        wide = hair(1000, (100, 500), left=0, right=400)  # lower end up, but as much hair
        self.assertFalse(hc.shortened(original, wide))

    def test_a_stray_strand_does_not_keep_the_hair_long(self):
        original = hair(1000, (100, 900))
        drawn = hair(1000, (100, 500))
        drawn[900:910, 300:302] = True
        self.assertTrue(hc.shortened(original, drawn))

    def test_no_hair_in_the_original_or_none_drawn(self):
        none = np.zeros((1000, 400), bool)
        self.assertFalse(hc.shortened(none, hair(1000, (100, 500))))
        self.assertTrue(hc.shortened(hair(1000, (100, 900)), none))


if __name__ == "__main__":
    unittest.main()


class WarningTest(unittest.TestCase):
    def test_the_warning_is_a_structured_item_with_boxes_round_the_hair_lost(self):
        item = hc.warning(hair(1000, (100, 900)), hair(1000, (100, 500)))
        self.assertEqual((item["kind"], item["part"]), ("region_changed", "hair"))
        (x0, y0, x1, y1), = item["boxes"]
        self.assertTrue(x0 <= 100 and x1 >= 130 and y0 <= 500 and y1 >= 900)
        self.assertLess(y0, 560)

    def test_nothing_changed_gives_none(self):
        self.assertIsNone(hc.warning(hair(1000, (100, 900)), hair(1000, (100, 900))))


class BoxesTest(unittest.TestCase):
    def test_far_apart_differences_are_separate_boxes_and_specks_are_dropped(self):
        from aigc_engine import region_warning as rw
        before = np.zeros((1000, 1000), bool)
        after = before.copy()
        after[100:200, 100:200] = True
        after[700:800, 600:700] = True
        after[500:502, 500:502] = True
        boxes = rw.boxes_between(before, after)
        self.assertEqual(len(boxes), 2)
        item = rw.region_changed("hand", boxes)
        self.assertEqual(item["kind"], "region_changed")
        self.assertEqual(item["part"], "hand")
