import unittest

import cv2
import numpy as np
from PIL import Image

from aigc_engine.band import band_of, filled
from aigc_engine.outfit_zones import PHRASES, carried


def _drawn(shape, *lines):
    """Straight bands: ((x, y), (x, y), width) each, as a bool mask."""
    out = np.zeros(shape, np.uint8)
    for start, end, width in lines:
        cv2.line(out, start, end, 1, width, cv2.LINE_8)
    return out > 0


class BandTest(unittest.TestCase):
    shape = (400, 300)

    def setUp(self):
        self.band = _drawn(self.shape, ((60, 340), (220, 60), 26))

    def test_a_band_by_itself_is_left_whole(self):
        for mask in (self.band, _drawn(self.shape, ((150, 40), (150, 360), 40)), _drawn(self.shape, ((40, 200), (260, 200), 8))):
            self.assertTrue(np.array_equal(band_of(mask), mask))

    def test_what_sticks_out_at_its_sides_goes_and_the_band_stays_whole(self):
        clip = np.zeros(self.shape, bool)
        clip[180:215, 90:140] = True
        loop = _drawn(self.shape, ((170, 190), (225, 195), 16))
        found = band_of(self.band | clip | loop)
        self.assertGreater((found & self.band).sum(), 0.99 * self.band.sum())
        self.assertLess((found & ~self.band).sum(), 0.02 * self.band.sum())

    def test_the_line_between_them_is_where_the_picture_has_its_edge(self):
        tab = _drawn(self.shape, ((150, 205), (90, 150), 34)) & ~self.band
        px = np.full((*self.shape, 3), 240, np.uint8)
        px[self.band] = (60, 90, 200)
        px[tab] = (220, 30, 40)
        without, with_ = band_of(self.band | tab), band_of(self.band | tab, 0, px)
        self.assertLess((with_ & tab).sum(), 0.5 * (without & tab).sum())
        self.assertLess((with_ & tab).sum(), 1.5 * 34)  # no more than the line along the joint, one pixel wide
        self.assertGreater((with_ & self.band).sum(), 0.985 * self.band.sum())

    def test_a_side_piece_as_long_as_a_strap_stays(self):
        fork = _drawn(self.shape, ((140, 200), (250, 330), 20))
        self.assertGreater((band_of(self.band | fork, 100) & fork).sum(), 0.97 * fork.sum())
        self.assertLess((band_of(self.band | fork, 400) & fork & ~self.band).sum(), 0.15 * fork.sum())

    def test_pinholes_are_closed_and_a_ring_stays_open(self):
        holed = self.band.copy()
        holed[198:203, 138:143] = False
        self.assertTrue(np.array_equal(band_of(holed), self.band))
        ring = np.zeros(self.shape, np.uint8)
        cv2.circle(ring, (150, 200), 60, 1, 12)
        self.assertFalse(filled(ring > 0)[200, 150])

    def test_a_curved_band_that_changes_its_width_stays_whole(self):
        # a wide pad over the shoulder, and the narrow webbing it hangs on
        mask = np.zeros(self.shape, np.uint8)
        cv2.ellipse(mask, (150, 200), (90, 90), 0, 180, 330, 1, 44)
        cv2.line(mask, (60, 200), (70, 290), 1, 14)
        cv2.line(mask, (228, 155), (262, 330), 1, 14)
        mask = mask > 0
        self.assertGreater((band_of(mask) & mask).sum(), 0.995 * mask.sum())

    def test_the_strap_a_held_thing_hangs_from_comes_without_the_clip_it_was_found_with(self):
        parts = {phrase: np.zeros(self.shape, bool) for phrase in PHRASES}
        parts["person"] = np.ones(self.shape, bool)
        parts["held object"][330:390, 20:80] = True
        clip = np.zeros(self.shape, bool)
        clip[180:215, 90:125] = True
        parts["strap"] = self.band | clip
        px = np.full((*self.shape, 3), 240, np.uint8)
        px[clip], px[self.band] = (200, 200, 205), (70, 70, 80)
        found = carried(parts, None, Image.fromarray(px))
        self.assertGreater((found & self.band).sum(), 0.985 * self.band.sum())
        self.assertLess((found & ~self.band).sum(), 0.02 * self.band.sum())


if __name__ == "__main__":
    unittest.main()
