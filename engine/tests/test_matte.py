import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aigc_engine.matte import outward, refine, same, taken


def arm(width=240, height=200, left=80.4, right=160.6, skin=(225, 190, 170), wall=(40, 30, 28)):
    """A light arm down a dark wall, its edges falling inside a pixel; the picture and each pixel's share of arm."""
    xs = np.arange(width, dtype=np.float32)[None, :].repeat(height, axis=0)
    share = np.clip(xs + 1 - left, 0, 1) * np.clip(right - xs, 0, 1)
    pixels = share[..., None] * np.float32(skin) + (1 - share[..., None]) * np.float32(wall)
    return np.rint(pixels).astype(np.uint8), share


class MatteTest(unittest.TestCase):
    def test_a_mask_drawn_a_few_pixels_off_ends_on_the_pictures_edge(self):
        pixels, share = arm()
        for shift in (-5, 0, 5):
            mask = np.zeros(share.shape, bool)
            mask[:, 80 + shift:161 + shift] = True
            alpha = refine(mask, pixels, band=10)
            self.assertLess(np.abs(alpha - share).max(), 0.1, f"mask {shift} px off")

    def test_where_the_picture_shows_no_edge_the_masks_outline_stays(self):
        pixels = np.full((200, 240, 3), 180, np.uint8)
        mask = np.zeros((200, 240), bool)
        mask[:, 80:160] = True
        alpha = refine(mask, pixels, band=10)
        self.assertTrue((alpha[:, 84:156] > 0.95).all())
        self.assertTrue((alpha[:, :76] < 0.05).all() and (alpha[:, 164:] < 0.05).all())

    def test_further_than_the_band_the_mask_decides_whatever_the_picture_shows(self):
        pixels, _ = arm()
        pixels[90:110, 110:130] = (40, 30, 28)  # a dark watch on the arm
        pixels[90:110, 10:30] = (225, 190, 170)  # a lamp of the skin's colour on the wall
        mask = np.zeros(pixels.shape[:2], bool)
        mask[:, 80:161] = True
        alpha = refine(mask, pixels, band=10)
        self.assertTrue((alpha[90:110, 110:130] == 1).all())
        self.assertTrue((alpha[90:110, 10:30] == 0).all())

    def test_a_feather_outward_leaves_the_inside_whole(self):
        alpha = np.zeros((100, 100), np.float32)
        alpha[:, :50] = 1
        soft = outward(alpha, 6)
        self.assertTrue((soft[:, :50] == 1).all())
        self.assertTrue((np.diff(soft[50, 49:56]) < 0).all(), "falling")
        self.assertTrue((soft[:, 56:] == 0).all())

    def test_a_wrist_narrower_than_the_band_still_ends_on_the_pictures_edge(self):
        # Nothing of it is further inside the mask than the band: its middle is what is certain.
        pixels, share = arm(width=600, height=400, left=300.4, right=312.6)
        mask = np.zeros(share.shape, bool)
        mask[:, 302:315] = True  # two pixels off
        alpha = refine(mask, pixels, band=10)
        self.assertLess(np.abs(alpha - share).max(), 0.1)

    def test_a_large_picture_is_worked_out_on_a_coarser_grid_to_the_same_edge(self):
        pixels, share = arm(width=2400, height=320, left=800.4, right=1600.6)
        mask = np.zeros(share.shape, np.uint8)
        mask[:, 808:1609] = 255  # as an L image has it, eight pixels off
        alpha = refine(mask, pixels)
        self.assertLess(np.abs(alpha - share).max(), 0.1)
        for plain in (np.zeros(share.shape, bool), np.ones(share.shape, bool)):
            self.assertTrue((refine(plain, pixels) == plain).all(), "nothing to end on")

    def test_an_outline_a_pixel_wider_is_the_same_whatever_the_contrast_and_size(self):
        for size in ((400, 300), (300, 400), (1232, 848)):
            under = np.zeros((size[1], size[0], 3), np.uint8)
            under[:, 100:200] = 255
            over = np.zeros_like(under)
            over[:, 99:200] = 255  # a pixel wider
            over[:, 240:280] = (120, 0, 0)  # and something that was not there
            kept = same(under, over, 0.006 * max(size))
            self.assertTrue((kept[:, 80:220] > 0.99).all(), f"the same outline at {size}")
            self.assertTrue((kept[:, 244:276] < 0.01).all(), "what is new is not")

    def test_what_is_taken_keeps_an_outline_that_stayed_and_follows_one_that_moved(self):
        pixels, _ = arm()
        mask = np.zeros(pixels.shape[:2], bool)
        mask[:, 79:161] = True
        wider, _ = arm(left=79.4)
        stayed = taken(mask, pixels, wider, 6.0)
        self.assertTrue((stayed.alpha[:, :80] == 0).all(), "nothing over the old wall")
        self.assertTrue((stayed.most[:, 75:80] < 0.01).all(), "nor of anything else beside it")
        self.assertTrue((stayed.alpha[:, 90:150] > 0.99).all())
        narrower, _ = arm(left=86.4)
        moved = taken(mask, pixels, narrower, 6.0)
        self.assertTrue((moved.alpha[:, 80:150] > 0.99).all(), "all of it, the old edge too")
        self.assertTrue((moved.most[:, 80:100] > 0.99).all(), "nothing held where it moved")


if __name__ == "__main__":
    unittest.main()
