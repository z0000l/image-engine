import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aigc_engine import hair_restore as hr
from aigc_engine import texts

W, H = 400, 1000
GROUND = (128, 128, 128)
COAT = (200, 40, 40)
FIGURE = (40, 40, 150)
HAIR = (20, 25, 40)


def block(mask, rows, cols):
    mask[rows[0]:rows[1], cols[0]:cols[1]] = True
    return mask


def hair_colour(column):
    """The lower hair is striped, a strand every other column: a guide of one flat colour would lose that."""
    return (20 + 30 * (column % 2), 25, 40)


class Scene:
    """A long coat (rows 300 to 600) hid the hair between the shoulders' hair (rows 100 to 300, columns 150 to 190)
    and the hair below the hem (rows 600 to 950, columns 120 to 230). The edit drew a narrow new figure (columns 200 to
    260 from row 250) and cut the hair at row 330."""

    def __init__(self):
        self.hair_o = block(np.zeros((H, W), bool), (100, 300), (150, 190))
        block(self.hair_o, (600, 950), (120, 230))
        coat = block(np.zeros((H, W), bool), (300, 600), (100, 300))
        self.person_o = self.hair_o | coat
        self.hair_d = block(np.zeros((H, W), bool), (100, 330), (150, 190))
        self.figure = block(np.zeros((H, W), bool), (250, 950), (200, 260))
        self.person_d = self.hair_d | self.figure
        original = np.full((H, W, 3), GROUND, np.uint8)
        original[coat] = COAT
        original[self.hair_o] = HAIR
        for column in range(120, 230):
            original[600:950, column] = hair_colour(column)
        self.original = Image.fromarray(original)
        pasted = np.full((H, W, 3), GROUND, np.uint8)
        pasted[self.figure] = FIGURE
        pasted[self.hair_d] = HAIR
        self.pasted = Image.fromarray(pasted)
        self.calls = []

    def layers(self):
        return hr.layers(self.original, self.pasted, self.hair_o, self.hair_d, self.person_o, self.person_d, 850)

    def restore(self, redraw=None):
        def kept(picture, prompt, weights):
            self.calls.append((picture.size, prompt, weights))
            return picture

        return hr.restore(self.original, self.pasted, self.hair_o, self.hair_d, self.person_o, self.person_d, 850,
                          redraw or kept)


class LayersTest(unittest.TestCase):
    def test_the_hair_the_coat_hid_is_drawn_from_the_hair_end_to_the_hem_widening_downwards(self):
        plan = Scene().layers()
        self.assertTrue(plan.free[450, 170], "below the shoulders' hair")
        self.assertTrue(plan.free[590, 125], "at the hem, as wide as the hair below it")
        self.assertFalse(plan.free[320, 125], "not a block: the hair widens downwards from the shoulders")
        self.assertFalse(plan.free[450, 230], "not over the new figure")
        self.assertFalse(plan.free[450, 280], "no hair below there: the coat's side is ground now")
        self.assertFalse(plan.free[200, 170], "the drawing's own hair above the junction stays")

    def test_the_guide_is_the_hair_below_carried_straight_up_never_a_flat_patch(self):
        plan = Scene().layers()
        guide = plan.composite.astype(int)
        self.assertEqual(guide[450, 170].tolist(), list(hair_colour(170)))
        self.assertEqual(guide[450, 171].tolist(), list(hair_colour(171)))

    def test_hair_the_segmenter_left_out_comes_back_and_clothes_do_not(self):
        scene = Scene()
        O = np.asarray(scene.original).copy()
        O[800:810, 300:304] = HAIR  # a strand tip the segmenter put outside the hair
        O[820:830, 300:304] = (250, 250, 250)  # a white bit of something else
        person = scene.person_o.copy()
        person[800:810, 300:304] = True
        person[820:830, 300:304] = True
        hair = hr.hair_of(O.astype(np.float32), scene.hair_o, person)
        self.assertTrue(hair[805, 302])
        self.assertFalse(hair[825, 302])
        self.assertFalse(hair[450, 280], "the coat is no hair")


    def test_a_thin_strand_the_segmenter_missed_comes_back_and_a_lone_speck_does_not(self):
        scene = Scene()
        O = np.asarray(scene.original).copy()
        O[700:900, 116] = HAIR  # a thin strand running on from the hair below the hem, outside its mask
        O[960:964, 20:24] = HAIR  # a speck far from any hair
        hair = scene.hair_o.copy()
        hair[960:964, 20:24] = True
        scene.hair_o = hair
        scene.person_o = scene.person_o | hair
        scene.original = Image.fromarray(O)
        pixels = np.asarray(scene.restore()[0]).astype(int)
        self.assertLessEqual(int(np.abs(pixels[850, 116] - HAIR).max()), 4, "the strand, its one-pixel width a little soft")
        self.assertEqual(pixels[962, 22].tolist(), list(GROUND))

    def test_qwen_draws_a_band_beside_the_hidden_hair_and_runs_on_into_the_hair_below(self):
        plan = Scene().layers()
        self.assertTrue(plan.free[400, 140], "its own outer edge, beside the hull")
        self.assertTrue(plan.free[610, 170], "below the hem, into the original's hair")
        self.assertGreater(plan.take[605, 170], plan.take[630, 170])
        self.assertEqual(float(plan.take[800, 170]), 0.0, "further down the original's hair as it is")
        self.assertLess(plan.hold[630, 170], 1.0, "let go late there, so the strands stay on the original's")


class RestoreTest(unittest.TestCase):
    def test_no_pixel_of_the_old_coat_is_left_anywhere(self):
        out, passes = Scene().restore()
        pixels = np.asarray(out).astype(int)
        self.assertEqual(passes, 1)
        self.assertFalse((np.abs(pixels - COAT).max(-1) < 40).any())

    def test_the_figure_lies_over_the_hair_and_the_seen_hair_stays_sharp_whatever_qwen_draws(self):
        scene = Scene()
        out, _ = scene.restore(lambda picture, prompt, weights: Image.new("RGB", picture.size, (0, 255, 0)))
        pixels = np.asarray(out).astype(int)
        self.assertEqual(pixels[450, 230].tolist(), list(FIGURE), "the new figure, in front")
        self.assertEqual(pixels[800, 150].tolist(), list(hair_colour(150)), "the original's hair below the hem")
        self.assertEqual(pixels[800, 151].tolist(), list(hair_colour(151)))
        self.assertEqual(pixels[200, 170].tolist(), list(HAIR), "the drawing's hair above the junction")
        self.assertEqual(pixels[20, 20].tolist(), list(GROUND), "far away nothing changes")
        self.assertLessEqual(int(np.abs(pixels[450, 160:180, 1] - 25).max()), 2, "in the hair's own tone, not green")

    def test_qwens_strands_are_kept_in_the_tone_of_the_hair(self):
        def strands(picture, prompt, weights):
            on = np.asarray(picture).astype(int)
            on[:, (np.arange(on.shape[1]) // 4) % 2 == 0] += 60  # strands finer than the tone's blur
            return Image.fromarray(np.clip(on, 0, 255).astype(np.uint8))

        pixels = np.asarray(Scene().restore(strands)[0]).astype(int)
        row = pixels[450, 150:190, 2]
        self.assertGreater(int(row.max() - row.min()), 40, "the strands are Qwen's")
        self.assertLessEqual(abs(int(row.mean()) - 40), 8, "their tone is the hair's")

    def test_one_held_pass_over_a_crop_with_the_modules_prompt(self):
        scene = Scene()
        scene.restore()
        self.assertEqual(len(scene.calls), 1)
        size, prompt, weights = scene.calls[0]
        self.assertEqual(prompt, texts.get("hairRestore"))
        self.assertEqual(weights.shape, (size[1], size[0]))
        self.assertEqual((size[0] % 16, size[1] % 16), (0, 0))
        self.assertEqual(float(weights.max()), 1.0)
        self.assertEqual(float(weights[0, 0]), 0.0, "the crop's edge is held to the picture")

    def test_a_small_crop_is_drawn_near_a_megapixel_and_comes_back_at_its_own_size(self):
        scene = Scene()
        sizes = []

        def redraw(picture, prompt, weights):
            sizes.append((picture.size, weights.shape))
            return picture

        scene.restore(redraw)
        (size, shape), = sizes
        plan = scene.layers()
        left, top, right, bottom = hr.crop_box(plan.free, scene.pasted.size)
        self.assertAlmostEqual(size[0] / (right - left), hr.DRAW_MOST, delta=0.1, msg="a tiny crop is enlarged at most so far")
        self.assertEqual(shape, (size[1], size[0]))
        self.assertEqual((size[0] % 32, size[1] % 32), (0, 0))
        small = Image.new("RGB", (848, 736), (10, 20, 30))
        out = hr.drawn_near_native(lambda p, t, w: p, small, "x", np.ones((736, 848), np.float32))
        self.assertEqual(out.size, small.size, "scaled back to the crop's size")
        big = Image.new("RGB", (1100, 1000))
        seen = []
        hr.drawn_near_native(lambda p, t, w: seen.append(p.size) or p, big, "x", np.ones((1000, 1100), np.float32))
        self.assertEqual(seen, [big.size], "a crop of a megapixel or more is drawn as it is")

    def test_nothing_changes_when_no_hair_is_missing(self):
        scene = Scene()
        scene.hair_d = scene.hair_o.copy()
        out, passes = scene.restore()
        self.assertEqual(passes, 0)
        self.assertEqual(scene.calls, [])
        self.assertIs(out, scene.pasted)

    def test_hair_over_plain_ground_needs_no_qwen(self):
        # No coat: the hair below the cut was seen whole and comes back as the original's pixels.
        scene = Scene()
        scene.person_o = scene.hair_o.copy()
        O = np.asarray(scene.original).copy()
        O[300:600, 100:300] = GROUND
        scene.original = Image.fromarray(O)
        out, passes = scene.restore()
        self.assertEqual(passes, 0)
        self.assertEqual(np.asarray(out)[800, 150].tolist(), list(hair_colour(150)))


class HoldTest(unittest.TestCase):
    def test_free_is_drawn_from_the_first_step_and_the_hold_fades_out_over_the_band(self):
        free = np.zeros((100, 100), bool)
        free[40:60, 40:60] = True
        weights = hr.hold_weights(free)
        self.assertEqual(float(weights[50, 50]), 1.0)
        self.assertTrue(0 < weights[50, 60 + hr.BAND // 2] < 1)
        self.assertEqual(float(weights[50, 60 + hr.BAND + 2]), 0.0)


class BoxTest(unittest.TestCase):
    def test_boxes_are_multiples_of_16_inside_the_picture(self):
        for box in ((0, 0, 37, 50), (390, 990, 400, 1000), (100, 100, 301, 517)):
            left, top, right, bottom = hr.sixteen(box, (W, H))
            self.assertEqual((right - left) % 16, 0)
            self.assertEqual((bottom - top) % 16, 0)
            self.assertGreaterEqual(left, 0)
            self.assertGreaterEqual(top, 0)
            self.assertLessEqual(right, W)
            self.assertLessEqual(bottom, H)
            self.assertLessEqual(left, box[0] + 16)


if __name__ == "__main__":
    unittest.main()
