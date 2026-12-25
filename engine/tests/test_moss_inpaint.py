import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aigc_engine.local_edit import (EASE, band, box_of, detail, free, grown, latent_weights, let_go, matched, over,
                                    plan, reached, stitch, taken, untouched, work_size)

STARTS = (1.0, 0.75, 0.5, 0.25)  # the noise levels four even steps start at


def put(image, drawn, local, starts=STARTS):
    """`drawn` put back as a drawing stepped from `starts` on latent cells of 16 px leaves it."""
    cells = latent_weights(local.weights, local.size[1] // 16, local.size[0] // 16)
    return stitch(image, drawn, local, let_go(cells, starts))


class MossInpaintTest(unittest.TestCase):
    def test_the_box_is_the_region_with_its_surroundings_within_the_picture(self):
        mask = np.zeros((400, 300), np.uint8)
        mask[100:300, 100:200] = 255
        self.assertEqual(box_of(mask), (0, 0, 300, 400))  # grown by its own size each way, cut to the picture
        mask[:] = 0
        mask[180:220, 140:160] = 255  # small: at least half the picture's sides, around it
        self.assertEqual(box_of(mask), (75, 100, 225, 300))
        mask[:] = 0
        mask[0:40, 0:40] = 255
        self.assertEqual(box_of(mask)[:2], (0, 0))
        with self.assertRaises(ValueError):
            box_of(np.zeros((10, 10), np.uint8))

    def test_a_box_is_drawn_at_about_a_megapixel_in_its_shape(self):
        w, h = work_size(150, 300)
        self.assertEqual((w % 16, h % 16), (0, 0))
        self.assertAlmostEqual(w * h / 1024**2, 1, delta=0.05)
        self.assertAlmostEqual(h / w, 2, delta=0.05)

    def test_the_drawing_meets_the_picture_through_a_band_and_nothing_beyond_it_changes(self):
        rng = np.random.default_rng(1)
        image = Image.fromarray(rng.integers(0, 255, (400, 400, 3), dtype=np.uint8))
        mask = Image.new("L", (400, 400), 0)
        mask.paste(255, (180, 180, 220, 220))
        local = plan(image, mask)
        self.assertEqual(local.box, (100, 100, 300, 300))
        self.assertEqual(local.size, (1024, 1024))
        out = put(image, Image.new("RGB", local.size, (250, 0, 0)), local)
        self.assertEqual(out.size, image.size)
        self.assertLess(np.abs(np.subtract(out.getpixel((200, 200)), (250, 0, 0))).max(), 3)
        # The band is 6% of the box as drawn: about 12 px of the picture. Beyond it every pixel is the picture's own.
        same = np.asarray(out) == np.asarray(image)
        self.assertTrue(same[:160].all() and same[240:].all() and same[:, :160].all() and same[:, 240:].all())
        # Within the band the drawing fades out: nearer the region, more of it.
        red = np.asarray(out, np.float32)[200, :, 0] - np.asarray(image, np.float32)[200, :, 0]
        self.assertGreater(abs(red[178]), 0)
        self.assertFalse(same[200, 175].all())

    def test_a_drawing_that_does_not_see_the_picture_gets_a_band_no_wider_than_half_its_region(self):
        image = Image.new("RGB", (800, 800), "gray")
        dot = Image.new("L", (800, 800), 0)
        dot.paste(255, (392, 392, 408, 408))
        wide, narrow = plan(image, dot), plan(image, dot, narrow=True)
        self.assertEqual(wide.size, narrow.size)
        # Drawn at 2.56 times its size, the dot is 41 px wide: the band 20 px, not the 61 px of 6% of the box.
        row = wide.size[1] // 2
        reach = lambda local: int(np.count_nonzero(local.weights[row] > 0) - np.count_nonzero(local.weights[row] == 1)) // 2
        self.assertTrue(55 <= reach(wide) <= 65, reach(wide))
        self.assertTrue(16 <= reach(narrow) <= 24, reach(narrow))
        # A large region keeps the band of 6% of the box.
        large = Image.new("L", (800, 800), 0)
        large.paste(255, (300, 300, 500, 500))
        self.assertTrue(np.array_equal(plan(image, large).weights, plan(image, large, narrow=True).weights))

    def test_the_band_lets_go_from_the_region_outwards_as_the_noise_falls(self):
        region = np.zeros((200, 200), np.uint8)
        region[80:120, 80:120] = 255
        weights = band(region, 40)
        self.assertEqual(weights[100, 100], 1)
        self.assertEqual(weights[100, 170], 0)
        self.assertTrue(0 < weights[100, 150] < weights[100, 130] < 1)
        first, last = free(weights, 0.9), free(weights, 0.0)
        self.assertEqual((first[100, 100], first[100, 140], last[100, 140], last[100, 170]), (1, 0, 1, 0))
        self.assertLess(first.sum(), free(weights, 0.5).sum())

    def test_a_place_is_let_go_where_its_first_free_step_starts_and_never_from_more_noise_than_its_weight(self):
        # MOSS's four steps at shift 5: one of them runs from 0.72 of the noise to 0.02.
        starts = (1.0, 0.91, 0.717, 0.024)
        weights = np.array([[1.0, 0.95, 0.8], [0.5, 0.03, 0.01], [0.0, 0.0, 0.0]], np.float32)
        self.assertEqual(free(weights, 1.0).tolist(), [[1, 0, 0], [0, 0, 0], [0, 0, 0]])  # the first step: the region
        self.assertEqual(free(weights, 0.717).tolist(), [[1, 1, 1], [0, 0, 0], [0, 0, 0]])
        let = let_go(weights, starts)
        np.testing.assert_allclose(let, [[1.0, 0.91, 0.717], [0.024, 0.024, 0.0], [0.0, 0.0, 0.0]], atol=1e-6)
        self.assertTrue((let <= weights).all())

    def test_only_what_the_model_was_let_draw_is_taken_of_its_drawing(self):
        # The band a model of four steps is let into only for the last 2% of the noise is the picture's own in its
        # latents; the drawing's pixels there (soft, tinted by what is beside them) are not taken.
        rng = np.random.default_rng(11)
        image = Image.fromarray(rng.integers(0, 255, (400, 400, 3), dtype=np.uint8))
        mask = Image.new("L", (400, 400), 0)
        mask.paste(255, (180, 180, 220, 220))
        local = plan(image, mask)
        red = Image.new("RGB", local.size, (250, 0, 0))
        fast = np.asarray(put(image, red, local, (1.0, 0.91, 0.717, 0.024)), np.int16)
        even = np.asarray(put(image, red, local), np.int16)
        original = np.asarray(image, np.int16)
        self.assertLess(np.abs(fast[200, 200] - (250, 0, 0)).max(), 3)
        # 28 px of the drawing outside the region (5.5 of the picture): weight 0.57, let go by even steps at half
        # the noise, by the fast ones only for the last of it.
        self.assertTrue(0.5 < local.weights[512, 512 + 102 + 28] < 0.6)
        self.assertLessEqual(np.abs(fast[200, 228] - original[200, 228]).max(), 2)
        self.assertGreater(np.abs(even[200, 225] - original[200, 225]).max(), 100)
        # A cell taken whole is taken to its edge, and nothing of it half through.
        cells = let_go(latent_weights(local.weights, 64, 64), (1.0, 0.91, 0.717, 0.024))
        whole = cv2.resize((cells >= 0.5).astype(np.uint8), local.size, interpolation=cv2.INTER_NEAREST) > 0
        self.assertTrue((taken(cells, local.size)[whole] == 1).all())
        # Held to the end, and not beside a cell that was let go: none of the drawing.
        held = cv2.erode((cells == 0).astype(np.uint8), np.ones((3, 3), np.uint8)).repeat(16, 0).repeat(16, 1) > 0
        self.assertEqual(float(taken(cells, local.size)[held].max()), 0.0)

    def test_moss_sees_the_local_box_stretched_to_its_grid_size(self):
        rng = np.random.default_rng(10)
        image = Image.fromarray(rng.integers(0, 255, (700, 500, 3), dtype=np.uint8))
        mask = Image.new("L", (500, 700), 0)
        mask.paste(255, (240, 340, 260, 360))
        local = plan(image, mask)
        self.assertNotEqual(local.crop.width * local.size[1], local.crop.height * local.size[0])
        self.assertEqual(local.seen.size, local.size)
        self.assertEqual(local.seen.tobytes(), local.crop.resize(local.size, Image.Resampling.LANCZOS).tobytes())

    def test_the_pictures_fine_detail_goes_back_where_the_drawing_kept_its_shapes(self):
        rng = np.random.default_rng(2)
        smooth = np.full((120, 120, 3), 128, np.float32)
        original = smooth + rng.normal(0, 12, (120, 120, 3)).astype(np.float32)  # skin with its grain
        blurred = cv2.GaussianBlur(original, (0, 0), 2.0, borderType=cv2.BORDER_REFLECT)
        soft = cv2.GaussianBlur(original, (0, 0), 1.0, borderType=cv2.BORDER_REFLECT)
        self.assertLess(np.abs(detail(original, soft, 1.0) - original).mean(), 1.0)
        block = soft.copy()
        block[30:90, 30:90] = (250, 0, 0)
        self.assertLess(np.abs(detail(original, block, 1.0)[30:90, 30:90] - block[30:90, 30:90]).mean(), 1.0)
        kept = detail(original, blurred, 2.0)  # drawn the same, but softer
        self.assertGreater(np.corrcoef(kept[20:100, 20:100].ravel(), original[20:100, 20:100].ravel())[0, 1], 0.8)
        other = np.zeros_like(smooth)
        other[..., 0] = 250  # drawn as something else: none of the picture's grain in it
        self.assertLess(np.abs(detail(original, other, 2.0) - other)[20:100, 20:100].mean(), 1)

    def test_thin_removed_lines_stay_removed_while_surrounding_grain_returns(self):
        rng = np.random.default_rng(3)
        skin = np.full((160, 160, 3), 180.0, np.float32) + rng.normal(0, 8, (160, 160, 1)).astype(np.float32)
        original = skin.copy()
        original[40:43, :] -= 60.0
        original[120:123, :] -= 60.0
        drawn = cv2.GaussianBlur(skin, (0, 0), 2.0, borderType=cv2.BORDER_REFLECT)
        out = detail(original, drawn, 2.0)
        surroundings = out[70:90, 20:140].mean()
        self.assertGreater(out[40:43, 20:140].mean(), surroundings - 8.0)
        self.assertGreater(out[120:123, 20:140].mean(), surroundings - 8.0)
        high = lambda a: a - cv2.GaussianBlur(a, (0, 0), 2.4, borderType=cv2.BORDER_REFLECT)
        self.assertGreater(high(out)[65:95, 20:140].std(), 0.5 * high(original)[65:95, 20:140].std())

    def test_the_band_never_reaches_a_cut_edge_of_the_box(self):
        image = Image.new("RGB", (300, 1500), "gray")
        mask = Image.new("L", (300, 1500), 0)
        mask.paste(255, (130, 550, 170, 950))
        local = plan(image, mask)
        self.assertEqual(local.box, (75, 150, 225, 1350))
        self.assertEqual(local.weights[0, :].max(), 0)
        self.assertEqual(local.weights[-1, :].max(), 0)
        self.assertEqual(local.weights[:, 0].max(), 0)
        self.assertEqual(local.weights[:, -1].max(), 0)

    def test_a_region_smaller_than_a_latent_cell_is_still_drawn_from_the_first_step(self):
        weights = np.zeros((64, 64), np.float32)
        weights[18:28, 18:28] = 1  # a 10x10 region inside one 16-px cell
        weights[32:48, 0:16] = 0.4  # a cell wholly in the band
        cells = latent_weights(weights, 4, 4)
        self.assertEqual(cells[1, 1], 1.0)
        self.assertAlmostEqual(float(cells[2, 0]), 0.4, places=5)
        self.assertEqual(cells[3, 3], 0.0)

    def test_carry_leaves_room_for_the_band_at_a_cut_edge(self):
        rng = np.random.default_rng(7)
        image = Image.fromarray(rng.integers(0, 255, (3000, 300, 3), dtype=np.uint8))
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (110, 1000, 190, 2000))
        local = plan(image, mask, carry=True)
        self.assertEqual(local.weights[:, 0].max(), 0)
        self.assertEqual(local.weights[:, -1].max(), 0)
        out = np.asarray(put(image, Image.new("RGB", local.size, (250, 30, 30)), local))
        original = np.asarray(image)
        self.assertTrue((out[:, local.box[0]] == original[:, local.box[0]]).all())
        self.assertTrue((out[:, local.box[2] - 1] == original[:, local.box[2] - 1]).all())

    def test_a_redrawn_patch_takes_the_pictures_tone_and_a_new_thing_keeps_its_own(self):
        from aigc_engine.local_edit import toned

        original = np.full((200, 200, 3), 180, np.float32)
        original[98:104, 98:104] = 60  # a mole
        yy, xx = np.mgrid[:200, :200]
        disc = ((yy - 100) ** 2 + (xx - 100) ** 2 < 40 ** 2)[..., None]
        lighter = np.where(disc, np.float32(188), np.float32(180)) * np.ones((1, 1, 3), np.float32)
        lighter[120:122, 70:130] = 230  # a chain drawn there
        out = toned(original, lighter, 6.0)
        self.assertLess(abs(float(out[100, 100, 0]) - 180), 3)  # the patch is gone, and the mole did not come back
        self.assertLess(abs(float(out[85, 100, 0]) - 180), 3)
        self.assertGreater(float(out[120, 100, 0]), 215)  # the chain stays
        dress = np.where(disc, np.float32(1), np.float32(0)) * np.array([[[220, 20, 30]]], np.float32) + (1 - disc) * 180
        self.assertGreater(float(toned(original, dress.astype(np.float32), 6.0)[100, 100, 0]), 210)  # asked for: kept

    def test_a_thin_stroke_and_a_dot_in_a_large_picture_are_not_lost(self):
        image = Image.new("RGB", (3000, 4000), "gray")
        mask = Image.new("L", (3000, 4000), 0)
        mask.paste(255, (1499, 100, 1501, 3900))
        local = plan(image, mask)
        self.assertTrue((local.weights > 0).any())
        self.assertEqual(local.weights.max(), 1.0)
        self.assertEqual(local.weights.min(), 0.0)
        tiny = Image.new("L", (6000, 6000), 0)
        tiny.putpixel((3000, 3000), 255)
        # A dot in a large picture is drawn in a box of its own surroundings, at the model's size: it is not lost.
        self.assertEqual(plan(Image.new("RGB", (6000, 6000), "gray"), tiny).weights.max(), 1.0)

    def test_a_kept_place_is_never_drawn_and_stays_the_pictures_own_to_the_pixel(self):
        # Clothes change with the face kept: the face lies in the region's box and band, and the drawing beside it is let go
        # late; every pixel of it is the original's.
        rng = np.random.default_rng(3)
        image = Image.fromarray(rng.integers(0, 255, (1536, 1024, 3), dtype=np.uint8).astype(np.uint8))
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (200, 300, 824, 1500))
        keep = Image.new("L", image.size, 0)
        keep.paste(255, (400, 250, 624, 520))  # half in the region, half above it in its band
        local = plan(image, mask, keep=keep)
        scale = local.size[0] / local.crop.width
        kept = np.asarray(local.keep.resize(local.size, Image.Resampling.BOX)) > 0
        self.assertEqual(float(local.weights[kept].max()), 0.0)
        # Just below the kept place the drawing is let go late; well inside the region at once.
        x, below = round((512 - local.box[0]) * scale), round((520 - local.box[1]) * scale)
        self.assertLess(local.weights[below + 4, x], 0.2)
        self.assertEqual(float(local.weights[below + 60, x]), 1.0)
        self.assertEqual(float(free(local.weights, 0.5)[kept].max()), 0.0)
        drawn = Image.new("RGB", local.size, (250, 30, 30))
        out = np.asarray(put(image, drawn, local))
        k = np.asarray(keep) > 127
        self.assertTrue((out[k] == np.asarray(image)[k]).all())
        self.assertEqual(tuple(out[1000, 512]), (250, 30, 30))
        # Nothing kept in the box: as without.
        far = Image.new("L", image.size, 0)
        small = Image.new("L", image.size, 0)
        small.paste(255, (480, 1300, 540, 1360))
        far.paste(255, (0, 0, 40, 40))
        self.assertIsNone(plan(image, small, keep=far).keep)
        self.assertTrue((plan(image, small, keep=far).weights == plan(image, small).weights).all())
        with self.assertRaisesRegex(ValueError, "empty"):
            plan(image, small, keep=small)
        thin_image = Image.new("RGB", (3000, 3000), "gray")
        thin_mask = Image.new("L", thin_image.size, 0)
        thin_mask.paste(255, (1499, 1000, 1500, 2000))
        thin_keep = Image.new("L", thin_image.size, 0)
        thin_keep.paste(255, (1495, 995, 1499, 2005))
        thin_keep.paste(255, (1500, 995, 1504, 2005))
        with self.assertRaisesRegex(ValueError, "The region is too small to draw."):
            plan(thin_image, thin_mask, keep=thin_keep)
    def test_a_selection_says_where_to_look_and_all_of_its_box_but_the_edge_is_drawn(self):
        # A dab on the arm for a long sleeve: the sleeve reaches well past the dab, and a drawing let go only around
        # the dab was cut off where it stopped. All of the box is drawn from the first step; a band along the box's
        # cut edges alone holds it to the picture around.
        image = Image.new("RGB", (1024, 1536), (90, 120, 150))
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (482, 650, 542, 710))  # 60 px square
        plain, carried = plan(image, mask), plan(image, mask, carry=True)
        self.assertEqual(carried.box, plain.box)
        left, top, right, bottom = carried.box
        scale = carried.size[0] / carried.crop.width
        x = round((512 - left) * scale)

        def weight(local, y):  # at the picture's row `y`, under the dab
            return float(local.weights[min(local.size[1] - 1, round((y - top) * scale)), x])

        self.assertLess(weight(plain, 710 + 120), 1.0)
        self.assertEqual(weight(carried, 710 + 120), 1.0)
        self.assertEqual(weight(carried, top + 60), 1.0)
        self.assertLess(weight(carried, bottom - 1), 0.01)  # the cut edge itself is the picture's
        self.assertLess(float(carried.weights[carried.size[1] // 2, 0]), 0.01)
        self.assertTrue((plan(image, mask, narrow=True, carry=True).weights == plan(image, mask, narrow=True).weights).all())
        # An edge of the box that is the picture's own edge cuts nothing: drawn up to it.
        corner = Image.new("L", image.size, 0)
        corner.paste(255, (0, 0, 60, 60))
        self.assertEqual(float(plan(image, corner, carry=True).weights[0, 0]), 1.0)
        out = np.asarray(put(image, Image.new("RGB", carried.size, (250, 30, 30)), carried))
        self.assertEqual(tuple(out[710 + 120, 512]), (250, 30, 30))  # far below the dab: as drawn
        self.assertEqual(tuple(out[bottom - 1, 512]), (90, 120, 150))
        self.assertEqual(tuple(out[bottom + 5, 512]), (90, 120, 150))

    @staticmethod
    def scene(size=800):
        # Smooth shapes with a little grain: what a photo has, and a drawing of it a little less.
        rng = np.random.default_rng(5)
        y, x = np.mgrid[0:size, 0:size].astype(np.float32) / size
        tones = np.stack([60 + 150 * x, 200 - 120 * y, 90 + 80 * np.sin(6 * x + 4 * y)], axis=2)
        return np.clip(tones + rng.normal(0, 3, tones.shape), 0, 255).astype(np.float32)

    def test_a_drawing_tinted_all_over_is_told_by_what_was_held(self):
        # A drawing that changes much of its box comes back darker and warmer all over, also where it was held to the
        # picture: there both show the same, so the drawing's colours are read from the picture's.
        original = self.scene(400)
        drawn = 0.94 * original - 9
        drawn[..., 2] -= 6
        drawn[150:250, 150:250] = (20, 20, 20)  # what was asked for
        held = np.zeros((400, 400), bool)
        held[:80] = held[:, :60] = True
        out = matched(original, drawn, held)
        outside = np.ones((400, 400), bool)
        outside[150:250, 150:250] = False
        self.assertGreater(np.abs(drawn - original)[outside].mean(), 15)
        self.assertLess(np.abs(out - original)[outside].max(), 2)
        self.assertLess(np.abs(out[200, 200] - 30).max(), 8)  # and what was drawn anew comes with it
        # Too little held to tell by, or what was held is not the picture at all: the drawing as it is.
        few = np.zeros((400, 400), bool)
        few[:20, :20] = True
        self.assertIs(matched(original, drawn, few), drawn)
        other = np.full_like(original, 250)
        self.assertIs(matched(original, other, held), other)

    def test_around_what_the_edit_is_of_the_picture_keeps_its_own_pixels_where_the_drawing_left_it(self):
        # Clothes change: the people are drawn with room around them. The drawing is a little softer and darker than the picture
        # everywhere; around the people it is taken only where it changed something.
        original = self.scene()
        image = Image.fromarray(original.astype(np.uint8))
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (150, 150, 650, 650))
        core = Image.new("L", image.size, 0)
        core.paste(255, (300, 300, 500, 500))
        local = plan(image, mask, core=core)
        self.assertEqual(local.box, (0, 0, 800, 800))
        self.assertEqual(local.core.size, local.crop.size)
        on = np.asarray(local.core) > 127
        self.assertTrue(on[400, 400] and not on[200, 200])
        self.assertIsNone(plan(image, mask).core)
        soft = cv2.GaussianBlur(np.asarray(local.seen, np.float32), (0, 0), 2) * 0.95 - 6
        scale = local.size[0] / 800
        a, b = round(300 * scale), round(500 * scale)
        soft[a:b, a:b] = (250, 30, 30)  # the dress
        c, d = round(560 * scale), round(600 * scale)
        soft[c:d, c:d] = (30, 30, 250)  # and something it carried on beside them
        drawn = Image.fromarray(np.clip(soft, 0, 255).astype(np.uint8))
        out = np.asarray(put(image, drawn, local))
        before = np.asarray(image)
        same = (out == before).all(axis=2)
        self.assertTrue(same[160:240, 160:640].all() and same[240:560, 160:240].all())  # the room around them
        self.assertTrue(np.abs(out[400, 400].astype(int) - (250, 30, 30)).max() < 25)  # the dress
        self.assertGreater(int(out[580, 580, 2]) - int(out[580, 580, 0]), 150)  # what was carried on is taken
        # As the region alone (no word of what it is of), all of the drawing is taken, softer as it is.
        plain = np.asarray(put(image, drawn, plan(image, mask)))
        self.assertFalse((plain[160:240, 160:640] == before[160:240, 160:640]).all())

    def test_a_thin_mark_put_in_beside_the_region_is_not_given_back_to_the_picture(self):
        # A chain below the dab on the neck: too thin for a coarse look, kept by the fine one.
        original = self.scene(400)
        drawn = original.copy()
        drawn[200:203, 100:300] = (250, 220, 40)
        left = untouched(original, drawn, 1.0)
        self.assertLess(float(left[201, 200]), 0.05)
        self.assertGreater(float(left[100, 200]), 0.99)
        self.assertGreater(float(left[320, 200]), 0.99)

    def test_an_eased_selection_comes_back_to_the_picture_over_a_wide_ramp_not_a_band(self):
        # Qwen draws all it is let go a little differently: knees standing together a little further apart. Let go
        # whole up to a band of a few cells along the box's cut edges, a contour that had moved met the picture's
        # own within two cells, a step sideways. Eased, the drawing is let go later and later towards a cut edge,
        # over several times that band, each of the late steps with cells of its own to bring a contour back in.
        image = Image.new("RGB", (1664, 2432), (90, 120, 150))
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (620, 900, 812, 1100))
        banded = plan(image, mask, multiple=32, carry=True)
        eased = plan(image, mask, multiple=32, carry=True, ease=True)
        self.assertEqual((eased.box, eased.size), (banded.box, banded.size))
        width, height = eased.size
        reach = round(EASE * min(width, height))
        row = eased.weights[height // 2]
        self.assertEqual((float(row[0]), float(row[-1])), (0.0, 0.0))  # the cut edges are the picture's
        self.assertTrue((np.diff(row[:reach + 2]) >= 0).all())
        self.assertLess(float(row[reach - 2]), 1.0)
        self.assertTrue((row[reach:width - reach] == 1).all())
        self.assertTrue((eased.weights[reach:height - reach, reach:width - reach] == 1).all())
        band_width = int(np.argmax(banded.weights[height // 2] >= 1))
        self.assertGreaterEqual(reach, 2 * band_width)
        self.assertLess(float(row[band_width]), 0.75)  # where the band had let all go, still held to late steps
        # Of Qwen's eight steps (the noise levels they start at), every one that starts with a ring of the ramp to
        # itself; the two that start from the least noise, which hold a contour where it is, with two cells or more.
        starts = (1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568)
        let = let_go(latent_weights(eased.weights, height // 16, width // 16), starts)[height // 32]
        self.assertEqual(float(let[0]), 0.0)
        for level in (0.414568, 0.704534):
            self.assertGreaterEqual(int((let[: width // 32] == np.float32(level)).sum()), 2)
        self.assertTrue((np.diff(let[: width // 32]) >= 0).all())
        before = let_go(latent_weights(banded.weights, height // 16, width // 16), starts)[height // 32]
        self.assertLessEqual(int(((before > 0) & (before < 0.8))[: width // 32].sum()), 2)
        # Put back: the box's edge is the picture's, the middle the drawing's.
        cells = let_go(latent_weights(eased.weights, height // 16, width // 16), starts)
        out = np.asarray(stitch(image, Image.new("RGB", eased.size, (250, 30, 30)), eased, cells))
        left, top, right, bottom = eased.box
        self.assertEqual(tuple(out[(top + bottom) // 2, left]), (90, 120, 150))
        self.assertEqual(tuple(out[(top + bottom) // 2, right - 1]), (90, 120, 150))
        self.assertEqual(tuple(out[top, (left + right) // 2]), (90, 120, 150))
        self.assertEqual(tuple(out[1000, 716]), (250, 30, 30))
        # An edge of the box that is the picture's own cuts nothing; a drawing that does not see the picture is
        # not eased; nor is anything but a selection.
        corner = Image.new("L", image.size, 0)
        corner.paste(255, (0, 0, 200, 200))
        cornered = plan(image, corner, multiple=32, carry=True, ease=True)
        self.assertEqual(float(cornered.weights[0, 0]), 1.0)
        self.assertEqual(float(cornered.weights[-1, -1]), 0.0)
        for other in (dict(narrow=True, carry=True), dict()):
            self.assertTrue((plan(image, mask, ease=True, **other).weights == plan(image, mask, **other).weights).all())

    def test_a_drawing_that_ran_into_its_box_is_told_and_the_box_grown_that_way(self):
        # Redraw in a larger box: stockings from a dab on a thigh run down the leg into the box's lower edge, where they are eased out.
        image = Image.new("RGB", (1664, 2432), (200, 170, 150))
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (620, 900, 812, 1100))
        local = plan(image, mask, multiple=32, carry=True, ease=True)
        self.assertEqual(local.box, (428, 700, 1004, 1300))
        width, height = local.size
        same = local.seen.copy()
        self.assertEqual(reached(local, same, image.size), (False, False, False, False))
        # A contour drawn a few pixels off, and a little tint, are not the edit reaching the edge.
        off = Image.new("RGB", local.size, (203, 172, 151))
        off.paste((120, 100, 90), (width // 2, 0, width // 2 + 4, height))
        self.assertEqual(reached(local, off, image.size), (False, False, False, False))
        # Dark down the middle to the lower edge: that edge only. Drawn at another size than the plan's, the same.
        legs = same.copy()
        legs.paste((30, 25, 25), (width // 3, height // 3, 2 * width // 3, height))
        self.assertEqual(reached(local, legs, image.size), (False, False, False, True))
        self.assertEqual(reached(local, legs.resize((width // 2, height // 2)), image.size), (False, False, False, True))
        # Something small in the ramp (the tip of a chain) is not it either.
        tip = same.copy()
        tip.paste((30, 25, 25), (width // 2, height - 60, width // 2 + 24, height - 20))
        self.assertEqual(reached(local, tip, image.size), (False, False, False, False))
        # An edge that is the picture's own is never run into.
        corner = Image.new("L", image.size, 0)
        corner.paste(255, (0, 0, 200, 200))
        cornered = plan(image, corner, multiple=32, carry=True, ease=True)
        dark = Image.new("RGB", cornered.size, (30, 25, 25))
        self.assertEqual(reached(cornered, dark, image.size), (False, False, True, True))
        # Grown by one and a half of the box's own side towards the edges run into, within the picture; and to the
        # picture's edge when little would be left to it (less than half of what it is grown by): no cut edge just
        # short of the picture's, easing out the feet. Not when more is left.
        self.assertEqual(grown((428, 700, 1004, 1100), (False, False, False, True), image.size), (428, 700, 1004, 1700))
        self.assertEqual(grown((428, 1000, 1004, 1400), (False, True, False, True), image.size), (428, 400, 1004, 2000))
        self.assertEqual(grown(local.box, (False, False, False, True), image.size), (428, 700, 1004, 2432))
        self.assertEqual(grown(local.box, (True, True, True, True), image.size), (0, 0, 1664, 2432))
        self.assertEqual(grown((600, 1000, 800, 1200), (True, False, True, False), image.size), (300, 1000, 1100, 1200))
        larger = plan(image, mask, multiple=32, carry=True, ease=True, box=(428, 700, 1004, 1900))
        self.assertEqual(larger.box, (428, 700, 1004, 1900))
        self.assertEqual(larger.crop.size, (576, 1200))
        self.assertEqual((larger.size[0] % 32, larger.size[1] % 32), (0, 0))
        self.assertAlmostEqual(larger.size[0] * larger.size[1] / 1024**2, 1, delta=0.06)
        self.assertEqual(float(larger.weights[larger.size[1] // 2, larger.size[0] // 2]), 1.0)
        self.assertEqual(float(larger.weights[-1, larger.size[0] // 2]), 0.0)
        self.assertEqual(larger.region.getbbox(), (192, 200, 384, 400))

    def test_a_plan_is_carried_over_to_the_picture_an_earlier_region_left(self):
        image = Image.new("RGB", (1024, 1536), (90, 120, 150))
        mask = Image.new("L", image.size, 0)
        mask.paste(255, (432, 600, 592, 760))
        local = plan(image, mask, carry=True)
        later = over(local, Image.new("RGB", image.size, (10, 200, 10)))
        self.assertEqual((later.box, later.size), (local.box, local.size))
        self.assertIs(later.weights, local.weights)
        self.assertEqual(later.crop.getpixel((5, 5)), (10, 200, 10))
        self.assertEqual((later.seen.size, later.seen.getpixel((5, 5))), (local.size, (10, 200, 10)))


if __name__ == "__main__":
    unittest.main()
