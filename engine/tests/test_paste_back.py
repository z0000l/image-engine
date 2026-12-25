import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aigc_engine.paste_back import (SAME_THIN, _figure, align, changed_parts, crop_box, faces_shown, follow_aligned,
                                    follow_back, hands_apart, heads, original_back, paste_back, pasted_over)


class PasteBackTest(unittest.TestCase):
    def setUp(self):
        self.original = Image.new("RGB", (320, 240), (100, 120, 140))

    def edited(self, box, colour=(250, 30, 30), background=(104, 118, 143)):
        image = Image.new("RGB", self.original.size, background)
        image.paste(colour, box)
        return image

    def test_only_the_changed_place_is_taken(self):
        result = paste_back(self.original, self.edited((40, 40, 120, 120)))
        self.assertFalse(result.whole)
        self.assertLess(result.changed, 0.3)
        self.assertEqual(result.image.getpixel((80, 80)), (250, 30, 30))
        self.assertEqual(result.image.getpixel((280, 200)), (100, 120, 140))

    def test_what_is_held_is_never_taken_whatever_the_edit_did_there(self):
        # A pin in the hair the edit left out, beside clothes it was asked to change.
        self.original.paste((210, 170, 60), (60, 60, 80, 110))
        edited = self.edited((40, 130, 160, 220))
        hold = Image.new("L", self.original.size, 0)
        hold.paste(255, (40, 40, 120, 120))
        taken = paste_back(self.original, edited)
        self.assertNotEqual(taken.image.getpixel((70, 85)), (210, 170, 60))  # as before: the pin goes with the change
        result = paste_back(self.original, edited, hold=hold)
        self.assertEqual(result.image.getpixel((70, 85)), (210, 170, 60))
        self.assertEqual(result.image.getpixel((45, 45)), (100, 120, 140))
        self.assertEqual(result.image.getpixel((100, 180)), (250, 30, 30))  # the clothes are the edit's
        self.assertLess(result.changed, taken.changed)
        # A larger original keeps its own pixels there too.
        large = self.original.resize((640, 480), Image.NEAREST)
        self.assertEqual(paste_back(large, edited, hold=hold).image.getpixel((140, 170)), (210, 170, 60))
        # So too where the people are taken up to their outline and the original is the larger (a Qwen edit of a photo).
        people = Image.new("L", self.original.size, 0)
        people.paste(255, (40, 40, 160, 220))
        outlined = paste_back(large, edited, None, people, people, as_drawn=people, ring=False, hold=hold)
        self.assertEqual(outlined.image.getpixel((140, 170)), (210, 170, 60))
        self.assertEqual(outlined.image.getpixel((200, 360)), (250, 30, 30))
        # An edit of the whole picture is still kept whole.
        whole = paste_back(self.original, Image.new("RGB", self.original.size, (20, 200, 90)), hold=hold)
        self.assertTrue(whole.whole)
        self.assertEqual(whole.image.getpixel((70, 85)), (20, 200, 90))

    def test_nothing_changed_keeps_the_original(self):
        result = paste_back(self.original, self.edited((0, 0, 0, 0)))
        self.assertEqual(result.changed, 0)
        self.assertEqual(result.image.tobytes(), self.original.tobytes())

    def test_specks_of_noise_are_not_a_change(self):
        edited = self.edited((0, 0, 0, 0))
        for x in range(0, 320, 37):
            edited.putpixel((x, 100), (255, 255, 255))
        self.assertEqual(paste_back(self.original, edited).changed, 0)

    def test_a_change_of_most_of_the_picture_is_kept_whole(self):
        edited = self.edited((0, 0, 300, 240))
        result = paste_back(self.original, edited)
        self.assertTrue(result.whole)
        self.assertEqual(result.image.tobytes(), edited.tobytes())

    def test_an_original_of_another_size_is_fitted_like_the_model_saw_it(self):
        original = Image.new("RGB", (640, 600), (100, 120, 140))
        original.paste((0, 0, 0), (0, 0, 640, 60))  # cut off by the fit to 4:3
        result = paste_back(original, self.edited((40, 40, 120, 120)))
        self.assertEqual(result.image.size, (640, 480), "the part the model saw, at the original's resolution")
        for got, want in zip(result.image.getpixel((320, 2)), (100, 120, 140)):
            self.assertAlmostEqual(got, want, delta=2)

    def test_a_given_mask_decides(self):
        mask = Image.new("L", (32, 24), 0)
        mask.paste(255, (0, 0, 16, 24))
        result = paste_back(self.original, self.edited((0, 0, 0, 0), background=(0, 200, 0)), mask)
        self.assertEqual(result.image.getpixel((10, 120)), (0, 200, 0))
        self.assertEqual(result.image.getpixel((310, 120)), (100, 120, 140))

    def test_only_one_persons_region_is_taken(self):
        # The edit changed two people (left and right); only the left one is asked for.
        edited = self.edited((20, 40, 100, 200))
        edited.paste((250, 30, 30), (220, 40, 300, 200))
        left = Image.new("L", self.original.size, 0)
        left.paste(255, (20, 40, 100, 200))
        result = paste_back(self.original, edited, only=left)
        self.assertFalse(result.whole)
        self.assertEqual(result.image.getpixel((60, 120)), (250, 30, 30))
        self.assertEqual(result.image.getpixel((260, 120)), (100, 120, 140))
        everything = paste_back(self.original, self.edited((0, 0, 300, 240)), only=left)
        self.assertFalse(everything.whole, "limited to a person, the edit is never kept whole")
        self.assertEqual(everything.image.getpixel((260, 120)), (100, 120, 140))

    def test_an_included_region_is_taken_even_where_it_changed_little(self):
        # A body slider: the person changes a little all over, below what counts as a change.
        edited = self.edited((0, 0, 0, 0), background=(108, 126, 148))
        edited.paste((250, 30, 30), (200, 40, 260, 100))
        region = Image.new("L", (320, 240), 0)
        region.paste(255, (40, 40, 120, 200))
        result = paste_back(self.original, edited, include=region)
        self.assertFalse(result.whole)
        # Taken from the edit, its slight colour drift pulled back toward the original (`restore`).
        for got, edit, was in zip(result.image.getpixel((80, 120)), (108, 126, 148), (100, 120, 140)):
            self.assertLess(abs(got - was), abs(edit - was), "inside the region")
        for got, want in zip(result.image.getpixel((36, 120)), (108, 126, 148)):
            self.assertAlmostEqual(got, want, delta=8, msg="the region grown")
        self.assertEqual(result.image.getpixel((230, 70)), (250, 30, 30), "what changed outside it")
        self.assertEqual(result.image.getpixel((300, 220)), (100, 120, 140))

    def test_an_arm_drawn_narrower_leaves_no_line_of_the_old_one_beside_it(self):
        # Qwen's people (`ring` False): a light arm on a dark wall, redrawn six pixels narrower on one side.
        wall, skin = (30, 26, 24), (225, 190, 170)
        original = Image.new("RGB", (320, 240), wall)
        original.paste(skin, (120, 0, 200, 240))
        edited = Image.new("RGB", (320, 240), wall)
        edited.paste((250, 30, 30), (140, 0, 194, 240))  # a sleeve now, so the arm counts as changed
        edited.paste(skin, (120, 0, 140, 240))
        people = Image.new("L", (320, 240), 0)
        people.paste(255, (120, 0, 200, 240))  # as they were and as drawn, together
        result = paste_back(original, edited, None, people, people, as_drawn=people, ring=False)
        for x in (194, 196, 198, 199):
            for got, want in zip(result.image.getpixel((x, 120)), wall):
                self.assertLessEqual(abs(got - want), 6, f"the wall as the edit drew it at {x}")
        self.assertEqual(result.image.getpixel((125, 120)), skin)
        self.assertEqual(result.image.getpixel((230, 120)), wall, "the original's wall further out")

    def test_an_arm_redrawn_a_pixel_wider_keeps_the_originals_outline(self):
        # Qwen draws skin before a dark wall half a pixel to a pixel wider: no rim of it over the old wall, in a
        # wide picture or a tall one, also right beside clothes that did change (a coarse look at the dress reaches
        # across an arm this narrow).
        wall, skin = (30, 26, 24), (225, 190, 170)
        for size in ((1000, 400), (400, 1000), (736, 1312)):
            height = size[1]
            original = Image.new("RGB", size, wall)
            original.paste(skin, (200, 0, 224, height))
            original.paste((20, 20, 20), (224, 0, 340, height))  # a black dress beside the arm
            edited = Image.new("RGB", size, wall)
            edited.paste(skin, (199, 0, 224, height))
            edited.paste((250, 30, 30), (224, 0, 340, height))  # red now
            people = Image.new("L", size, 0)
            people.paste(255, (199, 0, 340, height))
            result = paste_back(original, edited, None, people, people, as_drawn=people.copy(), ring=False)
            for got, want in zip(result.image.getpixel((199, height // 2)), wall):
                self.assertLessEqual(abs(got - want), 6, f"the wall beside the arm, as it was, at {size}")
            self.assertEqual(result.image.getpixel((212, height // 2)), skin)
            self.assertEqual(result.image.getpixel((280, height // 2)), (250, 30, 30), "the dress as the edit drew it")

    def test_hair_a_little_darker_is_taken_like_the_face_beside_it(self):
        # Hair and faces (`keep`) are taken where a coarse look says they changed: the closer look that holds a
        # person's outline does not undo that.
        size = (736, 1312)
        original = Image.new("RGB", size, (120, 125, 130))
        original.paste((95, 70, 55), (250, 100, 500, 500))  # brown hair
        original.paste((200, 160, 140), (250, 500, 500, 1100))
        edited = original.copy()
        edited.paste((50, 40, 35), (250, 100, 500, 500))  # darker, by less than an outline differs
        edited.paste((200, 30, 30), (250, 500, 500, 1100))
        people = Image.new("L", size, 0)
        people.paste(255, (250, 100, 500, 1100))
        hair = Image.new("L", size, 0)
        hair.paste(255, (250, 100, 500, 500))
        result = paste_back(original, edited, None, people, people, as_drawn=people, keep=hair, ring=False)
        for x in (255, 375):
            self.assertEqual(result.image.getpixel((x, 300)), (50, 40, 35), f"the hair as the edit drew it at {x}")

    def test_people_beside_the_one_asked_for_stay_as_they_were(self):
        wall, skin = (30, 26, 24), (225, 190, 170)
        size = (736, 1312)
        original = Image.new("RGB", size, wall)
        edited = Image.new("RGB", size, wall)
        both, left = Image.new("L", size, 0), Image.new("L", size, 0)
        for box, colour in (((120, 200, 270, 1000), (250, 30, 30)), ((470, 200, 620, 1000), (30, 30, 250))):
            original.paste(skin, box)
            edited.paste(colour, box)
            both.paste(255, box)
        left.paste(255, (120, 200, 270, 1000))
        result = paste_back(original, edited, None, both, left, as_drawn=both, ring=False)
        self.assertEqual(result.image.getpixel((195, 600)), (250, 30, 30))
        for x in (470, 545, 619):
            self.assertEqual(result.image.getpixel((x, 600)), skin, f"the other person at {x}")

    def test_an_edge_within_one_of_the_edits_pixels_does_not_spread_over_a_larger_original(self):
        # The original three times the edit's size, its arm ending a third into one of the edit's pixels; the edit
        # drew the arm a pixel wider.
        wall, skin = (30, 26, 24), (225, 190, 170)
        original = Image.new("RGB", (2208, 3936), wall)
        original.paste(skin, (598, 0, 1500, 3936))  # 199.3 of the edit's pixels
        edited = Image.new("RGB", (736, 1312), wall)
        edited.paste(skin, (198, 0, 500, 1312))
        edited.paste(tuple((2 * s + w) // 3 for s, w in zip(skin, wall)), (198, 0, 199, 1312))  # from 198.3
        people = Image.new("L", (736, 1312), 0)
        people.paste(255, (198, 0, 500, 1312))
        result = paste_back(original, edited, None, people, people, as_drawn=people, ring=False).image
        self.assertEqual(result.size, original.size)
        for x in range(586, 598):
            for got, want in zip(result.getpixel((x, 1900)), wall):
                self.assertLessEqual(abs(got - want), 6, f"the original's wall at {x}")
        self.assertEqual(result.getpixel((640, 1900)), skin)

    def test_a_larger_original_keeps_its_resolution_where_nothing_changed(self):
        original = Image.new("RGB", (640, 480), (100, 120, 140))
        original.putpixel((600, 400), (0, 0, 0))  # a detail the edit's size cannot hold
        result = paste_back(original, self.edited((40, 40, 120, 120)))
        self.assertFalse(result.whole)
        self.assertEqual(result.image.size, (640, 480))
        self.assertEqual(result.image.getpixel((600, 400)), (0, 0, 0))
        self.assertEqual(result.image.getpixel((160, 160)), (250, 30, 30))


    def test_the_edit_is_scaled_up_onto_a_larger_original_by_the_given_enlarger_once(self):
        original = Image.new("RGB", (640, 480), (100, 120, 140))
        calls = []

        def enlarge(image, size):
            calls.append((image.size, size))
            return image.resize(size, Image.LANCZOS)

        result = paste_back(original, self.edited((40, 40, 120, 120)), enlarge=enlarge)
        self.assertEqual(calls, [((320, 240), (640, 480))])
        self.assertEqual(result.image.size, (640, 480))
        self.assertEqual(result.image.getpixel((160, 160)), (250, 30, 30))
        calls.clear()
        paste_back(Image.new("RGB", (320, 240), (100, 120, 140)), self.edited((40, 40, 120, 120)), enlarge=enlarge)
        self.assertEqual(calls, [], "an original of the edit's own size needs no enlarging")

    def test_what_the_edit_is_pasted_onto_has_the_size_the_paste_comes_out(self):
        # A drawing a pixel or two larger than the original (1568 x 2448 of 1567 x 2446) is pasted at its own size, a
        # smaller one at the original's resolution: `pasted_over` says which, for `paste_back` and for what works on
        # its result afterwards (`original_back`, which needs the original at the paste's size).
        for size, drawn_size in (((319, 239), (320, 240)), ((318, 238), (320, 240)), ((640, 480), (320, 240)),
                                 ((321, 241), (320, 240)), ((320, 240), (320, 240))):
            original = Image.new("RGB", size, (100, 120, 140))
            original.putpixel((size[0] - 20, size[1] - 20), (0, 0, 0))
            drawn = self.edited((40, 40, 120, 120))
            drawn = drawn if drawn.size == drawn_size else drawn.resize(drawn_size)
            under = pasted_over(original, drawn_size)
            pasted = paste_back(original, drawn)
            self.assertEqual(pasted.image.size, under.size, size)
            self.assertEqual(under.size, size if size[0] > drawn_size[0] else drawn_size, size)
            result, _ = original_back(under, pasted.image)
            self.assertEqual(result.size, under.size)

    def test_one_region_is_drawn_in_a_box_around_it_only_when_that_gains_enough(self):
        region = Image.new("L", (160, 120), 0)
        region.paste(255, (10, 20, 50, 100))  # 40×80, grown by 20 on each side
        self.assertEqual(crop_box(region, (320, 240)), (0, 0, 140, 240))
        self.assertIsNone(crop_box(Image.new("L", (160, 120), 0), (320, 240)))
        region.paste(255, (0, 0, 150, 120))
        self.assertIsNone(crop_box(region, (320, 240)))

    def test_where_the_edit_is_taken_as_drawn_the_original_detail_stays_out(self):
        original = Image.fromarray(np.tile(np.array([[90], [110]], np.uint8), (120, 320))).convert("RGB")
        edited = Image.new("RGB", original.size, (100, 100, 100))
        whole = Image.new("L", original.size, 255)
        detailed = np.asarray(paste_back(original, edited, whole).image, np.float32)
        drawn = np.asarray(paste_back(original, edited, whole, as_drawn=whole).image, np.float32)
        self.assertGreater(detailed[100:140, 100:200].std(), 5)
        self.assertLess(drawn[100:140, 100:200].std(), 1)


if __name__ == "__main__":
    unittest.main()


class RestoreTest(unittest.TestCase):
    """The original's fine detail and colour go back where the edit kept its shapes; not onto what it changed."""

    @staticmethod
    def texture(colour, size=(128, 128)):
        import numpy as np
        rng = np.random.default_rng(3)
        a = np.full((size[1], size[0], 3), colour, np.float32) + rng.normal(0, 12, (size[1], size[0], 1))
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

    def test_a_softer_slightly_redder_redraw_gets_the_detail_and_colour_back(self):
        import numpy as np
        from PIL import ImageFilter
        from aigc_engine.paste_back import restore
        original = self.texture((180, 160, 150))
        soft = np.asarray(original.filter(ImageFilter.GaussianBlur(2)), np.float32) + (8, -3, -3)
        edited = Image.fromarray(np.clip(soft, 0, 255).astype(np.uint8))
        out = np.asarray(restore(original, edited, Image.new("L", original.size, 255), 1.0), np.float32)
        o = np.asarray(original, np.float32)
        before = np.abs(soft - o)[16:-16, 16:-16].mean()
        self.assertLess(np.abs(out - o)[16:-16, 16:-16].mean(), before / 2)

    def test_a_new_colour_keeps_the_edit_without_the_old_texture(self):
        import numpy as np
        from aigc_engine.paste_back import restore
        original = self.texture((60, 90, 160))
        edited = Image.new("RGB", original.size, (200, 30, 40))
        out = np.asarray(restore(original, edited, Image.new("L", original.size, 255), 1.0), np.float32)
        self.assertLess(np.abs(out - (200, 30, 40)).max(), 1.01)

    def test_nothing_outside_the_mask_changes(self):
        import numpy as np
        from aigc_engine.paste_back import restore
        original = self.texture((180, 160, 150))
        edited = Image.new("RGB", original.size, (180, 160, 150))
        out = restore(original, edited, Image.new("L", original.size, 0), 1.0)
        self.assertEqual(np.asarray(out).tolist(), np.asarray(edited).tolist())

    def test_restoring_a_picture_onto_itself_returns_it_unchanged(self):
        from aigc_engine.paste_back import restore

        original = self.texture((180, 160, 150))
        out = restore(original, original, Image.new("L", original.size, 255), 1.0)
        self.assertLessEqual(np.abs(np.asarray(out, int) - np.asarray(original, int)).max(), 1)

    def test_restoring_a_slightly_blurred_edit_improves_it_without_adding_extra_detail(self):
        import cv2
        from PIL import ImageFilter
        from aigc_engine.paste_back import restore

        original = self.texture((180, 160, 150))
        edited = original.filter(ImageFilter.GaussianBlur(0.6))
        out = np.asarray(restore(original, edited, Image.new("L", original.size, 255), 1.0), np.float32)
        o = np.asarray(original, np.float32)
        e = np.asarray(edited, np.float32)
        self.assertLess(np.abs(out - o)[16:-16, 16:-16].mean(), np.abs(e - o)[16:-16, 16:-16].mean())
        high = lambda a: a - cv2.GaussianBlur(a, (0, 0), 1.0, borderType=cv2.BORDER_REFLECT)
        ratio = high(out)[16:-16, 16:-16].std() / high(o)[16:-16, 16:-16].std()
        self.assertGreaterEqual(ratio, 0.9)
        self.assertLessEqual(ratio, 1.02)

    def test_thin_removed_lines_stay_removed(self):
        from aigc_engine.paste_back import restore

        clean = np.asarray(self.texture((180, 160, 150), (160, 160)), np.float32)
        edited = Image.fromarray(np.clip(clean, 0, 255).astype(np.uint8))
        with_line = clean.copy()
        with_line[78:81, :] -= 60.0
        original = Image.fromarray(np.clip(with_line, 0, 255).astype(np.uint8))
        full = Image.new("L", original.size, 255)
        for scale in (1.0, 2.0):
            with self.subTest(scale=scale):
                out = np.asarray(restore(original, edited, full, scale), np.float32)
                surroundings = out[30:50, 20:140].mean()
                self.assertGreater(out[78:81, 20:140].mean(), surroundings - 8.0)

    def test_an_edit_drawn_shifted_is_moved_back_and_its_person_with_it(self):
        rng = np.random.default_rng(0)
        texture = (rng.random((60, 80, 3)) * 255).astype(np.uint8)
        original = Image.fromarray(texture).resize((320, 240), Image.BICUBIC)
        person = Image.new("L", original.size, 0)
        person.paste(255, (140, 60, 180, 200))
        original.paste((40, 40, 200), (140, 60, 180, 200))
        # The edit: the whole picture drawn 6 px right and 4 px down, the person in red.
        edited = Image.new("RGB", original.size)
        edited.paste(original, (6, 4))
        edited.paste((220, 30, 30), (146, 64, 186, 204))
        moved = np.asarray(align(original, edited, person)).astype(int)
        background = np.asarray(original).astype(int)
        self.assertLess(np.abs(moved - background)[20:50, 20:120].mean(), 6, "the background lies on the original's")
        self.assertEqual(moved[130, 160].tolist(), [220, 30, 30], "the person moves with it")
        self.assertLess(np.abs(moved[130, 182] - background[130, 182]).max(), 40, "not beside where it was")

    def flat_figure(self, shoe):
        """A character on flat colour near the bottom edge, a textured prop beside her; `shoe`: the box of her shoe."""
        rng = np.random.default_rng(1)
        image = Image.new("RGB", (320, 480), (128, 128, 128))
        prop = Image.fromarray((rng.random((60, 40, 3)) * 255).astype(np.uint8)).resize((80, 120), Image.BICUBIC)
        image.paste(prop, (230, 300))
        image.paste((40, 60, 200), (125, 60, 165, 420))
        image.paste((230, 230, 230) if shoe[0] < 100 else (200, 20, 20), shoe)
        return image

    def test_a_new_shoe_beyond_the_old_one_at_the_bottom_edge_is_not_dragged_out_of_shape(self):
        original = self.flat_figure((105, 420, 175, 462))
        edited = self.flat_figure((85, 415, 205, 466))
        person = Image.new("L", original.size, 0)
        person.paste(255, (125, 60, 165, 420))
        person.paste(255, (105, 420, 175, 462))
        moved = np.asarray(align(original, edited, person)).astype(int)
        drawn = np.asarray(edited).astype(int)
        # Flow on flat colour is made up where the shoe changed; the shoe stays as it was drawn, not stretched down.
        self.assertLess(np.abs(moved[400:480, 60:220] - drawn[400:480, 60:220]).mean(), 6)
        rows = np.nonzero((np.abs(moved[:, :220] - 128).max(-1) > 20).any(1))[0]
        self.assertLessEqual(rows.max(), 468, "the shoe does not run out of the bottom of the picture")

    def test_flat_colour_alone_gives_nothing_to_read_so_the_edit_stays_where_it_was_drawn(self):
        original = Image.new("RGB", (240, 360), (128, 128, 128))
        original.paste((40, 60, 200), (100, 40, 140, 300))
        edited = Image.new("RGB", original.size, (128, 128, 128))
        edited.paste((220, 30, 30), (100, 40, 140, 330))
        person = Image.new("L", original.size, 0)
        person.paste(255, (100, 40, 140, 300))
        moved = np.asarray(align(original, edited, person)).astype(int)
        self.assertLess(np.abs(moved - np.asarray(edited).astype(int)).mean(), 2)
        red = np.nonzero((moved[:, 120, 0] > 180))[0]
        self.assertTrue(abs(red.max() - 329) <= 2 and abs(red.min() - 40) <= 2, "not shifted or stretched")


class FacesTest(unittest.TestCase):
    def setUp(self):
        self.original = Image.new("RGB", (320, 240), (100, 120, 140))

    def ring_face(self, shift=0, edge=(20, 20, 20)):
        """A plain face (a glasses' rim on it) on the original's grey, the rim moved `shift` pixels right."""
        image = self.original.copy()
        image.paste((220, 180, 160), (100, 60, 220, 180))
        image.paste(edge, (130 + shift, 100, 190 + shift, 104))
        return image

    def test_a_face_drawn_a_little_off_is_the_originals_whole_never_two_rims(self):
        # A thin, faint rim (a rimless lens's edge) a few pixels off: below what counts as a change.
        original = self.ring_face(edge=(190, 150, 130))
        edited = self.ring_face(shift=3, edge=(190, 150, 130))
        edited.paste((250, 30, 30), (100, 180, 220, 240))  # the clothes below: what was asked
        face = Image.new("L", original.size, 0)
        face.paste(255, (100, 60, 220, 180))
        person = Image.new("L", original.size, 0)
        person.paste(255, (100, 60, 220, 240))
        result = paste_back(original, edited, None, person, person, as_drawn=person, keep=face, faces=face)
        image = np.asarray(result.image).astype(int)
        self.assertEqual(np.abs(image[70:170, 110:210] - np.asarray(original)[70:170, 110:210]).max(), 0)
        self.assertEqual(result.image.getpixel((160, 220)), (250, 30, 30))

    def test_a_face_the_edit_changed_is_the_edits_whole_without_the_originals_rim(self):
        original = self.ring_face()
        edited = self.ring_face(shift=6)
        edited.paste((240, 120, 120), (120, 130, 200, 170))  # a smile, of most of the lower face
        face = Image.new("L", original.size, 0)
        face.paste(255, (100, 60, 220, 180))
        result = paste_back(original, edited, None, face, face, as_drawn=face, keep=face, faces=face)
        image = np.asarray(result.image).astype(int)
        self.assertEqual(image[150, 160].tolist(), [240, 120, 120])
        self.assertEqual(image[102, 132].tolist(), [220, 180, 160], "the original's rim does not show")
        self.assertEqual(image[102, 192].tolist(), [20, 20, 20], "the edit's rim does")

    def test_passers_by_the_edit_did_not_change_are_left_out(self):
        original = self.original.copy()
        edited = self.original.copy()
        edited.paste((250, 30, 30), (20, 20, 160, 230))
        region = Image.new("L", original.size, 0)
        region.paste(255, (20, 20, 160, 230))
        region.paste(255, (260, 100, 280, 140))  # small, behind, unchanged
        kept = np.asarray(changed_parts(region, original, edited)) > 127
        self.assertTrue(kept[100, 80])
        self.assertFalse(kept[120, 270])
        # The main person is kept, changed or not (a plain dress over a dark flowered shirt).
        kept = np.asarray(changed_parts(region, original, original)) > 127
        self.assertTrue(kept[100, 80])
        self.assertFalse(kept[120, 270])

    def test_a_face_outside_only_is_never_taken(self):
        original = self.original.copy()
        original.paste((220, 180, 160), (24, 64, 96, 136))
        original.paste((220, 180, 160), (224, 64, 296, 136))
        edited = original.copy()
        edited.paste((250, 30, 30), (24, 64, 96, 136))
        edited.paste((30, 220, 30), (224, 64, 296, 136))
        faces = Image.new("L", original.size, 0)
        faces.paste(255, (24, 64, 96, 136))
        faces.paste(255, (224, 64, 296, 136))
        only = Image.new("L", original.size, 0)
        only.paste(255, (16, 48, 104, 200))
        result = paste_back(original, edited, only=only, keep=faces, faces=faces)
        image = np.asarray(result.image).astype(int)
        self.assertEqual(image[100, 60].tolist(), [250, 30, 30])
        self.assertEqual(np.abs(image[64:136, 224:296] - np.asarray(original)[64:136, 224:296]).max(), 0)


class FacesShownTest(unittest.TestCase):
    """A face is judged and kept only where the edit still shows it as that face; what a new thing lies over is the edit's."""

    def setUp(self):
        self.original = Image.new("RGB", (320, 240), (100, 120, 140))
        self.original.paste((220, 180, 160), (100, 40, 220, 180))  # a face
        for x in (125, 175):  # its eyes, each with a highlight
            self.original.paste((40, 30, 30), (x, 100, x + 20, 116))
            self.original.paste((255, 255, 255), (x + 4, 102, x + 8, 106))
        self.face = Image.new("L", self.original.size, 0)
        self.face.paste(255, (100, 40, 220, 180))

    def capped(self):
        """The face redrawn softer, its eyes without the highlights, under a cap whose brim covers its top."""
        edited = self.original.copy()
        for x in (125, 175):
            edited.paste((60, 45, 45), (x, 100, x + 20, 116))
        edited.paste((200, 30, 40), (80, 10, 240, 72))
        shown = Image.new("L", self.original.size, 0)
        shown.paste(255, (102, 72, 218, 178))  # found in the edit: below the brim, its outline a little in
        return edited, shown

    def test_what_a_new_cap_lies_over_is_left_out_and_slivers_along_the_outline_are_not(self):
        edited, drawn_faces = self.capped()
        shown = np.asarray(faces_shown(self.face, drawn_faces, self.original, edited)) > 127
        self.assertFalse(shown[40:72, 100:220].any(), "under the brim")
        self.assertFalse(shown[72:72 + 4, 150].any(), "nor right below it, where the face's feather would reach it")
        self.assertTrue(shown[100:180, 100:220].all(), "the rest, to its own outline")
        # Nothing over it: two masks of one face differ by a sliver along the outline, and the faces are as they were.
        sliver = Image.new("L", self.original.size, 0)
        sliver.paste(255, (102, 42, 218, 178))
        self.assertIs(faces_shown(self.face, sliver, self.original, self.original), self.face)

    def test_a_face_is_judged_on_what_the_edit_still_shows_of_it(self):
        edited, drawn_faces = self.capped()
        take, leave = heads(self.face, self.original, edited)
        self.assertGreater(np.asarray(take)[110, 160], 127, "with the brim on it, all of the face counts as changed")
        shown = faces_shown(self.face, drawn_faces, self.original, edited)
        take, leave = heads(shown, self.original, edited)
        self.assertEqual(np.asarray(take).max(), 0, "below the brim it did not change")
        self.assertGreater(np.asarray(leave)[110, 160], 127)

    def test_a_change_beside_a_face_does_not_count_and_one_on_it_does(self):
        edited = self.original.copy()
        edited.paste((200, 30, 40), (60, 0, 260, 40))  # a new hat just above it
        take, leave = heads(self.face, self.original, edited)
        self.assertEqual(np.asarray(take).max(), 0)
        edited.paste((240, 120, 120), (120, 130, 200, 170))  # and a smile
        take, leave = heads(self.face, self.original, edited)
        self.assertGreater(np.asarray(take)[150, 160], 127)


class HandsApartTest(unittest.TestCase):
    """A glove held to the chin: whole from one source, not split through its knuckles."""

    def pictures(self):
        original = Image.new("RGB", (640, 480), (128, 128, 128))
        original.paste((230, 190, 170), (200, 80, 440, 320))  # the face
        original.paste((250, 250, 250), (300, 300, 400, 400))  # the glove, its top over the chin
        for x in range(304, 400, 8):
            original.paste((200, 200, 200), (x, 300, x + 3, 330))  # knuckle lines
        edited = original.copy()
        edited.paste(original.crop((300, 300, 400, 330)).filter(ImageFilter.GaussianBlur(1.2)), (300, 300))
        edited.paste((60, 60, 200), (300, 330, 400, 400))  # the lower part drawn another way
        face = Image.new("L", original.size, 0)
        face.paste(255, (200, 80, 440, 320))
        hand = Image.new("L", original.size, 0)
        hand.paste(255, (300, 300, 400, 400))
        return original, edited, face, hand

    def test_a_hand_touching_the_face_is_one_whole_part_and_the_face_keeps_away_from_it(self):
        original, edited, face, hand = self.pictures()
        parts = np.asarray(hands_apart(face, hand, hand, original.size)[0]) > 127
        self.assertTrue(parts[300:400, 300:400].all(), "the hand")
        self.assertFalse(parts[293:300, 310:390].any(), "the face stays COVER_MARGIN away from it")
        self.assertTrue(parts[150, 250], "the rest of the face")
        far = Image.new("L", original.size, 0)
        far.paste(255, (500, 420, 540, 460))  # a hand away from the face is no part of it
        self.assertEqual(hands_apart(face, far, far, original.size), (face, None))

    def test_the_original_hand_is_kept_only_where_the_edit_shows_a_hand_too(self):
        original, edited, face, hand = self.pictures()
        now = Image.new("L", original.size, 0)
        now.paste(255, (300, 300, 400, 370))  # a cuff in the edit covers the wrist
        part = np.asarray(hands_apart(face, hand, now, original.size)[1]) > 127
        self.assertTrue(part[305:365, 305:395].all(), "where both show it")
        self.assertFalse(part[375:400, 300:400].any(), "under the cuff: the edit's")
        notch = Image.new("L", original.size, 0)
        notch.paste(255, (300, 300, 400, 400))
        notch.paste(0, (340, 310, 360, 340))  # the original's dark collar between the fingers is no hand in the edit
        part = np.asarray(hands_apart(face, hand, notch, original.size)[1]) > 127
        self.assertFalse(part[315:335, 345:355].any(), "the gap between the fingers is the edit's")

    def test_a_hand_that_moved_is_the_edits_whole(self):
        original, edited, face, hand = self.pictures()
        moved = Image.new("L", original.size, 0)
        moved.paste(255, (350, 330, 450, 430))  # about a quarter in common
        part = np.asarray(hands_apart(face, hand, moved, original.size)[1]) > 127
        self.assertTrue(part[340:420, 360:440].all(), "the edit's hand")
        self.assertFalse(part[300:320, 300:340].any(), "not the original's hand")

    def test_the_whole_hand_is_the_edits_when_any_of_it_changed_and_no_line_runs_through_it(self):
        original, edited, face, hand = self.pictures()
        parts, hands = hands_apart(face, hand, hand, original.size)
        loose = np.asarray(original_back(original, edited, face)[0]).astype(int)
        self.assertEqual(loose[310, 304].tolist(), [200, 200, 200], "split: the top of it is the original's")
        whole = np.asarray(original_back(original, edited, parts)[0]).astype(int)
        for y, x in ((310, 304), (310, 305), (320, 380)):
            self.assertLessEqual(int(np.abs(whole[y, x] - np.asarray(edited)[y, x]).max()), 2, (y, x))
        self.assertEqual(whole[360, 350].tolist(), [60, 60, 200])


class RigidScaleTest(unittest.TestCase):
    """`_rigid`: a person is moved by the shift of the background around her, and zoomed only when the background says so."""

    def ring(self, flow_of, size=(400, 300)):
        from aigc_engine.paste_back import _rigid

        xx, yy = np.meshgrid(np.arange(size[0], dtype=np.float32), np.arange(size[1], dtype=np.float32))
        ring = np.zeros((size[1], size[0]), bool)
        ring[20:40, 20:380] = ring[260:280, 20:380] = ring[20:280, 20:40] = ring[20:280, 360:380] = True
        flow = flow_of(xx, yy)
        return _rigid(flow, ring, xx, yy), xx

    def test_a_real_zoom_of_the_background_is_kept(self):
        field, xx = self.ring(lambda x, y: np.stack([0.01 * (x - 200) + 2, 0.01 * (y - 150) - 1], -1).astype(np.float32))
        self.assertAlmostEqual(float((field[150, 399, 0] - field[150, 0, 0]) / 399), 0.01, places=3)

    def test_a_scale_that_only_the_stray_flow_of_other_structure_gives_is_not_taken(self):
        def flow(x, y):
            f = np.stack([np.full_like(x, 2.0), np.full_like(y, -1.0)], -1).astype(np.float32)
            f[20:40, 20:200, 0] = -80  # a wing the edit moved, in the ring
            f[20:280, 360:380, 0] = 30
            return f

        field, xx = self.ring(flow)
        self.assertEqual(float(field[150, 399, 0] - field[150, 0, 0]), 0.0, "no zoom")
        self.assertAlmostEqual(float(field[150, 200, 0]), 2.0, places=1)


class FollowBackTest(unittest.TestCase):
    """A character on a flat colour, redrawn a little shifted with one part changed."""

    def figure(self, dx=0, skirt=(60, 60, 160)):
        from PIL import ImageDraw

        image = Image.new("RGB", (240, 320), (128, 128, 128))
        draw = ImageDraw.Draw(image)
        draw.ellipse((90 + dx, 30, 150 + dx, 90), fill=(240, 210, 190), outline=(40, 30, 30), width=3)
        draw.rectangle((85 + dx, 95, 155 + dx, 190), fill=(250, 250, 250), outline=(40, 30, 30), width=3)
        draw.rectangle((80 + dx, 190, 160 + dx, 260), fill=skirt, outline=(40, 30, 30), width=3)
        return image

    def test_a_shifted_redraw_takes_only_the_change(self):
        original = self.figure()
        result = follow_back(original, self.figure(dx=3, skirt=(170, 30, 40)))
        self.assertFalse(result.whole)
        # the changed skirt is taken, in the original's place
        r, g, b = result.image.getpixel((120, 225))
        self.assertGreater(r, 140)
        self.assertLess(b, 90)
        # the shirt's outline is the original's, not doubled beside it
        self.assertEqual(result.image.getpixel((150, 140)), original.getpixel((150, 140)))
        self.assertEqual(result.image.getpixel((40, 40)), (128, 128, 128))
        self.assertLess(result.changed, 0.15)

    def small_things(self, dx=0, ribbon=(30, 170, 200), rims=(30, 30, 30)):
        """A head with a thin ribbon (one strip) beside it and glasses: a bigger picture, so the ribbon is a few pixels wide."""
        from PIL import ImageDraw

        image = Image.new("RGB", (480, 640), (128, 128, 128))
        draw = ImageDraw.Draw(image)
        draw.ellipse((180 + dx, 60, 300 + dx, 180), fill=(240, 210, 190), outline=(40, 30, 30), width=4)
        draw.rectangle((170 + dx, 190, 310 + dx, 380), fill=(250, 250, 250), outline=(40, 30, 30), width=4)
        draw.rectangle((150 + dx, 160, 155 + dx, 181), fill=ribbon)
        draw.ellipse((200 + dx, 110, 230 + dx, 135), outline=rims, width=2)
        draw.ellipse((250 + dx, 110, 280 + dx, 135), outline=rims, width=2)
        return image

    def test_a_small_object_recoloured_outright_is_taken_and_thin_rims_are_not(self):
        original = self.small_things()
        result = follow_back(original, self.small_things(dx=3, ribbon=(220, 20, 30), rims=(200, 30, 30)))
        # the ribbon, which the edit made red, is the edit's colour in the original's place
        r, g, b = result.image.getpixel((152, 170))
        self.assertGreater(r, 180)
        self.assertLess(b, 80)
        # the glasses were not asked for: their rims stay the original's
        self.assertEqual(result.image.getpixel((200, 122)), original.getpixel((200, 122)))
        self.assertEqual(result.image.getpixel((215, 110)), original.getpixel((215, 110)))
        self.assertLess(result.changed, 0.02)

    def test_a_shifted_redraw_is_moved_back_into_the_originals_place(self):
        original = self.figure()
        moved = follow_aligned(original, self.figure(dx=3))
        self.assertEqual(moved.size, original.size)
        self.assertLess(np.abs(np.asarray(moved).astype(int) - np.asarray(original)).mean(), 1.0)

    def test_nothing_changed_keeps_the_original(self):
        original = self.figure()
        result = follow_back(original, self.figure(dx=2))
        self.assertEqual(result.changed, 0.0)
        self.assertEqual(result.image.tobytes(), original.tobytes())



class FollowBackGarmentTest(unittest.TestCase):
    """A big change (a garment) is taken whole; a small one is not widened."""

    GREY = (128, 128, 128)

    def drawing(self, left, middle, right, shirt=(250, 250, 250), dx=0, edge=114, ground=None):
        from PIL import ImageDraw

        image = Image.new("RGB", (240, 320), ground or self.GREY)
        draw = ImageDraw.Draw(image)
        draw.ellipse((90 + dx, 30, 150 + dx, 90), fill=(240, 210, 190), outline=(40, 30, 30), width=3)
        draw.rectangle((85 + dx, 95, 155 + dx, 190), fill=shirt)
        draw.rectangle((80 + dx, 190, edge + dx, 260), fill=left)
        draw.rectangle((edge + dx, 190, 126 + dx, 260), fill=middle)
        draw.rectangle((126 + dx, 190, 160 + dx, 260), fill=right)
        return image

    def test_a_flat_colour_is_found_from_the_border(self):
        image = np.full((60, 80, 3), 128, np.uint8)
        image[10:50, 20:60] = (200, 40, 40)
        image[25:35, 35:45] = 128  # a hole in the figure the colour of the background
        figure = _figure(image)
        self.assertTrue(figure[30, 40], "a hole inside the figure belongs to it")
        self.assertTrue(figure[20, 30])
        self.assertFalse(figure[2, 2])
        self.assertFalse(figure[30, 70])

    def test_what_lies_between_the_parts_of_a_big_change_is_taken_too(self):
        original = self.drawing((60, 60, 160), (60, 60, 160), (60, 60, 160))
        # both sides of the strip changed a lot; the strip itself only a little (below what counts as a change)
        edited = self.drawing((170, 30, 40), (66, 66, 166), (170, 30, 40), shirt=(200, 60, 60), dx=2)
        result = follow_back(original, edited)
        self.assertGreater(result.changed, 0.04)
        middle = np.asarray(result.image)[225, 122].astype(int)
        self.assertLess(np.abs(middle - (66, 66, 166)).max(), 1, "the strip is the edit's, not the original's")

    def test_a_small_change_does_not_pull_in_what_is_beside_it(self):
        original = self.drawing((60, 60, 160), (60, 60, 160), (60, 60, 160))
        edited = self.drawing((170, 30, 40), (66, 66, 166), (66, 66, 166), dx=2, edge=96)
        result = follow_back(original, edited)
        self.assertLess(result.changed, 0.04)
        self.assertEqual(result.image.getpixel((122, 225)), original.getpixel((122, 225)))
        self.assertEqual(result.image.getpixel((150, 225)), original.getpixel((150, 225)))

    def test_a_limb_that_moved_leaves_no_trace_of_its_old_place(self):
        from PIL import ImageDraw

        def drawing(arm):
            image = self.drawing((60, 60, 160), (60, 60, 160), (60, 60, 160))
            ImageDraw.Draw(image).rectangle(arm, fill=(240, 210, 190), outline=(40, 30, 30), width=3)
            return image

        original = drawing((160, 100, 200, 180))  # the arm hangs beside the body
        edited = drawing((160, 20, 220, 60))  # raised, in another place
        result = follow_back(original, edited)
        image = np.asarray(result.image).astype(int)
        self.assertEqual(image[140, 190].tolist(), [128, 128, 128], "the old arm's place is background again")
        self.assertEqual(image[40, 190].tolist(), [240, 210, 190], "the raised arm is there")

    def test_the_edits_lighter_ground_does_not_show_around_what_was_taken(self):
        original = self.drawing((60, 60, 160), (60, 60, 160), (60, 60, 160))
        edited = self.drawing((170, 30, 40), (170, 30, 40), (170, 30, 40), shirt=(200, 60, 60), dx=2,
                              ground=(141, 141, 141))
        result = follow_back(original, edited)
        self.assertGreater(result.changed, 0.04)
        image = np.asarray(result.image).astype(int)
        # beside the taken skirt and shirt, and in the corner, the ground is the original's
        for y, x in ((225, 70), (225, 172), (140, 78), (140, 164), (10, 10), (300, 120)):
            self.assertLessEqual(np.abs(image[y, x] - 128).max(), 1, (y, x))
        self.assertEqual(image[225, 120].tolist(), [170, 30, 40], "the skirt is the edit's")

    def test_the_ground_is_shifted_to_the_originals_and_the_figure_is_not(self):
        from aigc_engine.paste_back import _same_ground

        original = np.full((60, 80, 3), 128, np.uint8)
        moved = np.full((60, 80, 3), 141, np.uint8)
        moved[10:50, 20:60] = (200, 40, 40)
        shifted = _same_ground(original, moved)
        self.assertEqual(shifted[2, 2].tolist(), [128, 128, 128])
        self.assertEqual(shifted[30, 40].tolist(), [200, 40, 40])
        same = _same_ground(original, np.full((60, 80, 3), 128, np.uint8))
        self.assertEqual(same[0, 0].tolist(), [128, 128, 128])


class RedrawnWholeTest(unittest.TestCase):
    """A new outfit on a character on a flat ground (what the app's AI Edit makes of a still): the people are taken as
    drawn, with nothing left of the old clothes' shape or of a coarse look's blocks beside a prop."""

    SIZE = (400, 600)
    GROUND = (128, 128, 128)

    def still(self):
        image = Image.new("RGB", self.SIZE, self.GROUND)
        image.paste((150, 150, 150), (100, 200, 240, 520))  # a long dress about as light as the ground
        image.paste((230, 190, 170), (150, 60, 200, 200))  # the head
        image.paste((35, 35, 45), (300, 120, 380, 520))  # a prop beside her
        return image

    def drawing(self, ground=(125, 125, 125)):
        image = Image.new("RGB", self.SIZE, ground)
        image.paste((200, 40, 50), (110, 200, 230, 330))  # a short red skirt
        image.paste((235, 195, 175), (160, 330, 190, 520))  # bare legs
        image.paste((230, 190, 170), (150, 60, 200, 200))
        image.paste((60, 35, 45), (300, 120, 380, 520))  # the prop redrawn a little reddish
        return image

    def people(self):
        people = Image.new("L", self.SIZE, 0)
        people.paste(255, (100, 60, 240, 520))
        return people

    def test_a_flat_ground_is_told_from_a_picture_with_a_background(self):
        from aigc_engine.paste_back import flat_ground

        self.assertTrue(flat_ground(self.still()))
        busy = np.random.default_rng(3).integers(0, 255, (600, 400, 3), dtype=np.uint8)
        self.assertFalse(flat_ground(Image.fromarray(busy)))

    def test_the_edits_ground_is_shifted_to_the_originals(self):
        from aigc_engine.paste_back import ground_matched

        matched = np.asarray(ground_matched(self.still(), self.drawing()))
        self.assertLessEqual(int(np.abs(matched[5, 5].astype(int) - 128).max()), 1)
        self.assertEqual(matched[250, 150].tolist(), [200, 40, 50])
        busy = Image.fromarray(np.random.default_rng(3).integers(0, 255, (600, 400, 3), dtype=np.uint8))
        drawn = self.drawing()
        self.assertIs(ground_matched(busy, drawn), drawn)

    def test_a_new_outfit_is_told_from_a_smile(self):
        from aigc_engine.paste_back import ground_matched, redrawn_whole

        still = self.still()
        drawn = ground_matched(still, self.drawing())
        self.assertTrue(redrawn_whole(self.people(), still, drawn))
        smiling = still.copy()
        smiling.paste((120, 30, 30), (165, 120, 185, 130))
        self.assertFalse(redrawn_whole(self.people(), still, smiling))

    def test_nothing_of_the_old_dress_or_of_blocks_beside_a_prop_stays(self):
        from aigc_engine.paste_back import ground_matched

        still = self.still()
        drawn = ground_matched(still, self.drawing())
        result = paste_back(still, drawn, None, self.people(), self.people(), as_drawn=self.people(), ring=False,
                            rebuilt=True).image
        out = np.asarray(result).astype(int)
        # the old dress below the new skirt, which was about as light as the ground, is ground now, its outline too
        self.assertLessEqual(int(np.abs(out[400, 94:106] - 128).max()), 2)
        self.assertLessEqual(int(np.abs(out[340:345, 104:150] - 128).max()), 2)
        self.assertEqual(out[250, 150].tolist(), [200, 40, 50], "the new skirt as drawn")
        self.assertEqual(out[420, 175].tolist(), [235, 195, 175], "the legs as drawn")
        # the prop, redrawn a little reddish, is the original's, and so is the ground beside it
        self.assertEqual(out[300, 340].tolist(), [35, 35, 45])
        self.assertEqual(out[300, 270].tolist(), [128, 128, 128])
        self.assertEqual(out[300, 395].tolist(), [128, 128, 128])

    def test_props_are_told_from_what_the_edit_took_out_and_from_hair_ends(self):
        from aigc_engine.paste_back import kept_props

        still = self.still()
        still.paste((90, 60, 100), (20, 300, 80, 360))  # a wing the edit does not draw again
        still.paste((200, 190, 170), (60, 100, 63, 150))  # a strand of hair beyond the head
        drawn = self.drawing(ground=self.GROUND)
        props = np.asarray(kept_props(self.people(), still, drawn)) > 127
        self.assertTrue(props[200:500, 310:370].all(), "the prop the edit drew again")
        self.assertFalse(props[300:360, 20:80].any(), "the wing the edit took out")
        self.assertFalse(props[100:150, 60:63].any(), "a strand of hair is too small to be a prop")
        self.assertFalse(props[:, 100:240].any(), "the people")

    def test_all_but_the_props_is_taken_and_so_nothing_of_the_old_figure_stays_beside_the_new(self):
        from aigc_engine.paste_back import kept_props

        still = self.still()
        still.paste((90, 60, 100), (20, 300, 80, 360))
        still.paste((200, 190, 170), (60, 100, 63, 150))
        still.paste((120, 120, 120), (250, 400, 256, 500))  # a faint remnant, nearly the ground's colour
        drawn = self.drawing(ground=self.GROUND)
        props = kept_props(self.people(), still, drawn)
        out = np.asarray(paste_back(still, drawn, None, None, None, as_drawn=Image.new("L", self.SIZE, 255),
                                    ring=False, rebuilt=True, props=props).image).astype(int)
        for box in ((300, 360, 20, 80), (100, 150, 60, 63), (400, 500, 250, 256)):
            self.assertLessEqual(int(np.abs(out[box[0]:box[1], box[2]:box[3]] - 128).max()), 1, box)
        self.assertEqual(out[300, 340].tolist(), [35, 35, 45], "the prop keeps the original's pixels")
        self.assertEqual(out[250, 150].tolist(), [200, 40, 50], "the new skirt as drawn")

    def coat_over_the_prop(self):
        """The edit drew a coat wider than the old dress, in front of the prop's left part, and left the rest of the prop
        as it was (a little reddish)."""
        drawn = self.drawing(ground=self.GROUND)
        drawn.paste((225, 215, 195), (110, 200, 330, 500))
        drawn.paste((60, 35, 45), (330, 120, 380, 520))
        figure = Image.new("L", self.SIZE, 0)
        figure.paste(255, (100, 60, 330, 520))
        return drawn, figure

    def test_a_prop_reaches_the_new_figures_outline_where_the_figure_is_wider_than_the_old_one(self):
        from aigc_engine.paste_back import kept_props

        drawn, figure = self.coat_over_the_prop()
        people = Image.new("L", self.SIZE, 0)
        people.paste(255, (100, 60, 330, 520))
        before = kept_props(people, self.still(), drawn)
        props = np.asarray(kept_props(people, self.still(), drawn, self.people(), figure)) > 127
        self.assertFalse(np.asarray(before)[300, 335:340].any() > 127, "before: a band of 8 px beside the figure")
        self.assertTrue(props[300, 334:375].all(), "now right up to the new figure's outline")
        self.assertFalse(props[300, 100:327].any(), "never the figure itself")

    def test_a_prop_drawn_a_few_pixels_off_is_the_originals_up_to_the_figure_so_that_no_step_shows(self):
        from aigc_engine.paste_back import in_front, kept_props

        still = self.still()
        still.paste((0, 200, 220), (326, 300, 346, 520))  # a glow bar down the prop's left edge, its top at 300
        drawn = self.drawing(ground=self.GROUND)
        drawn.paste((0, 200, 220), (326, 303, 346, 520))  # the edit draws it 3 px lower
        figure = Image.new("L", self.SIZE, 0)
        figure.paste(255, (100, 60, 322, 520))
        people = Image.new("L", self.SIZE, 0)
        people.paste(255, (100, 60, 322, 520))
        old = Image.new("L", self.SIZE, 0)
        old.paste(255, (100, 60, 322, 520))  # the old figure reached as far, its outline close to the prop's
        props = np.asarray(kept_props(people, still, drawn, old, figure)) > 127
        # the prop is the original's right up to the figure's outline, not a band short of it, so that the bar's two
        # tops are not met side by side
        self.assertTrue(props[310, 326:360].all())
        self.assertFalse(props[310, 100:320].any(), "never the figure itself")
        # a prop drawn off is no figure in front of it
        patch = in_front(still, drawn, figure, Image.fromarray(props.astype(np.uint8) * 255))
        self.assertFalse((patch[298:306, 326:346] > 0).any())

    def test_the_new_figure_in_front_of_a_prop_is_taken_not_the_props_original(self):
        from aigc_engine.paste_back import in_front, kept_props

        still = self.still()
        drawn, figure = self.coat_over_the_prop()
        props = Image.new("L", self.SIZE, 0)
        props.paste(255, (300, 120, 380, 520))  # the old prop, the part behind the new coat too
        front = in_front(still, drawn, figure, props)
        self.assertEqual(float(front[300, 315]), 1.0, "the coat over the prop's left part")
        self.assertEqual(float(front[300, 350]), 0.0, "the prop redrawn a little reddish")
        self.assertEqual(float(front[300, 200]), 0.0, "not a prop there")
        out = np.asarray(paste_back(still, drawn, None, None, None, as_drawn=Image.new("L", self.SIZE, 255), ring=False,
                                    rebuilt=True, props=props, front=figure).image).astype(int)
        self.assertLessEqual(int(np.abs(out[300, 312] - np.array([225, 215, 195])).max()), 1, "the coat as drawn")
        self.assertEqual(out[300, 350].tolist(), [35, 35, 45], "the prop beside it keeps the original's pixels")
        # without the figure the original's prop pixels lie over the coat
        old = np.asarray(paste_back(still, drawn, None, None, None, as_drawn=Image.new("L", self.SIZE, 255), ring=False,
                                    rebuilt=True, props=props).image).astype(int)
        self.assertEqual(old[300, 312].tolist(), [35, 35, 45])
        # the coat is whole up to its outline: no stripe of the original's prop inside it, nor a tint along it
        self.assertLessEqual(int(np.abs(out[300:310, 303:327] - np.array([225, 215, 195])).max()), 3)

    def test_a_prop_the_edit_shows_again_is_not_cut_where_it_meets_the_figure_without_differing(self):
        from aigc_engine.paste_back import in_front

        still = self.still()
        drawn = self.drawing(ground=self.GROUND)  # the prop a little reddish, the figure beside it
        figure = Image.new("L", self.SIZE, 0)
        figure.paste(255, (100, 60, 296, 520))
        props = Image.new("L", self.SIZE, 0)
        props.paste(255, (300, 120, 380, 520))
        self.assertFalse(in_front(still, drawn, figure, props).any())

    def test_a_piece_of_a_prop_cut_off_by_the_old_figure_is_a_prop_too(self):
        # A case's corner showing beside a leg: too narrow to count within PROP_BAND of the people, and cut off from the
        # rest of the case by them.
        from aigc_engine.paste_back import kept_props

        still = self.still()
        still.paste((35, 35, 45), (245, 440, 256, 485))
        drawn = self.drawing(ground=self.GROUND)
        drawn.paste((35, 35, 45), (245, 440, 256, 485))
        props = np.asarray(kept_props(self.people(), still, drawn)) > 127
        self.assertTrue(props[450:480, 248:253].all(), "the piece of the case")
        wing = still.copy()
        wing.paste((200, 60, 60), (245, 440, 256, 485))  # not the case's colour: no part of it
        drawn.paste((200, 60, 60), (245, 440, 256, 485))
        self.assertFalse((np.asarray(kept_props(self.people(), wing, drawn)) > 127)[450:480, 248:253].any())

    def test_a_prop_drawn_beyond_the_originals_corner_is_ground_even_where_the_old_figure_stood(self):
        from aigc_engine.paste_back import prop_trimmed

        original = Image.new("RGB", self.SIZE, self.GROUND)
        original.paste((35, 35, 45), (60, 100, 200, 300))  # the prop ends at y 300
        edited = Image.new("RGB", self.SIZE, self.GROUND)
        edited.paste((35, 35, 45), (60, 100, 200, 340))  # drawn 40 px lower
        props = Image.new("L", self.SIZE, 0)
        props.paste(255, (60, 100, 200, 300))
        old = Image.new("L", self.SIZE, 0)
        old.paste(255, (150, 280, 260, 520))  # the old figure stood here, over the prop's right part
        out = np.asarray(prop_trimmed(original, edited, props, old)).astype(int)
        self.assertLessEqual(int(np.abs(out[306:318, 70:130] - 128).max()), 2, "the sliver below the original's edge")
        self.assertLessEqual(int(np.abs(out[310:335, 150:200] - 128).max()), 2, "below the lowest edge, where the old figure stood")
        rim = edited.copy()
        rim.paste((35, 35, 45), (56, 150, 60, 250))  # beside it a rim a few pixels wide is an outline drawn a little off
        out = np.asarray(prop_trimmed(original, rim, props, old)).astype(int)
        self.assertEqual(out[200, 58].tolist(), [35, 35, 45])
        wide = edited.copy()
        wide.paste((35, 35, 45), (40, 150, 60, 250))  # a strip as wide as a prop's edge is ground
        out = np.asarray(prop_trimmed(original, wide, props, old)).astype(int)
        self.assertLessEqual(int(np.abs(out[160:240, 42:56] - 128).max()), 2)
        self.assertEqual(out[200, 100].tolist(), [35, 35, 45], "the prop itself")
        figure = Image.new("L", self.SIZE, 0)
        figure.paste(255, (60, 300, 130, 345))  # the new figure's boot there
        out = np.asarray(prop_trimmed(original, edited, props, old, figure)).astype(int)
        self.assertEqual(out[310, 90].tolist(), [35, 35, 45], "the new figure is not ground")

    def test_a_thin_strip_of_the_edits_prop_over_the_originals_ground_inside_the_grown_props_mask_is_ground(self):
        from aigc_engine.paste_back import prop_trimmed

        original = Image.new("RGB", self.SIZE, self.GROUND)
        original.paste((35, 35, 45), (60, 100, 200, 300))
        edited = original.copy()
        edited.paste((35, 35, 45), (60, 300, 200, 306))  # drawn 6 px lower: a strip thinner than an outline's width
        props = Image.new("L", self.SIZE, 0)
        props.paste(255, (56, 96, 204, 312))  # the props' mask is grown past the original's edge
        out = np.asarray(prop_trimmed(original, edited, props)).astype(int)
        self.assertLessEqual(int(np.abs(out[301:307, 70:190] - 128).max()), 2)
        self.assertEqual(out[200, 100].tolist(), [35, 35, 45], "the prop itself")

    def test_the_edits_prop_beside_a_small_kept_piece_is_moved_to_meet_its_edges_and_nothing_else_is(self):
        from aigc_engine.paste_back import prop_continued

        original = Image.new("RGB", self.SIZE, self.GROUND)
        original.paste((40, 40, 50), (60, 100, 340, 400))
        for y in range(110, 400, 20):
            original.paste((200, 200, 210), (60, y, 340, y + 3))  # panel lines
        for x in range(70, 340, 30):
            original.paste((200, 200, 210), (x, 100, x + 3, 400))
        edited = Image.new("RGB", self.SIZE, self.GROUND)
        edited.paste(original.crop((60, 100, 340, 400)), (60, 104))  # drawn 4 px lower
        props = Image.new("L", self.SIZE, 0)
        props.paste(255, (60, 300, 80, 400))  # a small piece, a corner of the prop
        out = np.asarray(prop_continued(original, edited, props)).astype(int)
        want = np.asarray(original).astype(int)
        was = np.asarray(edited).astype(int)
        beside = (slice(300, 390), slice(80, 87))
        self.assertLess(np.abs(out[beside] - want[beside]).mean(), 0.6 * np.abs(was[beside] - want[beside]).mean())
        far = (slice(130, 380), slice(200, 330))
        self.assertTrue((out[far] == was[far]).all(), "far from the piece")
        big = Image.new("L", self.SIZE, 0)
        big.paste(255, (60, 100, 330, 400))  # not a piece: the edit is left as drawn
        self.assertIs(prop_continued(original, edited, big), edited)

    def test_the_edits_prop_is_moved_to_the_originals_colour_along_the_join_only(self):
        from aigc_engine.paste_back import matched_to_props

        original = Image.new("RGB", self.SIZE, self.GROUND)
        original.paste((40, 40, 40), (100, 100, 300, 300))
        edited = Image.new("RGB", self.SIZE, self.GROUND)
        edited.paste((52, 40, 40), (100, 100, 300, 300))  # the same prop, a little redder
        props = Image.new("L", self.SIZE, 0)
        props.paste(255, (100, 100, 200, 300))
        out = np.asarray(matched_to_props(original, edited, props)).astype(int)
        self.assertLessEqual(abs(int(out[200, 202, 0]) - 40), 3, "beside the join")
        self.assertEqual(out[200, 290].tolist(), [52, 40, 40], "far from it")
        self.assertEqual(out[50, 202].tolist(), [128, 128, 128], "the ground")
        self.assertEqual(out[200, 150].tolist(), [52, 40, 40], "inside the props the original is used by the mask anyway")

    def test_ground_the_figure_encloses_is_set_to_the_originals_colour_but_a_tinted_garment_is_not(self):
        from aigc_engine.paste_back import ground_flattened

        original = Image.new("RGB", self.SIZE, self.GROUND)
        original.paste((90, 60, 120), (100, 200, 300, 400))  # the old cloak
        edited = Image.new("RGB", self.SIZE, self.GROUND)
        edited.paste((230, 230, 235), (60, 150, 340, 450))  # new clothes round two openings
        edited.paste((142, 144, 144), (90, 180, 180, 280))  # the edit's ground where the cloak was: a lighter grey
        edited.paste((136, 124, 146), (200, 300, 300, 400))  # a lilac scarf, about as light as the ground
        edited.paste((127, 109, 116), (20, 500, 60, 590))  # a pale reddish scarf end hanging against the ground
        edited.paste((140, 142, 142), (120, 330, 125, 336))  # a small grey detail in the clothes, where the cloak was
        out = np.asarray(ground_flattened(original, edited)).astype(int)
        self.assertLessEqual(int(np.abs(out[200:260, 100:170] - 128).max()), 1, "the ghost ground")
        self.assertEqual(out[350, 250].tolist(), [136, 124, 146], "the scarf as drawn")
        self.assertEqual(out[540, 40].tolist(), [127, 109, 116], "a scarf end against the ground as drawn")
        self.assertEqual(out[332, 122].tolist(), [140, 142, 142], "a detail as drawn")
        self.assertEqual(out[160, 70].tolist(), [230, 230, 235], "the figure as drawn")

    def test_on_a_key_colour_a_shade_of_it_is_ground_and_a_tint_is_not(self):
        from aigc_engine.paste_back import ground_flattened

        key = (0, 177, 64)
        original = Image.new("RGB", self.SIZE, key)
        original.paste((90, 60, 120), (100, 200, 300, 400))  # the old cloak
        edited = Image.new("RGB", self.SIZE, key)
        edited.paste((230, 230, 235), (60, 150, 340, 450))  # new clothes round two openings
        edited.paste((0, 163, 59), (90, 180, 180, 280))  # the edit's ground where the cloak was: a darker key
        edited.paste((14, 170, 80), (200, 300, 300, 400))  # a pale tinted garment, about as far from the ground
        out = np.asarray(ground_flattened(original, edited)).astype(int)
        self.assertLessEqual(int(np.abs(out[200:260, 100:170] - key).max()), 1, "the ghost ground")
        self.assertEqual(out[350, 250].tolist(), [14, 170, 80], "the garment as drawn")
        self.assertEqual(out[160, 70].tolist(), [230, 230, 235], "the figure as drawn")

    def test_without_rebuilt_the_old_dress_leaves_a_line_of_its_outline(self):
        from aigc_engine.paste_back import ground_matched

        still = self.still()
        drawn = ground_matched(still, self.drawing())
        result = paste_back(still, drawn, None, self.people(), self.people(), as_drawn=self.people(), ring=False).image
        out = np.asarray(result).astype(int)
        self.assertGreater(int(np.abs(out[400, 94:106] - 128).max()), 8)

    def test_what_the_edit_took_out_of_the_figure_is_told_from_a_prop_drawn_a_little_off(self):
        from aigc_engine.paste_back import erased_parts

        still = self.still()
        still.paste((200, 190, 170), (30, 300, 36, 480))  # a tail of hair beyond the dress, which the edit cut off
        drawn = self.drawing(ground=self.GROUND)
        drawn.paste(self.GROUND, (296, 118, 384, 524))
        drawn.paste((60, 35, 45), (304, 124, 384, 524))  # the prop, drawn eight pixels over and down
        gone = np.asarray(erased_parts(still, drawn)) > 127
        self.assertTrue(gone[300:480, 30:36].all(), "the tail")
        self.assertFalse(gone[130:520, 310:380].any(), "the prop")

    def test_the_tail_of_hair_the_edit_cut_off_is_ground_in_the_pasted_picture(self):
        from aigc_engine.paste_back import erased_parts
        from PIL import ImageChops

        still = self.still()
        still.paste((200, 190, 170), (30, 300, 36, 480))
        drawn = self.drawing(ground=self.GROUND)
        people = ImageChops.lighter(self.people(), erased_parts(still, drawn))
        out = np.asarray(paste_back(still, drawn, None, people, people, as_drawn=people, ring=False,
                                    rebuilt=True).image).astype(int)
        self.assertLessEqual(int(np.abs(out[320:460, 30:36] - 128).max()), 2)


class OriginalBackTest(unittest.TestCase):
    """A character on a flat colour whose outfit was drawn again: what the edit did not really change is the original's."""

    GROUND = (128, 128, 128)
    HAIR = (200, 160, 170)
    RIBBON = (30, 170, 210)

    def drawing(self, shift=0, softer=False, garment=(60, 50, 90), ribbon=None, face_shut=False):
        from PIL import ImageDraw

        image = Image.new("RGB", (480, 640), self.GROUND)
        draw = ImageDraw.Draw(image)
        draw.rectangle((100, 100, 220, 420), fill=self.HAIR, outline=(40, 30, 30), width=3)  # hair
        for x in (130, 160, 190):  # locks
            draw.line((x, 110, x, 410), fill=(150, 100, 120), width=3)
        draw.line((99, 120, 84, 400), fill=(210, 200, 190), width=1)  # a thin strand
        draw.rectangle((90, 70, 230, 99), fill=(235, 230, 235), outline=(40, 30, 30), width=2)  # a headdress
        draw.rectangle((96, 150, 106, 240), fill=ribbon or self.RIBBON)  # a ribbon
        draw.rectangle((130, 250, 190, 310), fill=(250, 235, 225))  # a face
        draw.line((140, 280, 180, 280), fill=(120, 40, 40) if face_shut else (250, 235, 225), width=3)
        draw.rectangle((230, 150, 400, 500), fill=garment, outline=(40, 30, 30), width=3)  # clothes
        draw.rectangle((140 + shift, 450, 215 + shift, 600), fill=(30, 30, 40))  # a held weapon
        if softer:
            image = image.filter(ImageFilter.GaussianBlur(2))
        return image

    def region(self, box):
        from PIL import ImageDraw

        mask = Image.new("L", (480, 640), 0)
        ImageDraw.Draw(mask).rectangle(box, fill=255)
        return mask

    def redraw(self, **kwargs):
        return self.drawing(softer=True, **kwargs)

    def test_what_the_edit_left_as_it_was_is_the_originals_with_its_neighbours(self):
        original = self.drawing(garment=(240, 240, 240))
        pasted = self.redraw(shift=2)
        result, taken = original_back(original, pasted)
        out, was = np.asarray(result).astype(int), np.asarray(original).astype(int)
        # hair, a lock, the thin strand, the headdress and the ribbon against it: pixel for pixel the original's
        for box in ((120, 200, 215, 300), (84, 200, 98, 300), (100, 72, 228, 98), (98, 155, 104, 235), (108, 110, 128, 140),
                    (92, 101, 99, 149)):
            x0, y0, x1, y1 = box
            self.assertEqual(int(np.abs(out[y0:y1, x0:x1] - was[y0:y1, x0:x1]).max()), 0, box)
        self.assertGreater(np.asarray(taken)[250, 130], 250)

    def test_a_new_garment_and_its_margin_stay_as_drawn(self):
        original = self.drawing(garment=(240, 240, 240))
        pasted = self.redraw(shift=2)
        result, taken = original_back(original, pasted)
        self.assertEqual(np.asarray(result)[300, 300].tolist(), np.asarray(pasted)[300, 300].tolist())
        self.assertEqual(np.asarray(taken)[250, 231], 0)
        self.assertEqual(np.asarray(result)[250, 231].tolist(), np.asarray(pasted)[250, 231].tolist())
        self.assertEqual(np.asarray(taken)[300:480, 240:390].max(), 0)

    def test_a_ribbon_drawn_another_colour_stays_whole_and_the_hair_beside_it_is_the_originals(self):
        original = self.drawing(garment=(240, 240, 240))
        pasted = self.redraw(shift=2, ribbon=(210, 30, 40))
        result, taken = original_back(original, pasted)
        out = np.asarray(result).astype(int)
        self.assertEqual(np.asarray(taken)[160:230, 101].max(), 0)
        self.assertLess(int(np.abs(out[160:230, 101] - np.asarray(pasted).astype(int)[160:230, 101]).max()), 1)
        self.assertEqual(int(np.abs(out[200:300, 150:160] - np.asarray(original).astype(int)[200:300, 150:160]).max()), 0)

    def test_a_weapon_drawn_a_few_pixels_off_is_the_originals_whole(self):
        original = self.drawing(garment=(240, 240, 240))
        pasted = self.redraw(shift=2)
        result, taken = original_back(original, pasted)
        self.assertEqual(int(np.abs(np.asarray(result).astype(int) - np.asarray(original).astype(int))[440:610, 120:225].max()), 0)

    def test_a_weapon_drawn_far_off_is_the_edits_whole_with_no_strip_of_the_original(self):
        original = self.drawing(garment=(240, 240, 240))
        pasted = self.redraw(shift=24)
        result, taken = original_back(original, pasted)
        out = np.asarray(result).astype(int)
        self.assertEqual(np.asarray(taken)[470:570, 140:240].max(), 0)
        self.assertEqual(int(np.abs(out[470:570, 140:240] - np.asarray(pasted).astype(int)[470:570, 140:240]).max()), 0)

    def test_the_old_clothes_place_needs_a_closer_match_than_the_rest(self):
        original = self.drawing(garment=(240, 240, 240))
        pasted = self.redraw(garment=(222, 222, 222))
        clothes, hair = self.region((230, 150, 400, 500)), self.region((100, 100, 220, 420))
        was = np.asarray(original_back(original, pasted)[0]).astype(int)
        now = np.asarray(original_back(original, pasted, None, clothes, hair)[0]).astype(int)
        self.assertEqual(int(np.abs(was[300:480, 240:390] - np.asarray(original).astype(int)[300:480, 240:390]).max()), 0)
        self.assertEqual(int(np.abs(now[300:480, 240:390] - np.asarray(pasted).astype(int)[300:480, 240:390]).max()), 0)

    def test_a_face_is_the_originals_unless_the_edit_changed_it_and_then_whole(self):
        original = self.drawing(garment=(240, 240, 240))
        face = self.region((130, 250, 190, 310))
        was = np.asarray(original).astype(int)
        same = np.asarray(original_back(original, self.redraw(), face)[0]).astype(int)
        self.assertEqual(int(np.abs(same[250:310, 130:190] - was[250:310, 130:190]).max()), 0)
        pasted = self.redraw(face_shut=True)
        shut = np.asarray(original_back(original, pasted, face)[0]).astype(int)
        self.assertEqual(int(np.abs(shut[250:310, 130:190] - np.asarray(pasted).astype(int)[250:310, 130:190]).max()), 0)

    def test_a_picture_the_edit_left_alone_is_the_originals(self):
        original = self.drawing(garment=(240, 240, 240))
        result, taken = original_back(original, original.filter(ImageFilter.GaussianBlur(2)))
        self.assertEqual(result.tobytes(), original.tobytes())
        self.assertEqual(np.asarray(taken).min(), 255)

    def test_an_outline_drawn_aside_and_back_joins_the_original_with_no_step(self):
        # a wing's edge, which the edit drew in place at the top and then aside and back again: where it lies furthest
        # aside it is a change; around that it is the edit's up to where the two edges nearly meet
        def wing(drift):
            a = np.full((1000, 1600, 3), 128, np.uint8)
            for y in range(60, 960):
                x = 400 + 0.6 * (y - 60) + drift(y)
                a[y, int(round(x - 8)):int(round(x + 8))] = (30, 30, 40)
            return Image.fromarray(a)

        original = wing(lambda y: 0)
        pasted = wing(lambda y: 0 if y < 300 else 16 * (0.5 - 0.5 * np.cos(2 * np.pi * (y - 300) / 300)))
        out = np.asarray(original_back(original, pasted)[0]).astype(int)
        self.assertEqual(int(np.abs(out[80:280] - np.asarray(original).astype(int)[80:280]).max()), 0, "in place")
        dark = [np.nonzero(out[y].max(-1) < 80)[0] for y in range(80, 940)]
        for side in (np.array([d.min() for d in dark]), np.array([d.max() for d in dark])):
            self.assertLessEqual(int(np.abs(np.diff(side)).max()), 2 * SAME_THIN, "no step along it")
