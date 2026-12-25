import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aigc_engine.reshape import LIMIT, reshape, reshape_each

# A standing person: head from row 40, neck at 80, hips at 160, feet at 280, on a 200 x 320 picture.
JOINTS = {"neck_1_joint": [100, 80], "left_upLeg_joint": [90, 160], "right_upLeg_joint": [110, 160],
          "left_foot_joint": [90, 276], "right_foot_joint": [110, 280]}


def picture():
    image = Image.new("RGB", (200, 320), (30, 90, 30))
    image.paste((200, 40, 40), (80, 40, 120, 80))  # head
    image.paste((40, 40, 200), (70, 80, 130, 280))  # body
    mask = Image.new("L", image.size, 0)
    mask.paste(255, (70, 40, 130, 280))
    return image, mask


def rows_of(image, colour):
    pixels = np.asarray(image)
    rows = np.where((np.abs(pixels[:, 100].astype(int) - colour).sum(axis=1) < 30))[0]
    return rows.min(), rows.max()


class ReshapeTest(unittest.TestCase):
    def test_taller_moves_the_head_up_and_keeps_the_feet(self):
        result = reshape(*picture(), JOINTS, 0.1)
        self.assertIsNone(result.bare)
        top, bottom = rows_of(result.image, (200, 40, 40))
        self.assertAlmostEqual(top, 40 - 24, delta=2)  # 10% of 240 px
        self.assertAlmostEqual(bottom - top, 39, delta=3)  # the head keeps its size
        self.assertAlmostEqual(rows_of(result.image, (40, 40, 200))[1], 279, delta=1)

    def test_shorter_fills_where_the_head_was_and_returns_that_band(self):
        result = reshape(*picture(), JOINTS, -0.1)
        top, _ = rows_of(result.image, (200, 40, 40))
        self.assertAlmostEqual(top, 40 + 24, delta=2)
        for row in (45, 60):  # the old head leaves no trace in the fill
            for got, want in zip(result.image.getpixel((100, row)), (30, 90, 30)):
                self.assertAlmostEqual(got, want, delta=3)
        bare = np.asarray(result.bare)
        self.assertEqual(bare[45, 100], 255)
        self.assertEqual(bare[200, 100], 0)
        self.assertEqual(bare[10, 10], 0)

    def test_a_given_fill_fills_the_whole_old_person_and_taller_does_not_ask_for_it(self):
        asked = []

        def fill(pixels, mask):
            asked.append(mask.copy())
            out = pixels.copy()
            out[mask > 0] = (250, 250, 0)
            return out

        result = reshape(*picture(), JOINTS, -0.1, fill=fill)
        self.assertEqual(len(asked), 1)
        self.assertGreater(asked[0][45, 100], 0)  # the old head
        self.assertGreater(asked[0][250, 100], 0)  # and the rest of the old person
        self.assertEqual(asked[0][10, 10], 0)
        self.assertEqual(result.image.getpixel((100, 45)), (250, 250, 0))
        reshape(*picture(), JOINTS, 0.1, fill=fill)
        self.assertEqual(len(asked), 1)

    def test_a_halo_over_the_head_moves_with_it_and_a_lamp_aside_stays(self):
        image, mask = picture()
        image.paste((240, 220, 60), (85, 20, 115, 30))  # halo over the head
        image.paste((250, 250, 250), (170, 20, 190, 40))  # a lamp, not over the head
        pieces = Image.new("L", image.size, 0)
        pieces.paste(255, (85, 20, 115, 30))
        pieces.paste(255, (170, 20, 190, 40))
        result = reshape(image, mask, JOINTS, -0.1, pieces=[pieces]).image
        self.assertAlmostEqual(rows_of(result, (240, 220, 60))[0], 20 + 24, delta=2, msg="the halo moves down")
        self.assertEqual(result.getpixel((180, 30)), (250, 250, 250), "the lamp stays")
        self.assertAlmostEqual(rows_of(result, (200, 40, 40))[0], 40 + 24, delta=2, msg="the change is the person's")

    def test_a_smaller_chest_pulls_in_below_the_shoulders_and_leaves_the_rest(self):
        image = Image.new("RGB", (200, 320), (30, 90, 30))
        image.paste((40, 40, 200), (60, 110, 140, 170))  # the chest, below shoulders at row 80, 60 px apart
        joints = dict(JOINTS, left_shoulder_1_joint=[130, 80], right_shoulder_1_joint=[70, 80])
        result = reshape(image, Image.new("L", image.size, 0), joints, 0, chest=3)
        self.assertIsNone(result.bare)
        pixels = np.asarray(result.image).astype(int)
        blue = lambda row: np.where(np.abs(pixels[row] - (40, 40, 200)).sum(axis=1) < 60)[0]
        self.assertGreater(blue(113).min(), 60, "the chest's sides come in")
        self.assertEqual(pixels[300, 100].tolist(), [30, 90, 30], "far below, nothing moves")
        with self.assertRaises(ValueError):
            reshape(image, Image.new("L", image.size, 0), JOINTS, 0, chest=2)  # no shoulders

    def test_the_body_skin_takes_the_faces_tone_and_the_rest_stays(self):
        image = Image.new("RGB", (200, 320), (30, 90, 30))
        image.paste((230, 190, 170), (80, 40, 120, 80))  # the face
        image.paste((150, 100, 80), (70, 90, 130, 280))  # darker body skin
        face, skin = Image.new("L", image.size, 0), Image.new("L", image.size, 0)
        face.paste(255, (80, 40, 120, 80))
        skin.paste(255, (80, 40, 120, 80))
        skin.paste(255, (70, 90, 130, 280))
        result = reshape(image, Image.new("L", image.size, 0), {}, 0, skin=dict(skin=skin, face=face)).image
        body = np.asarray(result)[200, 100].astype(int)
        self.assertLess(np.abs(body - (230, 190, 170)).max(), 20, "the body takes the face's tone")
        self.assertEqual(result.getpixel((100, 60)), (230, 190, 170), "the face stays")
        self.assertEqual(result.getpixel((10, 10)), (30, 90, 30), "the background stays")
        lighter = reshape(image, Image.new("L", image.size, 0), {}, 0,
                          skin=dict(skin=skin, face=face, match=False, shift=3)).image
        self.assertGreater(sum(lighter.getpixel((100, 200))), sum(image.getpixel((100, 200))))
        self.assertGreater(sum(lighter.getpixel((100, 60))), sum(image.getpixel((100, 60))), "the face goes with it")
        self.assertEqual(lighter.getpixel((10, 10)), (30, 90, 30), "the background stays")
        both = reshape(image, Image.new("L", image.size, 0), {}, 0, skin=dict(skin=skin, face=face, shift=-2)).image
        face_tone, body_tone = both.getpixel((100, 60)), both.getpixel((100, 200))
        self.assertLess(max(abs(a - b) for a, b in zip(face_tone, body_tone)), 20, "one tone, darker")
        self.assertLess(sum(face_tone), sum(image.getpixel((100, 60))))
        with self.assertRaises(ValueError):
            reshape(image, Image.new("L", image.size, 0), {}, 0, skin=dict(skin=face, face=face))

    def test_lighter_skin_leaves_the_dark_wall_beside_it_dark(self):
        # The masks reach two pixels past the arm, as a segmentation drawn smaller and scaled up does.
        image = Image.new("RGB", (320, 400), (28, 24, 22))
        image.paste((225, 190, 170), (140, 40, 180, 80))  # the face
        image.paste((215, 180, 160), (120, 90, 200, 380))  # the body
        face, skin = Image.new("L", image.size, 0), Image.new("L", image.size, 0)
        face.paste(255, (138, 38, 182, 82))
        skin.paste(255, (138, 38, 182, 82))
        skin.paste(255, (118, 90, 202, 380))
        lighter = reshape(image, Image.new("L", image.size, 0), {}, 0,
                          skin=dict(skin=skin, face=face, match=False, shift=5)).image
        self.assertGreater(sum(lighter.getpixel((160, 240))) - sum(image.getpixel((160, 240))), 60, "the skin")
        for x in (117, 118, 119, 200, 201, 202):
            for got, was in zip(lighter.getpixel((x, 240)), (28, 24, 22)):
                self.assertLessEqual(abs(got - was), 3, f"the wall at {x}")

    def test_the_faces_tone_on_the_body_leaves_a_black_strap_and_the_dark_wall_as_they_are(self):
        image = Image.new("RGB", (320, 400), (28, 24, 22))
        image.paste((230, 195, 175), (140, 40, 180, 80))  # the face
        image.paste((155, 115, 95), (120, 90, 200, 380))  # a tanned body
        image.paste((15, 12, 10), (155, 120, 165, 300))  # a black strap down it
        face, skin = Image.new("L", image.size, 0), Image.new("L", image.size, 0)
        face.paste(255, (138, 38, 182, 82))
        skin.paste(255, (138, 38, 182, 82))
        skin.paste(255, (118, 90, 202, 380))  # two pixels past the body, and over the strap
        matched = reshape(image, Image.new("L", image.size, 0), {}, 0, skin=dict(skin=skin, face=face)).image
        self.assertLess(np.abs(np.subtract(matched.getpixel((135, 240)), (230, 195, 175))).max(), 12, "the body")
        for got, was in zip(matched.getpixel((160, 200)), (15, 12, 10)):
            self.assertLessEqual(abs(got - was), 12, "the strap")
        for x in (117, 118, 119, 200, 201, 202):
            for got, was in zip(matched.getpixel((x, 240)), (28, 24, 22)):
                self.assertLessEqual(abs(got - was), 8, f"the wall at {x}")

    def test_darker_skin_leaves_a_white_strap_and_the_white_wall_white(self):
        image = Image.new("RGB", (320, 400), (250, 250, 250))
        image.paste((215, 170, 145), (140, 40, 180, 80))  # the face
        image.paste((215, 170, 145), (120, 90, 200, 380))  # the body
        image.paste((255, 255, 255), (155, 120, 165, 300))  # a white strap down it
        face, skin = Image.new("L", image.size, 0), Image.new("L", image.size, 0)
        face.paste(255, (138, 38, 182, 82))
        skin.paste(255, (138, 38, 182, 82))
        skin.paste(255, (118, 90, 202, 380))
        darker = reshape(image, Image.new("L", image.size, 0), {}, 0,
                         skin=dict(skin=skin, face=face, match=False, shift=-5)).image
        self.assertGreater(sum(image.getpixel((135, 240))) - sum(darker.getpixel((135, 240))), 60, "the skin")
        self.assertEqual(darker.getpixel((160, 200)), (255, 255, 255), "the strap")
        for x in (117, 118, 119, 200, 201, 202):
            for got, was in zip(darker.getpixel((x, 240)), (250, 250, 250)):
                self.assertLessEqual(abs(got - was), 4, f"the wall at {x}")

    def test_what_cannot_be_reshaped_is_refused(self):
        image, mask = picture()
        for joints, scale, mask in ((JOINTS, 0.5, mask), ({"neck_1_joint": [0, 80]}, 0.1, mask),
                                    (dict(JOINTS, neck_1_joint=[100, 200]), 0.1, mask),
                                    (JOINTS, 0.1, Image.new("L", image.size, 0))):
            with self.subTest(joints=joints, scale=scale), self.assertRaises(ValueError):
                reshape(image, mask, joints, scale)

    def test_joints_whose_change_folds_the_body_are_refused(self):
        image, mask = picture()
        joints = dict(JOINTS, left_upLeg_joint=[90, 85], right_upLeg_joint=[110, 85])
        with self.assertRaisesRegex(ValueError, "The person is not standing upright."):
            reshape(image, mask, joints, -LIMIT)

    def test_each_photo_of_a_collage_is_reshaped_by_its_own_person(self):
        backgrounds = [(30, 90, 30), (120, 120, 160), (170, 150, 110)]
        image, mask = Image.new("RGB", (200, 960)), Image.new("L", (200, 960), 0)
        for i, background in enumerate(backgrounds):
            one, its_mask = picture()
            pixels = np.asarray(one).copy()
            pixels[(pixels == (30, 90, 30)).all(axis=2)] = background
            image.paste(Image.fromarray(pixels), (0, 320 * i))
            mask.paste(its_mask, (0, 320 * i))
        # Joints only for the person in the middle photo, as the app finds one standing person.
        joints = {name: [x, y + 320] for name, (x, y) in JOINTS.items()}
        result = reshape_each(image, mask, joints, -0.1)
        for i, background in enumerate(backgrounds):
            panel = result.image.crop((0, 320 * i, 200, 320 * (i + 1)))
            top, _ = rows_of(panel, (200, 40, 40))
            self.assertAlmostEqual(top, 40 + 24, delta=2, msg=f"photo {i}: its own person's 10%")
            self.assertAlmostEqual(rows_of(panel, (40, 40, 200))[1], 279, delta=3, msg=f"photo {i}: feet stay")
            for got, want in zip(panel.getpixel((100, 45)), background):
                self.assertAlmostEqual(got, want, delta=3, msg=f"photo {i}: its own background where the head was")
            self.assertEqual(panel.getpixel((10, 10)), background)
        bare = np.asarray(result.bare)
        self.assertTrue(all(bare[320 * i + 45, 100] == 255 for i in range(3)))
        self.assertEqual(bare[320 * 1 + 200, 100], 0)
        one = reshape_each(*picture(), JOINTS, -0.1)  # one person: as before
        self.assertAlmostEqual(rows_of(one.image, (200, 40, 40))[0], 40 + 24, delta=2)

    def test_people_side_by_side_in_one_photo_each_take_their_own_height(self):
        image = Image.new("RGB", (400, 320), (30, 90, 30))
        mask = Image.new("L", image.size, 0)
        for left, head in ((40, 40), (260, 120)):  # a tall person and a short one, feet on the same floor
            image.paste((200, 40, 40), (left + 10, head, left + 50, head + 40))
            image.paste((40, 40, 200), (left, head + 40, left + 60, 280))
            mask.paste(255, (left, head, left + 60, 280))
        result = reshape_each(image, mask, {}, -0.1).image
        for left, head in ((40, 40), (260, 120)):
            column = np.asarray(result)[:, left + 30].astype(int)
            rows = np.where(np.abs(column - (200, 40, 40)).sum(axis=1) < 30)[0]
            self.assertAlmostEqual(rows.min(), head + 0.1 * (280 - head), delta=2)


if __name__ == "__main__":
    unittest.main()
