"""Reference zones: the weights by place and the picture the detail pass copies from."""

import unittest

import numpy as np
from PIL import Image


class ReferenceZonesTest(unittest.TestCase):
    def setUp(self):
        try:
            import mlx.core  # noqa: F401
        except ImportError:
            self.skipTest("MLX is not installed")

    def test_a_zone_weighs_its_tokens_down_and_partly_covered_ones_by_their_share(self):
        from aigc_engine.moss_edit_inputs import zone_bias
        from aigc_engine.moss_reference import ZONE_WEIGHT

        mask = Image.new("L", (64, 32), 0)
        mask.paste(255, (0, 0, 24, 32))  # the first token column whole, half of the second
        bias = zone_bias(mask, (4, 2)).reshape(2, 4)
        np.testing.assert_allclose(bias[:, 0], np.log(ZONE_WEIGHT), rtol=1e-5)
        np.testing.assert_allclose(bias[:, 1], np.log(1 - 0.5 * (1 - ZONE_WEIGHT)), rtol=1e-2)
        np.testing.assert_allclose(bias[:, 2:], 0.0, atol=1e-6)

    def test_the_view_grid_follows_the_reference_shape(self):
        from aigc_engine.moss_edit_inputs import view_grid

        self.assertEqual(view_grid(24 * 16, (300, 200)), (24, 16))
        self.assertEqual(view_grid(24 * 16, (200, 300)), (16, 24))

    def test_ground_is_painted_the_corner_colour_over_the_given_picture(self):
        from aigc_engine.moss_edit_inputs import zone_picture
        from aigc_engine.moss_reference import ReferenceZones

        reference = Image.new("RGB", (40, 20), (0, 200, 0))
        reference.paste((250, 250, 250), (10, 5, 30, 15))
        picture = Image.new("RGB", (40, 20), (10, 20, 30))
        ground = Image.new("L", (40, 20), 0)
        ground.paste(255, (0, 0, 20, 20))
        shown = zone_picture(reference, ReferenceZones(ground=ground, picture=picture), (40, 20))
        self.assertEqual(shown.getpixel((5, 10)), (0, 200, 0))
        self.assertEqual(shown.getpixel((35, 10)), (10, 20, 30))
        self.assertEqual(zone_picture(reference, ReferenceZones(), (40, 20)).getpixel((15, 10)), (250, 250, 250))

    def test_the_outfit_splits_by_what_is_behind_it(self):
        from aigc_engine.outfit_zones import PHRASES, outfit_zones

        high, wide = 200, 160
        still = np.zeros((high, wide, 3), np.uint8)
        still[:] = (0, 200, 0)
        figure = np.zeros((high, wide), bool)
        figure[20:180, 60:100] = True     # the body
        figure[60:180, 20:60] = True      # a cape hanging over the ground, left
        figure[60:180, 100:140] = True    # the outfit over a prop, right
        still[figure] = (240, 240, 240)
        still[20:40, 60:100] = (200, 150, 120)
        parts = {phrase: np.zeros((high, wide), bool) for phrase in PHRASES}
        parts["person"] = figure
        parts["head"][20:40, 60:100] = True
        parts["torso"][40:110, 64:96] = True
        parts["leg"][110:180, 64:96] = True
        behind = np.zeros((high, wide, 4), np.uint8)
        behind[50:190, 100:150] = (30, 30, 90, 255)
        zones, shares = outfit_zones(Image.fromarray(still), parts, Image.fromarray(behind, "RGBA"))
        hidden, ground = np.asarray(zones.hidden) > 0, np.asarray(zones.ground) > 0
        self.assertTrue(hidden[100, 80] and not hidden[30, 80])          # the body's outfit, not the head
        self.assertTrue(ground[120, 30] and not ground[120, 80])        # the cape is ground
        self.assertEqual(zones.picture.getpixel((125, 120)), (30, 30, 90))  # the prop's own pixels behind the outfit
        self.assertEqual(zones.picture.getpixel((80, 100)), (240, 240, 240))  # the hidden part keeps its pixels
        self.assertGreater(shares["known"], 0)
        self.assertIsNone(outfit_zones(Image.fromarray(still), {p: np.zeros((high, wide), bool) for p in PHRASES}))

    def test_the_body_is_drawn_from_keypoints(self):
        from aigc_engine.body_outline import outline

        points = np.zeros((17, 2), np.float32)
        scores = np.zeros(17, np.float32)
        for index, point in {5: (130, 100), 6: (70, 100), 7: (150, 160), 9: (150, 220), 11: (115, 220), 12: (85, 220),
                             13: (118, 300), 14: (82, 300), 15: (120, 380), 16: (80, 380)}.items():
            points[index], scores[index] = point, 0.9
        hands = np.zeros((420, 200), bool)
        hands[236:246, 166:176] = True   # the hand, a little off the wrist
        feet = np.zeros((420, 200), bool)
        feet[400:410, 116:126] = True
        body = outline((420, 200), points, scores, hands, feet)
        self.assertTrue(body[160, 100] and body[160, 150] and body[340, 119])  # trunk, elbow, calf
        self.assertTrue(body[232, 164])                                         # the forearm goes to the hand
        self.assertTrue(body[395, 120])                                         # the leg goes on to the foot
        self.assertFalse(body[160, 30] or body[340, 100] or body[160, 82 - 30])  # beside the trunk, between the legs
        self.assertFalse(body[395, 80])                                         # no foot found by the other ankle
        scores[5] = 0.1
        self.assertIsNone(outline((420, 200), points, scores))                  # no shoulder: no outline

    def test_a_limb_reaches_its_hand_and_its_foot_and_no_other(self):
        from aigc_engine.body_outline import near, outline, scale_of, trunk_length

        points = np.zeros((17, 2), np.float32)
        scores = np.zeros(17, np.float32)
        for index, point in {5: (130, 100), 6: (70, 100), 9: (150, 220), 11: (115, 220), 12: (85, 220),
                             13: (118, 300), 14: (82, 300), 15: (112, 380), 16: (88, 380)}.items():
            points[index], scores[index] = point, 0.9
        feet = np.zeros((420, 200), bool)
        feet[395:405, 108:118] = True   # one foot found, between two ankles close to each other
        blobs, _ = near(feet, [points[15], points[16]], 60, alone=True)
        self.assertEqual([blob is not None for blob in blobs], [True, False])  # the nearer ankle has it
        body = outline((420, 200), points.tolist(), scores.tolist(), None, feet)
        self.assertTrue(body[160, 140])   # the elbow is not found: the arm still runs from shoulder to wrist
        self.assertIsNotNone(scale_of(points, scores))
        scores[5] = float("nan")
        self.assertIsNone(trunk_length(points, scores))  # a NaN is no keypoint

    def test_a_figure_seen_from_the_side_keeps_a_trunk(self):
        from aigc_engine.body_outline import outline

        points = np.zeros((17, 2), np.float32)
        scores = np.zeros(17, np.float32)
        for index, point in {5: (102, 100), 6: (98, 104), 11: (101, 220), 12: (99, 222)}.items():
            points[index], scores[index] = point, 0.9
        body = outline((300, 200), points, scores)
        self.assertGreater(int(body[160].sum()), 30)   # as deep as a body, not a line
        self.assertFalse(body[160, 20] or body[160, 180])

    def test_layers_that_are_not_the_figure_tell_what_is_behind(self):
        from aigc_engine.outfit_zones import behind_of

        def layer(box, colour):
            picture = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
            picture.paste(colour, box)
            return picture

        prop = layer((50, 10, 90, 90), (20, 20, 20, 255))      # half behind the figure
        body = layer((30, 20, 70, 95), (200, 180, 160, 255))
        face = layer((40, 20, 60, 40), (250, 220, 200, 255))   # all of it on the figure
        person = np.zeros((100, 100), bool)
        person[20:95, 30:70] = True
        behind = behind_of([prop, body, face], person)
        self.assertEqual(behind.getpixel((60, 50)), (20, 20, 20, 255))   # the prop whole, also under the body
        self.assertEqual(behind.getpixel((35, 50))[3], 0)                # nothing of the figure's own
        self.assertIsNone(behind_of([body, face], person))
        hidden = layer((45, 45, 55, 55), (0, 0, 255, 255))               # shows nowhere: not known to be a prop
        self.assertIsNone(behind_of([hidden, body, face], person))

    def test_keypoints_are_read_back_into_the_picture(self):
        from aigc_engine.pose import HEIGHT, WIDTH, cut, decode, person_box

        person = np.zeros((400, 300), bool)
        person[50:350, 100:200] = True
        person[5:8, 290:293] = True   # a speck far away
        self.assertEqual(person_box(person), (100.0, 50.0, 200.0, 350.0))
        centre, size = cut((100, 50, 200, 350))
        self.assertEqual((float(size[0]), float(size[1])), (281.25, 375.0))   # widened, then to the input's shape
        simcc_x, simcc_y = np.zeros((1, 17, WIDTH * 2), np.float32), np.zeros((1, 17, HEIGHT * 2), np.float32)
        simcc_x[0, :, WIDTH], simcc_y[0, :, HEIGHT] = 0.8, 0.6   # every keypoint at the middle of the input
        spots, scores = decode(simcc_x, simcc_y, centre, size)
        np.testing.assert_allclose(spots[3], (150, 200), atol=0.01)
        np.testing.assert_allclose(scores, 0.7, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
