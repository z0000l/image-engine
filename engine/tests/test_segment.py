import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aigc_engine.segment import Segmenter


class Predictor:
    """Finds the red in a picture, but coarsely in a large one: as SAM 3, which sees every picture at 1008 square."""

    def __init__(self, coarse=40):
        self.sizes, self.coarse = [], coarse

    def predict(self, image, text_prompt, score_threshold):
        self.sizes.append(image.size)
        red = (np.abs(np.asarray(image).astype(int) - (220, 30, 30)).sum(axis=2) < 30).astype(np.uint8)
        if max(image.size) > 400:  # coarse: blocky outline
            small = Image.fromarray(red * 255).resize((image.width // self.coarse, image.height // self.coarse),
                                                      Image.BOX)
            red = (np.asarray(small.resize(image.size, Image.NEAREST)) > 60).astype(np.uint8)
        return SimpleNamespace(masks=[red], boxes=[])


class SegmentTest(unittest.TestCase):
    def segmenter(self):
        segmenter = Segmenter.__new__(Segmenter)
        segmenter.predictor = Predictor()
        return segmenter

    def test_each_thing_found_in_a_large_picture_is_looked_at_again_closely(self):
        image = Image.new("RGB", (300, 1200), (90, 120, 150))
        for top in (100, 500, 900):  # three people, as in a collage of three photos
            image.paste((220, 30, 30), (120, top, 170, top + 200))
        segmenter = self.segmenter()
        mask = np.asarray(segmenter.mask(image, "person")) > 127
        self.assertEqual(len(segmenter.predictor.sizes), 4)
        for top in (100, 500, 900):
            self.assertTrue(mask[top + 100, 120] and mask[top + 100, 169], "each outline exactly")
            self.assertFalse(mask[top + 100, 118] or mask[top + 100, 172])

    def test_a_picture_filled_by_what_was_found_is_looked_at_once(self):
        image = Image.new("RGB", (300, 400), (220, 30, 30))
        segmenter = self.segmenter()
        segmenter.mask(image, "person")
        self.assertEqual(segmenter.predictor.sizes, [(300, 400)])

    def test_a_closer_look_at_one_thing_does_not_erase_its_neighbour(self):
        import cv2

        class CropMissesNeighbour(Predictor):
            def predict(self, image, text_prompt, score_threshold):
                result = super().predict(image, text_prompt, score_threshold)
                if image.size != (800, 600):
                    # In the crop around the first, only the first is found; the neighbour's cut part is missed.
                    _, labels, stats, _ = cv2.connectedComponentsWithStats(result.masks[0], connectivity=8)
                    if len(stats) > 1:
                        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                        result.masks = [(labels == biggest).astype(np.uint8)]
                return result

        image = Image.new("RGB", (800, 600), (90, 120, 150))
        image.paste((220, 30, 30), (100, 200, 220, 360))  # the first: refined in a box that reaches past x=240
        image.paste((220, 30, 30), (240, 60, 640, 540))  # the neighbour beside it, large enough not to refine again
        segmenter = Segmenter.__new__(Segmenter)
        segmenter.predictor = CropMissesNeighbour(coarse=10)
        mask = np.asarray(segmenter.mask(image, "person")) > 127
        self.assertEqual(len(segmenter.predictor.sizes), 2)
        self.assertTrue(mask[200:360, 100:220].all())
        self.assertTrue(mask[60:540, 240:640].all())
        self.assertFalse(mask[200:360, 220:240].any())

    def test_a_closer_look_adds_nothing_that_lies_beside_what_was_found(self):
        # cut off by the box, the neighbour (a white sleeve beside a white glove) passes for the thing itself
        def predict(image, text_prompt, score_threshold):
            closer = image.size != (400, 400)
            found = np.zeros(image.size[::-1], bool)
            hand = (slice(150, 200), slice(150, 200))
            if not closer:
                found[hand] = True
                return SimpleNamespace(masks=[found])
            x, y = np.argwhere(np.asarray(image)[..., 0] == 255)[0][::-1]
            found[y:y + 54, x - 3:x + 50] = True
            beside = np.zeros_like(found)
            beside[:y + 8, x + 40:] = True
            return SimpleNamespace(masks=[beside, found])

        image = np.zeros((400, 400, 3), np.uint8)
        image[150:200, 150:200] = 255
        segmenter = Segmenter.__new__(Segmenter)
        segmenter.predictor = SimpleNamespace(predict=predict)
        mask = np.asarray(segmenter.mask(Image.fromarray(image), "hand")) > 127
        self.assertTrue(mask[150:204, 147:200].all())
        self.assertEqual(int(mask.sum()), 54 * 53)

    def test_scored_gives_each_thing_with_its_score_the_surest_first(self):
        class Scores:
            def predict(self, image, text_prompt, score_threshold):
                self.asked = (image.mode, text_prompt, score_threshold)
                masks = [np.zeros((4, 6), np.uint8) for _ in range(3)]
                for i, mask in enumerate(masks):
                    mask[i, i] = 1
                return SimpleNamespace(masks=masks, boxes=[], scores=np.array([0.2, 0.9, 0.4], np.float32))

        segmenter = Segmenter.__new__(Segmenter)
        segmenter.predictor = Scores()
        found = segmenter.scored(Image.new("L", (6, 4)), "chest", 0.15)
        self.assertEqual(segmenter.predictor.asked, ("RGB", "chest", 0.15))
        self.assertEqual([round(score, 2) for score, _ in found], [0.9, 0.4, 0.2])
        self.assertEqual([tuple(np.argwhere(mask)[0]) for _, mask in found], [(1, 1), (2, 2), (0, 0)])
        self.assertEqual(found[0][1].dtype, bool)
        segmenter.predictor.predict = lambda image, text_prompt, score_threshold: SimpleNamespace(masks=[], boxes=[], scores=[])
        self.assertEqual(segmenter.scored(Image.new("RGB", (6, 4)), "chest"), [])


if __name__ == "__main__":
    unittest.main()
