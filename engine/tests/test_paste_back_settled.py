"""`settled`: a whole drawing moved back into the reference's place as one piece."""
import unittest

import cv2
import numpy as np
from PIL import Image

from aigc_engine.paste_back import settled


def _picture(size=(480, 720), seed=7):
    rng = np.random.default_rng(seed)
    a = np.full((size[1], size[0], 3), (0, 177, 64), np.uint8)
    for _ in range(60):
        x, y = int(rng.integers(40, size[0] - 80)), int(rng.integers(40, size[1] - 80))
        colour = tuple(int(v) for v in rng.integers(0, 255, 3))
        cv2.rectangle(a, (x, y), (x + int(rng.integers(10, 60)), y + int(rng.integers(10, 60))), colour, -1)
    return Image.fromarray(a)


def _zoomed(image, scale, shift):
    w, h = image.size
    matrix = np.float32([[scale, 0, shift[0]], [0, scale, shift[1]]])
    return Image.fromarray(cv2.warpAffine(np.asarray(image), matrix, (w, h), flags=cv2.INTER_CUBIC,
                                          borderMode=cv2.BORDER_REPLICATE))


class Settled(unittest.TestCase):
    def test_a_zoomed_and_shifted_drawing_comes_back_onto_the_original(self):
        original = _picture()
        drawn = _zoomed(original, 1.02, (-6, 4))
        before = np.abs(np.asarray(original, np.float32) - np.asarray(drawn, np.float32)).mean()
        after = np.abs(np.asarray(original, np.float32) - np.asarray(settled(original, drawn), np.float32)).mean()
        self.assertLess(after, before / 4)

    def test_a_drawing_in_place_is_left_as_it_is(self):
        original = _picture()
        same = np.abs(np.asarray(original, np.float32) - np.asarray(settled(original, original), np.float32)).mean()
        self.assertLess(same, 0.5)

    def test_another_picture_is_left_as_it_is(self):
        original = _picture()
        other = _picture(seed=8)
        moved = np.abs(np.asarray(other, np.float32) - np.asarray(settled(original, other), np.float32)).mean()
        self.assertLess(moved, 0.5)


if __name__ == "__main__":
    unittest.main()
