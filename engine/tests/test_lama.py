import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aigc_engine import lama


class LamaTest(unittest.TestCase):
    def test_the_generator_keeps_the_size_and_fills_only_the_hole(self):
        import torch

        filler = lama.Filler.__new__(lama.Filler)
        filler.device = "cpu"
        torch.manual_seed(0)
        filler.generator = lama.Generator().eval()
        pixels = np.full((60, 90, 3), 120, np.uint8)
        mask = np.zeros((60, 90), np.uint8)
        mask[20:40, 30:60] = 255
        out = filler.fill(pixels, mask)
        self.assertEqual(out.shape, pixels.shape)
        self.assertTrue((out[mask == 0] == 120).all())

    def test_a_reduced_hole_keeps_pixels_covered_less_than_half(self):
        import torch

        seen = []

        def fake_generator(batch):
            seen.append(batch[:, 3].clone())
            return batch[:, 3:4].expand(-1, 3, -1, -1)

        filler = lama.Filler.__new__(lama.Filler)
        filler.device = "cpu"
        filler.generator = fake_generator
        pixels = np.zeros((2048, 2048, 3), np.uint8)
        mask = np.zeros((2048, 2048), np.uint8)
        mask[500, 500:1500] = 255
        out = filler.fill(pixels, mask)
        self.assertEqual(len(seen), 1)
        self.assertTrue((seen[0] > 0).any())
        self.assertGreater(out[500, 1000, 0], 200)
        self.assertTrue((out[mask == 0] == 0).all())

    @unittest.skipUnless(lama.MODEL.is_file(), "the background fill part is not installed")
    def test_the_weights_load_into_the_generator(self):
        lama.Filler(device="cpu")
