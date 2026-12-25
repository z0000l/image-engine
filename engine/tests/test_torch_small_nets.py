"""The upscaler and the background fill on a PC: the same pictures as on a Mac, sharing the card with the big models."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file

from torch_parity import ENGINE  # noqa: F401 (puts the engine on the path)

from aigc_engine import lama, upscale, waifu2x_swin
from aigc_engine.pytorch import device as devices
from aigc_engine.pytorch import foreign, layers, residency

# A card as far as the engine can tell; what it is given is worked out on the CPU.
CARD = devices.Device("nvidia", torch.device("cpu"), "card", torch.float32)


def picture(width, height, seed=0):
    small = np.random.default_rng(seed).integers(0, 255, (height // 8, width // 8, 3), np.uint8)
    return Image.fromarray(small).resize((width, height), Image.BICUBIC)


class SmallNetsTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.keeper = residency.Keeper()
        devices.use(CARD)
        self.addCleanup(devices.use, None)
        for change in (patch.object(residency, "_shared", self.keeper), patch.dict(os.environ, AIGC_ENGINE_BACKEND="torch"),
                       patch.object(torch.backends.mps, "is_available", lambda: False)):
            change.start()
            self.addCleanup(change.stop)
        torch.manual_seed(0)

    def on_a_mac(self):
        return patch.dict(os.environ, AIGC_ENGINE_BACKEND="mlx")

    def test_a_convolution_a_few_rows_at_a_time_is_the_same(self):
        for kernel, stride, padding, groups in ((3, 1, 1, 1), (3, 2, 1, 1), (7, 1, 0, 1), (5, 2, 2, 4), (1, 1, 0, 1)):
            x, weight, bias = torch.randn(2, 8, 37, 29), torch.randn(12, 8 // groups, kernel, kernel), torch.randn(12)
            whole = F.conv2d(x, weight, bias, stride, padding, groups=groups)
            for rows in (1, 5, 100):
                with self.subTest(kernel=kernel, stride=stride, padding=padding, groups=groups, rows=rows):
                    part = layers.convolved_in_rows(x, weight, bias, stride, padding, groups, rows)
                    torch.testing.assert_close(part, whole, atol=1e-4, rtol=1e-4)

    def upscaler(self):
        model = waifu2x_swin.SwinUNet2xV3()
        path = self.folder / "scale2x.pth"
        torch.save(dict(name="waifu2x.swin_unet_v3_2x", kwargs={}, state_dict=model.state_dict()), path)
        return upscale.Upscaler(path)

    def test_the_upscaler_draws_what_it_draws_on_a_mac(self):
        ours, image = self.upscaler(), picture(96, 72)
        with patch.object(layers, "written_out", lambda x: True), patch.object(layers, "WINDOWS", 1 << 20):
            drawn = np.asarray(ours.double(image), int)
        self.assertEqual(self.keeper.models, [ours.held])
        with self.on_a_mac():
            theirs = np.asarray(upscale.Upscaler(ours.weights).double(image), int)
        self.assertEqual(drawn.shape, (144, 192, 3))
        self.assertLessEqual(np.abs(drawn - theirs).max(), 1)
        ours.close()
        self.assertEqual(self.keeper.models, [])

    def test_what_was_on_the_card_stays_beside_the_upscaler_when_there_is_room(self):
        other = residency.Whole("other", torch.nn.Linear(4, 4))
        self.keeper.use(other, 0)
        ours = self.upscaler()
        ours.double(picture(64, 64))
        self.assertEqual(self.keeper.models, [other, ours.held])
        ours.close()
        with patch.object(devices, "free_bytes", lambda device=None: 2 * 2**30):
            self.upscaler().double(picture(64, 64))
        self.assertNotIn(other, self.keeper.models)

    def filler(self):
        path = self.folder / "lama.safetensors"
        save_file({f"model.generator.{name}": value.contiguous() for name, value in lama.Generator().state_dict().items()},
                  path)
        return path

    def test_the_fill_is_the_same_on_the_card_and_beside_a_job_that_leaves_no_room(self):
        path, pixels = self.filler(), np.asarray(picture(120, 80))
        mask = np.zeros((80, 120), np.uint8)
        mask[20:60, 30:70] = 255
        with self.on_a_mac():
            wanted = lama.Filler(path).fill(pixels, mask)
        ours = lama.Filler(path)
        visits = []

        def counted(module, work, function, visit=residency.visit):
            visits.append(visit(module, work, function))
            return visits[-1]

        with patch.object(residency, "visit", counted):
            with patch.object(layers, "written_out", lambda x: True), patch.object(layers, "WINDOWS", 1 << 20):
                on_card = ours.fill(pixels, mask)
            with patch.object(devices, "free_bytes", lambda device=None: 2**30):
                no_room = ours.fill(pixels, mask)
            with patch.object(ours.generator, "to", side_effect=[torch.OutOfMemoryError("out of memory"), None]):
                ran_out = ours.fill(pixels, mask)
            beside_a_job = ours.fill(pixels, mask, beside_a_job=True)
        self.assertEqual([result is None for result in visits], [False, True, True], "beside a job it does not ask")
        for filled in (on_card, no_room, ran_out, beside_a_job):
            self.assertLessEqual(np.abs(filled.astype(int) - wanted.astype(int)).max(), 1)
        self.assertTrue((on_card[mask == 0] == pixels[mask == 0]).all())

    def test_a_convolution_it_would_do_wrong_is_refused(self):
        with self.assertRaises(ValueError):
            foreign.sparing(torch.nn.Sequential(torch.nn.Conv2d(3, 3, 3, dilation=2)))


if __name__ == "__main__":
    unittest.main()
