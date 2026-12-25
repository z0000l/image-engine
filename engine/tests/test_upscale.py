import sys
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aigc_engine import upscale


class FakeUpscaler:
    """Doubles by nearest neighbour and remembers how it was used."""

    def __init__(self, fail_on=None):
        self.doubled, self.closed, self.fail_on = [], 0, fail_on

    def double(self, image):
        if self.fail_on == len(self.doubled):
            raise RuntimeError("out of memory")
        self.doubled.append(image.size)
        return image.resize((image.width * 2, image.height * 2), Image.NEAREST)

    def close(self):
        self.closed += 1


class PassesTest(unittest.TestCase):
    def test_a_drawing_as_large_as_the_target_or_larger_is_never_upscaled(self):
        self.assertEqual(upscale.passes((1024, 1536), (1024, 1536)), 0)
        self.assertEqual(upscale.passes((1568, 2448), (1024, 1536)), 0)
        self.assertEqual(upscale.passes((1568, 1000), (1024, 1536)), 1, "one side still short")

    def test_a_drawing_a_pixel_or_two_short_is_only_resized(self):
        self.assertEqual(upscale.passes((1567, 2446), (1568, 2448)), 0)
        self.assertEqual(upscale.passes((1000, 1500), (1080, 1620)), 0)

    def test_it_goes_through_once_more_only_while_it_is_still_smaller(self):
        self.assertEqual(upscale.passes((1024, 1536), (2048, 3072)), 1)
        self.assertEqual(upscale.passes((1024, 1536), (1500, 2200)), 1)
        self.assertEqual(upscale.passes((1024, 1536), (2049, 3072)), 2)
        self.assertEqual(upscale.passes((512, 768), (2048, 3072)), 2)
        self.assertEqual(upscale.passes((100, 100), (10 ** 6, 10 ** 6)), upscale.MAX_PASSES)


class EnlargedTest(unittest.TestCase):
    def test_a_smaller_drawing_is_doubled_then_resized_to_the_exact_size(self):
        fake = FakeUpscaler()
        out = upscale.enlarged(Image.new("RGB", (100, 150)), (190, 290), fake)
        self.assertEqual(out.size, (190, 290))
        self.assertEqual(fake.doubled, [(100, 150)])
        self.assertEqual(fake.closed, 1)

    def test_it_is_doubled_again_only_while_still_smaller_than_the_target(self):
        fake = FakeUpscaler()
        out = upscale.enlarged(Image.new("RGB", (100, 150)), (350, 500), fake)
        self.assertEqual(out.size, (350, 500))
        self.assertEqual(fake.doubled, [(100, 150), (200, 300)])
        self.assertEqual(fake.closed, 1)

    def test_a_drawing_already_large_enough_never_touches_the_upscaler(self):
        fake = FakeUpscaler()
        out = upscale.enlarged(Image.new("RGB", (400, 600)), (200, 300), fake)
        self.assertEqual(out.size, (200, 300))
        self.assertEqual((fake.doubled, fake.closed), ([], 0))

    def test_the_picture_of_the_exact_size_is_returned_as_it_is(self):
        image = Image.new("RGB", (64, 64))
        self.assertIs(upscale.enlarged(image, (64, 64), FakeUpscaler()), image)

    def test_a_failing_upscaler_is_let_go_and_the_plain_resize_stands_in(self):
        fake = FakeUpscaler(fail_on=0)
        with mock.patch("sys.stderr"):
            out = upscale.enlarged(Image.new("RGB", (100, 150)), (190, 290), fake)
        self.assertEqual(out.size, (190, 290))
        self.assertEqual(fake.closed, 1)

    def test_without_the_weights_it_is_a_plain_resize_and_nothing_loads(self):
        with mock.patch.object(upscale, "present", return_value=False), \
                mock.patch.object(upscale, "Upscaler", side_effect=AssertionError("loaded")):
            out = upscale.enlarged(Image.new("RGB", (100, 150)), (200, 300))
        self.assertEqual(out.size, (200, 300))

    def test_with_the_weights_the_default_upscaler_is_made_and_closed(self):
        fake = FakeUpscaler()
        with mock.patch.object(upscale, "present", return_value=True), \
                mock.patch.object(upscale, "Upscaler", return_value=fake) as made:
            out = upscale.enlarged(Image.new("RGB", (100, 150)), (200, 300))
        self.assertEqual(made.call_count, 1)
        self.assertEqual((out.size, fake.doubled, fake.closed), ((200, 300), [(100, 150)], 1))

    def test_importing_the_module_loads_no_torch(self):
        import subprocess

        code = "import sys; import aigc_engine.upscale; sys.exit('torch' in sys.modules)"
        done = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1])
        self.assertEqual(done.returncode, 0)


class TilePlanTest(unittest.TestCase):
    def test_tiles_cover_the_picture_and_the_output_is_twice_its_size(self):
        from aigc_engine.waifu2x_swin import tile_plan

        plan = tile_plan(1000, 700)
        self.assertEqual(plan["out"], (2000, 1400))
        self.assertGreaterEqual((plan["rows"] - 1) * plan["step"] + 256, 1000 + 16)
        self.assertGreaterEqual((plan["cols"] - 1) * plan["step"] + 256, 700 + 16)
        self.assertEqual(plan["pad"][0], 8)

    def test_the_network_returns_a_clamped_picture_twice_the_size_on_any_size(self):
        import torch

        from aigc_engine import waifu2x_swin

        torch.manual_seed(0)
        model = waifu2x_swin.SwinUNet2xV3().eval()
        for h, w in ((70, 90), (300, 20)):
            out = waifu2x_swin.render(model, torch.rand(3, h, w), tile=96, batch=3)
            self.assertEqual(tuple(out.shape), (3, h * 2, w * 2))
            self.assertTrue(bool(out.min() >= 0 and out.max() <= 1))


if __name__ == "__main__":
    unittest.main()
