import sys
import unittest
from math import sqrt
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aigc_engine.qwen_edit import BASE, MAX_BASE, _Held, base, drawn_size, unstretched_size


class QwenEditTest(unittest.TestCase):
    def test_drawn_size_uses_qwen_conditioning_grid_for_same_shape_near_a_megapixel(self):
        self.assertEqual(drawn_size((832, 1216), 832, 1216), (832, 1248))
        self.assertEqual(drawn_size((1080, 1920), 768, 1344), (768, 1376))
        self.assertEqual(drawn_size((1024, 1024), 1024, 1024), (1024, 1024))
        self.assertEqual(drawn_size((512, 768), 512, 768), (512, 768))
        self.assertEqual(drawn_size((832, 1216), 1024, 1024), (1024, 1024))

    def test_drawn_size_matches_mflux_latent_creator_dimensions_across_ratios(self):
        from mflux.models.qwen21.latent_creator.qwen_image21_latent_creator import QwenImage21LatentCreator

        sizes = [
            (1000, 3000), (1000, 2000), (1080, 1920), (1000, 1500),
            (832, 1216), (1200, 1600), (1600, 2000), (1024, 1024),
            (1600, 1200), (1500, 1000), (1920, 1080), (2000, 1000),
        ]
        for w, h in sizes:
            with self.subTest(size=(w, h)):
                scale = sqrt(1024 * 1024 / (w * h))
                asked = (max(16, round(w * scale / 16) * 16), max(16, round(h * scale / 16) * 16))
                self.assertEqual(drawn_size((w, h), *asked), QwenImage21LatentCreator.dimensions(1024, w / h))

    def test_up_to_about_a_megapixel_is_drawn_exactly_as_before(self):
        def before(picture, width, height):
            ratio = picture[0] / picture[1]
            seen_w = sqrt(1024 * 1024 * ratio)
            seen = (max(32, round(seen_w / 32) * 32), max(32, round(seen_w / ratio / 32) * 32))
            asked = (max(32, round(width / 32) * 32), max(32, round(height / 32) * 32))
            if max(ratio / (width / height), (width / height) / ratio) <= 1.06 and width * height >= 0.8 * seen[0] * seen[1]:
                return seen
            return asked

        for picture, asked in [((832, 1216), (832, 1216)), ((1080, 1920), (768, 1344)), ((1024, 1024), (1024, 1024)),
                               ((832, 1216), (1024, 1024)), ((2814, 1785), (1280, 800)), ((1567, 2446), (816, 1280)),
                               ((512, 768), (512, 768)), ((1600, 1200), (1152, 864)), ((1000, 3000), (592, 1776))]:
            with self.subTest(picture=picture, asked=asked):
                self.assertEqual(base(*asked), BASE)
                self.assertEqual(drawn_size(picture, *asked), before(picture, *asked))

    def test_a_larger_request_is_drawn_larger_on_the_grid_of_its_own_base_up_to_the_cap(self):
        from mflux.models.qwen21.latent_creator.qwen_image21_latent_creator import QwenImage21LatentCreator

        self.assertEqual(base(1856, 1184), 1472)
        self.assertEqual(base(1184, 1856), 1472)
        self.assertEqual(base(4000, 4000), MAX_BASE)
        for w, h in [(1000, 3000), (1000, 2000), (1080, 1920), (1000, 1500), (1200, 1600), (1024, 1024), (1600, 1200),
                     (1500, 1000), (1920, 1080), (2000, 1000), (3000, 1000), (2814, 1785), (1567, 2446)]:
            with self.subTest(size=(w, h)):
                scale = sqrt(2.2e6 / (w * h))
                asked = (max(16, round(w * scale / 16) * 16), max(16, round(h * scale / 16) * 16))
                side = base(*asked)
                self.assertEqual(drawn_size((w, h), *asked), QwenImage21LatentCreator.dimensions(side, w / h))
        # another shape than the picture's, above the cap: scaled down to it
        width, height = drawn_size((1000, 1000), 3000, 1500)
        self.assertLessEqual(width * height, MAX_BASE * MAX_BASE * 1.03)

    def test_a_drawing_is_handed_on_in_the_requests_shape_with_all_its_pixels(self):
        # mflux stretches the picture onto its 32-px grid (1888 x 1184 for a 1856 x 1184 request): back in the request's
        # shape the drawing lies on the picture again.
        self.assertEqual(unstretched_size((1888, 1184), 1856, 1184), (1872, 1194))
        self.assertEqual(unstretched_size((1216, 1888), 1184, 1856), (1210, 1897))
        w, h = unstretched_size((1280, 800), 1856, 1184)
        self.assertAlmostEqual(w / h, 1856 / 1184, places=2)
        self.assertAlmostEqual(w * h, 1280 * 800, delta=0.002 * 1280 * 800)

    def test_the_model_is_asked_at_the_requests_base_and_a_finer_drawing_is_handed_on(self):
        import tempfile
        from unittest.mock import patch

        from PIL import Image

        from aigc_engine import qwen_edit

        calls = []

        class Model:
            def __init__(self, *args, **kwargs):
                self.callbacks = SimpleNamespace(register=lambda *a: None)
                self._encode_prompt = lambda *a: None
                self.vae = None

            def generate_image(self, **kwargs):
                calls.append(kwargs)
                return SimpleNamespace(image=Image.new("RGB", (kwargs["width"], kwargs["height"])))

        try:
            import mlx.core  # noqa: F401
        except ImportError as exc:
            self.skipTest(str(exc))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "picture.png"
            Image.new("RGB", (2814, 1785)).save(path)
            with patch("mflux.models.qwen21.variants.edit.qwen_image_21_edit.QwenImage21Edit", Model), \
                    patch("mlx.core.set_cache_limit"), patch("mlx.core.clear_cache"):
                small = qwen_edit.edit(path, "x", 1280, 800, 1)
                large = qwen_edit.edit(path, "x", 1856, 1184, 1)
        self.assertEqual(calls[0]["output_resolution"], 1024)
        self.assertIsNone(small.drawn)
        self.assertEqual(small.image.size, (1280, 800))
        self.assertEqual(calls[1]["output_resolution"], 1472)
        self.assertEqual((calls[1]["width"], calls[1]["height"]), drawn_size((2814, 1785), 1856, 1184))
        self.assertEqual(large.image.size, (1856, 1184))
        self.assertEqual(large.drawn.size, unstretched_size((calls[1]["width"], calls[1]["height"]), 1856, 1184))

    def test_held_encodes_lazily_holds_and_frees_by_step_count_and_rejects_wrong_timesteps(self):
        try:
            import mlx.core as mx
        except ImportError as exc:
            if "No Metal device available" not in str(exc):
                raise
            self.skipTest(str(exc))

        weights = np.array([[1.0, 0.8], [0.3, 0.0]], np.float32)
        source = mx.array([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]], dtype=mx.float32)
        noise = mx.array([[[-1.0, 0.0], [1.0, -2.0], [2.0, 3.0], [-3.0, 1.0]]], dtype=mx.float32)
        velocity = mx.array([[[0.5, -0.5], [1.5, 2.5], [-1.0, 1.0], [0.2, -0.4]]], dtype=mx.float32)
        encode_calls = 0

        def encode():
            nonlocal encode_calls
            encode_calls += 1
            return source

        class FakeTransformer:
            def __call__(self, model_input, prompt_embeds, timestep):
                return velocity

        sigmas = [1.0, 0.6, 0.0]
        config = SimpleNamespace(scheduler=SimpleNamespace(sigmas=mx.array(sigmas, dtype=mx.float32)))
        held = _Held(mx, FakeTransformer(), encode, weights)
        self.assertEqual(encode_calls, 0)
        held.call_before_loop(latents=noise, config=config)
        self.assertEqual(encode_calls, 1)

        prompt_embeds = mx.zeros((1, 1, 2), dtype=mx.float32)
        # Step 0 (from 1.0): only token 0 (the region itself) is free, tokens 1..3 are held.
        answer0 = held(mx.concatenate([source, noise], axis=1), prompt_embeds, mx.array([1.0], dtype=mx.float32))
        latents0 = noise + (0.6 - 1.0) * answer0
        np.testing.assert_allclose(
            np.array(latents0[:, :1]), np.array((noise + (0.6 - 1.0) * velocity)[:, :1]), atol=1e-5,
        )
        np.testing.assert_allclose(
            np.array(latents0[:, 1:]), np.array((source + 0.6 * (noise - source))[:, 1:]), atol=1e-5,
        )

        # Step 1 (from 0.6): token 1 is let go too (0.8 > 0.6); token 2 (0.3) is not, and ends on the picture.
        answer1 = held(latents0, prompt_embeds, mx.array([0.6], dtype=mx.float32))
        latents1 = latents0 + (0.0 - 0.6) * answer1
        np.testing.assert_allclose(
            np.array(latents1[:, :2]), np.array((latents0 + (0.0 - 0.6) * velocity)[:, :2]), atol=1e-5,
        )
        np.testing.assert_allclose(
            np.array(latents1[:, 2:]), np.array((source + 0.0 * (noise - source))[:, 2:]), atol=1e-5,
        )

        # Counting calls keeps adjacent close sigmas apart and rejects a timestep off by more than 0.01.
        close_config = SimpleNamespace(scheduler=SimpleNamespace(sigmas=mx.array([1.0, 0.996, 0.0], dtype=mx.float32)))
        held.call_before_loop(latents=noise, config=close_config)
        held(noise, prompt_embeds, mx.array([1.0], dtype=mx.float32))
        answer_close = held(noise, prompt_embeds, mx.array([0.996], dtype=mx.float32))
        stepped_close = noise + (0.0 - 0.996) * answer_close
        np.testing.assert_allclose(np.array(stepped_close[:, 2:]), np.array(source[:, 2:]), atol=1e-5)

        # Before anything is let go the model is not asked.
        asked = []

        class Asked(FakeTransformer):
            def __call__(self, *arguments):
                asked.append(1)
                return super().__call__(*arguments)

        later = _Held(mx, Asked(), encode, weights * 0.8)
        later.call_before_loop(latents=noise, config=config)
        latents0 = noise + (0.6 - 1.0) * later(noise, prompt_embeds, mx.array([1.0], dtype=mx.float32))
        self.assertEqual(asked, [])
        np.testing.assert_allclose(np.array(latents0), np.array(source + 0.6 * (noise - source)), atol=1e-5)
        later(latents0, prompt_embeds, mx.array([0.6], dtype=mx.float32))
        self.assertEqual(asked, [1])

        held.call_before_loop(latents=noise, config=config)
        with self.assertRaises(RuntimeError):
            held(noise, prompt_embeds, mx.array([0.98], dtype=mx.float32))


if __name__ == "__main__":
    unittest.main()

    def test_weights_of_a_picture_are_whole_where_it_is_white_and_nothing_where_it_is_black(self):
        import numpy as np
        from PIL import Image

        from aigc_engine.local_edit import weights_of

        given = np.zeros((280, 280), np.uint8)
        given[:, :140] = 255
        given[:, 140:160] = 128
        for size in ((704, 704), (140, 140)):
            weights = weights_of(Image.fromarray(given), size)
            self.assertEqual((weights.shape, weights.dtype), (size[::-1], np.float32))
            self.assertEqual(float(weights[:, :size[0] * 130 // 280].min()), 1.0)
            self.assertAlmostEqual(float(weights[0, size[0] * 150 // 280]), 128 / 255, places=2)
            self.assertEqual(float(weights[:, size[0] * 170 // 280:].max()), 0.0)

    def test_an_exact_drawing_is_made_at_the_requests_size_below_a_megapixel_too(self):
        import tempfile
        from unittest.mock import patch

        from PIL import Image

        from aigc_engine import qwen_edit

        calls = []

        class Model:
            def __init__(self, *args, **kwargs):
                self.callbacks = SimpleNamespace(register=lambda *a: None)
                self._encode_prompt = lambda *a: None
                self.vae = None

            def generate_image(self, **kwargs):
                calls.append(kwargs)
                return SimpleNamespace(image=Image.new("RGB", (kwargs["width"], kwargs["height"])))

        try:
            import mlx.core  # noqa: F401
        except ImportError as exc:
            self.skipTest(str(exc))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "a.png"
            Image.new("RGB", (280, 280)).save(path)
            with patch("mflux.models.qwen21.variants.edit.qwen_image_21_edit.QwenImage21Edit", Model), \
                    patch("mlx.core.set_cache_limit"), patch("mlx.core.clear_cache"):
                small = qwen_edit.edit(path, "x", 704, 704, 1, exact=True)
                large = qwen_edit.edit(path, "x", 1408, 1408, 1, exact=True)
                usual = qwen_edit.edit(path, "x", 704, 704, 1)
        self.assertEqual([(c["width"], c["height"], c["output_resolution"]) for c in calls],
                         [(704, 704, 704), (1408, 1408, 1408), (704, 704, 1024)])
        self.assertEqual([r.image.size for r in (small, large, usual)], [(704, 704), (1408, 1408), (704, 704)])
        self.assertIsNone(large.drawn)  # nothing is pasted back: the one picture is the drawing

    def test_further_pictures_follow_the_first_and_none_leaves_the_single_picture_call(self):
        import tempfile
        from unittest.mock import patch

        from PIL import Image

        from aigc_engine import qwen_edit

        calls = []

        class Model:
            def __init__(self, *args, **kwargs):
                self.callbacks = SimpleNamespace(register=lambda *a: None)
                self._encode_prompt = lambda *a: None
                self.vae = None

            def generate_image(self, **kwargs):
                calls.append(kwargs)
                return SimpleNamespace(image=Image.new("RGB", (kwargs["width"], kwargs["height"])))

        try:
            import mlx.core  # noqa: F401
        except ImportError as exc:
            self.skipTest(str(exc))
        with tempfile.TemporaryDirectory() as directory:
            path, other = Path(directory) / "a.png", Path(directory) / "b.png"
            Image.new("RGB", (640, 800)).save(path)
            Image.new("RGB", (300, 300)).save(other)
            with patch("mflux.models.qwen21.variants.edit.qwen_image_21_edit.QwenImage21Edit", Model), \
                    patch("mlx.core.set_cache_limit"), patch("mlx.core.clear_cache"):
                qwen_edit.edit(path, "x", 640, 800, 1)
                qwen_edit.edit(path, "x", 640, 800, 1, references=(other,))
                qwen_edit.edit(path, "x", 640, 800, 1, references=(other,), exact=True)
                qwen_edit.edit(path, "x", 640, 800, 1, exact=True)
        self.assertEqual(calls[0]["image_paths"], [str(path)])
        self.assertEqual(calls[1]["image_paths"], [str(path), other])
        self.assertEqual(calls[2]["image_paths"], [other])      # what is only drawn on is not shown as well
        self.assertEqual(calls[3]["image_paths"], [str(path)])
        self.assertEqual({k: v for k, v in calls[0].items() if k != "image_paths"},
                         {k: v for k, v in calls[1].items() if k != "image_paths"})
