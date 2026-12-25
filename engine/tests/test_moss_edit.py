import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
from safetensors import TensorSpec, safe_open, serialize_file

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

from aigc_engine.moss_reference import EDIT_FORMATS, JOINT, ReferenceEdit, ReferenceImage, comfy_flow_sigmas
from aigc_engine.moss_rope import reference_offset, rope_ids, rope_pe
from aigc_engine.moss_vision_inputs import edit_prompt, multimodal_positions, multimodal_rope, vision_patches
from tools_vision_extract import extract_vision


class ComfyParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A ComfyUI checkout with its own .venv, named by COMFYUI_DIR, to compare against.
        comfy = Path(os.environ.get("COMFYUI_DIR", ""))
        if not comfy.is_absolute() or not (comfy / ".venv/bin/python").is_file():
            raise unittest.SkipTest("COMFYUI_DIR names no ComfyUI with a .venv.")
        cls.directory = Path(cls.enterClassContext(TemporaryDirectory()))
        fixture = cls.directory / "comfy.npz"
        result = subprocess.run(
            [str(comfy / ".venv/bin/python"), str(Path(__file__).with_name("moss_comfy_reference.py").resolve()),
             str(fixture)],
            cwd=comfy, capture_output=True, text=True, timeout=30,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1"),
        )
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        with np.load(fixture) as data:
            cls.data = dict(data)
        cls.metal_error = None
        try:
            import mlx.core as mx
        except ImportError as exc:
            if "No Metal device available" not in str(exc):
                raise
            cls.metal_error = str(exc)
        else:
            cls.mx = mx

    def mlx(self):
        if self.metal_error:
            self.skipTest(self.metal_error)
        return self.mx

    def test_rope_ids_and_matrices(self):
        refs = [(2, 2), (1, 3)]
        for count in (1, 2):
            for method, _ in EDIT_FORMATS.values():
                with self.subTest(method=method, refs=count):
                    name = f"{method}.{count}"
                    ids = rope_ids(2, 3, 4, refs[:count], reference_offset(method, 4))
                    np.testing.assert_array_equal(ids, self.data[name + ".ids"])
                    np.testing.assert_allclose(rope_pe(ids, 32), self.data[name + ".pe"], rtol=0, atol=1e-7)

    def test_transformer_with_one_block(self):
        mx = self.mlx()
        from mflux.models.moss_image.model.moss_image_transformer.moss_image_transformer import MOSSImageTransformer

        from aigc_engine.moss_edit_transformer import ReferenceTransformer

        model = MOSSImageTransformer(dim=64, ffn_dim=80, num_heads=2, num_layers=1, text_dim=20, latent_channels=4)
        model.load_weights([(key.removeprefix("transformer."), mx.array(value))
                            for key, value in self.data.items() if key.startswith("transformer.")])
        x, text, bias, ref0, ref1 = (mx.array(self.data[key]) for key in ("x", "text", "bias", "ref0", "ref1"))
        for count in (1, 2):
            for method, _ in EDIT_FORMATS.values():
                with self.subTest(method=method, refs=count):
                    name = f"{method}.{count}"
                    transform = ReferenceTransformer(model, (ref0, ref1)[:count], method, lambda: None)
                    output = transform(x, 730.0, text, bias)
                    np.testing.assert_allclose(np.array(output), self.data[name + ".output"], rtol=3e-5, atol=3e-5)
                    if method != JOINT:
                        k, v = transform.ref_kv[0]
                        flatten = lambda t: np.array(t.transpose(0, 2, 1, 3).reshape(1, t.shape[2], -1))
                        np.testing.assert_allclose(np.stack((flatten(k), flatten(v)), axis=1),
                                                   self.data[name + ".kv"], rtol=3e-5, atol=3e-5)

    def test_reference_weight_fades_the_reference_out(self):
        mx = self.mlx()
        from mflux.models.moss_image.model.moss_image_transformer.moss_image_transformer import MOSSImageTransformer

        from aigc_engine.moss_edit import reference_bias
        from aigc_engine.moss_edit_transformer import ReferenceTransformer
        from aigc_engine.moss_reference import ISOLATED

        model = MOSSImageTransformer(dim=64, ffn_dim=80, num_heads=2, num_layers=1, text_dim=20, latent_channels=4)
        model.load_weights([(key.removeprefix("transformer."), mx.array(value))
                            for key, value in self.data.items() if key.startswith("transformer.")])
        x, text, ref0, ref1 = (mx.array(self.data[key]) for key in ("x", "text", "ref0", "ref1"))
        one, two = (ReferenceTransformer(model, refs, ISOLATED, lambda: None) for refs in ((ref0,), (ref0, ref1)))
        full = np.array(one(x, 730.0, text, None))
        one.ref_bias = reference_bias((1.0, 0.3), 1)
        self.assertFalse(np.allclose(np.array(one(x, 730.0, text, None)), full, atol=1e-4))
        # With the reference weighted to nothing, which references there are no longer matters.
        one.ref_bias = two.ref_bias = -1e4
        np.testing.assert_allclose(np.array(one(x, 730.0, text, None)), np.array(two(x, 730.0, text, None)),
                                   rtol=1e-4, atol=1e-4)
        self.assertEqual([reference_bias((1.0, 0.5), step) for step in range(3)], [0.0, np.log(0.5), np.log(0.5)])

    def test_a_bias_per_reference_token_hides_only_those_tokens(self):
        mx = self.mlx()
        from mflux.models.moss_image.model.moss_image_transformer.moss_image_transformer import MOSSImageTransformer

        from aigc_engine.moss_edit_transformer import ReferenceTransformer
        from aigc_engine.moss_reference import ISOLATED

        model = MOSSImageTransformer(dim=64, ffn_dim=80, num_heads=2, num_layers=1, text_dim=20, latent_channels=4)
        model.load_weights([(key.removeprefix("transformer."), mx.array(value))
                            for key, value in self.data.items() if key.startswith("transformer.")])
        x, text, ref0 = (mx.array(self.data[key]) for key in ("x", "text", "ref0"))
        one = ReferenceTransformer(model, (ref0,), ISOLATED, lambda: None)

        def drawn(bias):
            one.ref_bias = bias
            return np.array(one(x, 730.0, text, None))

        full, none = drawn(0.0), drawn(-1e4)
        length = one.ref_length
        np.testing.assert_allclose(drawn(mx.zeros((length,))), full, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(drawn(mx.full((length,), -1e4)), none, rtol=1e-4, atol=1e-4)
        some = drawn(mx.array([-1e4] * (length // 2) + [0.0] * (length - length // 2)))
        self.assertFalse(np.allclose(some, full, atol=1e-4))
        self.assertFalse(np.allclose(some, none, atol=1e-4))

    def test_vision_pixels_and_multimodal_positions(self):
        for label in range(2):
            patches, grid = vision_patches(self.data[f"pixels.{label}"])
            np.testing.assert_array_equal([grid], self.data[f"grid.{label}"])
            np.testing.assert_allclose(patches, self.data[f"patches.{label}"], rtol=0, atol=2e-6)
        positions = multimodal_positions(20, [(2, (1, 4, 6)), (10, (1, 6, 4))])
        np.testing.assert_array_equal(positions, self.data["mrope.ids"])
        self.assertEqual(
            edit_prompt("render", 2),
            "<|im_start|>user\nPicture 1: <|vision_start|><|image_pad|><|vision_end|>"
            "Picture 2: <|vision_start|><|image_pad|><|vision_end|>render<|im_end|>\n<|im_start|>assistant\n<think>\n",
        )

    def test_vision_tower_on_32_by_32_image(self):
        mx = self.mlx()
        from aigc_engine.moss_vision import Qwen35Vision

        vision = Qwen35Vision(hidden_size=32, num_heads=4, intermediate_size=48, depth=2,
                              num_position_embeddings=25, out_hidden_size=20)
        weights = []
        for key, value in self.data.items():
            if key.startswith("vision."):
                name = key.removeprefix("vision.")
                if name == "patch_embed.proj.weight":
                    value = value.transpose(0, 2, 3, 4, 1)
                weights.append((name, mx.array(value)))
        vision.load_weights(weights)
        patches, grid = vision_patches(self.data["pixels.0"])
        np.testing.assert_allclose(np.array(vision(mx.array(patches), grid)), self.data["vision_output"],
                                   rtol=3e-5, atol=3e-5)

    def test_multimodal_rotation(self):
        cos, sin = multimodal_rope(self.data["mrope.ids"], 64, 10000000.0)
        np.testing.assert_allclose(cos[None], self.data["mrope.cos"], rtol=0, atol=1e-6)
        np.testing.assert_allclose(sin[None], self.data["mrope.sin"], rtol=0, atol=1e-6)

    def test_explicit_shift(self):
        for shift in (0.05, 1.0, 2.25, 5.0):
            np.testing.assert_allclose(comfy_flow_sigmas(29, shift), self.data[f"schedule.{shift}"], rtol=0, atol=5e-7)

    def test_extract_int8_and_convrot(self):
        source = self.directory / "synthetic.safetensors"
        destination = self.directory / "q8-vision" / "model.safetensors"
        weights = {}
        for name, scale, extra in (
            ("plain", np.array(0.125, dtype=np.float32), {}),
            ("rotated", self.data["quant.scale"], dict(convrot=True, convrot_groupsize=4)),
        ):
            stem = f"model.visual.{name}"
            weights[stem + ".weight"] = self.data["quant"]
            weights[stem + ".weight_scale"] = scale
            settings = json.dumps(dict(format="int8_tensorwise", **extra)).encode()
            weights[stem + ".comfy_quant"] = np.frombuffer(settings, dtype=np.uint8)
        patch = np.arange(48, dtype=np.float32).reshape(2, 3, 2, 2, 2)
        patch_bf16 = (patch.view(np.uint32) >> 16).astype(np.uint16)
        weights["model.visual.patch_embed.proj.weight"] = patch_bf16
        weights["model.language_model.ignore_this"] = np.array([1], dtype=np.int8)
        serialize_file({key: TensorSpec(dtype="bfloat16" if value.dtype == np.uint16 else value.dtype.name,
                                        shape=value.shape, data_ptr=value.ctypes.data, data_len=value.nbytes)
                        for key, value in weights.items()}, source)

        extract_vision(source, destination)
        with safe_open(destination, framework="np") as file:
            names = set(file.keys())
            self.assertTrue(all(file.get_slice(name).get_dtype() == "BF16" for name in names))
        self.assertEqual(names, {"plain.weight", "rotated.weight", "patch_embed.proj.weight"})
        with destination.open("rb") as file:
            header_len = int.from_bytes(file.read(8), "little")
            header = json.loads(file.read(header_len))
            payload = file.read()
        for name, expected in (
            ("plain.weight", self.data["quant.plain"]),
            ("rotated.weight", self.data["quant.convrot"]),
            ("patch_embed.proj.weight", patch_bf16.transpose(0, 2, 3, 4, 1)),
        ):
            start, end = header[name]["data_offsets"]
            result = np.frombuffer(payload[start:end], dtype="<u2").reshape(header[name]["shape"])
            np.testing.assert_array_equal(result, expected)


class ReferenceSizeTest(unittest.TestCase):
    """A reference is encoded at the size of the picture drawn with it. The half-size draft of a generation from a camera view got its full-size depth
    picture at a megapixel instead, and so drew the middle half of it twice as large (the camera much too close)."""

    def setUp(self):
        try:
            import mlx.core as mx
        except ImportError as exc:
            if "No Metal device available" not in str(exc):
                raise
            self.skipTest(str(exc))
        self.mx = mx

    def test_only_a_reference_of_the_pictures_size_shares_its_places(self):
        height, width, text = 38, 26, 5  # the draft of an 832×1216 picture, in tokens

        def places(reference):
            ids = rope_ids(height, width, text, [reference])[0]
            return ids[:height * width, 2:], ids[height * width + text:, 2:]

        picture, reference = places((height, width))
        np.testing.assert_array_equal(picture, reference)
        # The depth picture at a megapixel (77×53 tokens) reaches twice as far from the middle as the draft does.
        picture, reference = places((77, 53))
        self.assertEqual(np.abs(picture).max(axis=0).tolist(), [18.5, 12.5])
        self.assertEqual(np.abs(reference).max(axis=0).tolist(), [38.0, 26.0])

    def test_a_reference_is_encoded_at_the_pictures_size(self):
        from aigc_engine.moss_edit import prepare_edit

        mx = self.mx
        encoded, grids = [], []

        def encode(pixels):
            encoded.append(tuple(pixels.shape))
            return mx.zeros((1, 32, pixels.shape[2] // 8, pixels.shape[3] // 8))

        class Recorder:
            def __init__(self, transformer, latents, method, check_cancelled):
                grids.extend(tuple(latent.shape[-2:]) for latent in latents)

        model = SimpleNamespace(
            transformer=object(),
            vae=SimpleNamespace(encoder=SimpleNamespace(conv_in=SimpleNamespace(weight=mx.zeros((1,)))),
                                encode=encode, normalize_latents=lambda latents: latents),
            _encode_edit_prompts=lambda prompts, references, edit_format, vision: [(mx.zeros((1, 2, 4)), None)],
        )
        depth = ReferenceImage.from_image(Image.new("RGB", (832, 1216), (128, 128, 128)), name="depth.png")
        self.assertEqual(depth.megapixel_size, (848, 1232))
        with patch("aigc_engine.moss_edit.ReferenceTransformer", Recorder):
            for size in ((416, 608), (832, 1216), (1024, 1536)):
                prepare_edit(model, "p", (depth,), size, "ai-toolkit", 1.0, 1.0, lambda: None)
        self.assertEqual(encoded, [(1, 3, 608, 416), (1, 3, 1216, 832), (1, 3, 1536, 1024)])
        self.assertEqual(grids, [(38, 26), (76, 52), (96, 64)], "the picture's own grid of tokens, never a megapixel's")

    def test_a_reference_of_another_shape_is_cut_around_the_middle_not_stretched(self):
        from aigc_engine.moss_edit import prepare_edit

        mx = self.mx
        seen = []

        def encode(pixels):
            seen.append(np.array(pixels[0, 0, :, 0]))  # one column, top to bottom
            return mx.zeros((1, 32, pixels.shape[2] // 8, pixels.shape[3] // 8))

        model = SimpleNamespace(
            transformer=object(),
            vae=SimpleNamespace(encoder=SimpleNamespace(conv_in=SimpleNamespace(weight=mx.zeros((1,)))),
                                encode=encode, normalize_latents=lambda latents: latents),
            _encode_edit_prompts=lambda prompts, references, edit_format, vision: [(mx.zeros((1, 2, 4)), None)],
        )
        # A tall picture that gets brighter downwards: black at the top, white at the bottom.
        rows = np.repeat(np.linspace(0, 255, 1216).astype(np.uint8)[:, None], 832, axis=1)
        tall = ReferenceImage.from_image(Image.fromarray(np.stack([rows] * 3, axis=-1)), name="tall.png")
        with patch("aigc_engine.moss_edit.ReferenceTransformer", lambda *args: object()):
            prepare_edit(model, "p", (tall,), (1024, 1024), "ai-toolkit", 1.0, 1.0, lambda: None)
        column = (seen[0] + 1.0) * 127.5
        self.assertEqual(column.shape, (1024,))
        # A square picture sees the middle 832 of the 1216 rows; stretched, it would run from 0 to 255.
        self.assertAlmostEqual(float(column[0]), 255 * 192 / 1216, delta=3)
        self.assertAlmostEqual(float(column[-1]), 255 * 1024 / 1216, delta=3)

    def test_the_backend_prepares_the_reference_for_the_jobs_size(self):
        from aigc_engine.mflux_backend import MfluxBackend
        from aigc_engine.models import model_variant

        edit_lora = SimpleNamespace(name="moss_depth_camera", edit_format="ai-toolkit", default_scale=0.7,
                                    step_lora=True, steps=4, cfg=1.0, shift=None, trigger=None)
        backend = MfluxBackend()
        backend.mx = self.mx
        registered = []
        backend.model = SimpleNamespace(DEFAULT_STEPS=50, DEFAULT_GUIDANCE=3.0, callbacks=SimpleNamespace(
            register=registered.append, before_loop_callbacks=lambda: registered[:],
            in_loop_callbacks=lambda: registered[:]))
        depth = ReferenceImage.from_image(Image.new("RGB", (832, 1216)), name="depth.png")
        request = {"width": 416, "height": 608, "steps": None, "prompt": "p", "cfg": None,
                   "_edit": ReferenceEdit(depth, 1.0, None, (0.3,))}
        drawn = SimpleNamespace(image=Image.new("RGB", (416, 608)))
        with (patch("aigc_engine.moss_edit.prepare_edit", return_value=object()) as prepare,
              patch("aigc_engine.moss_edit.generate_moss_edit", return_value=drawn) as generate):
            result = backend.generate(model_variant("moss", False, (), edit_lora), request, 7,
                                      lambda *_: None, lambda: None)
        self.assertIs(result, drawn)
        self.assertEqual(prepare.call_args.args[3], (416, 608))
        self.assertEqual(generate.call_args.args[3:5], (416, 608))


class ReferenceWeightsSamplingTest(unittest.TestCase):
    """The reference's own weight per step (`reference.weights`) is the bias on its tokens at each step."""

    def setUp(self):
        try:
            import mlx.core as mx
        except ImportError as exc:
            if "No Metal device available" not in str(exc):
                raise
            self.skipTest(str(exc))
        self.mx = mx

    def sampled(self, **settings):
        """(timestep, the reference's bias) of each pass of a 4-step edit of a 64 x 64 picture."""
        from aigc_engine.moss_edit import EditConditioning, generate_moss_edit

        mx = self.mx
        passes = []

        class Transformer:
            ref_bias = 0.0

            def __call__(self, latents, timestep, *conditioning):
                passes.append((round(timestep), self.ref_bias))
                return mx.zeros_like(latents)

        context = SimpleNamespace(before_loop=lambda latents: None, in_loop=lambda step, latents: None,
                                  after_loop=lambda latents: None)
        model = SimpleNamespace(
            model_config=SimpleNamespace(requires_sigma_shift=False),
            callbacks=SimpleNamespace(start=lambda **_: context),
            vae=SimpleNamespace(decode_packed_latents=lambda latents, tiling_config=None: latents),
            tiling_config=None, bits=8, lora_paths=None, lora_scales=None,
        )
        conditioning = EditConditioning(Transformer(), (mx.zeros((1, 1)), None), None)
        with patch("aigc_engine.moss_edit.ImageUtil.to_image", side_effect=lambda **kw: kw):
            generate_moss_edit(model, 7, "p", 64, 64, 4, 1.0, None, conditioning, **settings)
        return passes

    def test_each_step_has_its_weight_and_the_last_holds(self):
        passes = self.sampled(ref_weights=(1.0, 0.5))
        # The 4-step schedule starts its steps at 1.0, 0.91, 0.717 and 0.024.
        self.assertEqual([timestep for timestep, _ in passes], [1000, 910, 717, 24])
        self.assertEqual([bias for _, bias in passes], [0.0] + [np.log(0.5)] * 3)
        self.assertEqual([bias for _, bias in self.sampled()], [0.0] * 4, "untouched without weights")


class VisionSideTest(unittest.TestCase):
    def test_the_512_px_format_shows_the_text_encoder_a_larger_view(self):
        from aigc_engine.moss_reference import DEFAULT_VISION_SIDE, VISION_SIDES

        pixels = np.zeros((1024, 1024, 3), dtype=np.float32)
        self.assertEqual(vision_patches(pixels)[1], (1, 24, 24))
        side = VISION_SIDES.get("ai-toolkit (512 px vision)", DEFAULT_VISION_SIDE)
        self.assertEqual(vision_patches(pixels, side)[1], (1, 32, 32))
        self.assertEqual(VISION_SIDES.get("ai-toolkit", DEFAULT_VISION_SIDE), 384)
        self.assertIn("ai-toolkit (512 px vision)", EDIT_FORMATS)
