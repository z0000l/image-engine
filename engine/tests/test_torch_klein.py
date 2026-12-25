"""Outpainting with FLUX.2 klein, from words and a picture to pixels, by the Mac's engine (mflux) and by its PyTorch
twin with the same small random models and LoRA, in files laid out and named as the real ones are."""

import json
import re
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from torch_parity import ParityTest, both, mx

from aigc_engine import outpaint
from aigc_engine.pytorch import klein, klein_engine
from aigc_engine.pytorch.residency import Keeper

TRANSFORMER = dict(num_layers=2, num_single_layers=3, num_attention_heads=2, attention_head_dim=64,
                   joint_attention_dim=192, axes_dims_rope=[16, 16, 16, 16])
TEXT = dict(vocab_size=151936, hidden_size=64, intermediate_size=96, num_hidden_layers=28, num_attention_heads=2,
            num_key_value_heads=1, head_dim=32, rms_norm_eps=1e-6, rope_theta=1000000)
CACHED = "models--black-forest-labs--FLUX.2-klein-4B/snapshots"
TOKENIZERS = (outpaint.KLEIN_DIR, *sorted((Path.home() / ".cache/huggingface/hub" / CACHED).glob("*")))


def in_file(mapping, parameters):
    """`parameters` of an mflux model under the names, and in the layout, that `mapping` reads them from."""
    named = {}
    for name, value in parameters:
        if "inv_freq" in name:
            continue
        for target in mapping:
            pattern = re.sub(r"\\{(\w+)\\}", r"(?P<\1>\\d+)", re.escape(target.to_pattern))
            match = re.fullmatch(pattern, name)
            if match:
                stored = target.from_pattern[0].format(**match.groupdict())
                named[stored] = value.transpose(0, 3, 1, 2) if value.ndim == 4 else value
                break
        else:
            raise AssertionError(f"mflux reads no {name}.")
    return named


def small_lora(rank=4):
    """A LoRA beside the same layers, under the same names, as the outpaint LoRA."""
    dim, hidden, random = 128, 384, np.random.default_rng(3)
    shapes = {"img_in": (128, dim), "txt_in": (192, dim), "time_in.in_layer": (256, dim),
              "time_in.out_layer": (dim, dim), "final_layer.linear": (dim, 128),
              "double_stream_modulation_img.lin": (dim, 6 * dim), "double_stream_modulation_txt.lin": (dim, 6 * dim),
              "single_stream_modulation.lin": (dim, 3 * dim)}
    for block in range(TRANSFORMER["num_layers"]):
        for side in ("img", "txt"):
            shapes[f"double_blocks.{block}.{side}_attn.qkv"] = dim, 3 * dim
            shapes[f"double_blocks.{block}.{side}_attn.proj"] = dim, dim
    for block in range(TRANSFORMER["num_single_layers"]):
        shapes[f"single_blocks.{block}.linear1"] = dim, 3 * dim + 2 * hidden
        shapes[f"single_blocks.{block}.linear2"] = dim + hidden, dim
    tensors = {}
    for name, (inputs, outputs) in shapes.items():
        for matrix, shape in (("lora_A", (rank, inputs)), ("lora_B", (outputs, rank))):
            values = random.standard_normal(shape).astype(np.float32) * 0.3 / shape[1] ** 0.5
            tensors[f"base_model.model.{name}.{matrix}.weight"] = mx.array(values)
    return tensors


class KleinTest(ParityTest):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        real = next((path for path in TOKENIZERS if (path / "tokenizer/tokenizer.json").is_file()), None)
        if real is None:
            raise unittest.SkipTest("The klein tokenizer is not here.")
        from mflux.models.common.config.model_config import ModelConfig

        cls.enterClassContext(patch.object(ModelConfig, "precision", mx.float32))
        config = ModelConfig.flux2_klein_4b()
        cls.enterClassContext(patch.object(config, "transformer_overrides", TRANSFORMER))
        cls.enterClassContext(patch.object(config, "text_encoder_overrides", TEXT))
        cls.model = cls.directory / "klein"
        shutil.copytree(real / "tokenizer", cls.model / "tokenizer")
        cls.write_models()
        cls.lora = cls.directory / "lora.safetensors"
        mx.save_safetensors(str(cls.lora), small_lora())
        cls.theirs = outpaint.Outpainter(cls.model, cls.lora, 1.1)
        cls.theirs.pipeline.vae.decode_mode = "full_precision"
        cls.ours = klein_engine.Outpainter(cls.model, cls.lora, 1.1, Keeper(), kept=torch.float32)
        cls.addClassCleanup(cls.theirs.close)

    @classmethod
    def write_models(cls):
        from mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import Qwen3TextEncoder
        from mflux.models.flux2.model.flux2_transformer.transformer import Flux2Transformer
        from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
        from mflux.models.flux2.weights.flux2_weight_mapping import Flux2WeightMapping
        from mlx.utils import tree_flatten

        for name, module, config, mapping in (
                ("transformer", Flux2Transformer(**TRANSFORMER), TRANSFORMER, Flux2WeightMapping.get_transformer_mapping()),
                ("text_encoder", Qwen3TextEncoder(**TEXT), TEXT, Flux2WeightMapping.get_text_encoder_mapping()),
                ("vae", Flux2VAE(), {}, Flux2WeightMapping.get_vae_mapping())):
            folder = cls.model / name
            folder.mkdir()
            (folder / "config.json").write_text(json.dumps(config))
            weights = in_file(mapping, tree_flatten(cls.randomized(cls, module).parameters()))
            mx.save_safetensors(str(folder / "model.safetensors"), weights, {"format": "pt"})

    def test_words(self):
        tokenizer = self.theirs.pipeline.tokenizers["qwen3"]
        for prompt in (outpaint.DEFAULT_PROMPT, " \u628a\u4e24\u8fb9\u8865\u4e0a\n<think> x", "word " * 700):
            with self.subTest(prompt=prompt[:20]):
                ids, words = self.ours.ids(prompt)
                told = tokenizer.tokenize(prompt=prompt, max_length=512)
                self.assertEqual(np.array(told.input_ids)[0].tolist(), ids)
                self.assertEqual(int(np.array(told.attention_mask).sum()), words)
                theirs = self.theirs.pipeline._encode_prompt_pair(prompt=prompt, negative_prompt=" ", guidance=1.0)[0]
                self.assertClose(theirs, self.ours.read(prompt), 1e-3)

    def test_a_reference_is_cut_to_whole_tokens_of_a_megapixel_at_most(self):
        from mflux.models.flux2.variants.edit.flux2_klein_edit_helpers import _Flux2KleinEditHelpers
        from mflux.utils.image_util import ImageUtil

        for size, mode in (((100, 75), "RGB"), ((1500, 1100), "RGB"), ((64, 48), "RGBA"), ((90, 33), "L")):
            pixels = np.random.default_rng(1).integers(0, 255, (size[1], size[0], len(mode)), np.uint8).squeeze()
            shown = Image.fromarray(pixels, mode)
            theirs = _Flux2KleinEditHelpers.prepare_reference_image(ImageUtil.load_image(shown).convert("RGB"))
            np.testing.assert_array_equal(np.asarray(theirs), np.asarray(klein_engine.reference(shown)))
        with self.assertRaises(ValueError):
            klein_engine.reference(Image.new("RGB", (15, 400)))

    def test_pictures_to_latents_and_back(self):
        from mflux.models.flux2.variants.edit.flux2_klein_edit_helpers import _Flux2KleinEditHelpers

        path = self.directory / "reference.png"
        noise = np.random.default_rng(2).integers(0, 255, (6, 8, 3), np.uint8)
        Image.fromarray(noise).resize((112, 80), Image.Resampling.BICUBIC).save(path)
        pipeline = self.theirs.pipeline
        theirs, places = _Flux2KleinEditHelpers.prepare_reference_image_conditioning(
            vae=pipeline.vae, tiling_config=None, image_paths=[path])
        ours = self.ours.encode(Image.open(path))
        self.assertClose(theirs, ours.flatten(2).transpose(1, 2), 1e-4)
        np.testing.assert_array_equal(np.array(places)[0], klein.places(5, 7, klein_engine.FIRST_REFERENCE))
        latents, latents_ = both((1, 128, 5, 7), 5)
        module = self.ours.vae.module
        self.assertClose(pipeline.vae.decode_packed_latents(latents),
                         self.ours.keeper.run(self.ours.vae, 0, lambda: module.decode(latents_, torch.float32)), 1e-4)

    def test_levels_of_noise(self):
        from mflux.models.common.config.config import Config
        from mflux.models.common.config.model_config import ModelConfig

        for steps, width, height in ((4, 1024, 768), (1, 256, 256), (9, 1600, 1200)):
            told = Config(model_config=ModelConfig.flux2_klein_4b(), num_inference_steps=steps, width=width,
                          height=height, guidance=1.0, scheduler="flow_match_euler_discrete").scheduler
            np.testing.assert_allclose(np.array(told.sigmas), klein.sigmas(steps, width * height // 256), atol=1e-6)

    def test_outpainting(self):
        """The whole way, with the LoRA; the picture's parts to fill are green."""
        noise = np.random.default_rng(4).integers(0, 255, (6, 8, 3), np.uint8)
        canvas = Image.new("RGB", (160, 100), (0, 255, 0))
        canvas.paste(Image.fromarray(noise).resize((90, 100), Image.Resampling.BICUBIC), (30, 0))
        path = self.directory / "green.png"
        canvas.save(path)
        for prompt, size, steps, seed in ((outpaint.DEFAULT_PROMPT, (160, 96), 4, 7), ("sea", (96, 128), 2, 2**70 + 3)):
            with self.subTest(prompt=prompt[:20]):
                told, results = [], []
                for outpainter in (self.theirs, self.ours):
                    told.append([])
                    results.append(np.asarray(outpainter.render(
                        str(path), *size, prompt, steps, seed, lambda step, total, _: told[-1].append((step, total)),
                        lambda: None), np.int16))
                self.assertEqual(*told)
                self.assertEqual(told[0], [(step, steps) for step in range(1, steps + 1)])
                self.assertEqual(results[0].shape, (size[1], size[0], 3))
                self.assertGreater(results[0].std(), 5, "an empty picture proves nothing")
                self.assertLessEqual(np.abs(results[0] - results[1]).max(), 1)

    def test_the_lora_is_beside_every_layer_it_names(self):
        layers = self.ours.transformer.linear_layers()
        beside = [path for path, layer in layers.items() for _ in layer.adapters]
        self.assertEqual(len(beside), 8 + 2 * 8 + 3 * 2)
        self.assertEqual(len(set(beside)), len(beside))


if __name__ == "__main__":
    unittest.main()
