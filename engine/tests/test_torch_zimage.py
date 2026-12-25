"""Z-Image-Turbo from words to pixels, by the Mac's backend (mflux) and by its PyTorch twin, with the same small random
model at 8 bits in files laid out as the real ones are."""

import unittest
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from torch_parity import ParityTest, both, mx

from aigc_engine.models import ModelVariant
from aigc_engine.pytorch import zimage, zimage_engine
from aigc_engine.pytorch.backend import TorchBackend
from aigc_engine.pytorch.residency import Keeper

TEXT = dict(hidden_size=64, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, intermediate_size=128,
            head_dim=32)
CACHED = "models--black-forest-labs--FLUX.2-klein-4B/snapshots"  # klein reads words with the same Qwen3


def tokenizer():
    folders = sorted((Path.home() / ".cache/huggingface/hub" / CACHED).glob("*/tokenizer"))
    if not folders:
        raise unittest.SkipTest("Qwen3's tokenizer is not here.")
    return folders[0]


class ZImageTest(ParityTest):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from transformers import AutoTokenizer

        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.common.weights.saving.model_saver import ModelSaver
        from mflux.models.z_image import z_image_initializer as initializer
        from mflux.models.z_image.weights.z_image_weight_definition import ZImageWeightDefinition
        from mlx import nn

        from aigc_engine.mflux_backend import MfluxBackend

        words = AutoTokenizer.from_pretrained(tokenizer())
        cls.enterClassContext(patch.object(ModelConfig, "precision", mx.float32))
        small = dict(dim=192, n_layers=3, n_refiner_layers=2, n_heads=3, cap_feat_dim=64, axes_dims=[16, 24, 24])
        for name, sizes in (("ZImageTransformer", small), ("TextEncoder", TEXT)):
            cls.enterClassContext(patch.object(initializer, name, partial(getattr(initializer, name), **sizes)))

        class Built:
            tokenizers = {"z_image": type("Wrapped", (), {"tokenizer": words})}
            vae, transformer, text_encoder = initializer.VAE(), initializer.ZImageTransformer(), initializer.TextEncoder()

        for number, module in enumerate((Built.vae, Built.transformer, Built.text_encoder)):
            cls.randomized(cls, module, number)
            nn.quantize(module, 64, 8, class_predicate=ZImageWeightDefinition.quantization_predicate)
        path = cls.directory / "zit-q8"
        ModelSaver.save_model(Built, 8, str(path), ZImageWeightDefinition)
        variant = ModelVariant("zit", "z-image-turbo", path, "z-image-turbo-q8")
        sizes = dict(transformer=dict(dim=192, layers=3, refiners=2, heads=3, words=64, axes=(16, 24, 24)), text=TEXT)
        cls.keeper = Keeper()
        cls.enterClassContext(patch.object(zimage_engine, "ZImage", partial(
            zimage_engine.ZImage, keeper=cls.keeper, sizes=sizes, kept=torch.float32)))
        cls.variant, cls.theirs, cls.ours = variant, MfluxBackend(), TorchBackend()
        for backend in (cls.theirs, cls.ours):
            backend.load(variant)
            cls.addClassCleanup(backend.unload)

    def test_the_real_model_has_the_sizes_the_mac_builds_it_with(self):
        from mflux.models.z_image.model.z_image_text_encoder.text_encoder import TextEncoder
        from mflux.models.z_image.model.z_image_transformer.transformer import ZImageTransformer

        theirs, ours = ZImageTransformer(), zimage.Transformer()
        self.assertEqual((theirs.dim, len(theirs.layers), len(theirs.noise_refiner), theirs.n_heads),
                         (ours.dim, len(ours.layers), len(ours.noise_refiner), ours.layers[0].attention.heads))
        self.assertEqual(theirs.layers[0].feed_forward.w1.weight.shape, ours.layers[0].feed_forward.w1.shape)
        self.assertEqual(theirs.cap_embedder[1].weight.shape, ours.cap_embedder[1].shape)
        self.assertEqual(tuple(theirs.rope_embedder.axes_dims), ours.axes)
        theirs, ours = TextEncoder(), zimage.text_encoder()
        self.assertEqual(len(theirs.layers) - 1, len(ours.layers))
        self.assertEqual(theirs.embed_tokens.weight.shape, ours.embed_tokens.shape)
        for name in ("q_proj", "k_proj", "o_proj"):
            self.assertEqual(getattr(theirs.layers[0].self_attn, name).weight.shape,
                             getattr(ours.layers[0].self_attn, name).shape)

    def test_words(self):
        from mflux.models.z_image.model.z_image_text_encoder.prompt_encoder import PromptEncoder

        model = self.theirs.model
        for prompt in ("\u4e00\u53ea\u732b \u5750\u5728\u7a97\u8fb9", " <think>\n x ", "word " * 700):
            with self.subTest(prompt=prompt[:20]):
                theirs = PromptEncoder.encode_prompt(prompt, model.tokenizers["z_image"], model.text_encoder)
                self.assertClose(theirs, self.ours.model.read(prompt)[0], 1e-3)

    def test_a_pass_of_the_transformer(self):
        """Pictures and texts that fill a multiple of 32 tokens, and that do not."""
        model = self.ours.model
        for size, length in (((16, 16), 32), ((10, 14), 45), ((2, 4), 1)):
            with self.subTest(size=size, length=length):
                (latents, latents_), (words, words_) = both((16, 1, *size), 1), both((length, 64), 2)
                theirs = self.theirs.model.transformer(latents, mx.array([0.3]), mx.zeros(2), words)
                module = model.transformer.module
                rope = module.rope(length, size[0] // 2, size[1] // 2)
                ours = self.keeper.run(model.transformer, 0, lambda: module(
                    latents_[:, 0][None], words_[None], np.float32(0.3), rope, torch.float32))
                self.assertClose(theirs[:, 0], ours[0], 1e-3)

    def test_levels_of_noise(self):
        from mflux.models.common.config.config import Config
        from mflux.models.common.config.model_config import ModelConfig

        for steps, width, height in ((9, 1024, 768), (1, 256, 256), (4, 1600, 1200)):
            told = Config(model_config=ModelConfig.z_image_turbo(), num_inference_steps=steps, width=width,
                          height=height).scheduler.sigmas
            np.testing.assert_allclose(np.array(told), zimage.sigmas(steps, width, height), atol=1e-6)

    def test_drawing(self):
        for prompt, size, steps, seed in (("\u4e00\u53ea\u732b", (160, 96), None, 7), ("sea", (100, 130), 2, 2**70 + 3)):
            with self.subTest(prompt=prompt):
                told, results = [], []
                for backend in (self.theirs, self.ours):
                    told.append([])
                    results.append(backend.generate(
                        self.variant, dict(prompt=prompt, width=size[0], height=size[1], steps=steps), seed,
                        lambda step, total, _: told[-1].append((step, total)), lambda: None))
                theirs, ours = (np.asarray(result.image, np.int16) for result in results)
                self.assertEqual(*told)
                self.assertEqual(len(told[0]), steps or 9)
                self.assertEqual(*((result.steps, result.guidance) for result in results))
                self.assertEqual(theirs.shape, (size[1] // 16 * 16, size[0] // 16 * 16, 3))
                self.assertGreater(theirs.std(), 5, "an empty picture proves nothing")
                self.assertLessEqual(np.abs(theirs - ours).max(), 1)


if __name__ == "__main__":
    unittest.main()
