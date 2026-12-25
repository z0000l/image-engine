"""Anima from words to pixels, by the Mac's backend (mflux) and by its PyTorch twin, with the same small random model at
8 bits in files laid out as the real ones are."""

import random
import unittest
from functools import partial
from unittest.mock import patch

import numpy as np
import torch

from test_torch_zimage import tokenizer
from torch_parity import ParityTest, both, mx

from aigc_engine.models import ModelVariant
from aigc_engine.pytorch import anima, anima_engine
from aigc_engine.pytorch.backend import TorchBackend
from aigc_engine.pytorch.residency import Keeper

TEXT = dict(hidden_size=64, num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1, intermediate_size=128,
            head_dim=32)


def small_t5(path):
    """A tokenizer that ends a text with </s> as T5's does."""
    from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    letters = "▁abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789,.:()'-\u4e00\u53ea\u732b\u5728\u7a97\u8fb9"
    words = [("<pad>", 0.0), ("</s>", 0.0), ("<unk>", 0.0), *((letter, -5.0) for letter in letters), ("▁the", -2.0)]
    made = Tokenizer(models.Unigram(words, 2, False))
    made.normalizer = normalizers.Replace(Regex(" {2,}"), " ")
    made.pre_tokenizer = pre_tokenizers.Metaspace()
    made.post_processor = processors.TemplateProcessing(single="$A </s>", pair="$A </s> $B </s>",
                                                        special_tokens=[("</s>", 1)])
    return PreTrainedTokenizerFast(tokenizer_object=made, eos_token="</s>", pad_token="<pad>", unk_token="<unk>")


class AnimaTest(ParityTest):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from transformers import AutoTokenizer

        from mflux.models.anima import anima_initializer as initializer
        from mflux.models.anima.weights.anima_weight_definition import AnimaWeightDefinition
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.common.tokenizer import tokenizer_loader
        from mflux.models.common.weights.saving.model_saver import ModelSaver
        from mlx import nn

        from aigc_engine.mflux_backend import MfluxBackend

        words = {"qwen3": AutoTokenizer.from_pretrained(tokenizer()), "t5": small_t5(cls.directory)}
        # The class the real files name rebuilds T5's own tokenizer; this one is read as it is.
        tokenizer_loader.transformers.T5Tokenizer = type(words["t5"])
        cls.addClassCleanup(delattr, tokenizer_loader.transformers, "T5Tokenizer")
        cls.enterClassContext(patch.object(ModelConfig, "precision", mx.float32))
        small = dict(dim=128, num_blocks=3, num_heads=2, context_dim=64, adaln_lora_dim=64)
        cls.enterClassContext(patch.object(initializer, "AnimaTransformer", partial(initializer.AnimaTransformer, **small)))
        cls.enterClassContext(patch.dict(initializer.QWEN3_06B_CONFIG, TEXT))

        class Built:
            tokenizers = {name: type("Wrapped", (), {"tokenizer": each}) for name, each in words.items()}
            vae, transformer = initializer.QwenVAE(), initializer.AnimaTransformer()
            text_encoder = initializer.Qwen3TextEncoder(**initializer.QWEN3_06B_CONFIG)

        for number, module in enumerate((Built.vae, Built.transformer, Built.text_encoder)):
            cls.randomized(cls, module, number)
        nn.quantize(Built.transformer, 64, 8, class_predicate=AnimaWeightDefinition.quantization_predicate)
        path = cls.directory / "anima-q8"
        ModelSaver.save_model(Built, 8, str(path), AnimaWeightDefinition)
        cls.turbo = ModelVariant("anima", "anima-turbo", path, "anima-turbo-q8")
        cls.aesthetic = ModelVariant("anima", "anima-aesthetic", path, "anima-aesthetic-q8")
        sizes = dict(transformer=dict(dim=128, layers=3, heads=2, words=64, narrow=64), adapter=dict(dim=64), text=TEXT)
        cls.keeper = Keeper()
        cls.enterClassContext(patch.object(anima_engine, "Anima", partial(
            anima_engine.Anima, keeper=cls.keeper, sizes=sizes)))
        cls.theirs, cls.ours = MfluxBackend(), TorchBackend()
        for backend in (cls.theirs, cls.ours):
            backend.load(cls.turbo)
            cls.addClassCleanup(backend.unload)

    def test_the_real_model_has_the_sizes_the_mac_builds_it_with(self):
        from mflux.models.anima.model.anima_transformer.anima_transformer import AnimaTransformer

        theirs, ours, adapter = AnimaTransformer(), anima.Transformer(), anima.Adapter()
        self.assertEqual(len(theirs.blocks), len(ours.blocks))
        self.assertEqual(theirs.blocks[0].self_attn.num_heads, ours.blocks[0].self_attn.heads)
        for path in ("cross_attn.k_proj", "mlp.layer1", "self_attn.q_norm"):
            block, name = path.split(".")
            self.assertEqual(getattr(getattr(theirs.blocks[0], block), name).weight.shape,
                             getattr(getattr(ours.blocks[0], block), name).shape)
        self.assertEqual(theirs.blocks[0].adaln_modulation_mlp[2].weight.shape, ours.blocks[0].adaln_modulation_mlp["2"].shape)
        self.assertEqual(theirs.llm_adapter.embed.weight.shape, adapter.embed.shape)
        self.assertEqual((len(theirs.llm_adapter.blocks), theirs.llm_adapter.blocks[0].self_attn.num_heads),
                         (len(adapter.blocks), adapter.blocks[0].self_attn.heads))

    def test_weights_of_words(self):
        from mflux.models.anima.model.anima_text_encoder.anima_prompt_weights import AnimaPromptWeights

        chance = random.Random(0)
        prompts = ["", "a cat", "(a cat)", "a (white:1.3) cat", "((a) b:0.5) c", r"a \(b\) (c\))", "(a:x) (:2) (a:b:2)",
                   ") ( a", "(a", "()", "((((x))))"]
        prompts += ["".join(chance.choice("ab ()():.12\\,") for _ in range(chance.randint(1, 24))) for _ in range(3000)]
        for prompt in prompts:
            self.assertEqual(anima.weighted(prompt), AnimaPromptWeights.parse(prompt), prompt)
        for prompt in ("(a:nan)", "(a:1e99)", "(a:inf) b"):
            with self.assertRaises(ValueError):
                anima.weighted(prompt)

    def test_words(self):
        model = self.theirs.model
        for prompt in ("\u4e00\u53ea\u732b in the window", "", "a (white:1.3) cat, (sitting)", "(a:0.7)", "a, b " * 300,
                       "(the:1.2) cat " * 900):
            with self.subTest(prompt=prompt[:20]):
                self.assertClose(model._encode_prompt(prompt), self.ours.model.read(prompt), 1e-3)

    def test_a_pass_of_the_transformer(self):
        model = self.ours.model
        (latents, latents_), (words, words_) = both((1, 16, 10, 14), 1), both((1, 530, 64), 2)
        theirs = self.theirs.model.transformer(latents, mx.array([0.7]), words)
        module = model.transformer.module
        ours = self.keeper.run(model.transformer, 0, lambda: module(latents_, words_, 0.7, module.rope(5, 7)))
        self.assertClose(theirs, ours, 1e-3)

    def test_a_picture_in_strips_is_the_picture(self):
        (latents, latents_), model = both((1, 16, 44, 9), 3), self.ours.model
        theirs = self.theirs.model.vae.decode(latents)[:, :, 0]
        for low, pixels in ((128, 1 << 20), (16, 16)):
            with patch.multiple(anima.Decoder, low_rows=low, strip_pixels=pixels):
                ours = self.keeper.run(model.vae, 0, lambda: model.vae.module.decode(latents_))
            self.assertClose(theirs, ours, 1e-3)

    def test_the_way_from_noise(self):
        from mflux.models.anima.model.anima_scheduler import AnimaSampler, AnimaScheduler

        for steps, seed in ((1, 3), (2, 4), (10, 5), (30, 2**64 - 1)):
            with self.subTest(steps=steps):
                sigmas = AnimaScheduler.compute_sigmas(steps)
                np.testing.assert_array_equal(np.array(sigmas), anima.sigmas(steps))
                theirs, ours = AnimaSampler.make("er_sde", sigmas, seed), anima.Sampler(steps, seed)
                x, x_ = both((1, 4, 6, 5), seed % 100)
                for i in range(steps):
                    self.assertAlmostEqual(theirs.sigma(i).item(), ours.levels[i], 6)
                    x, x_ = theirs.step(i, x, None, mx.sin(3 * x)), ours.step(i, x_, torch.sin(3 * x_))
                    self.assertClose(x, x_, 1e-4)
        for steps in (0, 1001):
            with self.assertRaises(ValueError):
                anima.sigmas(steps)

    def test_drawing(self):
        for variant, prompt, size, more, seed in (
                (self.turbo, "\u4e00\u53ea\u732b (the window:1.2)", (112, 80), dict(steps=None), 7),
                (self.turbo, "the sea", (64, 96), dict(steps=1), 2**64 - 5),
                (self.aesthetic, "the sea", (96, 64), dict(steps=4, cfg=3.0, negative="a cat"), 11),
                (self.aesthetic, "the sea", (64, 64), dict(steps=2), 12)):
            with self.subTest(variant=variant.version, **more):
                told, results = [], []
                for backend in (self.theirs, self.ours):
                    told.append([])
                    results.append(backend.generate(
                        variant, dict(prompt=prompt, width=size[0], height=size[1], **more), seed,
                        lambda step, total, _: told[-1].append((step, total)), lambda: None))
                theirs, ours = (np.asarray(result.image, np.int16) for result in results)
                self.assertEqual(*told)
                self.assertEqual(len(told[0]), more["steps"] or 10)
                self.assertEqual(*((result.steps, result.guidance) for result in results))
                if variant.uses_cfg:
                    self.assertEqual(*(result.negative_prompt for result in results))
                self.assertEqual(theirs.shape, (size[1], size[0], 3))
                self.assertGreater(theirs.std(), 5, "an empty picture proves nothing")
                self.assertLessEqual(np.abs(theirs - ours).max(), 1)


if __name__ == "__main__":
    unittest.main()
