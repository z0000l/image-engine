"""Qwen-Image-2.1 edits and answers, from words and pictures to pixels and words, by the Mac's engine (mflux) and by its
PyTorch twin with the same small random models in one folder, laid out as the real one is."""

import json
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from torch_parity import ParityTest, both, mx

from aigc_engine import backends, local_edit, paths, qwen_edit
from aigc_engine.memory import read_weights
from aigc_engine.pytorch import qwen21, qwen21_vae, qwen_engine
from aigc_engine.pytorch.qwen3vl import TextModel
from aigc_engine.pytorch.residency import Keeper

TRANSFORMER = dict(in_channels=64, out_channels=64, num_layers=3, attention_head_dim=32, num_attention_heads=4,
                   context_in_dim=64, mlp_ratio=2, axes_dims_rope=[8, 12, 12], eps=1e-6, patch_size=1,
                   causal_condition=True)
TEXT = dict(
    image_token_id=151655,
    text_config=dict(vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                     num_attention_heads=4, num_key_value_heads=2, head_dim=32, rms_norm_eps=1e-6, attention_bias=False,
                     max_position_embeddings=262144, rope_theta=5000000,
                     rope_scaling=dict(mrope_interleaved=True, mrope_section=[6, 5, 5])),
    vision_config=dict(hidden_size=64, num_heads=4, intermediate_size=96, depth=4, num_position_embeddings=36,
                       out_hidden_size=64, deepstack_visual_indexes=[0, 2, 3], patch_size=16, temporal_patch_size=2,
                       in_channels=3, spatial_merge_size=2))
VAE = dict(base_dim=8, decoder_base_dim=12, z_dim=64, dim_mult=[1, 2, 4, 8, 8], num_res_blocks=2,
           temperal_downsample=[False, True, True, True], in_channels=4, out_channels=4, attn_scales=[],
           is_residual=True, latents_mean=np.linspace(-0.4, 0.3, 64).tolist(),
           latents_std=np.linspace(0.6, 1.4, 64).tolist())
SIDE = 288  # what is drawn at in place of a megapixel; the vision processor refuses pictures under 256×256


def picture(seed, size, mode="RGB"):
    small = np.random.default_rng(seed).integers(0, 255, (5, 6, len(mode)), np.uint8)
    return Image.fromarray(small, mode).resize(size, Image.Resampling.BICUBIC)


class QwenTest(ParityTest):
    bits = 8

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        real = paths.MODELS / "qwen21-edit"
        if not real.is_dir():
            raise unittest.SkipTest("The Qwen tokenizer is not here.")
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit

        cls.enterClassContext(patch.object(ModelConfig, "precision", mx.float32))
        cls.model = cls.directory / "qwen"
        cls.model.mkdir()
        for name in ("processor", "scheduler", "model_index.json"):
            (cls.model / name).symlink_to(real / name)
        cls.write_models()
        cls.enterClassContext(patch.multiple(qwen_edit, MODEL=cls.model, BASE=SIDE, MAX_BASE=2 * SIDE))
        cls.theirs = QwenImage21Edit(model_path=str(cls.model), model_config=ModelConfig.qwen_image_21_turbo())
        read_weights(cls.theirs)
        cls.ours = qwen_engine.QwenImage(cls.model, Keeper(), kept=torch.float32)

    @classmethod
    def write_models(cls):
        from mflux.models.qwen21.model.qwen21_text_encoder.text_encoder import QwenImage21TextEncoder
        from mflux.models.qwen21.model.qwen21_transformer.qwen_image21_transformer import QwenImage21Transformer
        from mflux.models.qwen21.model.qwen21_vae.vae import QwenImage21VAE
        from mflux.models.qwen21.weights.qwen_image21_weight_definition import QwenImage21WeightDefinition
        from mlx import nn
        from mlx.utils import tree_flatten

        for name, kind, config in (("transformer", QwenImage21Transformer, TRANSFORMER),
                                   ("text_encoder", QwenImage21TextEncoder, TEXT), ("vae", QwenImage21VAE, VAE)):
            module = cls.randomized(cls, kind(config))
            if name != "vae":
                nn.quantize(module, bits=cls.bits, class_predicate=QwenImage21WeightDefinition.quantization_predicate)
            folder = cls.model / name
            folder.mkdir()
            (folder / "config.json").write_text(json.dumps(config))
            mx.save_safetensors(str(folder / "0.safetensors"), dict(tree_flatten(module.parameters())),
                                {"quantization_level": str(cls.bits), "mflux_version": "0.24.0"})

    def test_reading_words_and_pictures(self):
        shown = [picture(1, (256, 288), "RGBA"), picture(2, (320, 224), "RGBA")]
        for prompt, pictures in (("\u628a\u8863\u670d\u6362\u6210\u7ea2\u8272 a red coat", shown), ("", shown[:1])):
            with self.subTest(prompt=prompt):
                theirs, slots = self.theirs._encode_prompt(prompt, pictures)
                ours, seen = self.ours.read(prompt, pictures)
                np.testing.assert_array_equal(np.array(slots), seen)
                self.assertClose(theirs, ours, 1e-3)

    def test_answering(self):
        for seed, longest in ((1, 12), (2, 1)):
            shown = picture(seed, (300, 200))
            theirs = self.theirs._vision_reply("\u56fe\u91cc\u6709\u4ec0\u4e48\uff1f", [shown], longest)
            self.assertTrue(theirs)
            self.assertEqual(theirs, self.ours.ask(shown, "\u56fe\u91cc\u6709\u4ec0\u4e48\uff1f", longest))

    def test_an_answer_ends_at_a_stop_word(self):
        said, answer = [], TextModel.answer

        def noting(*arguments):
            said.append(answer(*arguments))
            return said[-1]

        self.enterContext(patch.object(TextModel, "answer", noting))
        shown = picture(1, (300, 200))
        self.ours.ask(shown, "x", 6)
        self.assertEqual(len(said[0]), 6)
        stop = said[0][3]
        with patch.object(qwen_engine, "STOPS", (self.ours.tokenizer.id_to_token(stop),)):
            self.ours.ask(shown, "x", 6)
        self.assertEqual(said[1], said[0][:said[0].index(stop)])

    def test_pictures_to_latents_and_back(self):
        from mflux.models.qwen21.latent_creator.qwen_image21_latent_creator import QwenImage21LatentCreator

        shown = picture(3, (96, 672), "RGBA")
        pixels = mx.array(np.asarray(shown).astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]
        theirs = QwenImage21LatentCreator.pack_latents(self.theirs.vae.encode(pixels))
        self.assertClose(theirs, self.ours.encode(shown), 1e-4)
        latents, latents_ = both((1, 64, 42, 6), 4)
        whole = np.array(self.theirs.vae.decode(latents[:, :, None]))
        vae = self.ours.vae
        for low, strip in ((16, 16384), (7, 400), (1000, 10**9)):
            with self.subTest(low=low, strip=strip), patch.multiple(qwen21_vae, LOW_ROWS=low, STRIP_PIXELS=strip):
                ours = self.ours.keeper.run(vae, 0, lambda: vae.module.decode(latents_))[:, :whole.shape[1]]
                self.assertClose(whole.reshape(ours.shape), ours, 2e-4)

    def test_levels_of_noise(self):
        from mflux.models.common.config.config import Config
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.qwen21.model.qwen21_scheduler import Qwen21TurboScheduler

        config = ModelConfig.qwen_image_21_turbo()
        for steps in (8, 4, 12):
            told = np.array(Config(model_config=config, num_inference_steps=steps, width=256, height=256, guidance=1.0,
                                   scheduler=Qwen21TurboScheduler.for_model(config, "linear")).scheduler.sigmas)
            np.testing.assert_allclose(told, qwen21.sigmas(steps), atol=1e-6)
            for sigma in told[:-1]:
                theirs = (mx.array([float(sigma)]) * 1000).astype(mx.bfloat16) / 1000
                self.assertEqual(float(theirs.astype(mx.float32).item()), qwen21.seen_level(sigma))

    def edited(self, shown, prompt="\u628a\u80cc\u666f\u6362\u6210\u6d77\u8fb9", size=(250, 290), **options):
        """The same edit through `qwen_edit.edit` on both."""
        told, results = [], []
        self.enterContext(patch.object(qwen_engine, "qwen_image", lambda _path: self.ours))
        for library in ("mlx", "torch"):
            told.append([])
            with patch.dict("os.environ", {backends.ENV: library}):
                results.append(qwen_edit.edit(shown, prompt, *size, 2**40 + 7, 4,
                                              lambda step, steps, _: told[-1].append((step, steps)), **options))
        self.assertEqual(told, [[(1, 4), (2, 4), (3, 4), (4, 4)]] * 2)
        theirs, ours = results
        for a, b in ((theirs.image, ours.image), (theirs.drawn, ours.drawn)):
            self.assertEqual(a is None, b is None)
            if a is not None:
                a, b = np.asarray(a, np.int16), np.asarray(b, np.int16)
                self.assertEqual(a.shape, b.shape)
                self.assertGreater(a.std(), 5, "an empty picture proves nothing")
                self.assertLessEqual(np.abs(a - b).max(), 1)
        self.assertEqual((theirs.steps, theirs.guidance, theirs.negative_prompt),
                         (ours.steps, ours.guidance, ours.negative_prompt))
        return theirs, ours

    def test_edits(self):
        path, other = self.directory / "a.png", self.directory / "b.png"
        picture(5, (500, 580)).save(path)
        picture(6, (200, 100), "RGBA").save(other)
        self.edited(path)
        self.edited(picture(7, (600, 300)), "x" * 300, references=(other,))
        theirs, _ = self.edited(path, size=(400, 464))
        self.assertIsNotNone(theirs.drawn)

    def test_part_of_a_picture(self):
        mask = np.zeros((290, 250), np.uint8)
        mask[100:200, 60:160] = 255
        theirs, ours = self.edited(picture(8, (250, 290)), hold=local_edit.band(mask, 40))
        np.testing.assert_allclose(theirs.let_go, ours.let_go, atol=1e-6)

    def test_a_drawing_at_exactly_the_requests_size(self):
        shown, says = picture(9, (384, 320)), np.zeros((320, 384), np.uint8)
        says[60:200, 100:300] = 255
        says[200:260] = 120
        hold = local_edit.weights_of(Image.fromarray(says), (320, 272))
        with patch.object(qwen_edit, "BASE", 2 * SIDE):  # what is usually the least is more than this one asks for
            theirs, ours = self.edited(shown, size=(320, 272), exact=True, hold=hold)
        np.testing.assert_allclose(theirs.let_go, ours.let_go, atol=1e-6)
        _, ours = self.edited(shown, size=(480, 400), exact=True)
        self.assertIsNone(ours.drawn)
        # Given pictures of its own to see, the model does not see the one drawn on, which it is still held to.
        other = self.directory / "b.png"
        picture(6, (200, 240), "RGBA").save(other)
        beside, _ = self.edited(shown, size=(320, 272), hold=hold, exact=True, references=(other,))
        alone, _ = self.edited(shown, size=(320, 272), hold=hold, exact=True)
        self.assertGreater(np.abs(np.asarray(beside.image, np.int16) - np.asarray(alone.image, np.int16)).max(), 5)

    def test_the_model_is_not_asked_before_anything_is_let_go(self):
        shown, says = picture(9, (320, 272)), np.zeros((272, 320), np.uint8)
        says[60:200, 100:300] = 200   # let go for the last of four steps
        hold = local_edit.weights_of(Image.fromarray(says), (320, 272))
        self.edited(shown, size=(320, 272), exact=True, hold=hold)
        held = (shown, local_edit.latent_weights(hold, 17, 20))
        model, asked = type(self.ours.transformer.module), []
        forward, free = model.forward, qwen_engine.free

        def noting(*arguments, **options):
            asked.append(1)
            return forward(*arguments, **options)

        class Always(np.ndarray):
            def any(self):
                return True

        with patch.object(model, "forward", noting):
            once = self.ours.edit([shown], "x", SIDE, (320, 272), 1, 4, held=held)
            self.assertEqual(len(asked), 1)
            with patch.object(qwen_engine, "free", lambda *arguments: free(*arguments).view(Always)):
                every = self.ours.edit([shown], "x", SIDE, (320, 272), 1, 4, held=held)
        self.assertEqual(len(asked), 5)
        self.assertEqual(once.image.tobytes(), every.image.tobytes())

    def test_what_comes_before_the_picture_may_wait_in_the_computers_memory(self):
        shown, model = [picture(1, (256, 288), "RGBA")], type(self.ours.transformer.module)
        whole = self.ours.edit(shown, "x", SIDE, (256, 256), 1, 2)
        aside, read = [], model.read

        def noting(*arguments):
            aside.append(arguments[-1])
            return read(*arguments)

        with patch.object(Keeper, "free", lambda self: 0), patch.object(model, "read", noting):
            small = self.ours.edit(shown, "x", SIDE, (256, 256), 1, 2)
        self.assertEqual(aside, ["cpu"])
        self.assertEqual(whole.image.tobytes(), small.image.tobytes())


if __name__ == "__main__":
    unittest.main()
