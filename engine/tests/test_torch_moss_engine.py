"""Whole MOSS jobs, from words and pictures to pixels, by the Mac's engine and by its PyTorch twin with the same small
random models."""

import unittest
from functools import partial
from unittest.mock import patch

import numpy as np
from PIL import Image

from torch_parity import ParityTest, mx

from aigc_engine import paths
from aigc_engine.moss_reference import ReferenceImage, ReferenceZones
from aigc_engine.pytorch import device as devices
from aigc_engine.pytorch import moss, moss_engine, residency

TRANSFORMER = dict(dim=64, num_layers=3)
TEXT = dict(hidden_size=48, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
            head_dim=48, partial_rotary_factor=0.5, linear_num_key_heads=2, linear_num_value_heads=4,
            linear_key_head_dim=16, linear_value_head_dim=8)
VISION = dict(depth=1, num_position_embeddings=36)
SIZE = (128, 96)


def picture(seed, size):
    """A smooth coloured picture, so scaling and cutting it means something."""
    small = np.random.default_rng(seed).integers(0, 255, (5, 6, 3), np.uint8)
    return Image.fromarray(small).resize(size, Image.Resampling.BICUBIC)


def spot(size, box):
    mask = Image.new("L", size)
    mask.paste(255, box)
    return mask


class EngineTest(ParityTest):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        tokenizer = paths.MODELS / "q8/tokenizer"
        if not tokenizer.is_dir():
            raise unittest.SkipTest("The MOSS tokenizer is not here.")
        from mflux.models.common.config.model_config import ModelConfig

        cls.model = cls.directory / "q8"
        cls.model.mkdir()
        (cls.model / "tokenizer").symlink_to(tokenizer)
        cls.vision = cls.directory / "vision.safetensors"
        cls.write_models()
        config = ModelConfig.moss_image_sft()
        config.transformer_overrides = dict(TRANSFORMER, ffn_dim=96, num_heads=2, text_dim=48)
        config.text_encoder_overrides = TEXT
        from aigc_engine.moss_vision import Qwen35Vision

        for target, name, value in (
                (ModelConfig, "precision", mx.float32), (ModelConfig, "moss_image_sft", staticmethod(lambda: config))):
            cls.enterClassContext(patch.object(target, name, value))
        for name, value in {
                "aigc_engine.models.MOSS_MODEL": cls.model, "aigc_engine.moss_vision.VISION_WEIGHTS": cls.vision,
                "aigc_engine.moss_vision.Qwen35Vision": partial(Qwen35Vision, 32, 2, 48, out_hidden_size=48, **VISION),
                "aigc_engine.moss_edit.REFINE_WORK_SIZE": 96, "aigc_engine.pytorch.moss_engine.REFINE_WORK_SIZE": 96,
                "aigc_engine.moss_inpaint.work_size": lambda *_: SIZE,
                "aigc_engine.pytorch.moss_engine.work_size": lambda *_: SIZE}.items():
            cls.enterClassContext(patch(name, value))
        from aigc_engine.models import load_moss

        cls.theirs = load_moss(None)
        cls.ours = moss_engine.MossImage(cls.model, cls.vision, sizes=dict(
            transformer=dict(dim=64, depth=3, hidden=96, heads=2, text_dim=48), text=TEXT,
            vision=dict(size=32, heads=2, hidden=48, depth=1, positions=36, out=48)))

    @classmethod
    def write_models(cls):
        from mflux.models.common_models.qwen3_5 import Qwen35TextModel
        from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
        from mflux.models.moss_image.model.moss_image_transformer.moss_image_transformer import MOSSImageTransformer
        from mlx.utils import tree_flatten

        from aigc_engine.moss_vision import Qwen35Vision

        vae = Flux2VAE(decoder_block_out_channels=(96, 192, 384, 384))
        for name, module in (
                ("transformer", MOSSImageTransformer(ffn_dim=96, num_heads=2, text_dim=48, **TRANSFORMER)),
                ("vae", vae), ("text_encoder", Qwen35TextModel(**TEXT)),
                (None, Qwen35Vision(32, 2, 48, out_hidden_size=48, **VISION))):
            cls.randomized(cls, module)
            if module is vae:
                vae.bn.running_var = mx.abs(vae.bn.running_var) + 0.1
            path = cls.vision if name is None else cls.model / name / "model.safetensors"
            path.parent.mkdir(exist_ok=True)
            mx.save_safetensors(str(path), dict(tree_flatten(module.parameters())),
                                {"quantization_level": "None", "mflux_version": "0.24.0"})

    def assertSame(self, theirs, ours):
        a, b = (np.asarray(image, np.int16) for image in (theirs.image, ours.image))
        self.assertEqual(a.shape, b.shape)
        self.assertGreater(a.std(), 5, "an empty picture proves nothing")
        self.assertLessEqual(np.abs(a - b).max(), 1)

    def test_drawing(self):
        from mflux.models.moss_image.variants import MOSSImage

        settings = (MOSSImage.DEFAULT_STEPS, MOSSImage.DEFAULT_GUIDANCE, set(MOSSImage.DEFAULT_UNCOND_SKIP_LAYERS))
        self.assertEqual(settings, (self.ours.DEFAULT_STEPS, self.ours.DEFAULT_GUIDANCE,
                                    self.ours.SKIPPED_WITHOUT_WORDS))
        self.enterContext(patch.object(moss_engine.MossImage, "SKIPPED_WITHOUT_WORDS", frozenset({1})))
        for guidance, seed in ((1.0, 3), (2.5, 2**63 + 5)):
            with self.subTest(guidance=guidance):
                a = self.theirs.generate_image(seed=seed, prompt="\u7a97\u8fb9\u7684\u732b", width=SIZE[0], height=SIZE[1],
                                               num_inference_steps=4, guidance=guidance, uncond_skip_layers=(1,),
                                               negative_prompt="" if guidance != 1 else None)
                told = []
                b = self.ours.generate(seed, "\u7a97\u8fb9\u7684\u732b", *SIZE, 4, guidance, lambda *step: told.append(step[:2]),
                                       lambda: None)
                self.assertSame(a, b)
                self.assertEqual(told, [(1, 4), (2, 4), (3, 4), (4, 4)])
                self.assertEqual((a.steps, a.guidance, a.negative_prompt), (b.steps, b.guidance, b.negative_prompt))

    def edited(self, prompt="\u6362\u6210\u7ea2\u8272", references=1, edit_format="ai-toolkit", strength=1.0, cfg=1.0, zones=None,
               steps=4, shift=None, **options):
        from aigc_engine.moss_edit import generate_moss_edit, prepare_edit

        shown = [ReferenceImage.from_image(picture(seed, size)) for seed, size in ((1, (200, 150)), (2, (90, 160)))]
        shown = tuple(shown[:references])
        a = prepare_edit(self.theirs, prompt, shown, SIZE, edit_format, strength, cfg, lambda: None, zones=zones)
        b = self.ours.prepare_edit(prompt, shown, SIZE, edit_format, strength, cfg, lambda: None, zones=zones)
        theirs, ours = ({key: value(side) if callable(value) else value for key, value in options.items()}
                        for side in ("theirs", "ours"))
        a = generate_moss_edit(self.theirs, 7, prompt, *SIZE, steps, cfg, shift, a, **theirs)
        b = self.ours.generate_edit(7, *SIZE, steps, cfg, shift, b, None, lambda: None, **ours)
        self.assertSame(a, b)
        return a, b

    def test_edits_in_every_format(self):
        from aigc_engine.moss_reference import EDIT_FORMATS

        for edit_format in EDIT_FORMATS:
            for options in (dict(), dict(references=2, cfg=2.0, strength=0.6), dict(shift=3.0, ref_weights=(1.0, 0.4))):
                with self.subTest(edit_format=edit_format, **options):
                    self.edited(edit_format=edit_format, **options)

    def test_parts_of_the_reference_treated_apart(self):
        size = (200, 150)
        zones = ReferenceZones(hidden=spot(size, (20, 20, 90, 100)), ground=spot(size, (0, 0, 40, 150)),
                               first_step=spot(size, (60, 50, 150, 140)), view=spot(size, (100, 0, 200, 80)),
                               picture=picture(9, size))
        self.edited(zones=zones, strength=0.8)
        self.edited(zones=ReferenceZones(first_step=zones.first_step))

    def test_a_region_held_to_the_picture(self):
        from aigc_engine.local_edit import latent_weights
        from aigc_engine.moss_edit import _encode_latent, reference_start

        shown = picture(4, SIZE)
        weights = np.zeros((SIZE[1], SIZE[0]), np.float32)
        weights[20:70, 30:90] = np.linspace(0.1, 1, 60)
        weights = latent_weights(weights, 6, 8)

        def hold(side):
            x0 = _encode_latent(self.theirs.vae, shown, SIZE) if side == "theirs" else self.ours.encode_latent(shown, SIZE)
            return x0, weights

        a, b = self.edited(hold=hold)
        np.testing.assert_array_equal(a.let_go, b.let_go)
        a = reference_start(self.theirs, shown, 7, *SIZE, 4, None, 1)
        b = self.ours.reference_start(shown, 7, *SIZE, 4, None, 1)
        self.assertClose(a["initial_latents"], b["initial_latents"], 1e-4)
        both = {key: partial(lambda key, side: (a if side == "theirs" else b)[key], key) for key in a}
        a_, b_ = self.edited(hold=hold, **both)
        np.testing.assert_array_equal(a_.let_go, b_.let_go)

    def test_from_a_draft_and_the_faces_redrawn(self):
        from aigc_engine.moss_edit import generate_from_picture, refine_moss_edit

        a = generate_from_picture(self.theirs, 5, "\u6d77\u8fb9", picture(6, (64, 48)), *SIZE, 4, 1.0, None)
        b = self.ours.generate_from_picture(5, "\u6d77\u8fb9", picture(6, (64, 48)), *SIZE, 4, 1.0, None, None, lambda: None)
        self.assertSame(a, b)
        regions = [{"box": [0.1, 0.1, 0.4, 0.5], "prompt": "\u8138"}, {"box": [0.5, 0.4, 0.9, 0.9], "prompt": "\u624b"}]
        reference = ReferenceImage.from_image(picture(1, (200, 150)))
        b.image = a.image.copy()
        a = refine_moss_edit(self.theirs, a, regions, 5, reference, "ai-toolkit", 1.0, 1.0, None, lambda: None)
        b = self.ours.refine(b, regions, 5, reference, "ai-toolkit", 1.0, 1.0, None, None, lambda: None)
        self.assertSame(a, b)
        self.assertEqual([r["box"] for r in a.refine], [r["box"] for r in b.refine])

    def test_a_region_drawn_from_words(self):
        from aigc_engine.moss_inpaint import inpaint

        shown, mask = picture(8, (300, 220)), spot((300, 220), (120, 60, 180, 130))
        a = inpaint(self.theirs, shown, mask, "\u4e00\u53ea\u732b", 11, 4)
        b = self.ours.inpaint(shown, mask, "\u4e00\u53ea\u732b", 11, 4, None, lambda: None)
        self.assertSame(a, b)

    def test_the_references_stay_on_the_card_only_beside_the_whole_model(self):
        shown = (ReferenceImage.from_image(picture(1, (200, 150))),)
        prepare = moss.ReferenceTransformer
        model, aside = self.ours.transformer, []

        def noting(*arguments):
            aside.append((arguments[-1], model.waiting))
            return prepare(*arguments)

        def edited(spare):
            """With room for this much beside all of the transformer and what a pass over the reference takes."""
            tokens = SIZE[0] // 16 * (SIZE[1] // 16)
            limit = model.bytes + residency.MARGIN + self.ours._work(tokens) + spare
            self.ours.unload()
            with patch.object(residency, "_limit", return_value=limit), patch.object(moss, "ReferenceTransformer", noting):
                conditioning = self.ours.prepare_edit("x", shown, SIZE, "ai-toolkit", 1.0, 1.0, lambda: None)
                return self.ours.generate_edit(7, *SIZE, 2, 1.0, None, conditioning, None, lambda: None).image.tobytes()

        self.addCleanup(self.ours.unload)
        self.assertEqual(edited(devices.GB), edited(0))
        self.assertEqual(aside, [(None, 0), ("cpu", 0)])

    def test_only_the_last_prompts_are_kept(self):
        self.enterContext(patch.object(self.ours, "prompts", {}))
        first = self.ours.encode_prompt("0")
        for number in range(moss_engine.KEPT_PROMPTS + 1):
            self.ours.encode_prompt(str(number))
        self.assertEqual(list(self.ours.prompts), [str(number) for number in range(1, moss_engine.KEPT_PROMPTS + 1)])
        np.testing.assert_array_equal(self.ours.encode_prompt("0").cpu(), first.cpu())

    def test_a_cancel_stops_between_steps(self):
        class Cancelled(Exception):
            pass

        told = []

        def check():
            if len(told) == 2:
                raise Cancelled

        with self.assertRaises(Cancelled):
            self.ours.generate(1, "\u732b", *SIZE, 4, 1.0, lambda *step: told.append(step), check)
        self.assertEqual(len(told), 2)


if __name__ == "__main__":
    unittest.main()
