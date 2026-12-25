"""MOSS in PyTorch against the Mac's MLX models, with small random weights."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from torch_parity import ParityTest, both, mx

from aigc_engine.memory import read_weights
from aigc_engine.pytorch import flux2_vae, moss, qwen35

SMALL = dict(dim=64, num_heads=2, num_layers=3, text_dim=40, latent_channels=16)
TEXT = dict(vocab_size=100, hidden_size=64, intermediate_size=96, num_hidden_layers=8, num_attention_heads=4,
            num_key_value_heads=2, head_dim=48, partial_rotary_factor=0.5, linear_num_key_heads=2,
            linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=8)


class TransformerTest(ParityTest):
    def models(self, bits=None):
        from mflux.models.moss_image.model.moss_image_transformer.moss_image_transformer import MOSSImageTransformer

        theirs = self.randomized(MOSSImageTransformer(ffn_dim=128, **SMALL))
        if bits:
            import mlx.nn as nn
            nn.quantize(theirs, group_size=64, bits=bits, class_predicate=lambda _, layer: (
                isinstance(layer, nn.Linear) and layer.weight.shape[-1] % 64 == 0))
        ours = moss.Transformer(hidden=128, dim=64, heads=2, depth=3, text_dim=40, channels=16)
        return theirs, self.twin(theirs, ours, ours.layers)

    def test_drawing_and_the_skipped_layer(self):
        theirs, held = self.models()
        (x, x_), (text, text_) = both((1, 16, 5, 7), 1), both((1, 11, 40), 2)
        for skip in (frozenset(), frozenset({1})):
            self.assertClose(theirs(x, 730.0, text, skip), held.module(x_, 730.0, text_, skip), 2e-5)

    def test_eight_bit_weights(self):
        theirs, held = self.models(bits=8)
        self.assertIsNotNone(held.module.layers[0].proj["q"].scales)
        (x, x_), (text, text_) = both((1, 16, 5, 7), 1), both((1, 11, 40), 2)
        self.assertClose(theirs(x, 730.0, text), held.module(x_, 730.0, text_), 2e-5)

    def test_references_in_every_way_an_edit_lora_was_trained(self):
        from aigc_engine.moss_edit_transformer import ReferenceTransformer
        from aigc_engine.moss_reference import EDIT_FORMATS

        theirs, held = self.models()
        (x, x_), (text, text_) = both((1, 16, 4, 6), 1), both((1, 9, 40), 2)
        refs = [both((1, 16, 4, 6), 3), both((1, 16, 2, 3), 4)]
        bias, bias_ = both((1, 9), 5)
        for method in sorted({method for method, _ in EDIT_FORMATS.values()}):
            for count in (1, 2):
                a = ReferenceTransformer(theirs, [r[0] for r in refs[:count]], method, lambda: None)
                b = moss.ReferenceTransformer(held.module, [r[1] for r in refs[:count]], method, torch.float32,
                                              lambda: None)
                places = sum(r[0].shape[2] * r[0].shape[3] for r in refs[:count])
                for weight, weight_ in ((0.0, 0.0), (-0.7, -0.7), both((places,), 6)):
                    a.ref_bias, b.ref_bias = weight, weight_
                    for words, words_ in ((None, None), (bias, bias_)):
                        with self.subTest(method=method, count=count, weight=type(weight).__name__, words=words is None):
                            self.assertClose(a(x, 250.0, text, words), b(x_, 250.0, text_, words_), 3e-5)

    def test_noise_levels(self):
        from mflux.models.moss_image.model.moss_image_scheduler.moss_image_scheduler import MOSSImageScheduler

        from types import SimpleNamespace
        for steps in (1, 4, 8, 50):
            config = SimpleNamespace(num_inference_steps=steps, model_config=None, width=1024, height=1024)
            np.testing.assert_array_equal(np.array(MOSSImageScheduler(config).sigmas), moss.sigmas(steps))


class LoraTest(ParityTest):
    """Every way a LoRA is written that the Mac's engine reads, beside its own reading."""

    def files(self):
        import json

        rng = np.random.default_rng(3)

        def pair(rows, columns, rank=4):
            return rng.standard_normal((rank, columns)) * 0.2, rng.standard_normal((rows, rank)) * 0.2

        sizes = {"q": (64, 64), "k": (64, 64), "v": (64, 64), "o": (64, 64), "ffn_up_gate": (256, 64),
                 "ffn_down": (64, 128)}

        def dotted(prefix="diffusion_model.", down="lora_A.weight", up="lora_B.weight", alpha=None, layers=(0, 2)):
            out = {}
            for layer in layers:
                for projection, size in sizes.items():
                    base = f"{prefix}layers.{layer}.proj.{projection}"
                    out[f"{base}.{down}"], out[f"{base}.{up}"] = pair(*size)
                    if alpha is not None:
                        out[f"{base}.alpha"] = np.array(alpha)
            return out

        yield "no alpha", dotted(), None
        yield "alpha", dotted(down="lora_down.weight", up="lora_up.weight", alpha=3.0), None
        yield "bare", dotted("", "lora_A", "lora_B"), None
        yield "peft", dotted("base_model.model.", "lora_A.default.weight", "lora_B.default.weight"), {
            "lora_adapter_metadata": json.dumps({"lora_alpha": 2, "alpha_pattern": {"proj.q": 7}, "use_rslora": True})}
        yield "one alpha for the file", dotted("transformer."), {"alpha": "2", "rank": "4"}
        kohya = {}
        for layer in range(3):
            base = f"lora_unet_layers_{layer}_proj"
            for projection, size in (("qkv", (192, 64)), ("ffn_down", (64, 128))):
                kohya[f"{base}_{projection}.lora_down.weight"], kohya[f"{base}_{projection}.lora_up.weight"] = pair(*size)
                kohya[f"{base}_{projection}.alpha"] = np.array(2.0)
        yield "kohya, fused", kohya, None
        lokr = {}
        for layer in range(2):
            base = f"diffusion_model.layers.{layer}.proj"
            lokr[f"{base}.o.lokr_w1"], lokr[f"{base}.o.lokr_w2"] = pair(8, 8, 8)
            lokr[f"{base}.o.alpha"] = np.array(3.0)
            lokr[f"{base}.k.alpha"] = np.array(3.0)
            # 192 rows out of 16 × 12: a third of them stops within a row of w1.
            lokr[f"{base}.qkv.lokr_w1"] = rng.standard_normal((16, 8)) * 0.2
            lokr[f"{base}.qkv.lokr_w2_a"], lokr[f"{base}.qkv.lokr_w2_b"] = (
                rng.standard_normal((12, 2)) * 0.2, rng.standard_normal((2, 8)) * 0.2)
            lokr[f"{base}.qkv.alpha"] = np.array(3.0)
        yield "lokr", lokr, None

    def test_every_layout(self):
        from mflux.models.common.lora.mapping.lora_loader import LoRALoader
        from mflux.models.moss_image.weights.moss_image_lora_mapping import MOSSImageLoRAMapping

        from aigc_engine.loras import enable_lokr, prepare_lora
        from aigc_engine.pytorch.adapters import moss_adapters

        enable_lokr()
        self.enterContext(patch("aigc_engine.loras.LORA_DIR", self.directory))
        (x, x_), (text, text_) = both((1, 16, 5, 7), 1), both((1, 11, 40), 2)
        paths = []
        for name, weights, metadata in self.files():
            path = self.directory / f"{name}.safetensors"
            mx.save_safetensors(str(path), {k: mx.array(v.astype(np.float32)) for k, v in weights.items()}, metadata)
            paths.append(path)
        for name, used in (*((path.stem, [path]) for path in paths), ("two at once", paths[1:3] + paths[-1:])):
            with self.subTest(name):
                theirs, held = TransformerTest.models(self)
                plain = np.array(theirs(x, 730.0, text))
                scales = [0.8, -0.5, 1.3][:len(used)]
                # The Mac's engine writes a LoKr's change rounded to bfloat16; not here, to compare the reading alone.
                with patch.object(mx, "bfloat16", mx.float32):
                    prepared = [str(prepare_lora(path)) for path in used]
                LoRALoader.load_and_apply_lora(lora_mapping=MOSSImageLoRAMapping.get_mapping(), transformer=theirs,
                                               bake_lora=False, lora_paths=prepared, lora_scales=scales)
                read_weights(theirs)
                layers = held.linear_layers()
                for path, scale in zip(used, scales):
                    held.add(moss_adapters(path, path.stem, scale, layers))
                held.place(float("inf"))
                changed = theirs(x, 730.0, text)
                self.assertGreater(np.abs(np.array(changed) - plain).max(), 1e-2)
                self.assertClose(changed, held.module(x_, 730.0, text_), 3e-5)

    def test_what_does_not_fit_is_refused(self):
        from aigc_engine.loras import BadLora
        from aigc_engine.pytorch.adapters import moss_adapters

        _, held = TransformerTest.models(self)
        layers, base = held.linear_layers(), "diffusion_model.layers.0.proj"
        down, up = np.zeros((4, 64)), np.zeros((64, 4))
        for name, weights in {
            "half": {f"{base}.q.lora_A.weight": down},
            "of a layer that is not there": {f"{base.replace('.0.', '.9.')}.q.lora_A.weight": down,
                                             f"{base.replace('.0.', '.9.')}.q.lora_B.weight": up},
            "wrong size": {f"{base}.q.lora_A.weight": down, f"{base}.q.lora_B.weight": np.zeros((60, 4))},
            "dora": {f"{base}.q.lora_A.weight": down, f"{base}.q.lora_B.weight": up,
                     f"{base}.q.dora_scale": np.zeros((64, 1))},
            "twice": {f"{base}.q.lora_A.weight": down, f"{base}.q.lora_B.weight": up,
                      f"{base}.qkv.lora_A.weight": down, f"{base}.qkv.lora_B.weight": np.zeros((192, 4))},
            "tucker": {f"{base}.o.lokr_w1": np.zeros((8, 8)), f"{base}.o.lokr_w2": np.zeros((8, 8)),
                       f"{base}.o.lokr_t2": np.zeros((8, 8))},
            "nothing of this model": {"unet.down.0.weight": down},
        }.items():
            with self.subTest(name), self.assertLogs("aigc_engine.pytorch.adapters", "WARNING"):
                path = self.directory / f"bad {name}.safetensors"
                mx.save_safetensors(str(path), {k: mx.array(v.astype(np.float32)) for k, v in weights.items()})
                with self.assertRaises(BadLora):
                    moss_adapters(path, name, 1.0, layers)
        path = self.directory / "broken.safetensors"
        path.write_bytes(b"not a safetensors file")
        with self.assertLogs("aigc_engine.pytorch.adapters", "WARNING"), self.assertRaises(BadLora):
            moss_adapters(path, "broken", 1.0, layers)


class TextTest(ParityTest):
    """The linear attention adds up along the text in float32, so the two drift apart with its length: about twice as
    far as MLX on the graphics card does from MLX on the processor (9e-5 at 400 words)."""

    def test_text(self):
        from mflux.models.common_models.qwen3_5 import Qwen35TextModel

        theirs = self.randomized(Qwen35TextModel(**TEXT))
        held = self.twin(theirs, ours := qwen35.TextModel(**TEXT), ours.layers)
        for length in (3, 64, 150):
            ids = np.random.default_rng(length).integers(0, 100, length).tolist()
            words, seen = held.module(ids, torch.float32, torch.device("cpu"))
            self.assertIsNone(seen)
            self.assertClose(theirs(mx.array([ids])), words, 3e-4)

    def test_text_with_pictures(self):
        from mflux.models.common_models.qwen3_5 import Qwen35TextModel

        from aigc_engine.moss_vision import _multimodal_text

        theirs = self.randomized(Qwen35TextModel(**TEXT))
        held = self.twin(theirs, ours := qwen35.TextModel(**TEXT), ours.layers)
        ids = np.random.default_rng(0).integers(0, 100, 40).tolist()
        pictures = [(5, *both((12, 64), 1), (1, 6, 8)), (20, *both((4, 64), 2), (1, 4, 4))]
        a, seen = _multimodal_text(theirs, ids, [p[0] for p in pictures], [(p[1], p[3]) for p in pictures])
        b, seen_ = held.module(ids, torch.float32, torch.device("cpu"), [(p[0], p[2], p[3]) for p in pictures])
        self.assertClose(a, b, 3e-4)
        np.testing.assert_array_equal(np.array(seen), seen_.numpy())

    def test_vision_tower(self):
        from aigc_engine.moss_vision import Qwen35Vision

        sizes = dict(depth=2, out_hidden_size=24)
        theirs = self.randomized(Qwen35Vision(64, 4, 96, num_position_embeddings=36, **sizes))
        ours = qwen35.VisionTower(64, 4, 96, 2, 36, 24)
        held = self.twin(theirs, ours, ours.blocks)
        patches, patches_ = both((8 * 6, 3 * 2 * 16 * 16), 1)
        self.assertClose(theirs(patches, (1, 8, 6)), held.module(patches_, (1, 8, 6))[0], 3e-5)


class PictureTest(ParityTest):
    def test_pictures_to_latents_and_back(self):
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.flux2.latent_creator.flux2_latent_creator import Flux2LatentCreator
        from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE

        theirs = self.randomized(Flux2VAE(decoder_block_out_channels=(32, 64, 96, 96)))
        theirs.bn.running_var = mx.abs(theirs.bn.running_var) + 0.1
        held = self.twin(theirs, flux2_vae.Flux2VAE((32, 64, 96, 96)))
        # mflux rounds to bfloat16 after every normalisation; here both compute in float32.
        self.enterContext(patch.object(ModelConfig, "precision", mx.float32))
        pixels, pixels_ = both((1, 3, 64, 48), 1, 0.4)
        a = Flux2LatentCreator.patchify_latents(theirs.normalize_latents(theirs.encode(pixels)))
        self.assertClose(a, held.module.encode(pixels_), 5e-5)
        latents, latents_ = both((1, 128, 4, 3), 2)
        whole = theirs.decode_packed_latents(latents)
        for rows in (128, 24, 7):
            with self.subTest(rows=rows), patch.object(flux2_vae, "STRIP_ROWS", rows):
                self.assertClose(whole, held.module.decode(latents_, torch.float32), 5e-5)


if __name__ == "__main__":
    unittest.main()
