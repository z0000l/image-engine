import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors.numpy import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aigc_engine.loras import BadLora, list_loras, prepare_lora, resolve_lora
from aigc_engine.memory import read_weights

DOTTED = "diffusion_model.layers.0.proj"
FUSED = f"{DOTTED}.qkv"


class LoraTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("aigc_engine.loras.LORA_DIR", self.directory))
        self.down = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]], dtype=np.float32)
        self.up = np.arange(12, dtype=np.float32).reshape(6, 2)
        self.alpha = np.array(4.0, dtype=np.float32)

    def save(self, name, weights):
        path = self.directory / f"{name}.safetensors"
        save_file(weights, path)
        return path

    def test_dotted_passes_through_without_loading_tensors(self):
        path = self.save("dotted", {
            "base_model.model.layers.0.proj.q.lora_A.default.weight": self.down,
            "base_model.model.layers.0.proj.q.lora_B.default": self.up[:2],
            "base_model.model.layers.0.proj.q.alpha": self.alpha,
        })
        with patch("aigc_engine.loras._write_conversion", side_effect=AssertionError("weights loaded")):
            self.assertEqual(prepare_lora(path), path)
        self.assertFalse((self.directory / ".mflux").exists())

    def test_fused_split_and_alpha(self):
        path = self.save("fused", {f"{FUSED}.lora_A.weight": self.down, f"{FUSED}.lora_B.weight": self.up,
                                   f"{FUSED}.alpha": self.alpha})
        weights = load_file(prepare_lora(path))
        full_update = self.up @ self.down
        self.assertEqual(len(weights), 9)
        for index, projection in enumerate("qkv"):
            prefix = f"{DOTTED}.{projection}"
            np.testing.assert_array_equal(weights[f"{prefix}.lora_down.weight"], self.down)
            np.testing.assert_array_equal(weights[f"{prefix}.lora_up.weight"] @ weights[f"{prefix}.lora_down.weight"],
                                          full_update[index * 2:(index + 1) * 2])
            np.testing.assert_array_equal(weights[f"{prefix}.alpha"], self.alpha)

    def test_kohya_and_partial_mapping(self):
        kohya = "lora_unet_layers_0_proj"
        path = self.save("kohya", {f"{kohya}_qkv.lora_down.weight": self.down,
                                   f"{kohya}_qkv.lora_up.weight": self.up,
                                   f"{kohya}_ffn_down.alpha": self.alpha,
                                   f"{kohya}_ffn_down.lora_down.weight": self.down,
                                   f"{kohya}_ffn_down.lora_up.weight": self.up,
                                   "extra": self.alpha})
        with self.assertLogs("aigc_engine.loras", "WARNING") as logs:
            weights = load_file(prepare_lora(path))
        self.assertIn("dropped 1 unmapped keys", logs.output[0])
        self.assertEqual(len(weights), 9)
        np.testing.assert_array_equal(weights[f"{DOTTED}.v.lora_up.weight"], self.up[4:])
        np.testing.assert_array_equal(weights[f"{DOTTED}.ffn_down.alpha"], self.alpha)

    def test_unsupported_layouts_raise(self):
        for name, key, value in (
            ("loha", f"{DOTTED}.q.hada_w1", self.down),
            ("conv", f"{DOTTED}.q.lora_A.weight", self.down.reshape(2, 3, 1, 1)),
            ("dora", f"{DOTTED}.q.dora_scale", self.alpha),
            ("uneven", f"{FUSED}.lora_B.weight", self.up[:5]),
            ("unknown", "unknown", self.alpha),
        ):
            with self.subTest(name=name):
                path = self.save(name, {key: value, f"{DOTTED}.k.lora_A.weight": self.down} if name != "unknown"
                                 else {key: value})
                with self.assertRaisesRegex(BadLora, f"LoRA {name} could not be applied"):
                    prepare_lora(path)

    def test_lokr_whole_and_fused(self):
        import mlx.core as mx

        w1 = np.array([[1.0, 2.0], [0.5, -1.0]], dtype=np.float32)
        w2 = np.arange(6, dtype=np.float32).reshape(3, 2) / 8
        w2_a, w2_b = np.ones((2, 1), np.float32), np.array([[0.25, 0.5]], np.float32)
        kohya = "lora_unet_layers_0_proj"
        path = self.save("lokr", {f"{FUSED}.lokr_w1": w1, f"{FUSED}.lokr_w2": w2, f"{FUSED}.alpha": np.array(1e10, np.float32),
                                  f"{kohya}_o.lokr_w1": w1, f"{kohya}_o.lokr_w2_a": w2_a, f"{kohya}_o.lokr_w2_b": w2_b,
                                  f"{kohya}_o.alpha": np.array(2.0, np.float32), f"{DOTTED}.q.alpha": self.alpha})
        written = mx.load(str(prepare_lora(path)))
        read_weights(written)
        weights = {k: np.array(v.astype(mx.float32)) for k, v in written.items()}
        self.assertEqual(len(weights), 8)
        change = np.kron(w1, w2)
        for index, projection in enumerate("qkv"):
            prefix = f"{DOTTED}.{projection}"
            got = np.kron(weights[f"{prefix}.lokr_w1"], weights[f"{prefix}.lokr_w2"])
            np.testing.assert_allclose(got, change[index * 2:(index + 1) * 2], rtol=1e-2)
        # Decomposed: w2 = a @ b, scaled by alpha / dim (2 / 1).
        np.testing.assert_allclose(weights[f"{DOTTED}.o.lokr_w2"], w2_a @ w2_b * 2, rtol=1e-2)
        np.testing.assert_allclose(weights[f"{DOTTED}.o.lokr_w1"], w1, rtol=1e-2)

    def test_lokr_mixed_with_lora_matrices_raises(self):
        path = self.save("mixed", {f"{DOTTED}.o.lokr_w1": self.down[:, :2], f"{DOTTED}.o.lokr_w2": self.down[:, :2],
                                   f"{DOTTED}.q.lora_A.weight": self.down})
        with self.assertRaises(BadLora):
            prepare_lora(path)

    def test_mflux_finds_lokr_factors(self):
        from aigc_engine.loras import enable_lokr
        from mflux.models.moss_image.weights.moss_image_lora_mapping import MOSSImageLoRAMapping

        enable_lokr()
        enable_lokr()
        q = next(t for t in MOSSImageLoRAMapping.get_mapping() if t.model_path == "layers.{block}.proj.q")
        self.assertEqual(q.possible_lokr_w1_patterns, ["diffusion_model.layers.{block}.proj.q.lokr_w1"])

    def test_cache_reused_and_rebuilt_when_source_changes(self):
        weights = {f"{FUSED}.lora_A.weight": self.down, f"{FUSED}.lora_B.weight": self.up}
        path = self.save("cache", weights)
        source = path.stat()
        previous = prepare_lora(path)
        self.assertEqual(previous, self.directory / ".mflux" / f"cache-{source.st_size}-{source.st_mtime_ns}.safetensors")
        with patch("aigc_engine.loras._write_conversion", side_effect=AssertionError("cache miss")):
            self.assertEqual(prepare_lora(path), previous)

        weights[f"{FUSED}.lora_B.weight"] = self.up * 2
        self.save("cache", weights)
        os.utime(path, ns=(source.st_atime_ns, source.st_mtime_ns + 1_000_000_000))
        current = prepare_lora(path)
        self.assertNotEqual(current, previous)
        self.assertFalse(previous.exists())
        np.testing.assert_array_equal(load_file(current)[f"{DOTTED}.k.lora_up.weight"], self.up[2:4] * 2)

    def test_resolve_lora(self):
        path = self.save("valid", {"alpha": self.alpha})
        self.save(".hidden", {"alpha": self.alpha})
        (self.directory / "link.safetensors").symlink_to(path)
        self.assertEqual(resolve_lora("valid"), path)
        for name in ("../x", "a/b", "a\\b", "\0", ".hidden", "unknown", "link"):
            with self.subTest(name=name), self.assertRaises(BadLora):
                resolve_lora(name)

    def test_list_loras_reads_sidecars_and_defaults(self):
        style = self.save("z_style", {"alpha": self.alpha})
        edit = self.save("a_edit", {"alpha": self.alpha})
        self.save(".hidden", {"alpha": self.alpha})
        (self.directory / "directory.safetensors").mkdir()
        (self.directory / "nested").mkdir()
        self.save("nested/ignored", {"alpha": self.alpha})
        edit.with_suffix(".json").write_text(json.dumps(dict(kind="edit", trigger="change", default_scale=0.7,
                                                           edit_format="ai-toolkit", steps=28, cfg=3.2, shift=5.0,
                                                           unused="ignored")))
        style.with_suffix(".json").write_text(json.dumps(dict(steps=False, cfg="3.2", shift=-1)))
        self.assertEqual(list_loras(), [
            dict(name="a_edit", size=edit.stat().st_size, kind="edit", trigger="change", default_scale=0.7,
                 edit_format="ai-toolkit", steps=28, cfg=3.2, shift=5.0),
            dict(name="z_style", size=style.stat().st_size, kind="style", trigger=None, default_scale=1.0,
                 edit_format=None, steps=None, cfg=None, shift=None),
        ])
