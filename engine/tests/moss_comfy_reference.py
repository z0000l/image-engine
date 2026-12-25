"""Generate synthetic parity fixtures using the local ComfyUI interpreter."""

import sys
from pathlib import Path
from unittest.mock import patch

output, = sys.argv[1:]
sys.argv[1:] = ["--cpu"]
sys.path.insert(0, str(Path.cwd()))

import comfy.options

comfy.options.enable_args_parsing()

import numpy as np
import torch
from comfy import model_sampling, ops, samplers
from comfy.ldm.flux import math as flux_math
from comfy.ldm.moss_image.model import MOSSImage
from comfy.text_encoders.llama import precompute_freqs_cis
from comfy.text_encoders.qwen35 import Qwen35VisionModel
from comfy.text_encoders.qwen_vl import process_qwen2vl_images, qwen2vl_mrope_position_ids
from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight

torch.set_num_threads(1)
torch.manual_seed(835)
data = {}


def record(name, tensor):
    data[name] = tensor.detach().numpy()


def random_weights(model, prefix):
    for name, param in model.named_parameters():
        param.copy_(torch.randn_like(param) * 0.15 + (0.8 if "norm" in name and name.endswith(".weight") else 0))
        record(prefix + name, param)


@torch.no_grad()
def transformer():
    model = MOSSImage(dim=64, ffn_dim=80, num_heads=2, num_layers=1, text_dim=20,
                      latent_channels=4, operations=ops.disable_weight_init)
    random_weights(model, "transformer.")
    x = torch.randn(1, 4, 2, 3)
    text = torch.randn(1, 4, 20)
    refs = [torch.randn(1, 4, 2, 2), torch.randn(1, 4, 1, 3)]
    bias = torch.tensor([[0.0, 0.6, -0.4, 0.0]])
    for name, tensor in (("x", x), ("text", text), ("ref0", refs[0]), ("ref1", refs[1]), ("bias", bias)):
        record(name, tensor)

    original_rope = flux_math.rope
    methods = ("index_timestep_zero_isolated", "index_timestep_zero", "index_timestep_zero_text_start")
    for count in (1, 2):
        selected = refs[:count]
        shapes = [r.shape[-2:] for r in selected]
        for method in methods:
            key = f"{method}.{count}"
            offset = 0 if method == "index_timestep_zero_text_start" else -text.shape[1]
            dimensions = []

            def capture_ids(ids, *args):
                dimensions.append(ids)
                return original_rope(ids, *args)

            with patch.object(flux_math, "rope", side_effect=capture_ids):
                pe = model.rope(2, 3, text.shape[1], x.device, ref_shapes=shapes, f_offset=offset)
            record(key + ".ids", torch.stack(dimensions[:4], dim=-1))
            record(key + ".pe", pe)

            appended = method == "index_timestep_zero"
            kv = None if appended else model.preprocess_refs(selected)
            output = model._forward(x, torch.tensor([0.73]), text,
                                    ref_latents=selected if appended else [], ref_latents_method=method,
                                    ref_kv=kv, context_attention_bias=bias)
            record(key + ".output", output)
            if kv is not None:
                record(key + ".kv", kv[:, 0])


@torch.no_grad()
def vision():
    config = dict(hidden_size=32, num_heads=4, intermediate_size=48, depth=2, patch_size=16,
                  temporal_patch_size=2, in_channels=3, spatial_merge_size=2,
                  num_position_embeddings=25, out_hidden_size=20)
    model = Qwen35VisionModel(config, ops=ops.disable_weight_init)
    random_weights(model, "vision.")
    for label, (height, width) in enumerate(((32, 32), (395, 513))):
        pixels = torch.rand(1, height, width, 3)
        factor = min(1.0, (384 * 384 / (height * width)) ** 0.5)
        resized = torch.nn.functional.interpolate(pixels.movedim(-1, 1),
                                                  size=(round(height * factor), round(width * factor)),
                                                  mode="area").movedim(1, -1)
        patches, grid = process_qwen2vl_images(resized, patch_size=16, image_mean=[0.5] * 3, image_std=[0.5] * 3)
        record(f"pixels.{label}", pixels[0])
        record(f"patches.{label}", patches)
        record(f"grid.{label}", grid)
        if label == 0:
            record("vision_output", model(patches, grid))

    images = [{"type": "image", "extra": torch.tensor([[1, 4, 6]]), "index": 2, "size": 6},
              {"type": "image", "extra": torch.tensor([[1, 6, 4]]), "index": 10, "size": 6}]
    positions = qwen2vl_mrope_position_ids(images, 20, torch.device("cpu"))
    record("mrope.ids", positions)
    cos, sin, _ = precompute_freqs_cis(64, positions, 10000000, rope_dims=[11, 11, 10], interleaved_mrope=True)
    record("mrope.cos", cos[..., :32])
    record("mrope.sin", sin)


def sampling_and_quantization():
    flow = model_sampling.ModelSamplingDiscreteFlow()
    for shift in (0.05, 1.0, 2.25, 5.0):
        flow.set_parameters(shift=shift, multiplier=1.0)
        record(f"schedule.{shift}", samplers.normal_scheduler(flow, 29))
    q = torch.tensor([[7, 1, -3, -4, 2, 6, 0, -1], [3, -5, 0, 4, 6, -2, 1, 3]], dtype=torch.int8)
    scale = torch.tensor([[0.25], [0.125]])
    record("quant", q)
    record("quant.scale", scale)
    record("quant.convrot", dequantize_int8_convrot_weight(q, scale, 4).bfloat16().view(torch.uint16))
    record("quant.plain", (q * 0.125).bfloat16().view(torch.uint16))


transformer()
vision()
sampling_and_quantization()
np.savez(output, **data)
