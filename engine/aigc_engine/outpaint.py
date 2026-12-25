"""Outpainting with FLUX.2 klein 4B and its outpaint LoRA (mflux `Flux2KleinEdit`).

The picture to extend has the area to fill in pure green; the model draws it. The weights are the unquantised diffusers
checkpoint (about 16 GB resident), used with 4 steps, guidance 1.0 and the LoRA at 1.1 by default.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import backends, paths, texts
from .memory import clear_mlx_cache, configure_mlx_cache, log_phase, read_weights

KLEIN_REPO = "black-forest-labs/FLUX.2-klein-4B"
LORA_REPO = "fal/flux-2-klein-4B-outpaint-lora"
LORA_FILENAME = "flux-outpaint-lora.safetensors"
KLEIN_DIR = paths.MODELS / "outpaint" / "klein"
LORA_FILE = paths.MODELS / "outpaint" / "lora" / LORA_FILENAME

VERSION = "flux2-klein-4b-outpaint"
STEPS = 4
LORA_SCALE = 1.1
SEED = 7
GUIDANCE = 1.0
GRID = 16
MAX_SIDE = 4096
# klein reads its text encoder after 9, 18 and 27 of the 36 layers (`encode_prompt` in mflux): the last ones, 2 GB,
# are never computed, so they are not read from the disk either.
ENCODER_LAYERS = 27

# One fixed prompt for every picture (`texts.json`): the outpaint LoRA's own instruction first, then what outpainting asks
# for in general (the picture continues past its edge as one scene), never anything about a particular picture.
DEFAULT_PROMPT = texts.TEXTS["outpaint"]["text"]


def _nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _has_weights(component: Path) -> bool:
    if not component.is_dir() or not _nonempty_file(component / "config.json"):
        return False
    indexes = sorted(component.glob("*.safetensors.index.json"))
    if indexes:
        for index in indexes:
            try:
                weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
                if not isinstance(weight_map, dict) or not weight_map:
                    return False
                shards = {str(v) for v in weight_map.values() if isinstance(v, str)}
                if not shards or not all(_nonempty_file(component / shard) for shard in shards):
                    return False
            except (OSError, ValueError, AttributeError):
                return False
        return True
    return any(_nonempty_file(p) for p in component.glob("*.safetensors"))


def is_valid_klein_dir(path: Path) -> bool:
    """Whether `path` holds a complete FLUX.2 klein 4B diffusers checkpoint."""
    if not path.is_dir():
        return False
    try:
        parsed = json.loads((path / "model_index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(parsed, dict) or any(True for _ in path.rglob("*.incomplete")):
        return False
    if not _nonempty_file(path / "scheduler" / "scheduler_config.json"):
        return False
    if not _nonempty_file(path / "tokenizer" / "tokenizer_config.json"):
        return False
    return all(_has_weights(path / sub) for sub in ("text_encoder", "transformer", "vae"))


def weights(klein_dir=None, lora_path=None):
    """(klein folder, LoRA file) of a request: the paths it names, else the engine's own. None where a part is not
    there or not complete."""
    klein = Path(klein_dir) if klein_dir else KLEIN_DIR
    lora = Path(lora_path) if lora_path else LORA_FILE
    return (klein if is_valid_klein_dir(klein) else None, lora if _nonempty_file(lora) else None)


def grid_size(size):
    """`size` (width, height) rounded to the 16 px grid the model works on."""
    return tuple(max(GRID, round(side / GRID) * GRID) for side in size)


def outpainter(klein_dir, lora_path, lora_scale=LORA_SCALE):
    """What fills in the green on this computer: `Outpainter` on a Mac, its twin on a PC's graphics card."""
    if backends.on_torch():
        from .pytorch.klein_engine import Outpainter as OnCard

        return OnCard(klein_dir, lora_path, lora_scale)
    return Outpainter(klein_dir, lora_path, lora_scale)


class Outpainter:
    """The klein pipeline with the outpaint LoRA baked in. Built once per (klein folder, LoRA file, LoRA scale)."""

    def __init__(self, klein_dir, lora_path, lora_scale=LORA_SCALE):
        import os

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import mlx.core as mx
        from mflux.models.common.lora.mapping.lora_saver import LoRASaver
        from mflux.models.flux2.variants.edit.flux2_klein_edit import Flux2KleinEdit

        self.mx = mx
        configure_mlx_cache(mx)
        clear_mlx_cache(mx)
        self.key = (str(klein_dir), str(lora_path), float(lora_scale))
        self.klein_dir = Path(klein_dir)
        # Only the checkpoint folder and the LoRA; the model config is the class default.
        self.pipeline = Flux2KleinEdit(model_path=str(klein_dir), lora_paths=[str(lora_path)],
                                       lora_scales=[float(lora_scale)], bake_lora=False)
        read_weights(self.pipeline.transformer)
        LoRASaver.bake_and_strip_lora(self.pipeline.transformer)
        read_weights(self.pipeline.transformer)
        self._prompt_cache = {}
        encode_pair = getattr(self.pipeline, "_encode_prompt_pair", None)
        if callable(encode_pair):
            def encode_then_drop(*, prompt, negative_prompt, guidance):
                key = (prompt, negative_prompt, float(guidance))
                if key not in self._prompt_cache:
                    if getattr(self.pipeline, "text_encoder", None) is None:
                        self.pipeline.text_encoder = self._load_text_encoder()
                    try:
                        encoder = self.pipeline.text_encoder
                        read_weights(encoder.embed_tokens, *encoder.layers[:ENCODER_LAYERS])
                        encoded = encode_pair(prompt=prompt, negative_prompt=negative_prompt, guidance=guidance)
                        arrays = [item for item in encoded if item is not None]
                        if arrays:
                            mx.eval(*arrays)
                        self._prompt_cache[key] = encoded
                        log_phase("outpaint_encode_peak")
                    finally:
                        encoder = self.pipeline.text_encoder = None
                        clear_mlx_cache(mx)
                        log_phase("outpaint_encode_done")
                read_weights(self.pipeline.vae)
                return self._prompt_cache[key]

            self.pipeline._encode_prompt_pair = encode_then_drop

    def _load_text_encoder(self):
        from mflux.models.common.weights.loading.weight_applier import WeightApplier
        from mflux.models.common.weights.loading.weight_loader import WeightLoader
        from mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import Qwen3TextEncoder
        from mflux.models.flux2.weights.flux2_weight_definition import Flux2KleinWeightDefinition

        component = next(c for c in Flux2KleinWeightDefinition.get_components() if c.name == "text_encoder")
        weights = WeightLoader.load_single_local(component=component, root_path=self.klein_dir)
        encoder = Qwen3TextEncoder(**self.pipeline.model_config.text_encoder_overrides)
        WeightApplier.apply_and_quantize_single(
            weights=weights, model=encoder, component=component, quantize_arg=getattr(self.pipeline, "bits", None)
        )
        return encoder

    def render(self, image_path, width, height, prompt, steps, seed, on_step, check_cancelled):
        """The picture at `image_path` with its green filled in, as a PIL image of `width` x `height`.
        `on_step(step, steps, seconds)` after each denoising step; `check_cancelled()` may raise to stop."""
        from .mflux_backend import ProgressCallback

        callback = ProgressCallback(self.mx, on_step, check_cancelled)
        callbacks = self.pipeline.callbacks
        callbacks.register(callback)
        try:
            generated = self.pipeline.generate_image(
                seed=seed % 2**64, prompt=prompt, num_inference_steps=steps, width=width, height=height,
                guidance=GUIDANCE, image_paths=[str(image_path)])
        finally:
            callbacks.before_loop_callbacks().remove(callback)
            callbacks.in_loop_callbacks().remove(callback)
        return generated.image if hasattr(generated, "image") else generated

    def close(self):
        self.pipeline = None
        self._prompt_cache = {}
        clear_mlx_cache(self.mx)
