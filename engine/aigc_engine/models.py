"""Model variants and generation helpers shared by the worker and CLIs."""

from __future__ import annotations

import gc
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from weakref import ref
from contextlib import contextmanager

from . import paths
from .memory import clear_mlx_cache, log_phase, read_weights

if TYPE_CHECKING:
    from .loras import EditLora

MOSS_MODEL = paths.MODELS / "q8"
MOSS_LORAS = {
    "turbo4": (paths.MODELS / "turbo4/lora.safetensors", 1.0, 4),
    "dmd8": (paths.MODELS / "dmd8/lora_latest.safetensors", 0.7, 8),
}
DEFAULT_NEGATIVE = "worst quality, low quality, blurry, bad anatomy, bad hands, extra fingers, watermark"
MAX_NAN_RETRIES = 3


class ModelMissing(Exception):
    """A model the job needs is not installed."""


@dataclass(frozen=True)
class ModelVariant:
    model: str
    base: str
    path: Path
    version: str
    lora: str | None = None
    loras: tuple[tuple[str, float], ...] = ()
    edit_lora: EditLora | None = None

    @property
    def uses_cfg(self):
        return self.base == "anima-aesthetic" or self.edit_lora is not None


QWEN_EDIT_BASE = "qwen-image-2.1-turbo"


def qwen_edit_variant():
    """Picture editing with Qwen-Image-2.1-Turbo (`qwen_edit`). Reported as a MOSS job: the app knows the edit by its reference,
    and the version names the model."""
    return ModelVariant("moss", QWEN_EDIT_BASE, paths.MODELS / "qwen21-edit", "qwen-image-2.1-turbo-q8")


def model_variant(model, quality, loras=(), edit_lora=None, accel=True):
    if model == "moss":
        lora = "dmd8" if quality else "turbo4"
        if edit_lora is not None:
            step_lora = lora if edit_lora.step_lora else None
            suffix = f"-{step_lora}" if step_lora else ""
            return ModelVariant(model, "moss-image", MOSS_MODEL, f"moss-image-q8-edit{suffix}",
                                step_lora, loras, edit_lora)
        if not accel:
            return ModelVariant(model, "moss-image", MOSS_MODEL, "moss-image-q8", None, loras)
        return ModelVariant(model, "moss-image", MOSS_MODEL, f"moss-image-q8-{lora}", lora, loras)
    if model == "zit":
        return ModelVariant(model, "z-image-turbo", paths.MODELS / "zit-q8", "z-image-turbo-q8")
    base = "anima-aesthetic" if quality else "anima-turbo"
    return ModelVariant(model, base, paths.MODELS / f"{base}-q8", f"{base}-q8")


def command_args(variant, width, height, steps=None, cfg=None, negative=DEFAULT_NEGATIVE):
    if variant.model == "zit":
        from mflux.models.z_image.cli.z_image_turbo_generate import ZImageTurboCommand as command, build_parser
    else:
        from mflux.models.anima.cli.anima_generate import AnimaCommand as command, build_parser

    argv = [sys.argv[0], "--model", str(variant.path), "--base-model", variant.base,
            "--prompt", "x", "--seed", "1", "--width", str(width), "--height", str(height)]
    if steps:
        argv += ["--steps", str(steps)]
    if variant.uses_cfg:
        argv += ["--guidance", str(cfg or 4.0), "--negative-prompt", negative]
    # The mflux parser reads sys.argv directly, including when resolving model defaults.
    previous_argv = sys.argv
    try:
        sys.argv = argv
        return command, build_parser().parse_args()
    finally:
        sys.argv = previous_argv



@contextmanager
def _without_moss_text_encoder(*, skip):
    """Builds MOSS without reading its 7.9 GB text encoder (it is loaded per prompt later), so loading the model
    peaks near the transformer's size instead of both together."""
    if not skip:
        yield
        return
    from mflux.models.moss_image.moss_image_initializer import MOSSImageInitializer
    from mflux.models.moss_image.weights.moss_image_weight_definition import MOSSImageWeightDefinition

    # The raw class attributes (staticmethod objects), so restoring puts back exactly what was there.
    original_components = MOSSImageWeightDefinition.__dict__["get_components"]
    original_init_models = MOSSImageInitializer.__dict__["_init_models"]
    original_apply = MOSSImageInitializer.__dict__["_apply_weights"]
    all_components = MOSSImageWeightDefinition.get_components

    def components():
        return [c for c in all_components() if c.name != "text_encoder"]

    def init_models(model, model_config):
        from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
        from mflux.models.moss_image.model.moss_image_transformer.moss_image_transformer import MOSSImageTransformer
        from mflux.models.moss_image.moss_image_initializer import MOSS_IMAGE_DECODER_BLOCK_OUT_CHANNELS

        model.vae = Flux2VAE(decoder_block_out_channels=MOSS_IMAGE_DECODER_BLOCK_OUT_CHANNELS)
        model.transformer = MOSSImageTransformer(**model_config.transformer_overrides)
        model.text_encoder = None

    def apply_weights(model, weights, quantize):
        from mflux.models.common.weights.loading.weight_applier import WeightApplier

        model.bits = WeightApplier.apply_and_quantize(
            weights=weights, quantize_arg=quantize, weight_definition=MOSSImageWeightDefinition,
            models={"vae": model.vae, "transformer": model.transformer},
        )

    MOSSImageWeightDefinition.get_components = staticmethod(components)
    MOSSImageInitializer._init_models = staticmethod(init_models)
    MOSSImageInitializer._apply_weights = staticmethod(apply_weights)
    try:
        yield
    finally:
        MOSSImageWeightDefinition.get_components = original_components
        MOSSImageInitializer._init_models = original_init_models
        MOSSImageInitializer._apply_weights = original_apply

def load_moss(lora, *, extra_loras=None, keep_text_encoder=False, no_tiling=False, apply_fix=True):
    import mlx.core as mx

    if apply_fix:
        import mflux_fixes  # noqa: F401
    from mflux.models.common.config import ModelConfig
    from mflux.models.common.weights.loading.weight_applier import WeightApplier
    from mflux.models.common.weights.loading.weight_loader import WeightLoader
    from mflux.models.common_models.qwen3_5 import Qwen35TextModel
    from mflux.models.moss_image.variants import MOSSImage
    from mflux.models.moss_image.weights.moss_image_weight_definition import MOSSImageWeightDefinition

    from .loras import enable_lokr

    enable_lokr()
    adapters = [] if lora is None else [MOSS_LORAS[lora][:2]]
    adapters.extend(extra_loras or ())
    config = ModelConfig.moss_image_sft()
    component = next(c for c in MOSSImageWeightDefinition.get_components() if c.name == "text_encoder")
    with _without_moss_text_encoder(skip=not keep_text_encoder):
        model = MOSSImage(model_config=config, model_path=str(MOSS_MODEL),
                          lora_paths=[str(path) for path, _ in adapters], lora_scales=[scale for _, scale in adapters])
    if not no_tiling:
        # Row strips with whole-image GroupNorm. 512 px tiles each normalised on their own, which left a grey seam
        # at y 448-512 wherever the lower tiles were mostly floor (low camera shots).
        from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
        model.vae.decode_mode = Flux2VAE.DECODE_LOW_MEMORY
    if keep_text_encoder:
        read_weights(model)
        return model

    model.text_encoder = None
    clear_mlx_cache(mx)
    read_weights(model.vae)
    model_ref = ref(model)
    edit_cache = {}

    def load_text_encoder():
        weights = WeightLoader.load_single_local(component=component, root_path=MOSS_MODEL)
        encoder = Qwen35TextModel(**config.text_encoder_overrides)
        WeightApplier.apply_and_quantize_single(weights=weights, model=encoder, component=component, quantize_arg=None)
        read_weights(encoder)
        return encoder

    def lazy_encode(prompt, *more):
        """The words of `prompt`; those of `more` are read while the encoder is there."""
        active_model = model_ref()
        missing = [words for words in (prompt, *more) if words not in active_model.prompt_cache]
        if missing:
            clear_mlx_cache(mx)
            try:
                active_model.text_encoder = load_text_encoder()
                for words in missing:
                    MOSSImage._encode_prompt(active_model, words)
                log_phase("encode_peak")
            finally:
                active_model.text_encoder = None
                clear_mlx_cache(mx)
                log_phase("encode_done")
            read_weights(active_model.transformer)
        return active_model.prompt_cache[prompt]

    def lazy_encode_edit(prompts, references, edit_format, sees_images):
        from .moss_reference import DEFAULT_VISION_SIDE, VISION_SIDES
        from .moss_vision import encode_edit_prompts, encode_reference_images

        active_model = model_ref()
        hashes = tuple(reference.sha256 for reference in references)
        keys = [(prompt, hashes, edit_format, sees_images) for prompt in prompts]
        missing = dict.fromkeys(key for key in keys if key not in edit_cache)
        if missing:
            clear_mlx_cache(mx)
            # Evaluate and release the tower before loading the much larger text encoder.
            side = VISION_SIDES.get(edit_format, DEFAULT_VISION_SIDE)
            vision = encode_reference_images(references, side) if sees_images else ()
            try:
                active_model.text_encoder = load_text_encoder()
                for key, value in zip(missing, encode_edit_prompts(
                    [key[0] for key in missing], active_model.tokenizers["qwen3_5"],
                    active_model.text_encoder, vision,
                )):
                    edit_cache[key] = value
                keep = set(keys)
                for old in [k for k in edit_cache if k not in keep]:
                    if len(edit_cache) <= 8:
                        break
                    del edit_cache[old]
                log_phase("encode_peak")
            finally:
                vision = ()
                active_model.text_encoder = None
                clear_mlx_cache(mx)
                log_phase("encode_done")
            read_weights(active_model.transformer)
        return tuple(edit_cache[key] for key in keys)

    model._encode_prompt = model.encode_together = lazy_encode
    model._encode_edit_prompts = lazy_encode_edit
    return model


def edit_steps(variant, request, on_step, default_steps):
    """How many steps a drawing has, the step it starts at when it is drawn from the reference itself, and `on_step`
    counting all the steps of an edit as one: the picture's own (fewer when it starts from a picture) and those of the
    regions redrawn after it."""
    from .moss_edit_inputs import DRAFT_START_STEP
    from .moss_refine import REFINE_START_STEP, REFINE_STEPS

    steps = request["steps"]
    if not variant.edit_lora:
        return steps, 0, on_step
    steps = steps or (MOSS_LORAS[variant.lora][2] if variant.lora else default_steps)
    edit, regions = request["_edit"], request.get("refine") or ()
    redraw_from = min(edit.redraw_from, steps - 1)
    if not (regions or edit.start_image or redraw_from):
        return steps, 0, on_step
    total = steps + len(regions) * (REFINE_STEPS - REFINE_START_STEP) - redraw_from
    if edit.start_image:
        total -= min(DRAFT_START_STEP, steps - 1)
    done = 0

    def counted(_step, _steps, duration):
        nonlocal done
        done += 1
        on_step(done, total, duration)

    return steps, redraw_from, counted


def generate_moss(model, seed, prompt, width, height, steps, guidance=1.0):
    options = dict(negative_prompt="") if guidance != 1 else {}
    if options and hasattr(model, "encode_together"):
        model.encode_together(prompt, "")  # the encoder loaded once for both, and gone before the transformer is read
    return model.generate_image(seed=seed, prompt=prompt, width=width, height=height,
                                num_inference_steps=steps, guidance=guidance, **options)


def detect_nan(generate, seed):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        image = generate(seed)
    has_nan = any("invalid value encountered in cast" in str(warning.message) for warning in caught)
    return image, has_nan


def generate_checked(generate, seed, retries=MAX_NAN_RETRIES):
    """Keep the standalone CLIs' seed and warning behavior."""
    for _ in range(retries + 1):
        image, has_nan = detect_nan(generate, seed)
        if not has_nan:
            return image, seed
        print(f"Seed {seed} overflowed (NaN) and would give a broken picture; redrawing with seed {seed + 1000}", file=sys.stderr, flush=True)
        seed += 1000
    return image, seed
