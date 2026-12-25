"""Prepare references once and sample a MOSS edit with the existing Q8 model."""

from time import perf_counter

import mlx.core as mx
import numpy as np
from mflux.models.common.config.config import Config
from mflux.models.flux2.latent_creator.flux2_latent_creator import Flux2LatentCreator
from mflux.models.moss_image.latent_creator.moss_image_latent_creator import MOSSImageLatentCreator
from mflux.utils.image_util import ImageUtil
from PIL import Image, ImageOps
from tqdm import tqdm

from .local_edit import free, let_go
from .memory import clear_mlx_cache, log_phase
from .moss_edit_inputs import (
    DRAFT_START_STEP, EditConditioning, reference_bias, reference_biases, words_bias, zone_picture,
)
from .moss_edit_transformer import ReferenceTransformer
from .moss_reference import EDIT_FORMATS, ReferenceImage, comfy_flow_sigmas
from .moss_refine import (
    REFINE_START_STEP,
    REFINE_STEPS,
    REFINE_WORK_SIZE,
    crop_image_for_refine,
    crop_reference_for_refine,
    mix_start_latents,
    paste_region,
    square_crop_box,
)

def _encode_latent(vae, image, size=None):
    """The latent of `image`, brought to `size` (width, height) first (None: as it is). An image of another shape is
    not stretched: it is scaled to cover `size` and cut to it around the middle."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    if size is not None and image.size != tuple(size):
        image = ImageOps.fit(image, tuple(size), Image.Resampling.LANCZOS)
    pixels = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    pixels = mx.array(pixels).transpose(2, 0, 1)[None].astype(vae.encoder.conv_in.weight.dtype)
    latent = vae.normalize_latents(vae.encode(pixels))
    packed = Flux2LatentCreator.patchify_latents(latent)
    mx.eval(packed)
    return packed


def prepare_edit(model, prompt, references, size, edit_format, strength, cfg, check_cancelled, zones=None):
    """The conditioning of a picture of `size` (width, height) drawn with `references`. Each reference is encoded at
    `size`, whatever its own (see `_encode_latent`): the picture's tokens and a reference's are placed by their
    distance from the middle (moss_rope), so only with both of one size does every place of the picture look at the
    same place of the reference. A reference twice the picture's size gave the picture the middle half of it, twice
    as large. The depth LoRA's own workflow gives the reference the picture's size too. A LoRA trained with
    references of another size than its pictures (ai-toolkit without `match_target_res`) would need its own rule
    here.

    `zones` (`ReferenceZones`, one reference only) treats parts of the reference apart. The reference is prepared
    whole and unweighed (`ReferenceTransformer.preprocess_refs`): what is kept reads the hidden parts there, which is
    how copied hands know where their arms run, so a hidden part keeps its own pixels in what the detail pass sees."""
    method, vision = EDIT_FORMATS[edit_format]
    prompts = (prompt,) if cfg == 1.0 else (prompt, "")
    encoded = model._encode_edit_prompts(prompts, references, edit_format, vision and strength > 0)
    if zones is not None and len(references) != 1:
        raise ValueError("Reference zones need exactly one reference.")

    def with_bias(encoding):
        embeds, seen = encoding
        bias = words_bias(None if seen is None else np.asarray(seen), strength, zones, references[0].image.size)
        return embeds, None if bias is None else mx.array(bias)

    latents = []
    for reference in references:
        check_cancelled()
        shown = reference.image if zones is None else zone_picture(reference.image, zones, size)
        latents.append(_encode_latent(model.vae, shown, size))
    mx.clear_cache()
    transformer = ReferenceTransformer(model.transformer, latents, method, check_cancelled)
    biases = reference_biases(zones, size, *latents[0].shape[2:])
    if biases is not None:
        transformer.ref_bias_steps = tuple(mx.array(bias) for bias in biases)
        transformer.ref_bias = transformer.ref_bias_steps[0]
    return EditConditioning(transformer, with_bias(encoded[0]), with_bias(encoded[1]) if len(encoded) == 2 else None)


class PlainTransformer:
    """The model's own transformer behind the conditioning call shape, for a pass without a reference."""

    def __init__(self, transformer):
        self.transformer = transformer

    def __call__(self, latents, timestep, context, _bias):
        return self.transformer(latents, timestep, context)


def plain_conditioning(model, prompt):
    return EditConditioning(PlainTransformer(model.transformer), (model._encode_prompt(prompt), None), None)


def held(latents, x0, noise, weights, start, sigma):
    """`latents` (1, C, rows, columns) after a step from noise level `start` to `sigma`, held to the picture's own
    (`x0`, noised by `noise` to `sigma`) wherever `weights` had not let them go when the step started
    (`local_edit.free`)."""
    m = mx.array(free(weights, start)[None, None])
    return m * latents + (1 - m) * mix_start_latents(x0, noise, sigma)


def generate_moss_edit(model, seed, prompt, width, height, steps, cfg, shift, conditioning,
                       *, initial_latents=None, start_step=0, ref_weights=None, hold=None, start_noise=None):
    """`hold` (local edit, `local_edit`): the picture's own latents and, on their grid, how early each place is let go;
    until then a place is held to the picture, noised to each step's level, so only the region is drawn anew. With
    `initial_latents` (the picture itself, noised: `reference_start`) the hold needs `start_noise`, the noise they
    were made with."""
    if not 0 <= start_step < steps:
        raise ValueError(f"Expected 0 <= start_step < steps, got start_step={start_step}, steps={steps}.")
    config = Config(width=width, height=height, guidance=cfg, scheduler="moss_image",
                    model_config=model.model_config, num_inference_steps=steps)
    sigmas = config.scheduler.sigmas if shift is None else mx.array(comfy_flow_sigmas(steps, shift))
    if initial_latents is None:
        start_noise = MOSSImageLatentCreator.create_noise(seed=seed, height=height, width=width)
        latents = start_noise if shift is None else start_noise * sigmas[0]
    else:
        if hold is not None and start_noise is None:
            raise ValueError("A held edit drawn from a picture needs the noise it was started with.")
        latents = initial_latents
    timesteps = (sigmas[:-1] * 1000.0).tolist()
    time_steps = config.time_steps if start_step == 0 else tqdm(range(start_step, steps))
    ctx = model.callbacks.start(seed=seed, prompt=prompt, config=config)
    ctx.before_loop(latents)
    for step in time_steps:
        timestep = timesteps[step]
        by_step = getattr(conditioning.transformer, "ref_bias_steps", None)
        if by_step is not None:  # reference zones: their own weights by place, the first step's and the later steps'
            conditioning.transformer.ref_bias = by_step[min(step, 1)]
        elif ref_weights is not None:
            conditioning.transformer.ref_bias = reference_bias(ref_weights, step)
        positive = conditioning.transformer(latents, timestep, *conditioning.positive).astype(mx.float32)
        noise = positive
        if conditioning.negative is not None:
            mx.eval(positive)
            negative = conditioning.transformer(latents, timestep, *conditioning.negative).astype(mx.float32)
            noise = negative + config.guidance * (positive - negative)
        latents = latents + noise * (sigmas[step + 1] - sigmas[step])
        if hold is not None:
            latents = held(latents, hold[0], start_noise, hold[1], float(sigmas[step]), float(sigmas[step + 1]))
        ctx.in_loop(step, latents)
        mx.eval(latents)
    ctx.after_loop(latents)
    log_phase("denoise_done")
    clear_mlx_cache(mx)
    decoded = model.vae.decode_packed_latents(latents.astype(config.precision), tiling_config=model.tiling_config)
    result = ImageUtil.to_image(
        decoded_latents=decoded, config=config, seed=seed, prompt=prompt, quantization=model.bits,
        lora_paths=model.lora_paths, lora_scales=model.lora_scales, negative_prompt="",
        generation_time=time_steps.format_dict["elapsed"],
    )
    log_phase("decode_done")
    if hold is not None:  # Local edit: what `local_edit.stitch` takes of the drawing
        result.let_go = let_go(hold[1], sigmas.tolist()[start_step:-1])
    return result


def generate_from_picture(model, seed, prompt, picture, width, height, steps, cfg, shift):
    """Final render of a generation from a camera view: the picture drawn at full size from the upscaled draft
    (`picture`), starting at DRAFT_START_STEP and without the depth reference: the draft is its only guide."""
    x0 = _encode_latent(model.vae, picture, (width, height))
    config = Config(width=width, height=height, guidance=cfg, scheduler="moss_image",
                    model_config=model.model_config, num_inference_steps=steps)
    sigmas = config.scheduler.sigmas if shift is None else mx.array(comfy_flow_sigmas(steps, shift))
    noise = MOSSImageLatentCreator.create_noise(seed=(seed + 1) % 2**64, height=height, width=width)
    start = min(DRAFT_START_STEP, steps - 1)
    return generate_moss_edit(model, seed, prompt, width, height, steps, cfg, shift, plain_conditioning(model, prompt),
                              initial_latents=mix_start_latents(x0, noise, float(sigmas[start])), start_step=start)


def reference_start(model, reference, seed, width, height, steps, shift, start):
    """The chest levels of editing a picture: the reference itself, noised to `start`'s level, as the latents to draw
    from; the edit then redraws only the steps after it (measured: 3 of 4 steps a light change, 1 nearly the whole
    one)."""
    x0 = _encode_latent(model.vae, reference, (width, height))
    config = Config(width=width, height=height, guidance=1.0, scheduler="moss_image",
                    model_config=model.model_config, num_inference_steps=steps)
    sigmas = config.scheduler.sigmas if shift is None else mx.array(comfy_flow_sigmas(steps, shift))
    noise = MOSSImageLatentCreator.create_noise(seed=(seed + 1) % 2**64, height=height, width=width)
    return dict(initial_latents=mix_start_latents(x0, noise, float(sigmas[start])), start_step=start,
                start_noise=noise)


def refine_moss_edit(model, result, regions, seed, reference, edit_format, strength, cfg, shift, check_cancelled):
    """Redraw small regions at 768 px because faces and hands in a full-body shot are only ~100 px."""
    canvas = result.image
    sigma_config = Config(width=REFINE_WORK_SIZE, height=REFINE_WORK_SIZE, guidance=cfg, scheduler="moss_image",
                          model_config=model.model_config, num_inference_steps=REFINE_STEPS)
    sigmas = sigma_config.scheduler.sigmas if shift is None else mx.array(comfy_flow_sigmas(REFINE_STEPS, shift))
    sigma_start = float(sigmas[REFINE_START_STEP])
    records = []
    for region_index, region in enumerate(regions, 1):
        check_cancelled()
        region_start = perf_counter()
        crop_box = square_crop_box(region["box"], canvas.size)
        depth_crop = crop_reference_for_refine(reference.image, crop_box, canvas.size, REFINE_WORK_SIZE)
        region_ref = ReferenceImage.from_image(depth_crop, name=f"refine-{region_index}.png")
        region_conditioning = None
        try:
            region_conditioning = prepare_edit(model, region["prompt"], (region_ref,),
                                               (REFINE_WORK_SIZE, REFINE_WORK_SIZE), edit_format, strength, cfg,
                                               check_cancelled)
            image_crop = crop_image_for_refine(canvas, crop_box, REFINE_WORK_SIZE)
            x0 = _encode_latent(model.vae, image_crop)
            # 1-based region_index keeps region noise independent from the main image seed.
            region_seed = (seed + region_index) % 2**64
            noise = MOSSImageLatentCreator.create_noise(
                seed=region_seed, height=REFINE_WORK_SIZE, width=REFINE_WORK_SIZE,
            )
            start_latents = mix_start_latents(x0, noise, sigma_start)
            region_result = generate_moss_edit(
                model, region_seed, region["prompt"], REFINE_WORK_SIZE, REFINE_WORK_SIZE,
                REFINE_STEPS, cfg, shift, region_conditioning,
                initial_latents=start_latents, start_step=REFINE_START_STEP,
            )
            canvas = paste_region(canvas, region_result.image, crop_box)
        finally:
            region_conditioning = None
            clear_mlx_cache(mx)
        records.append({"box": list(region["box"]), "seconds": perf_counter() - region_start})
    result.image = canvas
    result.refine = records
    return result
