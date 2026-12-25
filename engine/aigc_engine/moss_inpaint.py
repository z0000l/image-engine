"""Redraw selection: MOSS (base with its step LoRA, no edit LoRA) draws a selected region anew from words, the rest of the
picture kept. The region's box, grown for context, is cut out and drawn at about a megapixel, so a small region gets
the model's full detail. Outside the mask the latents are held to the picture's own, noised to each step's level, so
what is drawn inside meets them; the drawn box goes back feathered at the original's resolution."""

import mlx.core as mx
import numpy as np
from PIL import Image

from mflux.models.common.config.config import Config
from mflux.models.moss_image.latent_creator.moss_image_latent_creator import MOSSImageLatentCreator
from mflux.utils.image_util import ImageUtil

from .moss_edit import _encode_latent, plain_conditioning
from .moss_inpaint_region import box_of, drawn_cells, paste, work_size
from .moss_refine import mix_start_latents


def inpaint(model, image, mask, prompt, seed, steps):
    """`image` (RGB) with the region of `mask` (L, the image's size) drawn anew by `prompt`. Returns mflux's generated
    image with `.image` the whole picture at the original's size."""
    image = image.convert("RGB")
    region_all = np.asarray(mask.convert("L").resize(image.size, Image.Resampling.BILINEAR))
    box = box_of(region_all)
    crop = image.crop(box)
    width, height = work_size(*crop.size)
    region = Image.fromarray(region_all).crop(box)
    x0 = _encode_latent(model.vae, crop, (width, height))
    gh, gw = x0.shape[2], x0.shape[3]
    m = mx.array(drawn_cells(region, gh, gw)[None, None])
    config = Config(width=width, height=height, guidance=1.0, scheduler="moss_image",
                    model_config=model.model_config, num_inference_steps=steps)
    sigmas = config.scheduler.sigmas
    noise = MOSSImageLatentCreator.create_noise(seed=seed, height=height, width=width)
    latents = mix_start_latents(x0, noise, float(sigmas[0]))
    conditioning = plain_conditioning(model, prompt)
    timesteps = (sigmas[:-1] * 1000.0).tolist()
    ctx = model.callbacks.start(seed=seed, prompt=prompt, config=config)
    ctx.before_loop(latents)
    time_steps = config.time_steps
    for step in time_steps:
        v = conditioning.transformer(latents, timesteps[step], *conditioning.positive).astype(mx.float32)
        latents = latents + v * (sigmas[step + 1] - sigmas[step])
        known = mix_start_latents(x0, noise, float(sigmas[step + 1]))
        latents = m * latents + (1 - m) * known
        ctx.in_loop(step, latents)
        mx.eval(latents)
    ctx.after_loop(latents)
    decoded = model.vae.decode_packed_latents(latents.astype(config.precision), tiling_config=model.tiling_config)
    result = ImageUtil.to_image(
        decoded_latents=decoded, config=config, seed=seed, prompt=prompt, quantization=model.bits,
        lora_paths=model.lora_paths, lora_scales=model.lora_scales, negative_prompt="",
        generation_time=time_steps.format_dict["elapsed"],
    )
    result.image = paste(image, result.image, region, box)
    return result
