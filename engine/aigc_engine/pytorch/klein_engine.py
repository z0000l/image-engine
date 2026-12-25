"""Outpainting with FLUX.2 klein on a PC's graphics card: the twin of `outpaint.Outpainter`, which runs mflux's
`Flux2KleinEdit`, step for step, so a seed gives the same picture as on the Mac."""

from __future__ import annotations

import json
from math import sqrt
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageOps

from . import device as devices
from . import klein, noise
from .adapters import klein_adapters
from .checkpoint import Shards
from .flux2_vae import FULL_DECODER, Flux2VAE
from .moss_engine import to_image
from .residency import Model, shared

# Qwen3's chat template for one message, without a stretch of thinking.
PROMPT = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
LONGEST = 512
FILLER = "<|endoftext|>"
LARGEST_REFERENCE = 1024 * 1024
FIRST_REFERENCE = 10


def reference(picture):
    """`picture` as the model is shown it: RGB over white, at most a megapixel, cut around the middle to whole
    tokens (16 px)."""
    picture = ImageOps.exif_transpose(picture)
    if picture.has_transparency_data:
        picture = picture.convert("RGBA")
        picture = Image.alpha_composite(Image.new("RGBA", picture.size, "white"), picture)
    picture = picture.convert("RGB")
    if picture.width * picture.height > LARGEST_REFERENCE:
        scale = sqrt(LARGEST_REFERENCE / (picture.width * picture.height))
        picture = picture.resize((round(picture.width * scale), round(picture.height * scale)),
                                 Image.Resampling.LANCZOS)
    width, height = picture.width // 16 * 16, picture.height // 16 * 16
    if not width or not height:
        raise ValueError("The picture is smaller than 16 pixels.")
    left, top = (picture.width - width) // 2, (picture.height - height) // 2
    return picture.crop((left, top, left + width, top + height))


class Outpainter:
    def __init__(self, klein_dir, lora_path, lora_scale, keeper=None, kept=torch.bfloat16):
        """`kept`: what the latents are rounded to between the steps, whatever the card computes in, as on the Mac."""
        self.key = (str(klein_dir), str(lora_path), float(lora_scale))
        self.path, self.kept = Path(klein_dir), kept
        self.device, self.keeper = devices.current(), keeper or shared()
        self.transformer = self._part("transformer", klein.Transformer(**self._config("transformer")), "blocks")
        self.transformer.add(klein_adapters(lora_path, Path(lora_path).name, float(lora_scale),
                                            self.transformer.linear_layers()))
        self.text = self._part("text_encoder", klein.TextEncoder(self._config("text_encoder")), "layers",
                               lambda name: f"model.{name}")
        self.vae = self._part("vae", Flux2VAE(FULL_DECODER), None, lambda name: name.replace(".to_out.", ".to_out.0."))
        self._tokenizer, self._prompts = None, {}

    def _config(self, name):
        return json.loads((self.path / name / "config.json").read_text(encoding="utf-8"))

    def _part(self, name, module, blocks, key=None):
        return Model(name, module, Shards(self.path / name), getattr(module, blocks) if blocks else (), mlx=False, key=key)

    def close(self):
        for model in (self.transformer, self.text, self.vae):
            self.keeper.release(model)
        self._prompts.clear()

    def ids(self, prompt):
        """The numbers of `prompt` in its template, filled up to the length the model takes, and how many are its."""
        if self._tokenizer is None:
            from tokenizers import Tokenizer

            self._tokenizer = Tokenizer.from_file(str(self.path / "tokenizer/tokenizer.json"))
        ids = self._tokenizer.encode(PROMPT.format(prompt), add_special_tokens=False).ids[:LONGEST]
        return ids + [self._tokenizer.token_to_id(FILLER)] * (LONGEST - len(ids)), len(ids)

    def read(self, prompt):
        if prompt not in self._prompts:
            work = LONGEST * 8 * self.text.module.config["intermediate_size"] * self.device.dtype.itemsize \
                + 512 * devices.MB
            self._prompts[prompt] = self.keeper.run(self.text, work, lambda: self.text.module(
                *self.ids(prompt), self.device.dtype, self.device.torch))
        return self._prompts[prompt]

    def encode(self, picture):
        """The packed latents of `picture` (RGB, its sides multiples of 16), worked out in float32 as on the Mac."""
        pixels = torch.from_numpy(np.asarray(picture, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
        work = 3 * 128 * 4 * picture.width * picture.height + 512 * devices.MB
        return self.keeper.run(self.vae, work, lambda: self.vae.module.encode(pixels.to(self.device.torch)))

    def decode(self, latents):
        rows, columns = latents.shape[-2:]
        work = 3 * FULL_DECODER[1] * self.device.dtype.itemsize * 256 * rows * columns + 512 * devices.MB
        return to_image(self.keeper.run(self.vae, work, lambda: self.vae.module.decode(latents, self.device.dtype)))

    def _rounded(self, latents):
        return latents.to(self.kept).float()

    def render(self, image_path, width, height, prompt, steps, seed, on_step, check_cancelled):
        """The picture at `image_path` with its green filled in, as a PIL image of `width` × `height`.
        `on_step(step, steps, seconds)` after each step; `check_cancelled()` may raise to stop."""
        words = self.read(prompt)
        check_cancelled()
        with Image.open(image_path) as picture:
            shown = self.encode(reference(picture))
        check_cancelled()
        model, rows, columns = self.transformer.module, height // 16, width // 16
        rope = model.rope(LONGEST, klein.places(rows, columns), klein.places(*shown.shape[-2:], FIRST_REFERENCE))
        shown = shown.flatten(2).transpose(1, 2)
        latents = noise.normal((1, model.channels, rows, columns), seed % 2**64).to(self.device.torch)
        latents = self._rounded(latents.flatten(2).transpose(1, 2))
        # The widest layer, attention and feed-forward at once, with what is made of it.
        work = 2 * rope[0].shape[0] * (3 * model.dim + 2 * model.hidden) * self.device.dtype.itemsize + 512 * devices.MB
        levels = klein.sigmas(steps, rows * columns)
        for step in range(steps):
            begun = perf_counter()
            velocity = self.keeper.run(self.transformer, work, lambda: model(
                latents, shown, words, levels[step] * np.float32(1000), rope, self.device.dtype))
            latents = self._rounded(latents + float(levels[step + 1] - levels[step]) * velocity.float())
            devices.synchronize()
            on_step(step + 1, steps, perf_counter() - begun)
            check_cancelled()
        return self.decode(latents.transpose(1, 2).reshape(1, model.channels, rows, columns))
