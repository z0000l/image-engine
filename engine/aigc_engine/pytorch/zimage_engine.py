"""Drawing with Z-Image-Turbo on a PC's graphics card: the twin of mflux's `ZImage`, step for step, so a seed gives the
same picture as on the Mac."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import torch

from . import device as devices
from . import noise, zimage
from .checkpoint import Shards
from .flux2_vae import FULL_DECODER
from .moss_engine import Drawn, to_image
from .residency import Model, shared

# Qwen3's chat template for one message.
PROMPT = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
LONGEST = 512
KEPT_PROMPTS = 8


class ZImage:
    DEFAULT_STEPS = 9

    def __init__(self, path, keeper=None, sizes=None, kept=torch.bfloat16):
        """`path`: the folder of the model's parts. `sizes`: other than the real sizes of the models, for tests.
        `kept`: what the latents are rounded to between the steps, whatever the card computes in, as on the Mac."""
        sizes = sizes or {}
        self.path, self.kept = path, kept
        self.device, self.keeper = devices.current(), keeper or shared()
        transformer = zimage.Transformer(**sizes.get("transformer", {}))
        text = zimage.text_encoder(zimage.TEXT | sizes.get("text", {}))
        self.transformer = Model("transformer", transformer, Shards(path / "transformer"), transformer.blocks)
        self.text = Model("text_encoder", text, Shards(path / "text_encoder"), text.layers)
        self.vae = Model("vae", zimage.VAE(), Shards(path / "vae"), key=zimage.VAE.stored)
        self._tokenizer, self._prompts = None, {}

    def unload(self):
        for model in (self.transformer, self.text, self.vae):
            self.keeper.release(model)

    def ids(self, prompt):
        if self._tokenizer is None:
            from tokenizers import Tokenizer

            self._tokenizer = Tokenizer.from_file(str(self.path / "tokenizer/tokenizer.json"))
        return self._tokenizer.encode(PROMPT.format(prompt), add_special_tokens=False).ids[:LONGEST]

    def read(self, prompt):
        """What the text encoder makes of `prompt`, worked out in float32 as on the Mac."""
        if prompt not in self._prompts:
            ids, text = self.ids(prompt), self.text.module
            while len(self._prompts) >= KEPT_PROMPTS:
                del self._prompts[next(iter(self._prompts))]
            self._prompts[prompt] = self.keeper.run(self.text, text.work(len(ids), torch.float32), lambda: text(
                ids, torch.float32, self.device.torch)).to(self.device.dtype)
        return self._prompts[prompt]

    def decode(self, latents):
        work = 3 * FULL_DECODER[1] * self.device.dtype.itemsize * 64 * latents[0, 0].numel() + 512 * devices.MB
        return to_image(self.keeper.run(self.vae, work, lambda: self.vae.module.decode(latents, self.device.dtype)))

    def _rounded(self, numbers):
        return numbers.to(self.kept).float()

    def generate(self, seed, prompt, width, height, steps, on_step, check_cancelled):
        """`on_step(step, steps, seconds)` after each step; `check_cancelled()` may raise to stop."""
        width, height = width // 16 * 16, height // 16 * 16
        words = self.read(prompt)
        check_cancelled()
        model, dtype = self.transformer.module, self.device.dtype
        latents = self._rounded(noise.normal((1, model.channels, height // 8, width // 8), seed)).to(self.device.torch)
        rope = model.rope(words.shape[1], height // 16, width // 16)
        tokens = sum(turns[0].shape[0] for turns in rope)
        work = tokens * (6 * model.dim + 4 * model.hidden) * dtype.itemsize + 512 * devices.MB
        levels = zimage.sigmas(steps, width, height)
        for step in range(steps):
            begun = perf_counter()
            velocity = self.keeper.run(self.transformer, work, lambda: model(
                latents, words, np.float32(1) - levels[step], rope, dtype))
            change = self._rounded(torch.tensor(levels[step + 1] - levels[step]))
            latents = self._rounded(latents + self._rounded(self._rounded(velocity) * change.item()))
            devices.synchronize()
            on_step(step + 1, steps, perf_counter() - begun)
            check_cancelled()
        return Drawn(self.decode(latents), steps, 0.0)
