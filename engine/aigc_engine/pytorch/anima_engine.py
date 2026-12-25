"""Drawing with Anima on a PC's graphics card: the twin of mflux's `Anima`, step for step, so a seed gives the same
picture as on the Mac."""

from __future__ import annotations

from time import perf_counter

import torch

from . import anima, noise
from . import device as devices
from .checkpoint import Shards
from .moss_engine import Drawn, to_image
from .residency import Model, shared

LONGEST = 4096
EMPTY = 151643  # the word an empty text is read as
KEPT_PROMPTS = 8


class Anima:
    DEFAULT_STEPS = {"anima-turbo": 10, "anima-aesthetic": 30}

    def __init__(self, path, keeper=None, sizes=None):
        """`path`: the folder of the model's parts. `sizes`: other than the real sizes of the models, for tests."""
        sizes = sizes or {}
        self.path = path
        self.device, self.keeper = devices.current(), keeper or shared()
        shards = Shards(path / "transformer")
        transformer, text = anima.Transformer(**sizes.get("transformer", {})), anima.text_encoder(
            anima.TEXT | sizes.get("text", {}))
        self.transformer = Model("transformer", transformer, shards, transformer.blocks)
        self.adapter = Model("adapter", anima.Adapter(**sizes.get("adapter", {})), shards,
                             key=lambda name: f"llm_adapter.{name}")
        self.text = Model("text_encoder", text, Shards(path / "text_encoder"), text.layers)
        self.vae = Model("vae", anima.VAE(), Shards(path / "vae"), key=anima.VAE.stored)
        self._tokenizers, self._prompts = None, {}

    def unload(self):
        for model in (self.transformer, self.adapter, self.text, self.vae):
            self.keeper.release(model)

    def ids(self, prompt):
        """The numbers Qwen3 has for `prompt`, those T5 has, and the weight of each of these (None: no word has one)."""
        if self._tokenizers is None:
            from tokenizers import Tokenizer

            self._tokenizers = [Tokenizer.from_file(str(self.path / folder / "tokenizer.json"))
                                for folder in ("tokenizer", "tokenizer_2")]
        qwen, t5 = self._tokenizers
        parts, words, others, weights = anima.weighted(prompt), [], [], []
        for part, weight in parts:
            words += qwen.encode(part, add_special_tokens=False).ids
            numbers = t5.encode(part).ids[:-1]
            others += numbers
            weights += [weight] * len(numbers)
        end = t5.encode("").ids[-1]
        plain = len(parts) <= 1 and all(weight == 1 for _, weight in parts)
        return (words[:LONGEST] or [EMPTY], others[:LONGEST - 1] + [end],
                None if plain else weights[:LONGEST - 1] + [1.0])

    def read(self, prompt):
        """What the transformer looks at for `prompt`, worked out in float32 as on the Mac."""
        if prompt not in self._prompts:
            words, others, weights = self.ids(prompt)
            text, adapter, where = self.text.module, self.adapter.module, self.device.torch
            seen = self.keeper.run(self.text, text.work(len(words), torch.float32),
                                   lambda: text(words, torch.float32, where))
            while len(self._prompts) >= KEPT_PROMPTS:
                del self._prompts[next(iter(self._prompts))]
            work = 4 * 40 * seen.shape[-1] * (len(words) + len(others)) + 256 * devices.MB
            self._prompts[prompt] = self.keeper.run(self.adapter, work, lambda: adapter(seen, others, weights)).to(
                self.device.dtype)
        return self._prompts[prompt]

    def decode(self, latents):
        rows, columns = latents.shape[-2:]
        return to_image(self.keeper.run(self.vae, self.vae.module.work(8 * columns, 8 * rows),
                                        lambda: self.vae.module.decode(latents)))

    def generate(self, seed, prompt, width, height, steps, cfg, negative, on_step, check_cancelled):
        """`on_step(step, steps, seconds)` after each step; `check_cancelled()` may raise to stop."""
        if width <= 0 or height <= 0 or width % 16 or height % 16:
            raise ValueError(f"Anima draws pictures whose sides are multiples of 16, not {width}×{height}.")
        sampler = anima.Sampler(steps, seed)
        words = self.read(prompt)
        without = None if cfg == 1.0 else self.read(negative or "")
        check_cancelled()
        model, rows, columns = self.transformer.module, height // 16, width // 16
        latents = noise.normal((1, model.channels, 2 * rows, 2 * columns), seed).to(self.device.torch)
        rope = model.rope(rows, columns)
        work = 20 * model.dim * (rows * columns + words.shape[1]) * self.device.dtype.itemsize + 512 * devices.MB
        for step in range(steps):
            begun = perf_counter()

            def velocity(seen, level=sampler.levels[step], latents=latents):
                return self.keeper.run(self.transformer, work, lambda: model(latents, seen, level, rope)).float()

            way = velocity(words)
            if without is not None:
                other = velocity(without)
                way = other + cfg * (way - other)
            latents = sampler.step(step, latents, latents - sampler.levels[step] * way)
            devices.synchronize()
            on_step(step + 1, steps, perf_counter() - begun)
            check_cancelled()
        return Drawn(self.decode(latents), steps, cfg, negative)
