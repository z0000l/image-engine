"""Qwen-Image-2.1-Turbo on a PC's graphics card: a picture changed as an instruction says (`qwen_edit.edit`), and a
question about one answered (`qwen_edit.ask`).

The twin of mflux's `QwenImage21Edit` as `qwen_edit` runs it, step for step, so a seed gives the same picture as on the
Mac. There the text encoder is dropped before the transformer is loaded; here both stay on the card where it has room,
and `residency` lets go of what does not fit."""

from __future__ import annotations

import json
from math import sqrt
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from ..local_edit import free, let_go
from ..moss_vision_inputs import IMAGE_MARKER, PATCH_SIZE, vision_patches
from . import device as devices
from . import noise, qwen21
from .checkpoint import Shards
from .moss_engine import Drawn, to_image
from .qwen21_vae import QwenVAE
from .qwen35 import VisionTower
from .qwen3vl import TextModel
from .residency import Model, shared

SYSTEM = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
USER = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
STOPS = ("<|im_end|>", "<|endoftext|>")
STAND_IN = "<|image_pad|>"
ASKED_ABOUT = 512  # a question's picture is shown at the pixels of a square of this side


def dimensions(side, ratio):
    """The size of `ratio` (width over height) with about the pixels of a square of `side`, to 32 px."""
    width = sqrt(side * side * ratio)
    return max(32, round(width / 32) * 32), max(32, round(width / ratio / 32) * 32)


def over_white(picture):
    """`picture` (RGBA) as the text encoder is shown it: RGB, white behind what is transparent."""
    white = Image.new("RGB", picture.size, "white")
    white.paste(picture, mask=picture.getchannel("A"))
    return white


class QwenImage:
    def __init__(self, path, keeper=None, kept=torch.bfloat16):
        """`path`: the folder of the model's parts, with their configs. `kept`: what the latents are rounded to between
        the steps, whatever the card computes in: the model was made with bfloat16 there, and so draws the Mac."""
        self.path, self.kept = path, kept
        self.device, self.keeper = devices.current(), keeper or shared()
        text, picture = self._config("text_encoder"), self._config("vae")
        self.transformer = self._part("transformer", qwen21.Transformer(**self._config("transformer")),
                                      "transformer_blocks")
        self.vae = self._part("vae", QwenVAE(**picture))
        self.text = self._part("text_encoder", TextModel(text["text_config"]), "blocks")
        vision = text["vision_config"]
        tower = VisionTower(vision["hidden_size"], vision["num_heads"], vision["intermediate_size"], vision["depth"],
                            vision["num_position_embeddings"], vision["out_hidden_size"],
                            vision["deepstack_visual_indexes"])
        self.vision = Model("vision", tower, self.text.shards, tower.blocks, key=lambda name: f"visual.{name}")
        self._tokenizer = None

    def _config(self, name):
        return json.loads((self.path / name / "config.json").read_text(encoding="utf-8"))

    def _part(self, name, module, blocks=None):
        return Model(name, module, Shards(self.path / name), getattr(module, blocks) if blocks else ())

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from tokenizers import Tokenizer

            self._tokenizer = Tokenizer.from_file(str(self.path / "processor/tokenizer.json"))
        return self._tokenizer

    def unload(self):
        for model in (self.transformer, self.text, self.vision, self.vae):
            self.keeper.release(model)

    # MARK: words

    def _ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def _shown(self, text, pictures):
        """`text` as numbers, with what the text encoder's eyes make of `pictures` (RGB) for the places it has them."""
        seen = []
        for picture in pictures:
            pixels = np.asarray(picture, dtype=np.float32) / 255
            patches, grid = vision_patches(pixels, max(picture.size))  # their sides fit its patches: not resized
            patches = torch.from_numpy(patches).to(self.device.torch, self.device.dtype)
            work = len(patches) * 4 * self.vision.module.blocks[0].mlp.linear_fc1.shape[0] * 4 + 512 * devices.MB
            seen.append((*self.keeper.run(self.vision, work, lambda: self.vision.module(patches, grid)), grid))
        self.keeper.release(self.vision)
        ids, stand_in = self._ids(text), self.tokenizer.token_to_id(STAND_IN)
        # A stand-in's text in the prompt itself comes after the pictures' own.
        places = [place for place, token in enumerate(ids) if token == stand_in][:len(seen)]
        if len(places) != len(seen):
            raise ValueError("The tokenizer has no place for the pictures.")
        return ids, [(place, *shown) for place, shown in zip(places, seen)]

    def _reading(self, ids, pictures):
        """About what the text encoder needs beside its weights."""
        length = len(ids) + sum(embedding.shape[0] for _, embedding, _, _ in pictures)
        return length * 8 * self.text.module.config["intermediate_size"] * self.device.dtype.itemsize + 512 * devices.MB

    def read(self, prompt, pictures):
        """What the text encoder makes of `prompt` and `pictures` (RGBA), without the words before the user's, and
        which of its words show a picture."""
        markers = " ".join(f"<image{number}>{IMAGE_MARKER}" for number in range(1, len(pictures) + 1))
        ids, shown = self._shown(SYSTEM + USER.format(markers + (prompt or " ")), [over_white(p) for p in pictures])
        words, seen = self.keeper.run(self.text, self._reading(ids, shown), lambda: self.text.module(
            ids, self.device.dtype, self.device.torch, shown))
        before = len(self._ids(SYSTEM))
        return words[:, before:], seen[before:].numpy()

    def ask(self, picture, question, longest):
        """The answer about `picture` (any mode) to `question`, at most `longest` words of the vocabulary long."""
        small = over_white(picture.convert("RGBA")).resize(
            dimensions(ASKED_ABOUT, picture.width / picture.height), Image.Resampling.BICUBIC)
        ids, shown = self._shown(USER.format(IMAGE_MARKER + question), [small])
        stops = [self.tokenizer.token_to_id(word) for word in STOPS]
        said = self.keeper.run(self.text, self._reading(ids, shown), lambda: self.text.module.answer(
            ids, self.device.dtype, self.device.torch, shown, longest, stops))
        return self.tokenizer.decode(said, skip_special_tokens=False)

    # MARK: pictures

    def encode(self, picture):
        """The latents of `picture` (RGBA, its sides multiples of 16) as a row of tokens."""
        pixels = torch.from_numpy(np.asarray(picture, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
        latents = self.keeper.run(self.vae, self.vae.module.work(*picture.size),
                                  lambda: self.vae.module.encode(pixels.to(self.device.torch)))
        return self._rounded(latents.flatten(2).transpose(1, 2))

    def decode(self, latents, width, height):
        latents = latents.transpose(1, 2).reshape(1, -1, height // 16, width // 16)
        pixels = self.keeper.run(self.vae, self.vae.module.work(width, height),
                                 lambda: self.vae.module.decode(latents))
        return to_image(pixels[:, :3])

    def _rounded(self, latents):
        return latents.to(self.kept).float()

    # MARK: drawing

    def _work(self, tokens):
        """About what a pass over `tokens` tokens needs beside the weights: what the widest layer gives, three times,
        and what the attention turns, with that layer's weight written out."""
        model = self.transformer.module
        return (tokens * (3 * model.hidden + 8 * model.dim) + 2 * model.hidden * model.dim) * self.device.dtype.itemsize \
            + 512 * devices.MB

    def _read_before(self, words, references, layout, check_cancelled):
        """What stands before the picture, run through the transformer: 2 GB a reference at a megapixel. As in
        `moss_engine`, it stays on the card only where the whole model has room beside it."""
        model, dtype = self.transformer.module, self.device.dtype
        tokens = layout.rope[0].shape[0]
        left = 2 * len(model.transformer_blocks) * tokens * model.dim * dtype.itemsize
        spare = self.keeper.spare(self.transformer)
        aside = spare is not None and spare < self._work(tokens) + left
        return self.keeper.run(
            self.transformer, self._work(tokens) + (0 if aside else left),
            lambda: model.read(words, references, layout, dtype, check_cancelled, "cpu" if aside else None))

    def edit(self, pictures, prompt, side, size, seed, steps, on_step=None, check_cancelled=lambda: None, held=None):
        """What `prompt` says, drawn with `pictures` seen at about the pixels of a square of `side`; the drawing is
        `size` (width, height). `held`: the picture it is drawn on and, per cell of the latents, how early it is let go
        of that picture (`local_edit.latent_weights`); None: from the start."""
        width, height = size
        seen = [picture.convert("RGBA").resize(dimensions(side, picture.width / picture.height), Image.Resampling.LANCZOS)
                for picture in pictures]
        words, slots = self.read(prompt, seen)
        check_cancelled()
        references = [self.encode(picture) for picture in seen]
        model, levels = self.transformer.module, qwen21.sigmas(steps)
        layout = qwen21.layout(slots, [(p.height // PATCH_SIZE, p.width // PATCH_SIZE) for p in seen]
                               + [(height // 16, width // 16)], model.axes)
        start = noise.first_normal((1, model.channels, height // 16, width // 16), seed)
        latents = start = self._rounded(start.flatten(2).transpose(1, 2).to(self.device.torch))
        if held is not None:
            source = self.encode(held[0].convert("RGBA").resize(size, Image.Resampling.LANCZOS))
            weights = held[1].reshape(1, -1, 1)
        check_cancelled()
        before = self._read_before(words, references, layout, check_cancelled)
        for step in range(steps):
            begun = perf_counter()
            level, after = float(levels[step]), float(levels[step + 1])
            going = None if held is None else free(weights, level)
            if going is None or going.any():   # else nothing is let go yet: the model need not be asked
                velocity = self.keeper.run(self.transformer, self._work(latents.shape[1]), lambda: model(
                    latents, qwen21.seen_level(levels[step], self.kept), layout.picture_rope, before, self.device.dtype))
                latents = latents + float(levels[step + 1] - levels[step]) * velocity.float()
            if held is not None:
                mine = torch.from_numpy(going).to(latents)
                latents = mine * latents + (1 - mine) * (source + after * (start - source))
            latents = self._rounded(latents)
            devices.synchronize()
            if on_step is not None:
                on_step(step + 1, steps, perf_counter() - begun)
            check_cancelled()
        del before
        drawn = Drawn(self.decode(latents, width, height), steps, 1.0, "")
        if held is not None:
            drawn.let_go = let_go(held[1], levels[:-1].tolist())
        return drawn


_qwen = None


def qwen_image(path):
    """The one of this process: `qwen_edit` and with it several parts of the worker use it."""
    global _qwen
    if _qwen is None or _qwen.path != path or _qwen.device is not devices.current():
        _qwen = QwenImage(path)
    return _qwen
