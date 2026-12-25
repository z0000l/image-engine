"""MOSS-Image on a PC's graphics card: drawing, editing with references, redrawing a region.

The twin of `moss_edit`, `moss_inpaint`, `moss_vision` and `models.load_moss`, step for step, so a seed gives the same
picture as on the Mac. The reasons for what is done are told there; here only what is different on a card with its own
memory."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageOps

from ..local_edit import free, let_go
from ..moss_edit_inputs import (
    DRAFT_START_STEP, EditConditioning, reference_bias, reference_biases, words_bias, zone_picture,
)
from ..moss_inpaint_region import box_of, drawn_cells, paste, work_size
from ..moss_reference import (
    DEFAULT_VISION_SIDE, EDIT_FORMATS, JOINT, VISION_SIDES, VISION_WEIGHTS, ReferenceImage, comfy_flow_sigmas,
)
from ..moss_refine import (
    REFINE_START_STEP, REFINE_STEPS, REFINE_WORK_SIZE, crop_image_for_refine, crop_reference_for_refine,
    mix_start_latents, paste_region, square_crop_box,
)
from ..moss_vision_inputs import CHAT_TEMPLATE, edit_prompt, vision_patches
from . import device as devices
from . import moss, noise
from .checkpoint import Shards
from .flux2_vae import Flux2VAE
from .qwen35 import TextModel, VisionTower
from .residency import Model, shared

LONGEST_PROMPT = 4096  # words of a prompt that is only drawn from (mflux's limit)
KEPT_EDITS = 8  # prompts of an edit whose reading is kept
KEPT_PROMPTS = 8


@dataclass
class Drawn:
    """What the worker takes of a drawing (mflux's `GeneratedImage` on the Mac)."""

    image: Image.Image
    steps: int
    guidance: float
    negative_prompt: str | None = None
    drawn: Image.Image | None = None
    let_go: np.ndarray | None = None
    refine: list | None = None


def to_image(pixels):
    """The picture of `pixels` (1, 3, height, width) in -1…1. Numbers that overflowed are told of the way numpy does
    when it makes pixels of them (`models.detect_nan` listens for that): not every processor raises it by itself."""
    pixels = (pixels[0].float() / 2 + 0.5).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    if not np.isfinite(pixels).all():
        warnings.warn("invalid value encountered in cast", RuntimeWarning, stacklevel=2)
        pixels = np.nan_to_num(pixels)
    return Image.fromarray((pixels * 255).round().astype(np.uint8))


class MossImage:
    DEFAULT_STEPS, DEFAULT_GUIDANCE = 50, 3.0
    # The pass without words of a guided drawing leaves this layer out (the model card's setting; edits do not).
    SKIPPED_WITHOUT_WORDS = frozenset({22})

    def __init__(self, path, vision_weights=VISION_WEIGHTS, keeper=None, sizes=None):
        """`path`: the folder of the model's parts. `sizes`: other than the real sizes of the models, for tests."""
        sizes = sizes or {}
        self.path, self.vision_weights = path, vision_weights
        self.device, self.keeper = devices.current(), keeper or shared()
        self.vision_sizes = sizes.get("vision", {})
        self.transformer = self._part("transformer", moss.Transformer(**sizes.get("transformer", {})), "layers")
        self.vae = self._part("vae", Flux2VAE(**sizes.get("vae", {})))
        self.text = self._part("text_encoder", TextModel(**sizes.get("text", {})), "layers")
        self._tokenizer = None
        self.prompts, self.edits = {}, {}

    def _part(self, name, module, blocks=None):
        return Model(name, module, Shards(self.path / name), getattr(module, blocks) if blocks else ())

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from tokenizers import Tokenizer

            self._tokenizer = Tokenizer.from_file(str(self.path / "tokenizer/tokenizer.json"))
        return self._tokenizer

    def unload(self):
        for model in (self.transformer, self.text, self.vae):
            self.keeper.release(model)

    # MARK: memory

    def _work(self, tokens):
        """About what a pass over `tokens` tokens needs beside the weights: the widest layer's output with what its
        activation makes of it, that layer's weight written out, and the score parts where there is no fused kernel."""
        numbers = 12 * self.transformer.module.dim + 7 * self.transformer.module.layers[0].proj["ffn_down"].shape[1]
        return tokens * numbers * self.device.dtype.itemsize + 512 * devices.MB

    def _pass(self, function, tokens, more=0):
        return self.keeper.run(self.transformer, self._work(tokens) + more, function)

    # MARK: words

    def _read(self, ids, pictures=()):
        length = len(ids) + sum(embedding.shape[0] for _, embedding, _ in pictures)
        config = self.text.module.config
        work = length * 8 * config["intermediate_size"] * self.device.dtype.itemsize + 512 * devices.MB
        return self.keeper.run(self.text, work, lambda: self.text.module(ids, self.device.dtype, self.device.torch,
                                                                         pictures))

    def encode_prompt(self, prompt):
        if prompt not in self.prompts:
            ids = self.tokenizer.encode(CHAT_TEMPLATE.format(prompt.strip()), add_special_tokens=False).ids
            while len(self.prompts) >= KEPT_PROMPTS:
                del self.prompts[next(iter(self.prompts))]
            self.prompts[prompt] = self._read(ids[:LONGEST_PROMPT])[0]
        return self.prompts[prompt]

    def _see(self, references, side):
        """What the text encoder is shown of each reference: (embeddings, patch grid)."""
        if not self.vision_weights.is_file():
            raise FileNotFoundError(self.vision_weights)
        tower = VisionTower(**self.vision_sizes)
        tower = Model("vision", tower, Shards(self.vision_weights), tower.blocks)
        seen = []
        try:
            for reference in references:
                patches, grid = vision_patches(np.asarray(reference.image, dtype=np.float32) / 255, side)
                patches = torch.from_numpy(patches).to(self.device.torch, self.device.dtype)
                embeddings, _ = self.keeper.run(tower, 512 * devices.MB, lambda: tower.module(patches, grid))
                seen.append((embeddings, grid))
        finally:
            self.keeper.release(tower)
        return seen

    def encode_edit_prompts(self, prompts, references, edit_format, sees_images):
        """For each prompt its embeddings and which of their tokens show a reference (None: no reference is shown)."""
        hashes = tuple(reference.sha256 for reference in references)
        keys = [(prompt, hashes, edit_format, sees_images) for prompt in prompts]
        missing = [key for key in dict.fromkeys(keys) if key not in self.edits]
        if missing:
            seen = self._see(references, VISION_SIDES.get(edit_format, DEFAULT_VISION_SIDE)) if sees_images else ()
            stand_in = self.tokenizer.token_to_id("<|image_pad|>")
            for key in missing:
                ids = self.tokenizer.encode(edit_prompt(key[0], len(seen)), add_special_tokens=False).ids
                places = [place for place, token in enumerate(ids) if token == stand_in][:len(seen)]
                if len(places) != len(seen):
                    raise ValueError("Missing image placeholders in the MOSS tokenizer.")
                self.edits[key] = self._read(ids, [(place, *shown) for place, shown in zip(places, seen)])
            for old in [key for key in self.edits if key not in keys]:
                if len(self.edits) <= KEPT_EDITS:
                    break
                del self.edits[old]
        return tuple(self.edits[key] for key in keys)

    # MARK: pictures

    def encode_latent(self, image, size=None):
        """The latent of `image`, brought to `size` (width, height) first: scaled to cover it and cut around the
        middle, never stretched."""
        if image.mode != "RGB":
            image = image.convert("RGB")
        if size is not None and image.size != tuple(size):
            image = ImageOps.fit(image, tuple(size), Image.Resampling.LANCZOS)
        pixels = torch.from_numpy(np.asarray(image, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)[None]
        pixels = pixels.to(self.device.torch, self.device.dtype)
        return self.keeper.run(self.vae, self._picture_work(*image.size), lambda: self.vae.module.encode(pixels))

    def decode(self, latents):
        rows, columns = latents.shape[-2:]
        return to_image(self.keeper.run(self.vae, self._picture_work(16 * columns, 16 * rows),
                                        lambda: self.vae.module.decode(latents, self.device.dtype)))

    def _picture_work(self, width, height):
        """The VAE's largest layers hold the picture at its full size, 128 to 192 numbers a pixel, three times over."""
        return 3 * 192 * width * height * self.device.dtype.itemsize + 512 * devices.MB

    # MARK: references

    def prepare_edit(self, prompt, references, size, edit_format, strength, cfg, check_cancelled, zones=None):
        """`moss_edit.prepare_edit`."""
        method, vision = EDIT_FORMATS[edit_format]
        encoded = self.encode_edit_prompts((prompt,) if cfg == 1.0 else (prompt, ""), references, edit_format,
                                           vision and strength > 0)
        if zones is not None and len(references) != 1:
            raise ValueError("Reference zones need exactly one reference.")

        def with_bias(encoding):
            embeddings, seen = encoding
            bias = words_bias(None if seen is None else seen.cpu().numpy(), strength, zones, references[0].image.size)
            return embeddings, None if bias is None else torch.from_numpy(bias).to(self.device.torch)

        latents = []
        for reference in references:
            check_cancelled()
            shown = reference.image if zones is None else zone_picture(reference.image, zones, size)
            latents.append(self.encode_latent(shown, size))
        transformer = self._references(latents, method, check_cancelled)
        biases = reference_biases(zones, size, *latents[0].shape[2:])
        if biases is not None:
            transformer.ref_bias_steps = tuple(torch.from_numpy(bias).to(self.device.torch) for bias in biases)
            transformer.ref_bias = transformer.ref_bias_steps[0]
        return EditConditioning(_Placed(self, transformer), with_bias(encoded[0]),
                                with_bias(encoded[1]) if len(encoded) == 2 else None)

    def _references(self, latents, method, check_cancelled):
        """The transformer with its references run. What they leave behind for the picture to look at is 2 GB at a
        megapixel: it stays on the card only where the whole model has room beside it. In the computer's memory each
        block's share is brought over as it runs, a few hundredths of a second a step."""
        tokens = sum(latent.shape[2] * latent.shape[3] for latent in latents)
        model = self.transformer.module
        left = 0 if method == JOINT else 2 * len(model.layers) * tokens * model.dim * self.device.dtype.itemsize
        spare = self.keeper.spare(self.transformer)
        aside = spare is not None and spare < self._work(tokens) + left

        def prepare():
            return moss.ReferenceTransformer(model, latents, method, self.device.dtype, check_cancelled,
                                             "cpu" if aside else None)
        return self._pass(prepare, tokens, 0 if aside else left)

    def plain_conditioning(self, prompt):
        return EditConditioning(_Placed(self, _Plain(self.transformer.module)), (self.encode_prompt(prompt), None),
                                None)

    # MARK: drawing

    def create_noise(self, seed, width, height):
        if width <= 0 or height <= 0 or width % 16 or height % 16:
            raise ValueError("MOSS-Image needs a width and height that are positive multiples of 16, got "
                             f"{width}x{height}.")
        channels = self.transformer.module.channels
        return noise.normal((1, channels, height // 16, width // 16), seed).to(self.device.torch)

    def _steps(self, latents, levels, start, velocity, on_step, check_cancelled, settled=None):
        """The denoising loop from step `start` on. `velocity(latents, step, timestep)`; `settled(latents, step)`: the
        latents as a step leaves them, given what it drew."""
        steps = len(levels) - 1
        timesteps = (levels[:-1] * np.float32(1000)).tolist()
        check_cancelled()
        for step in range(start, steps):
            begun = perf_counter()
            latents = latents + velocity(latents, step, timesteps[step]).float() * float(levels[step + 1] - levels[step])
            if settled is not None:
                latents = settled(latents, step)
            devices.synchronize()
            if on_step is not None:
                on_step(step + 1, steps, perf_counter() - begun)
            check_cancelled()
        return latents

    def generate(self, seed, prompt, width, height, steps, guidance, on_step, check_cancelled):
        """A picture from words alone."""
        latents = self.create_noise(seed, width, height)
        words = self.encode_prompt(prompt)
        without = self.encode_prompt("") if guidance != 1.0 else None
        tokens = latents.shape[2] * latents.shape[3] + words.shape[1]
        model = self.transformer.module

        def velocity(latents, _step, timestep):
            positive = self._pass(lambda: model(latents, timestep, words).float(), tokens)
            if without is None:
                return positive
            negative = self._pass(lambda: model(latents, timestep, without, self.SKIPPED_WITHOUT_WORDS).float(), tokens)
            return negative + guidance * (positive - negative)

        latents = self._steps(latents, moss.sigmas(steps), 0, velocity, on_step, check_cancelled)
        return Drawn(self.decode(latents), steps, guidance, None if without is None else "")

    @staticmethod
    def levels(steps, shift):
        return moss.sigmas(steps) if shift is None else comfy_flow_sigmas(steps, shift)

    def generate_edit(self, seed, width, height, steps, cfg, shift, conditioning, on_step, check_cancelled, *,
                      initial_latents=None, start_step=0, ref_weights=None, hold=None, start_noise=None):
        """`moss_edit.generate_moss_edit`."""
        if not 0 <= start_step < steps:
            raise ValueError(f"Expected 0 <= start_step < steps, got start_step={start_step}, steps={steps}.")
        levels = self.levels(steps, shift)
        if initial_latents is None:
            start_noise = self.create_noise(seed, width, height)
            latents = start_noise if shift is None else start_noise * float(levels[0])
        else:
            if hold is not None and start_noise is None:
                raise ValueError("A held edit drawn from a picture needs the noise it was started with.")
            latents = initial_latents
        transformer = conditioning.transformer

        def velocity(latents, step, timestep):
            by_step = getattr(transformer, "ref_bias_steps", None)
            if by_step is not None:
                transformer.ref_bias = by_step[min(step, 1)]
            elif ref_weights is not None:
                transformer.ref_bias = reference_bias(ref_weights, step)
            positive = transformer(latents, timestep, *conditioning.positive).float()
            if conditioning.negative is None:
                return positive
            negative = transformer(latents, timestep, *conditioning.negative).float()
            return negative + cfg * (positive - negative)

        def held(latents, step):
            mine = torch.from_numpy(free(hold[1], float(levels[step]))[None, None]).to(latents)
            return mine * latents + (1 - mine) * mix_start_latents(hold[0], start_noise, float(levels[step + 1]))

        latents = self._steps(latents, levels, start_step, velocity, on_step, check_cancelled,
                              None if hold is None else held)
        result = Drawn(self.decode(latents), steps, cfg, "")
        if hold is not None:
            result.let_go = let_go(hold[1], levels.tolist()[start_step:-1])
        return result

    def _noised(self, picture, seed, width, height, steps, shift, start):
        """`picture` as it stands at the start of step `start`, and the noise it was brought there with."""
        x0 = self.encode_latent(picture, (width, height))
        own = self.create_noise((seed + 1) % 2**64, width, height)
        return mix_start_latents(x0, own, float(self.levels(steps, shift)[start])), own

    def generate_from_picture(self, seed, prompt, picture, width, height, steps, cfg, shift, on_step, check_cancelled):
        """`moss_edit.generate_from_picture`."""
        start = min(DRAFT_START_STEP, steps - 1)
        latents, _ = self._noised(picture, seed, width, height, steps, shift, start)
        return self.generate_edit(seed, width, height, steps, cfg, shift, self.plain_conditioning(prompt), on_step,
                                  check_cancelled, initial_latents=latents, start_step=start)

    def reference_start(self, reference, seed, width, height, steps, shift, start):
        """`moss_edit.reference_start`."""
        latents, own = self._noised(reference, seed, width, height, steps, shift, start)
        return dict(initial_latents=latents, start_step=start, start_noise=own)

    def refine(self, result, regions, seed, reference, edit_format, strength, cfg, shift, on_step, check_cancelled):
        """`moss_edit.refine_moss_edit`."""
        canvas, records = result.image, []
        level = float(self.levels(REFINE_STEPS, shift)[REFINE_START_STEP])
        side = REFINE_WORK_SIZE
        for index, region in enumerate(regions, 1):
            check_cancelled()
            begun = perf_counter()
            box = square_crop_box(region["box"], canvas.size)
            shown = ReferenceImage.from_image(crop_reference_for_refine(reference.image, box, canvas.size, side),
                                              name=f"refine-{index}.png")
            conditioning = self.prepare_edit(region["prompt"], (shown,), (side, side), edit_format, strength, cfg,
                                             check_cancelled)
            x0 = self.encode_latent(crop_image_for_refine(canvas, box, side))
            own_seed = (seed + index) % 2**64
            latents = mix_start_latents(x0, self.create_noise(own_seed, side, side), level)
            drawn = self.generate_edit(own_seed, side, side, REFINE_STEPS, cfg, shift, conditioning, on_step,
                                       check_cancelled, initial_latents=latents, start_step=REFINE_START_STEP)
            canvas = paste_region(canvas, drawn.image, box)
            records.append({"box": list(region["box"]), "seconds": perf_counter() - begun})
        result.image, result.refine = canvas, records
        return result

    def inpaint(self, image, mask, prompt, seed, steps, on_step, check_cancelled):
        """`moss_inpaint.inpaint`."""
        image = image.convert("RGB")
        region = np.asarray(mask.convert("L").resize(image.size, Image.Resampling.BILINEAR))
        box = box_of(region)
        crop, region = image.crop(box), Image.fromarray(region).crop(box)
        width, height = work_size(*crop.size)
        x0 = self.encode_latent(crop, (width, height))
        mine = torch.from_numpy(drawn_cells(region, *x0.shape[2:])[None, None]).to(x0)
        levels, own = moss.sigmas(steps), self.create_noise(seed, width, height)
        conditioning = self.plain_conditioning(prompt)

        def velocity(latents, _step, timestep):
            return conditioning.transformer(latents, timestep, *conditioning.positive)

        def held(latents, step):
            return mine * latents + (1 - mine) * mix_start_latents(x0, own, float(levels[step + 1]))

        latents = self._steps(mix_start_latents(x0, own, float(levels[0])), levels, 0, velocity, on_step,
                              check_cancelled, held)
        return Drawn(paste(image, self.decode(latents), region, box), steps, 1.0, "")


class _Plain:
    """The transformer behind the conditioning call shape, for a pass without a reference."""

    def __init__(self, transformer):
        self.transformer = transformer

    def __call__(self, latents, timestep, context, _bias):
        return self.transformer(latents, timestep, context)


class _Placed:
    """A transformer whose weights are brought to the card before each pass; everything else is the transformer's."""

    def __init__(self, engine, transformer):
        self.__dict__.update(engine=engine, transformer=transformer)

    def __getattr__(self, name):
        return getattr(self.transformer, name)

    def __setattr__(self, name, value):
        setattr(self.transformer, name, value)

    def __call__(self, latents, timestep, context, bias):
        tokens = latents.shape[2] * latents.shape[3] + context.shape[1]
        if getattr(self.transformer, "method", None) == JOINT:
            tokens += self.transformer.ref_length
        return self.engine._pass(lambda: self.transformer(latents, timestep, context, bias), tokens)
