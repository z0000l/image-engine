"""Editing a picture with Qwen-Image-2.1-Turbo (8 steps, no guidance; transformer and Qwen3-VL text encoder at 8 bits).

The text encoder (9 GB) is dropped as soon as the prompt and picture are encoded, so it and the transformer (8 GB) are
not both in memory on a 24 GB Mac. Measured: about 140 s a picture at a megapixel, 14 GB at most; it keeps
faces, expressions and light better than Qwen-Image-Edit-2511 did, and stable-diffusion.cpp took twice as long.

A larger request is drawn larger (`base`): at the most, about 2.3 megapixels, the drawing lies on the picture within a
pixel and has about twice the fine detail of one drawn at a megapixel and scaled up, but takes 6 to 8 minutes and
15 GB (measured: 1.5 megapixels about 4 minutes)."""

from math import sqrt
from time import perf_counter

from . import backends, paths
from .memory import clear_mlx_cache, configure_mlx_cache, log_phase, read_weights

MODEL = paths.MODELS / "qwen21-edit"
STEPS = 8


def present():
    return (MODEL / "transformer/model.safetensors.index.json").is_file()


def _to_32(size):
    return max(32, round(size / 32) * 32)


# The side of the square whose pixel count Qwen draws at and sees the picture at (mflux's `output_resolution`): a
# megapixel at the least, mflux's own default, so a request of about a megapixel or less draws exactly as it always
# did; at the most MAX_BASE, about 2.3 megapixels (measured: 15 GB and 6 to 8 minutes a picture; more would swap on a
# 24 GB Mac).
BASE = 1024
MAX_BASE = 1504
# The least a drawing at exactly the request's size (`edit`'s `exact`) may be: a small place redrawn by itself, a draft.
LEAST_SIDE, LEAST_PIXELS = 256, 512 * 512


def base(width, height):
    """The side of the square whose pixel count a `width`×`height` request is drawn at: the request's own, rounded to
    32, between BASE and MAX_BASE."""
    return min(MAX_BASE, max(BASE, _to_32(sqrt(width * height))))


def drawn_size(picture, width, height, side=None):
    """The size Qwen draws at when given a picture of `picture` `(width, height)` and asked for `width`×`height`, on
    the grid of a square of `side` (None: `base`).

    When the request is for the picture's own shape and near its size (`base`), draw on the 32-px grid mflux
    conditions on (`QwenImage21LatentCreator.dimensions`) rather than rounding independently. Another shape is drawn
    at the request's own size, at most MAX_BASE squared pixels."""
    side = side or base(width, height)
    ratio = picture[0] / picture[1]
    # Matches mflux's QwenImage21LatentCreator.dimensions(side, ratio).
    seen_w = sqrt(side * side * ratio)
    seen = (_to_32(seen_w), _to_32(seen_w / ratio))
    asked = (_to_32(width), _to_32(height))
    asked_ratio = width / height
    if max(ratio / asked_ratio, asked_ratio / ratio) <= 1.06 and width * height >= 0.8 * seen[0] * seen[1]:
        return seen
    if width * height > MAX_BASE * MAX_BASE:
        scale = MAX_BASE / sqrt(width * height)
        return _to_32(width * scale), _to_32(height * scale)
    return asked


def unstretched_size(drawn, width, height):
    """The size a drawing of `drawn` asked for as `width`×`height` is handed to paste-back at: the request's shape, as
    many pixels as were drawn. mflux stretches the picture onto its 32-px grid; scaled back to the request's shape the
    drawing lies on the picture again, and keeps the detail it has beyond the request's size."""
    scale = sqrt(drawn[0] * drawn[1] / (width * height))
    return max(1, round(width * scale)), max(1, round(height * scale))


class _Progress:
    def __init__(self, mx, on_step, check_cancelled, vae):
        self.mx, self.on_step, self.check_cancelled, self.vae = mx, on_step, check_cancelled, vae

    def call_before_loop(self, *, latents, **_):
        self.check_cancelled()
        self.previous = perf_counter()

    def call_in_loop(self, *, t, latents, config, **_):
        self.mx.eval(latents)
        now = perf_counter()
        if self.on_step:
            self.on_step(t + 1, config.num_inference_steps, now - self.previous)
        self.check_cancelled()
        self.previous = perf_counter()

    def call_after_loop(self, **_):
        read_weights(self.vae)  # its decoder, first used now


class _Held:
    """Local edit (`local_edit`): the transformer, answering so that the loop's own step leaves every place not yet let go
    exactly on the picture, noised to the level the step ends at; a place let go gets the model's answer. The loop
    (mflux's) is not ours to change, so the holding is done through what it is told to step by."""

    def __init__(self, mx, transformer, encode, weights):
        self.mx, self.transformer, self.encode = mx, transformer, encode
        self.weights = weights.reshape(1, -1, 1)  # numpy, per token
        self.source = self.sigmas = self.noise = None
        self.step = 0

    def call_before_loop(self, *, latents, config, **_):
        """The picture's latents (encoded after the text encoder is dropped) and the loop's noise and levels."""
        self.sigmas = [float(s) for s in config.scheduler.sigmas.tolist()]
        if abs(self.sigmas[0] - 1.0) > 1e-3:
            raise RuntimeError("A held edit is drawn from pure noise.")
        self.source = self.encode().astype(self.mx.float32)
        self.noise = latents.astype(self.mx.float32)
        self.step = 0

    def __getattr__(self, name):
        return getattr(self.transformer, name)

    def __call__(self, model_input, prompt_embeds, timestep, *args, **kwargs):
        from .local_edit import free

        mx = self.mx
        if self.sigmas is None or self.step >= len(self.sigmas) - 1:
            raise RuntimeError("Unexpected denoising step in a held edit.")
        now = float(timestep.reshape(-1)[0].item())
        sigma = self.sigmas[self.step]
        if abs(now - sigma) > 0.01:
            raise RuntimeError(f"Held edit step {self.step} expected sigma {sigma}, got {now}.")
        after = self.sigmas[self.step + 1]
        self.step += 1
        latents = model_input[:, -self.source.shape[1]:].astype(mx.float32)
        kept = self.source + after * (self.noise - self.source)
        back = (kept - latents) / (after - sigma)
        going = free(self.weights, sigma)
        if not going.any():   # nothing is let go yet: the model need not be asked
            return back
        velocity = self.transformer(model_input, prompt_embeds, timestep, *args, **kwargs).astype(mx.float32)
        m = mx.array(going)
        return m * velocity + (1 - m) * back


def edit(image, prompt, width, height, seed, steps=STEPS, on_step=None, check_cancelled=lambda: None, hold=None,
         references=(), exact=False):
    """The picture `image` (a path or an image) changed as `prompt` says, drawn at the model's conditioning grid around
    `width`×`height` (`drawn_size`) and returned at `width`×`height`. Returns mflux's generated image (`.image` RGB,
    `.steps`) or on a PC its like; `.drawn` is the drawing at its own resolution in the request's shape
    (`unstretched_size`) when the request is drawn above a megapixel (`base`), for paste-back to scale only once, else
    None. `hold` (local edit): how early each place of the picture is let go, as weights at the requested size
    (`local_edit.Local.weights`); until then it is held to `image` itself. `references`: further pictures (paths) the
    model sees after `image` ("image 2"), as mflux takes them; the drawing's size and shape follow `image` alone.
    Without them the call is the single-picture edit it always was. `exact`: drawn (and the picture seen) at the
    request's own size, also below a megapixel, down to LEAST_PIXELS: a small place enlarged, a draft; the model then
    sees the `references` instead of `image`, so that they can show what is only drawn on to be changed (the old arm,
    outlined, where `image` has none)."""
    from PIL import Image

    # The picture is seen on the grid of the same square the drawing is made on.
    side = min(MAX_BASE, _to_32(sqrt(width * height))) if exact else base(width, height)
    source = image if isinstance(image, Image.Image) else str(image)
    seen = list(references) if exact and references else [source, *references]
    draw = _draw_on_torch if backends.on_torch() else _draw_on_mlx
    result = draw(source, seen, prompt, width, height, side, seed, steps, on_step, check_cancelled, hold)
    out = result.image.convert("RGB")
    result.drawn = None
    if side > BASE and not exact:
        fine = unstretched_size(out.size, width, height)
        result.drawn = out if fine == out.size else out.resize(fine, Image.Resampling.LANCZOS)
    if out.size != (width, height):
        out = out.resize((width, height), Image.Resampling.LANCZOS)
    result.image = out
    result.steps = steps
    result.guidance = 1.0
    result.negative_prompt = ""
    return result


def asked(request, seed, on_step, check_cancelled):
    """The edit a request of the worker's asks for (its reference, its size, what of the picture is held), on either
    backend."""
    from .local_edit import weights_of

    size, hold, let_go = (request["width"], request["height"]), request.get("_hold"), request.get("_let_go")
    if (start := request.get("_start")) is not None:
        # a base drawn over the measured body (`base_hold`): the model sees the original
        return edit(start.image, request["prompt"], *size, seed, request["steps"] or STEPS, on_step, check_cancelled,
                    hold=start.weights, references=(request["reference"]["path"],), exact=True)
    weights = weights_of(let_go, size) if let_go is not None else hold.weights if hold else None
    # Local edit: the box around the region, held to itself outside the region.
    return edit(hold.crop if hold else request["reference"]["path"], request["prompt"], *size, seed,
                request["steps"] or STEPS, on_step, check_cancelled, hold=weights,
                references=tuple(request["reference"].get("extra", ())) if not hold else (), exact="let_go" in request)


def _draw_on_torch(source, seen, prompt, width, height, side, seed, steps, on_step, check_cancelled, hold):
    from PIL import Image, ImageOps

    from .local_edit import latent_weights
    from .pytorch.qwen_engine import qwen_image

    def upright(picture):
        if isinstance(picture, Image.Image):
            return ImageOps.exif_transpose(picture)
        with Image.open(picture) as opened:
            return ImageOps.exif_transpose(opened)

    check_cancelled()
    picture = upright(source)
    drawn = drawn_size(picture.size, width, height, side)
    held = None if hold is None else (picture, latent_weights(hold, drawn[1] // 16, drawn[0] // 16))
    return qwen_image(MODEL).edit([picture if one is source else upright(one) for one in seen], prompt, side, drawn,
                                  seed, steps, on_step, check_cancelled, held)


def _draw_on_mlx(source, seen, prompt, width, height, side, seed, steps, on_step, check_cancelled, hold):
    import mlx.core as mx
    from PIL import Image
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit
    from mflux.utils.exif_orientation import open_oriented

    configure_mlx_cache(mx)
    clear_mlx_cache(mx)
    model = QwenImage21Edit(model_path=str(MODEL), model_config=ModelConfig.qwen_image_21_turbo())
    encode = model._encode_prompt

    def encode_then_drop(text, images):
        read_weights(model.text_encoder.visual, model.text_encoder.language_model)  # its lm_head only answers (`ask`)
        encoded = encode(text, images)
        if isinstance(encoded, tuple):
            arrays = [item for item in encoded if item is not None]
            if arrays:
                mx.eval(*arrays)
        elif encoded is not None:
            mx.eval(encoded)
        log_phase("qwen_encode_peak")
        model.text_encoder = None
        clear_mlx_cache(mx)
        log_phase("qwen_encode_done")
        read_weights(model.vae.encoder, model.vae.quant_conv, model.transformer)
        check_cancelled()
        return encoded

    model._encode_prompt = encode_then_drop
    model.callbacks.register(_Progress(mx, on_step, check_cancelled, model.vae))
    picture = None
    try:
        check_cancelled()
        picture = open_oriented(source)
        drawn = drawn_size(picture.size, width, height, side)
        if hold is not None:
            import numpy as np
            from mflux.models.qwen21.latent_creator.qwen_image21_latent_creator import QwenImage21LatentCreator

            from .local_edit import latent_weights, let_go

            def encode_source():
                # As mflux encodes the source of its own masked edit: RGBA, at the drawn size.
                resized = picture.convert("RGBA").resize(drawn, Image.Resampling.LANCZOS)
                pixels = mx.array(np.asarray(resized).astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]
                latent = QwenImage21LatentCreator.pack_latents(model.vae.encode(pixels))
                mx.eval(latent)
                return latent

            weights = latent_weights(hold, drawn[1] // 16, drawn[0] // 16)
            model.transformer = _Held(mx, model.transformer, encode_source, weights)
            model.callbacks.before_loop_callbacks().append(model.transformer)
        elif not isinstance(source, Image.Image):
            picture.close()
            picture = None
        result = model.generate_image(seed=seed, prompt=prompt, num_inference_steps=steps, width=drawn[0],
                                      height=drawn[1], image_paths=seen, output_resolution=side)
        log_phase("qwen_generate_done")
        if hold is not None:  # Local edit: what `local_edit.stitch` takes of the drawing
            result.let_go = let_go(weights, model.transformer.sigmas[:-1])
        return result
    finally:
        if picture is not None and not isinstance(source, Image.Image):
            picture.close()
        del model
        clear_mlx_cache(mx)
        log_phase("qwen_released")


def ask(image, question, max_tokens=300):
    """What the edit model's own Qwen3-VL answers about `image` (a path) when asked `question`: greedy, so the same
    picture and question always get the same answer. Only the vision-language encoder is kept in memory, and only for
    the answer (on a PC it stays on the card while there is room)."""
    from PIL import Image

    if backends.on_torch():
        from .pytorch.qwen_engine import qwen_image

        with Image.open(image) as picture:
            return qwen_image(MODEL).ask(picture.convert("RGB"), question, max_tokens)
    import mlx.core as mx
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit

    configure_mlx_cache(mx)
    clear_mlx_cache(mx)
    model = QwenImage21Edit(model_path=str(MODEL), model_config=ModelConfig.qwen_image_21_turbo())
    model.transformer = None
    model.vae = None
    clear_mlx_cache(mx)
    try:
        read_weights(model.text_encoder)
        with Image.open(image) as picture:
            return model._vision_reply(question, [picture.convert("RGB")], max_tokens)
    finally:
        del model
        clear_mlx_cache(mx)
