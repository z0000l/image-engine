"""Local mflux model lifecycle and denoising callbacks."""

import os
from copy import copy
from time import perf_counter

from .loras import BadLora, is_edit_lora, prepare_lora, resolve_lora
from .memory import clear_mlx_cache, configure_mlx_cache, read_weights
from .models import (
    DEFAULT_NEGATIVE, MOSS_LORAS, QWEN_EDIT_BASE, ModelMissing, command_args, edit_steps, generate_moss, load_moss,
)


class ProgressCallback:
    def __init__(self, mx, on_step, check_cancelled):
        self.mx = mx
        self.on_step = on_step
        self.check_cancelled = check_cancelled

    def call_before_loop(self, *, latents, **_):
        self.check_cancelled()
        self.mx.eval(latents)
        self.previous = perf_counter()

    def call_in_loop(self, *, t, latents, config, **_):
        # mflux invokes this callback before its own eval. Synchronize here so the
        # event and any cancellation occur after the current GPU step completes.
        self.mx.eval(latents)
        now = perf_counter()
        self.on_step(t + 1, config.num_inference_steps, now - self.previous)
        self.check_cancelled()
        self.previous = perf_counter()


class MfluxBackend:
    model = None

    def load(self, variant):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        if variant.base == QWEN_EDIT_BASE:
            from . import qwen_edit

            if not qwen_edit.present():
                raise ModelMissing()
            # Built per picture in phases (`qwen_edit.edit`); nothing stays loaded between pictures.
            self.model = "qwen"
            return
        if not variant.path.is_dir():
            raise ModelMissing()

        adapters = []
        if variant.lora:
            step_path = MOSS_LORAS[variant.lora][0]
            if not step_path.is_file():
                raise ModelMissing()
            adapters.append((variant.lora, step_path))
        extra_loras = []
        if variant.edit_lora:
            edit = variant.edit_lora
            prepared = prepare_lora(resolve_lora(edit.name))
            extra_loras.append((prepared, edit.default_scale))
            adapters.append((edit.name, prepared))
        for name, scale in variant.loras:
            path = resolve_lora(name)
            if is_edit_lora(path):
                raise BadLora(name)
            prepared = prepare_lora(path)
            extra_loras.append((prepared, scale))
            adapters.append((name, prepared))

        import mlx.core as mx

        self.mx = mx
        configure_mlx_cache(mx)
        try:
            if variant.model == "moss":
                self.model = load_moss(variant.lora, extra_loras=extra_loras)
            else:
                self.command, self.args = command_args(variant, 512, 512)
                self.model = self.command.load(self.args)
                read_weights(self.model)
        except (FileNotFoundError, ValueError) as exc:
            message = str(exc)
            for name, path in adapters:
                if (message.startswith((f"LoRA file not found: {path}", f"LoRA file not found: '{path}'",
                                        f"Failed to load LoRA file {path}:", f"No LoRA layers were applied from {path.name}."))
                        or f" layers named by {path.name} could not be applied " in message):
                    raise BadLora(name) from exc
            if isinstance(exc, FileNotFoundError):
                raise ModelMissing() from exc
            raise

    def unload(self):
        self.model = None
        clear_mlx_cache(getattr(self, "mx", None))

    def generate(self, variant, request, seed, on_step, check_cancelled):
        width, height = request["width"], request["height"]
        steps, prompt = request["steps"], request["prompt"]
        seed %= 2**64  # MLX's PRNG key accepts an unsigned 64-bit seed.
        regions = request.get("refine") or ()
        start_image = request["_edit"].start_image if variant.edit_lora else None
        main_steps, redraw_from, step_progress = edit_steps(variant, request, on_step, getattr(
            self.model, "DEFAULT_STEPS", None))

        if variant.base == QWEN_EDIT_BASE:
            from . import qwen_edit

            try:
                return qwen_edit.asked(request, seed, on_step, check_cancelled)
            except FileNotFoundError as exc:
                raise ModelMissing() from exc
        callback = ProgressCallback(self.mx, step_progress, check_cancelled)
        callbacks = self.model.callbacks
        callbacks.register(callback)
        try:
            if variant.edit_lora:
                from .moss_edit import generate_from_picture, generate_moss_edit, prepare_edit, refine_moss_edit

                edit = request["_edit"]
                cfg = request["cfg"] if request["cfg"] is not None else self.model.DEFAULT_GUIDANCE
                try:
                    if start_image is not None:
                        result = generate_from_picture(self.model, seed, prompt, start_image.image, width, height,
                                                       main_steps, cfg, edit.shift)
                    else:
                        if edit.conditioning is None:
                            edit.conditioning = prepare_edit(self.model, prompt, (edit.draw or edit.reference,), (width, height),
                                                             variant.edit_lora.edit_format, edit.image_strength, cfg,
                                                             check_cancelled, zones=edit.zones)
                        start = {}
                        if redraw_from:
                            from .moss_edit import reference_start
                            start = reference_start(self.model, edit.reference.image, seed, width, height, main_steps,
                                                    edit.shift, redraw_from)
                        hold = request.get("_hold")
                        if hold is not None:
                            # Local edit: `edit.reference` is the box around the region, held to itself outside it.
                            from .local_edit import latent_weights
                            from .moss_edit import _encode_latent

                            x0 = _encode_latent(self.model.vae, hold.seen, (width, height))
                            start = dict(start, hold=(x0, latent_weights(hold.weights, x0.shape[2], x0.shape[3])))
                        result = generate_moss_edit(self.model, seed, prompt, width, height, main_steps,
                                                    cfg, edit.shift, edit.conditioning, ref_weights=edit.ref_weights,
                                                    **start)
                except FileNotFoundError as exc:
                    raise ModelMissing() from exc
                if regions:
                    try:
                        result = refine_moss_edit(
                            self.model, result, regions, seed, edit.reference,
                            variant.edit_lora.edit_format, edit.image_strength, cfg, edit.shift, check_cancelled,
                        )
                    except FileNotFoundError as exc:
                        raise ModelMissing() from exc
                return result
            if request.get("_inpaint") is not None:
                from .moss_inpaint import inpaint

                steps = steps or (MOSS_LORAS[variant.lora][2] if variant.lora else self.model.DEFAULT_STEPS)
                # One region after another, each drawn on the picture as the one before left it.
                picture = request["_edit"].reference.image
                for mask, words in request["_inpaint"]:
                    check_cancelled()
                    result = inpaint(self.model, picture, mask, words if words is not None else prompt, seed, steps)
                    picture = result.image
                return result
            if variant.model == "moss":
                if variant.lora:
                    steps = steps or MOSS_LORAS[variant.lora][2]
                    default_cfg = 1.0
                else:
                    steps = steps or self.model.DEFAULT_STEPS
                    default_cfg = self.model.DEFAULT_GUIDANCE
                cfg = request.get("cfg")
                return generate_moss(self.model, seed, prompt, width, height, steps,
                                     cfg if cfg is not None else default_cfg)

            args = copy(self.args)
            args.width, args.height = width, height
            args.steps = steps or args.steps
            if variant.uses_cfg:
                args.guidance = request.get("cfg") or 4.0
                args.negative_prompt = request.get("negative", DEFAULT_NEGATIVE)
            return self.command.generate(self.model, args, seed, prompt)
        finally:
            callbacks.before_loop_callbacks().remove(callback)
            callbacks.in_loop_callbacks().remove(callback)
