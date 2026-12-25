"""The worker's drawing backend on a PC: `mflux_backend.MfluxBackend` with the models of this package."""

from ..loras import BadLora, is_edit_lora, resolve_lora
from ..models import DEFAULT_NEGATIVE, MOSS_LORAS, QWEN_EDIT_BASE, ModelMissing, edit_steps
from . import device as devices


class TorchBackend:
    model = None

    def load(self, variant):
        devices.current()
        if variant.base == QWEN_EDIT_BASE:
            from .. import qwen_edit

            if not qwen_edit.present():
                raise ModelMissing()
            self.model = "qwen"  # it is `qwen_engine.qwen_image`, which other parts of the worker use as well
            return
        if not variant.path.is_dir():
            raise ModelMissing()
        if variant.model == "zit":
            from .zimage_engine import ZImage

            self.model = self._from(variant.path, ZImage)
            return
        if variant.model == "anima":
            from .anima_engine import Anima

            self.model = self._from(variant.path, Anima)
            return
        if variant.model != "moss":
            raise ModelMissing()
        from .adapters import moss_adapters
        from .moss_engine import MossImage

        files = []
        if variant.lora:
            path, scale, _ = MOSS_LORAS[variant.lora]
            if not path.is_file():
                raise ModelMissing()
            files.append((variant.lora, path, scale))
        if variant.edit_lora:
            files.append((variant.edit_lora.name, resolve_lora(variant.edit_lora.name),
                          variant.edit_lora.default_scale))
        for name, scale in variant.loras:
            path = resolve_lora(name)
            if is_edit_lora(path):
                raise BadLora(name)
            files.append((name, path, scale))
        self.model = self._from(variant.path, MossImage)
        layers = self.model.transformer.linear_layers()
        for name, path, scale in files:
            self.model.transformer.add(moss_adapters(path, name, scale, layers))

    @staticmethod
    def _from(path, model):
        try:
            return model(path)
        except FileNotFoundError as error:
            raise ModelMissing() from error

    def unload(self):
        model, self.model = self.model, None
        if hasattr(model, "unload"):
            model.unload()
        devices.empty_cache()

    def generate(self, variant, request, seed, on_step, check_cancelled):
        seed %= 2**64  # the noise's key is an unsigned 64-bit number
        try:
            if variant.base == QWEN_EDIT_BASE:
                from .. import qwen_edit

                return qwen_edit.asked(request, seed, on_step, check_cancelled)
            if variant.edit_lora:
                return self._edit(variant, request, seed, on_step, check_cancelled)
            if variant.model == "moss":
                return self._moss(variant, request, seed, on_step, check_cancelled)
            size, steps = (request["width"], request["height"]), request["steps"]
            if variant.model == "zit":
                return self.model.generate(seed, request["prompt"], *size, steps or self.model.DEFAULT_STEPS, on_step,
                                           check_cancelled)
            cfg, negative = 1.0, None
            if variant.uses_cfg:
                cfg, negative = request.get("cfg") or 4.0, request.get("negative", DEFAULT_NEGATIVE)
            return self.model.generate(seed, request["prompt"], *size, steps or self.model.DEFAULT_STEPS[variant.base],
                                       cfg, negative, on_step, check_cancelled)
        except FileNotFoundError as error:
            raise ModelMissing() from error

    def _moss(self, variant, request, seed, on_step, check_cancelled):
        model, prompt = self.model, request["prompt"]
        steps = request["steps"] or (MOSS_LORAS[variant.lora][2] if variant.lora else model.DEFAULT_STEPS)
        if request.get("_inpaint") is not None:
            # One region after another, each drawn on the picture as the one before left it.
            picture = request["_edit"].reference.image
            for mask, words in request["_inpaint"]:
                check_cancelled()
                result = model.inpaint(picture, mask, words if words is not None else prompt, seed, steps, on_step,
                                       check_cancelled)
                picture = result.image
            return result
        cfg = request.get("cfg")
        if cfg is None:
            cfg = 1.0 if variant.lora else model.DEFAULT_GUIDANCE
        return model.generate(seed, prompt, request["width"], request["height"], steps, cfg, on_step, check_cancelled)

    def _edit(self, variant, request, seed, on_step, check_cancelled):
        model, edit, prompt = self.model, request["_edit"], request["prompt"]
        size = width, height = request["width"], request["height"]
        steps, redraw_from, on_step = edit_steps(variant, request, on_step, model.DEFAULT_STEPS)
        cfg = request["cfg"] if request["cfg"] is not None else model.DEFAULT_GUIDANCE
        drawn_with = variant.edit_lora.edit_format, edit.image_strength, cfg
        if edit.start_image is not None:
            result = model.generate_from_picture(seed, prompt, edit.start_image.image, *size, steps, cfg, edit.shift,
                                                 on_step, check_cancelled)
        else:
            if edit.conditioning is None:
                edit.conditioning = model.prepare_edit(prompt, (edit.draw or edit.reference,), size, *drawn_with,
                                                       check_cancelled, zones=edit.zones)
            start = {}
            if redraw_from:
                start = model.reference_start(edit.reference.image, seed, *size, steps, edit.shift, redraw_from)
            hold = request.get("_hold")
            if hold is not None:
                # Local edit: `edit.reference` is the box around the region, held to itself outside it.
                from ..local_edit import latent_weights

                x0 = model.encode_latent(hold.seen, size)
                start["hold"] = x0, latent_weights(hold.weights, *x0.shape[2:])
            result = model.generate_edit(seed, width, height, steps, cfg, edit.shift, edit.conditioning, on_step,
                                         check_cancelled, ref_weights=edit.ref_weights, **start)
        regions = request.get("refine") or ()
        if regions:
            result = model.refine(result, regions, seed, edit.reference, *drawn_with, edit.shift, on_step,
                                  check_cancelled)
        return result
