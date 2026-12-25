"""Reference image inputs and edit layouts shared by the worker and MOSS."""

from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
from math import sqrt
from pathlib import Path

from PIL import Image, ImageOps

from . import paths
from .memory import out_of_memory

ISOLATED = "index_timestep_zero_isolated"
JOINT = "index_timestep_zero"
TEXT_START = "index_timestep_zero_text_start"
EDIT_FORMATS = {
    "ai-toolkit": (ISOLATED, True),
    "ai-toolkit (kv_cache off)": (JOINT, True),
    "Moss-Image-Edit": (TEXT_START, False),
    # ai-toolkit trained with the text encoder seeing each reference at up to 512x512 pixels (vlm_max_pixels 262144),
    # as MOSS-Image-Edit-HQ v5 was.
    "ai-toolkit (512 px vision)": (ISOLATED, True),
}
# The side of the square whose area the text encoder's view of a reference is brought down to.
VISION_SIDES = {"ai-toolkit (512 px vision)": 512}
DEFAULT_VISION_SIDE = 384
VISION_WEIGHTS = paths.MODELS / "q8-vision/model.safetensors"


@dataclass
class ReferenceImage:
    file: str
    sha256: str
    image: Image.Image

    @classmethod
    def read(cls, path: Path):
        try:
            if not path.is_file():
                raise ValueError()
            content = path.read_bytes()
            with Image.open(BytesIO(content), formats=["PNG", "JPEG"]) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            if out_of_memory(exc):  # Pillow's decoders say so with an OSError
                raise MemoryError() from exc
            raise ValueError("Could not read the reference PNG or JPEG.") from exc
        return cls(path.name, sha256(content).hexdigest(), image)

    @classmethod
    def from_image(cls, image: Image.Image, name: str = "crop.png"):
        rgb = image.convert("RGB")
        digest = sha256(f"{rgb.width}x{rgb.height}:".encode() + rgb.tobytes()).hexdigest()
        return cls(name, digest, rgb)

    @property
    def megapixel_size(self):
        """The size of the picture drawn from this reference when the request names none: about a megapixel in the
        reference's shape, to the 16 pixels the model works in. Never the size the reference is encoded at: that is
        the picture's (see `prepare_edit`)."""
        width, height = self.image.size
        scale = sqrt(1024 * 1024 / (width * height))
        return max(16, round(width * scale / 16) * 16), max(16, round(height * scale / 16) * 16)

    def metadata(self):
        return {"file": self.file, "sha256": self.sha256}


# How far a zone's tokens are weighed down in attention: enough that nothing of them is copied, yet the place still
# belongs to the picture (at 0.0001 the model drew the place as if the reference ended there).
ZONE_WEIGHT = 0.02


@dataclass
class ReferenceZones:
    """Parts of the reference a whole-picture edit treats apart (greyscale masks of the reference, white = the part;
    each may be None). They let an edit replace what a figure wears without copying it: the caller says where the old
    outfit lies over the body, where it hangs beside it, and what is behind it.

    `hidden`: not copied (the detail pass's tokens there weighed down to `ZONE_WEIGHT`): the model draws the place
    anew. `ground`: shown to the detail pass as the picture's ground colour (its corner pixel): nothing of the figure
    is there. `first_step`: shown to the first step only, hidden like `hidden` afterwards: the first step lays the
    picture out with what is there, the later steps draw it themselves. `view`: where the text encoder's picture
    tokens are weighed down (the encoder still reads the whole reference, so the pose is kept; the drawing looks less
    at that part of it). `picture`: what the detail pass copies from instead of the reference (RGB, the reference
    with what is known to be behind the old outfit laid in); the text encoder still reads the reference."""

    hidden: Image.Image | None = None
    ground: Image.Image | None = None
    first_step: Image.Image | None = None
    view: Image.Image | None = None
    picture: Image.Image | None = None


@dataclass
class ReferenceEdit:
    reference: ReferenceImage
    image_strength: float
    shift: float | None
    # The reference's attention weight per step (the last one holds for later steps); None: full weight.
    ref_weights: tuple[float, ...] | None = None
    # Generation from a camera view, final render: the draft the picture is drawn from, without the reference; None:
    # drawn with the reference.
    start_image: ReferenceImage | None = None
    # The chest levels of editing a picture: the edit starts from the reference itself at this step, so only the later
    # steps redraw it (a smaller change); 0: drawn from noise.
    redraw_from: int = 0
    # Parts of the reference treated apart (`ReferenceZones`); None: the whole reference as it is.
    zones: ReferenceZones | None = None
    # Whole-outfit change: the picture the model reads and copies from instead of the reference (the base,
    # `outfit_base`); the reference stays what the result is settled on and pasted back to. None: the reference itself.
    draw: ReferenceImage | None = None
    conditioning: object = field(default=None, init=False, repr=False)


def comfy_flow_sigmas(steps, shift):
    """ComfyUI's normal schedule for ModelSamplingDiscreteFlow (AuraFlow/SD3)."""
    import numpy as np

    # ComfyUI computes the grid in float32. Use a stable form for shifts whose
    # subtract-one coefficient would round to -1 or overflow in that dtype.
    use_float32 = 2**-24 <= shift <= np.finfo(np.float32).max
    dtype = np.float32 if use_float32 else np.float64

    def sigma(t):
        if use_float32:
            return np.float32(shift) * t / (1.0 + np.float32(shift - 1.0) * t)
        return shift * t / ((1.0 - t) + shift * t)

    # The normal scheduler applies sigma() again to the grid from sigma_max to sigma_min.
    start, end = sigma(np.array([1.0, 1 / 1000], dtype=dtype))
    if abs(sigma(end)) <= 0.00001:
        return sigma(np.linspace(start, end, steps + 1, dtype=dtype)).astype(np.float32)
    return np.append(sigma(np.linspace(start, end, steps, dtype=dtype)), 0.0).astype(np.float32)
