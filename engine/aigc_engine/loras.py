"""Discover local LoRAs and adapt community MOSS keys to mflux."""

import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISREG
from tempfile import NamedTemporaryFile

from . import paths
from .memory import out_of_memory, read_weights

LORA_DIR = paths.LORAS
logger = logging.getLogger(__name__)

PROJECTIONS = r"(?P<projection>qkv|q|k|v|o|ffn_up_gate|ffn_down)"
TENSOR = r"(?:\.(?P<matrix>lora_A|lora_B|lora_down|lora_up)(?:\.default)?(?:\.weight)?|\.alpha)"
DOTTED_KEY = re.compile(
    rf"(?:diffusion_model\.|transformer\.|base_model\.model\.)?layers\.(?P<layer>\d+)\.proj\.{PROJECTIONS}{TENSOR}"
)
KOHYA_KEY = re.compile(rf"lora_unet_layers_(?P<layer>\d+)_proj_{PROJECTIONS}{TENSOR}")
MATRIX_SUFFIX = re.compile(r"\.(?:lora_A|lora_B|lora_down|lora_up)(?:\.default)?(?:\.weight)?$")
UNSUPPORTED_KEY = re.compile(r"(?:^|[._])(?:loha|hada|dora|lora_magnitude_vector|conv\d*d?)(?:[._]|$)")
# LoKr (LyCORIS): the weight's change is kron(w1, w2), each factor whole or as a product a @ b.
LOKR_TENSOR = r"\.(?P<factor>lokr_w1|lokr_w2|lokr_w1_a|lokr_w1_b|lokr_w2_a|lokr_w2_b|lokr_t2|alpha)"
LOKR_KEY = re.compile(
    rf"(?:(?:diffusion_model\.|transformer\.|base_model\.model\.)?layers\.(?P<layer>\d+)\.proj\.|"
    rf"lora_unet_layers_(?P<klayer>\d+)_proj_){PROJECTIONS}{LOKR_TENSOR}")


class BadLora(ValueError):
    def __init__(self, name):
        super().__init__(f"LoRA {name} could not be applied.")


def is_lora_name(name):
    return isinstance(name, str) and bool(name) and not name.startswith(".") and not any(c in name for c in "/\\\0")


def _read_sidecar(path):
    sidecar = path.with_suffix(".json")
    try:
        if not sidecar.is_symlink() and sidecar.is_file():
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            if isinstance(metadata, dict):
                return metadata
    except (OSError, ValueError, RecursionError):
        pass
    return {}


def is_edit_lora(path):
    return _read_sidecar(path).get("kind") == "edit"


def _finite_number(value):
    try:
        return value if type(value) in (int, float) and math.isfinite(value) else None
    except OverflowError:
        return None


def _sampling_defaults(metadata):
    steps = metadata.get("steps")
    cfg, shift = (_finite_number(metadata.get(key)) for key in ("cfg", "shift"))
    return dict(steps=steps if type(steps) is int and steps > 0 else None, cfg=cfg,
                shift=shift if shift is not None and shift > 0 else None)


@dataclass(frozen=True)
class EditLora:
    name: str
    edit_format: str
    trigger: str | None
    default_scale: float
    step_lora: bool
    steps: int | None
    cfg: float | None
    shift: float | None


def resolve_edit_lora(name):
    from .moss_reference import EDIT_FORMATS

    path = resolve_lora(name)
    metadata = _read_sidecar(path)
    edit_format = metadata.get("edit_format")
    if (metadata.get("kind") != "edit" or not isinstance(edit_format, str)
            or edit_format not in EDIT_FORMATS):
        raise BadLora(name)
    trigger = metadata.get("trigger")
    scale = _finite_number(metadata.get("default_scale"))
    return EditLora(name, edit_format, trigger if isinstance(trigger, str) else None,
                    1.0 if scale is None else scale, metadata.get("step_lora") is True,
                    **_sampling_defaults(metadata))


def list_loras() -> list[dict]:
    items = []
    for path in sorted(LORA_DIR.glob("*.safetensors"), key=lambda path: path.stem):
        if path.name.startswith("."):
            continue
        try:
            info = path.lstat()
        except OSError:
            continue
        if not S_ISREG(info.st_mode):
            continue
        metadata = _read_sidecar(path)
        kind, scale = metadata.get("kind"), metadata.get("default_scale")
        trigger, edit_format = metadata.get("trigger"), metadata.get("edit_format")
        scale = _finite_number(scale)
        items.append(dict(name=path.stem, size=info.st_size, kind="edit" if kind == "edit" else "style",
                          trigger=trigger if isinstance(trigger, str) else None,
                          default_scale=1.0 if scale is None else scale,
                          edit_format=edit_format if isinstance(edit_format, str) else None,
                          **_sampling_defaults(metadata)))
    return items


def resolve_lora(name: str) -> Path:
    if is_lora_name(name):
        path = LORA_DIR / f"{name}.safetensors"
        try:
            if S_ISREG(path.lstat().st_mode):
                return path
        except (OSError, UnicodeError):
            pass
    raise BadLora(name)


def _lokr_tensors(path):
    """A LoKr file as mflux reads it: per projection lokr_w1 and lokr_w2, whole, the alpha scale folded into w2. A
    fused qkv change cannot be cut into q, k and v as Kronecker products (the rows of a third do not line up with w2),
    so each third is written whole, as kron([[1]], change)."""
    import mlx.core as mx

    groups, weights = {}, mx.load(str(path))
    read_weights(weights)
    for key, value in weights.items():
        match = LOKR_KEY.fullmatch(key)
        if match is None:
            if MATRIX_SUFFIX.search(key):
                raise ValueError("A LoKr file with LoRA matrices.")
            continue
        layer = int(match["layer"] or match["klayer"])
        groups.setdefault((layer, match["projection"]), {})[match["factor"]] = value.astype(mx.float32)
    tensors = {}
    for (layer, projection), parts in sorted(groups.items()):
        if parts.keys() == {"alpha"}:
            continue  # LyCORIS writes an alpha for every projection, also those it did not train (q, k, v beside qkv)
        if "lokr_t2" in parts:
            raise ValueError("Tucker LoKr is not supported.")
        dim = None
        factors = []
        for name in ("lokr_w1", "lokr_w2"):
            if name in parts:
                factors.append(parts[name])
            elif f"{name}_a" in parts and f"{name}_b" in parts:
                dim = parts[f"{name}_b"].shape[0]
                factors.append(parts[f"{name}_a"] @ parts[f"{name}_b"])
            else:
                raise ValueError("Incomplete LoKr factors.")
        w1, w2 = factors
        if w1.ndim != 2 or w2.ndim != 2:
            raise ValueError("Expected two-dimensional LoKr factors.")
        if dim is not None and "alpha" in parts:
            w2 = w2 * (parts["alpha"].item() / dim)
        prefix = f"diffusion_model.layers.{layer}.proj."
        if projection == "qkv":
            change = mx.kron(w1, w2)
            if change.shape[0] % 3:
                raise ValueError("Expected three equally sized QKV blocks.")
            for name, block in zip(("q", "k", "v"), mx.split(change, 3, axis=0)):
                tensors[f"{prefix}{name}.lokr_w1"] = mx.ones((1, 1), mx.bfloat16)
                tensors[f"{prefix}{name}.lokr_w2"] = block.astype(mx.bfloat16)
        else:
            tensors[f"{prefix}{projection}.lokr_w1"] = w1.astype(mx.bfloat16)
            tensors[f"{prefix}{projection}.lokr_w2"] = w2.astype(mx.bfloat16)
    if not tensors:
        raise ValueError("No MOSS LoKr keys found.")
    mx.eval(tensors)
    return tensors


def enable_lokr():
    """Let mflux's MOSS mapping find the lokr_w1 and lokr_w2 that `prepare_lora` writes (its LoKr layers do the rest)."""
    from mflux.models.moss_image.weights.moss_image_lora_mapping import MOSSImageLoRAMapping

    if getattr(MOSSImageLoRAMapping, "_aigc_lokr", False):
        return
    target = MOSSImageLoRAMapping._target

    def with_lokr(model_path):
        t = target(model_path)
        t.possible_lokr_w1_patterns.append(f"diffusion_model.{model_path}.lokr_w1")
        t.possible_lokr_w2_patterns.append(f"diffusion_model.{model_path}.lokr_w2")
        return t

    MOSSImageLoRAMapping._target = staticmethod(with_lokr)
    MOSSImageLoRAMapping._aigc_lokr = True


def _conversion_plan(file):
    tensors = {}
    targets = set()
    dropped = 0
    changed = False
    for key in file.keys():
        shape = file.get_slice(key).get_shape()
        if UNSUPPORTED_KEY.search(key.lower()) or (MATRIX_SUFFIX.search(key) and len(shape) > 2):
            raise ValueError("Unsupported LoRA tensor.")
        dotted = DOTTED_KEY.fullmatch(key)
        match = dotted or KOHYA_KEY.fullmatch(key)
        if match is None:
            dropped += 1
            continue
        layer = int(match["layer"])
        projection, matrix = match["projection"], match["matrix"]
        suffix = {"lora_A": "lora_down.weight", "lora_B": "lora_up.weight",
                  "lora_down": "lora_down.weight", "lora_up": "lora_up.weight", None: "alpha"}[matrix]
        if matrix is not None and (len(shape) != 2 or not all(shape)):
            raise ValueError("Expected a two-dimensional LoRA matrix.")
        if matrix is None and math.prod(shape) != 1:
            raise ValueError("Expected a scalar LoRA alpha.")
        fused = projection == "qkv"
        split = fused and suffix == "lora_up.weight"
        if split and shape[0] % 3:
            raise ValueError("Expected three equally sized QKV blocks.")
        native = dotted is not None and not fused and match["layer"] == str(layer)
        changed |= not native
        for index, name in enumerate(("q", "k", "v") if fused else (projection,)):
            target = f"diffusion_model.layers.{layer}.proj.{name}.{suffix}"
            if target in targets:
                raise ValueError("Multiple tensors map to the same LoRA target.")
            targets.add(target)
            tensors[key if native else target] = (key, index if split else None)
    if not tensors:
        raise ValueError("No MOSS LoRA keys found.")
    return tensors, dropped, changed


def _write_conversion(path, source_stat, cache, tensors):
    # The header has already been validated by safetensors. Copy contiguous
    # rows as bytes so BF16 weights keep their dtype and conversion needs no GPU.
    temporary = None
    try:
        with path.open("rb") as source, NamedTemporaryFile(dir=cache.parent, delete=False) as output:
            temporary = Path(output.name)
            header_size = int.from_bytes(source.read(8), "little")
            if header_size > min(100_000_000, source_stat.st_size - 8):
                raise ValueError("Invalid LoRA header size.")
            header = json.loads(source.read(header_size))
            converted = {"__metadata__": header["__metadata__"]} if "__metadata__" in header else {}
            segments = []
            offset = 0
            for destination, (key, block) in tensors.items():
                tensor = header[key]
                start, end = tensor["data_offsets"]
                size = end - start
                shape = tensor["shape"]
                if block is not None:
                    size //= 3
                    start += block * size
                    shape = [shape[0] // 3, *shape[1:]]
                converted[destination] = dict(dtype=tensor["dtype"], shape=shape, data_offsets=[offset, offset + size])
                segments.append((8 + header_size + start, size))
                offset += size

            encoded = json.dumps(converted, separators=(",", ":")).encode("utf-8")
            encoded += b" " * (-len(encoded) % 8)
            output.write(len(encoded).to_bytes(8, "little"))
            output.write(encoded)
            for start, remaining in segments:
                source.seek(start)
                while remaining > 0:
                    chunk = source.read(min(remaining, 1 << 20))
                    if not chunk:
                        raise ValueError("Incomplete LoRA tensor data.")
                    output.write(chunk)
                    remaining -= len(chunk)
        current = path.stat()
        if (current.st_size, current.st_mtime_ns) != (source_stat.st_size, source_stat.st_mtime_ns):
            raise ValueError("The LoRA changed during conversion.")
        written = temporary.stat().st_mtime_ns
        temporary.replace(cache)
        return written
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_lokr(path, source_stat, cache):
    import mlx.core as mx

    temporary = cache.with_name(f".{cache.stem}.tmp.safetensors")
    try:
        mx.save_safetensors(str(temporary), _lokr_tensors(path))
        current = path.stat()
        if (current.st_size, current.st_mtime_ns) != (source_stat.st_size, source_stat.st_mtime_ns):
            raise ValueError("The LoRA changed during conversion.")
        written = temporary.stat().st_mtime_ns
        temporary.replace(cache)
        return written
    finally:
        temporary.unlink(missing_ok=True)


def prepare_lora(path: Path) -> Path:
    from safetensors import SafetensorError, safe_open

    try:
        source = path.stat()
        with safe_open(path, framework="np") as file:
            lokr = any(LOKR_KEY.fullmatch(key) and "lokr" in key for key in file.keys())
            tensors, dropped, changed = (None, 0, True) if lokr else _conversion_plan(file)
        if not changed and not dropped:
            return path

        cache_dir = LORA_DIR / ".mflux"
        if cache_dir.is_symlink():
            raise ValueError("The LoRA cache directory must be local.")
        cache_dir.mkdir(exist_ok=True)
        cache = cache_dir / f"{path.stem}-{source.st_size}-{source.st_mtime_ns}.safetensors"
        if cache.is_symlink() or not cache.is_file():
            written = _write_lokr(path, source, cache) if lokr else _write_conversion(path, source, cache, tensors)
            pattern = re.compile(rf"{re.escape(path.stem)}-[0-9]+--?[0-9]+\.safetensors")
            for old in cache_dir.iterdir():
                if old == cache or not pattern.fullmatch(old.name):
                    continue
                try:
                    info = old.lstat()
                except FileNotFoundError:
                    continue
                if S_ISREG(info.st_mode) and info.st_mtime_ns <= written:
                    old.unlink(missing_ok=True)
        if dropped:
            logger.warning("LoRA %r dropped %d unmapped keys.", path.stem, dropped)
        return cache
    except (OSError, SafetensorError, ValueError, RuntimeError, KeyError) as exc:
        if out_of_memory(exc):
            raise
        raise BadLora(path.stem) from exc
