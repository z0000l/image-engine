"""LoRA and LoKr files beside a model's layers.

The names and the rules are those of the Mac's engine (`loras`, and mflux behind it), read here straight from the file:
nothing is converted or cached. A file that does not fit the model is refused whole (`BadLora`); half an adapter is
neither the model nor the adapter."""

from __future__ import annotations

import json
import logging
import math
import re

import torch

from ..loras import DOTTED_KEY, KOHYA_KEY, LOKR_KEY, MATRIX_SUFFIX, UNSUPPORTED_KEY, BadLora
from ..memory import out_of_memory
from . import device as devices
from .checkpoint import BadCheckpoint, Shards
from .layers import LoKr, LoRA
from .residency import FromFile, FromMemory

logger = logging.getLogger(__name__)
FUSED = ("q", "k", "v")  # what a `qkv` matrix holds, one under the other
_MATRIX_END = re.compile(r"\.(lora_[AB]|lora_down|lora_up|lora\.down|lora\.up)(\.[^.]+)?(\.weight)?$")


def moss_adapters(path, name, scale, layers):
    """What the file `path` puts beside the layers of the MOSS transformer, for `residency.Model.add`. `layers`: {path:
    linear layer}. `name`: what a refusal calls the file."""
    return _read(path, name, scale, layers, _moss_place)


def klein_adapters(path, name, scale, layers):
    """The same for FLUX.2 klein's transformer, LoRA only."""
    return _read(path, name, scale, layers, _klein_place)


def _read(path, name, scale, layers, place):
    try:
        shards = Shards(path)
        if place is _moss_place and any("lokr" in key and LOKR_KEY.fullmatch(key) for key in shards.entries):
            found = _lokr(shards, scale, layers)
        else:
            found = _lora(shards, scale, layers, place, name)
        if not found:
            raise ValueError("No layers of this model.")
        return found
    except (OSError, BadCheckpoint, ValueError, KeyError) as error:
        if out_of_memory(error):
            raise
        logger.warning("LoRA %r: %s", name, error)
        raise BadLora(name) from error


# MARK: LoRA

_KINDS = {"lora_A": "down", "lora_down": "down", "lora_B": "up", "lora_up": "up", None: "alpha"}


def _moss_place(key):
    """(layer paths, "down", "up" or "alpha") of a tensor; None: of nothing here. Several layers share a fused one."""
    match = DOTTED_KEY.fullmatch(key) or KOHYA_KEY.fullmatch(key)
    if match is None:
        return None
    kind = _KINDS[match["matrix"]]
    projections = FUSED if match["projection"] == "qkv" else (match["projection"],)
    return tuple(f"layers.{int(match['layer'])}.proj.{projection}" for projection in projections), kind


# FLUX.2's layers as its makers name them, in the checkpoint's words. A fused matrix is of several layers.
_KLEIN = {
    "img_in": "x_embedder", "txt_in": "context_embedder", "final_layer.linear": "proj_out",
    "time_in.in_layer": "time_guidance_embed.timestep_embedder.linear_1",
    "time_in.out_layer": "time_guidance_embed.timestep_embedder.linear_2",
    **{f"{name}.lin": f"{name}.linear" for name in (
        "double_stream_modulation_img", "double_stream_modulation_txt", "single_stream_modulation")}}
_KLEIN_BLOCKS = {
    "double_blocks": ("transformer_blocks", {
        "img_attn.qkv": ("attn.to_q", "attn.to_k", "attn.to_v"), "img_attn.proj": ("attn.to_out.0",),
        "txt_attn.qkv": ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"),
        "txt_attn.proj": ("attn.to_add_out",), "img_mlp.0": ("ff.linear_in",), "img_mlp.2": ("ff.linear_out",),
        "txt_mlp.0": ("ff_context.linear_in",), "txt_mlp.2": ("ff_context.linear_out",)}),
    "single_blocks": ("single_transformer_blocks", {
        "linear1": ("attn.to_qkv_mlp_proj",), "linear2": ("attn.to_out",)})}
_KLEIN_KEY = re.compile(r"(?:base_model\.model\.|diffusion_model\.|transformer\.)?(?P<layer>.+?)"
                        r"\.(?:(?P<matrix>lora_[AB]|lora_down|lora_up)(?:\.default)?\.weight|alpha)")


def _klein_place(key):
    match = _KLEIN_KEY.fullmatch(key)
    if match is None:
        return None
    layer, kind = match["layer"], _KINDS[match["matrix"]]
    block = re.fullmatch(r"(double_blocks|single_blocks)\.(\d+)\.(.+)", layer)
    if block is None:
        return (_KLEIN.get(layer, layer),), kind
    stack, parts = _KLEIN_BLOCKS[block[1]]
    return tuple(f"{stack}.{int(block[2])}.{part}" for part in parts.get(block[3], (block[3],))), kind


def _number(shards, key):
    if math.prod(shards.entries[key].shape) != 1:
        raise ValueError(f"{key} is not one number.")
    return shards.read(key).reshape(()).item()


def _lora(shards, scale, layers, place, name):
    parts, dropped = {}, 0
    for key, entry in shards.entries.items():
        if UNSUPPORTED_KEY.search(key.lower()) or (MATRIX_SUFFIX.search(key) and len(entry.shape) != 2):
            raise ValueError(f"{key} is of a kind that is not supported.")
        placed = place(key)
        if placed is None:
            dropped += 1
            continue
        paths, kind = placed
        for index, path in enumerate(paths):
            if kind in parts.setdefault(path, {}):
                raise ValueError(f"Two tensors for {path}.")
            parts[path][kind] = (key, index, len(paths))
    if dropped:
        logger.warning("LoRA %r dropped %d unmapped keys.", name, dropped)

    kept, found = _kept_type(), []
    alphas = _metadata_alphas(shards.metadata)
    for path, tensors in parts.items():
        if path not in layers or not {"down", "up"} <= tensors.keys():
            raise ValueError(f"{path} has no layer or not both matrices.")
        (down, _, _), (up, index, count) = tensors["down"], tensors["up"]
        rows = shards.entries[up].shape[0]
        if rows % count:
            raise ValueError(f"{up} does not divide into {count}.")
        rows //= count
        rank = shards.entries[down].shape[0]
        outputs, inputs = layers[path].shape
        if shards.entries[down].shape != (rank, inputs) or shards.entries[up].shape != (rows * count, rank) or (
                rows != outputs):
            raise ValueError(f"{path}: the matrices do not fit the layer.")
        alpha = _number(shards, tensors["alpha"][0]) if "alpha" in tensors else alphas(down, rank)
        found.append((path, LoRA(scale if alpha is None else scale * alpha / rank), {
            "down": FromFile(shards, down, dtype=kept(shards, down)),
            "up": FromFile(shards, up, rows=(index * rows, (index + 1) * rows), dtype=kept(shards, up))}))
    return found


def _kept_type():
    """Matrices saved in float32 are kept in the type they are used in: half the memory, the same result."""
    used = devices.current().dtype

    def kept(shards, key):
        stored = shards.entries[key].dtype
        return used if stored == torch.float32 and used == torch.bfloat16 else stored
    return kept


def _metadata_alphas(metadata):
    """A function (key of a `down` matrix, rank) → its alpha where the file keeps that in its metadata, as PEFT and
    diffusers do, or as one alpha for the whole file; None where it says nothing (then the update counts as it is)."""
    raw = metadata.get("lora_adapter_metadata")
    if not raw:
        try:
            alpha, rank = float(metadata["alpha"]), float(metadata["rank"])
        except (KeyError, TypeError, ValueError):
            return lambda key, rank: None
        good = math.isfinite(alpha) and math.isfinite(rank) and rank > 0
        return lambda key, rank: alpha if good else None
    try:
        flat = json.loads(raw)
    except ValueError:
        flat = None
    configs = {}
    for key, value in (flat if isinstance(flat, dict) else {}).items():
        component, _, setting = key.rpartition(".")
        configs.setdefault(component, {})[setting] = value
    configs = {component: config for component, config in configs.items() if "lora_alpha" in config}

    def alpha_of(key, rank):
        module = _MATRIX_END.sub("", key)
        owner = next((c for c in configs if c and module.startswith(f"{c}.")), None)
        if owner is not None:
            config, module = configs[owner], module.removeprefix(f"{owner}.")
        elif "" in configs or len(configs) == 1:
            config = configs.get("") or next(iter(configs.values()))
        else:
            return None
        alpha = next((value for pattern, value in (config.get("alpha_pattern") or {}).items()
                      if re.match(rf"(.*\.)?({pattern})$", module)), config["lora_alpha"])
        return float(alpha) * (math.sqrt(rank) if config.get("use_rslora") else 1.0)
    return alpha_of


# MARK: LoKr

def _lokr(shards, scale, layers):
    """LyCORIS's LoKr: the change is kron(w1, w2), each factor whole or a product a·b, the latter with alpha / rank."""
    groups = {}
    for key in shards.entries:
        match = LOKR_KEY.fullmatch(key)
        if match is None:
            if MATRIX_SUFFIX.search(key):
                raise ValueError("A LoKr file with LoRA matrices.")
            continue
        groups.setdefault((int(match["layer"] or match["klayer"]), match["projection"]), {})[match["factor"]] = key
    found = []
    for (layer, projection), keys in sorted(groups.items()):
        if keys.keys() == {"alpha"}:
            continue  # LyCORIS writes an alpha for every projection, also those it did not train
        if "lokr_t2" in keys:
            raise ValueError("Tucker LoKr is not supported.")
        rank, factors = None, []
        for name in ("lokr_w1", "lokr_w2"):
            if name in keys:
                factors.append(shards.read(keys[name]).float())
            elif f"{name}_a" in keys and f"{name}_b" in keys:
                a, b = (shards.read(keys[f"{name}_{half}"]).float() for half in "ab")
                rank = b.shape[0]
                factors.append(a @ b)
            else:
                raise ValueError("Incomplete LoKr factors.")
        w1, w2 = factors
        if w1.ndim != 2 or w2.ndim != 2:
            raise ValueError("Expected two-dimensional LoKr factors.")
        weight = scale
        if rank is not None and "alpha" in keys:
            weight *= _number(shards, keys["alpha"]) / rank
        names = FUSED if projection == "qkv" else (projection,)
        height, rows = w2.shape[0], w1.shape[0] * w2.shape[0]
        for index, name in enumerate(names):
            path = f"layers.{layer}.proj.{name}"
            if path not in layers or (rows, w1.shape[1] * w2.shape[1]) != (
                    layers[path].shape[0] * len(names), layers[path].shape[1]):
                raise ValueError(f"{path}: the factors do not fit the layer.")
            # The third of a fused change starts and stops within rows of w1: those are kept, and the rest cut off.
            start, stop = (rows // len(names) * i for i in (index, index + 1))
            first, last = start // height, -(-stop // height)
            cut = slice(start - first * height, stop - first * height)
            found.append((path, LoKr(weight, cut), {"w1": FromMemory(w1[first:last]), "w2": FromMemory(w2)}))
    return found
