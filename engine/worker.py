"""Serve the image engine JSON Lines protocol on stdin and stdout."""

import json
import logging
import math
import os
import platform
import random
import sys
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from itertools import count
from pathlib import Path
from threading import Condition, Event, Lock, Thread
from time import perf_counter

from PIL import Image, ImageChops
from PIL.PngImagePlugin import PngInfo

from aigc_engine import backends, outpaint, paths, qwen_edit, texts
from aigc_engine.model_lock import ModelLock
from aigc_engine.loras import BadLora, is_lora_name, list_loras, resolve_edit_lora
from aigc_engine.memory import clear_mlx_cache, empty_torch_cache, log_phase, out_of_memory, process_memory
from aigc_engine.upscale import enlarged
from aigc_engine.models import (
    MAX_NAN_RETRIES, QWEN_EDIT_BASE, ModelMissing, detect_nan, model_variant, qwen_edit_variant,
)
from aigc_engine.paste_back import crop_box, fit, follow_back, ground_matched, paste_back, seen_box, settled
from aigc_engine.reshape import LIMIT as RESHAPE_LIMIT, reshape_each
from aigc_engine.moss_reference import EDIT_FORMATS, VISION_WEIGHTS, ReferenceEdit, ReferenceImage, ReferenceZones

# The segmentation model of editing a picture (SAM 3, part moss/segment); loaded on first use.
SEGMENT_MODEL = paths.MODELS / "sam3"
# Background fill behind a shorter person (Big-LaMa, part moss/fill); loaded on first use, a smooth fill without it.
FILL_MODEL = paths.MODELS / "lama" / "big-lama.safetensors"
# The body outline of an outfit change (part moss/pose): RTMPose-l, an ONNX file OpenCV runs. Without it the outline
# follows the clothing.
POSE_MODEL = paths.MODELS / "pose" / "rtmpose-l.onnx"


def _segment_model_ready(*, required=False):
    ready = SEGMENT_MODEL.is_dir() and (SEGMENT_MODEL / "config.json").is_file()
    if required and not ready:
        raise ModelMissing()
    return ready


ENGINE_VERSION = "0.1"
# Bumped when a request or event changes in a way an older client cannot ignore; new optional fields and new events
# do not count (clients ignore what they do not know).
PROTOCOL_VERSION = 1
COMMANDS = ("load", "generate", "outpaint", "list_loras", "reshape", "joints", "segment", "select", "smaller", "ask",
            "cancel", "unload", "shutdown")
# Request features that are no command, announced in `ready.capabilities` after the commands: a client that wants one
# checks it there (an older engine does not list it and would refuse the field). "reference_extra": a Qwen edit's
# reference may carry `extra`, further pictures handed to the model after the still. "full_size": a reference edit may
# ask for the drawing at the reference's own size (`full_size: true`).
# "reference_zones": a MOSS edit of the whole picture takes `reference.zones`.
# "reference_outfit": it takes `reference.outfit` and finds the zones for a change of outfit itself.
# "let_go": a Qwen edit draws the reference itself, at exactly the request's size, each place let go as early as the
# picture `let_go` says, and the drawing is returned as the model made it.
# "change": a Qwen edit may draw the pose, the clothes or the hair of a figure anew, each by words of its own (`change`):
# the engine finds what they touch, and the rest keeps the reference's own pixels. With `whole` it draws a new picture.
# "base_strap": with the `base` of a change of outfit it takes `strap: true`, for a base that shows a held thing's strap.
# "base_grown": with `make: "base"` it takes `grown`, which of `wings` and `tail` the figure has, and keeps them.
# "change_body": `change` takes `body`, what grows on the figure, whatever it changes, and not only with `whole`.
# "texts": a request may carry `texts`, {id: string} in place of sentences of `aigc_engine/texts.json`, for itself alone.
# "keep_prompt": with `keep_prompt: false` no words of a request are written into the files made for it.
FEATURES = ("reference_extra", "full_size", "reference_zones", "reference_outfit", "outfit_base", "let_go", "change",
            "base_strap", "base_grown", "change_body", "texts",
            "keep_prompt")
# What a request with `let_go` cannot also carry: it is one drawing of the whole reference, handed back untouched.
LET_GO_WITHOUT = {"paste_back", "paste_people", "paste_follow", "full_size", "local", "regrow", "people", "keep_faces",
                  "also", "inpaint", "refine", "start_image", "redraw_from"}
# A change by parts decides itself what is drawn and how often.
CHANGE_WITHOUT = LET_GO_WITHOUT | {"let_go"}
CHANGE_PARTS, CHANGE_MASKS = ("pose", "clothes", "hair"), ("cover", "moves")   # `figure_change.PARTS`
ZONE_NAMES = ("hidden", "ground", "first_step", "view", "picture")
# What a request with zones (given, or found for an outfit) cannot also carry: the zones are laid over the whole
# reference from the first step on, and a region, a later start or the caller's own weights say otherwise.
ZONES_WITHOUT = {"local", "people", "inpaint", "refine", "start_image", "redraw_from"}
OUTFIT_LAYERS = 12
OUTFIT_BUILDS = ("auto", "thin", "standard", "full", "custom")  # `outfit_base.BUILDS`
OUTFIT_BUILD_TEXT = 200  # `outfit_base.BUILD_TEXT`
# Commands that may put a model in memory: they take the model lock (aigc_engine.model_lock) first.
LOCKED_COMMANDS = ("load", "generate", "outpaint", "segment", "select", "smaller", "ask")
# A few seconds of the segmentation model that a change is waiting for: they run next, before the jobs in the queue.
NEXT_COMMANDS = ("segment", "select", "smaller")
# A second or so on the CPU, done at once even while a job runs, each with the event that answers it.
AT_ONCE = {"reshape": "reshaped", "joints": "joints"}
# What `smaller` makes smaller, and by how many levels at most.
SMALLER_PARTS = ("chest",)
SMALLER_LEVELS = 3
# Jobs that are queued in arrival order and that `cancel` can name.
JOB_COMMANDS = ("generate", "outpaint")


class BadRequest(ValueError):
    pass


class Cancelled(Exception):
    pass


@dataclass
class Request:
    id: str
    cmd: str
    args: dict
    loras: tuple[tuple[str, float], ...] = ()
    cancellation: Event = field(default_factory=Event)

    def check_cancelled(self):
        if self.cancellation.is_set():
            raise Cancelled()


def front_names(answer):
    """The objects named in the answer to `frontQuestion` (asked of the original by `Worker.front_kept`): at most three
    short names, none for "none"."""
    names = []
    for part in str(answer or "").replace("\n", ",").replace(";", ",").split(","):
        name = part.strip().strip(".").strip().lower()
        if name.startswith("the "):
            name = name[4:]
        if not name or name in ("none", "nothing", "no") or len(name.split()) > 4 or name in names:
            continue
        if any(word in name.replace("'s", " ").split() for word in ("person", "woman", "man", "girl", "boy", "she", "he", "her", "his")):
            continue
        names.append(name)
    return names[:3]


def _parse_loras(value):
    if not isinstance(value, list) or len(value) > 4:
        raise BadRequest("Expected a list of up to four LoRAs.")
    loras = {}
    for item in value:
        if not isinstance(item, dict) or set(item) != {"name", "scale"}:
            raise BadRequest("Expected a LoRA name and scale.")
        name, scale = item["name"], item["scale"]
        if not isinstance(name, str) or type(scale) not in (int, float) or not -2 <= scale <= 2:
            raise BadRequest("Expected a string LoRA name and a numeric scale from -2 to 2.")
        if name in loras:
            raise BadRequest("LoRA names must be unique.")
        loras[name] = float(scale)
    return tuple(loras.items())


def _numeric_setting(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _parse_refine(value):
    if not isinstance(value, list) or len(value) > 4:
        raise BadRequest("Expected a list of up to four refine regions.")
    for item in value:
        if not isinstance(item, dict) or set(item) != {"box", "prompt"}:
            raise BadRequest("Expected a refine box and prompt.")
        box, prompt = item["box"], item["prompt"]
        if not isinstance(box, list) or len(box) != 4 or not all(_numeric_setting(v) for v in box):
            raise BadRequest("Expected four finite numbers for refine box.")
        x0, y0, x1, y1 = (float(v) for v in box)
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            raise BadRequest("Expected refine box fractions in 0..1 with x0 < x1 and y0 < y1.")
        if not isinstance(prompt, str) or not prompt.strip():
            raise BadRequest("Expected a non-empty refine prompt.")


def parse_request(data):
    if not isinstance(data, dict):
        raise BadRequest("Expected a JSON object.")
    if not isinstance(data.get("id"), str):
        raise BadRequest("Expected a string id.")
    cmd = data.get("cmd")
    if cmd not in COMMANDS:
        raise BadRequest("Unknown command.")
    if cmd == "reshape":
        _parse_reshape(data)
    if cmd == "joints":
        _parse_joints(data)
    if cmd == "segment":
        _parse_segment(data)
    if cmd == "outpaint":
        _parse_outpaint(data)
    if cmd == "select":
        _parse_select(data)
    if cmd == "ask":
        _parse_ask(data)
    if cmd == "smaller":
        _parse_smaller(data)
    if "texts" in data:
        given = data["texts"]
        if not isinstance(given, dict) or not all(isinstance(said, str) and len(said) <= texts.LONGEST
                                                  for said in given.values()):
            raise BadRequest(f"Expected texts as {{id: string}}, each of at most {texts.LONGEST} characters.")
    if "keep_prompt" in data and type(data["keep_prompt"]) is not bool:
        raise BadRequest("Expected a boolean keep_prompt.")
    if cmd == "cancel" and not isinstance(data.get("target"), str):
        raise BadRequest("Expected a string target.")
    has_reference = "reference" in data
    if has_reference:
        if cmd != "generate" or data.get("model") != "moss":
            raise BadRequest("Only MOSS generate supports a reference.")
        reference = data["reference"]
        if (not isinstance(reference, dict) or not {"path", "edit_lora"} <= set(reference)
                or not set(reference) <= {"path", "edit_lora", "edit_scale", "weights", "extra", "zones", "outfit"}):
            raise BadRequest("Expected a reference path and edit LoRA name.")
        path, name = reference["path"], reference["edit_lora"]
        if not isinstance(path, str) or "\0" in path or not Path(path).is_absolute() or not is_lora_name(name):
            raise BadRequest("Expected an absolute reference path and an edit LoRA file stem.")
        # The edit LoRA's scale for this job instead of its sidecar's default_scale.
        if "edit_scale" in reference and (not _numeric_setting(reference["edit_scale"])
                                          or not 0 <= reference["edit_scale"] <= 2):
            raise BadRequest("Expected an edit_scale from 0 to 2.")
        # The reference's attention weight per step, the last one holding for later steps.
        if "weights" in reference and (not isinstance(reference["weights"], list) or not 1 <= len(reference["weights"]) <= 8
                                       or not all(_numeric_setting(w) and 0 < w <= 1 for w in reference["weights"])):
            raise BadRequest("Expected one to eight reference weights above 0 and at most 1.")
        # Further pictures a Qwen edit sees after the reference ("image 2"): only with edit_model qwen, and only for an
        # edit of the whole picture (a crop is drawn from the picture itself, so no second picture would belong to it).
        if "extra" in reference:
            extra = reference["extra"]
            if (data.get("edit_model") != "qwen" or {"local", "people", "inpaint", "refine"} & set(data)
                    or not isinstance(extra, list) or not 1 <= len(extra) <= 3
                    or not all(_absolute_path(item) for item in extra)):
                raise BadRequest("Expected one to three absolute extra picture paths in the reference, only with "
                                 "edit_model qwen on an edit of the whole picture.")
        # Parts of the reference treated apart (moss_reference.ReferenceZones): absolute paths of masks of the reference
        # (and of `picture`, what the detail pass copies from); only for a MOSS edit of the whole picture.
        if "zones" in reference:
            zones = reference["zones"]
            if (data.get("edit_model") == "qwen" or ZONES_WITHOUT & set(data) or "weights" in reference
                    or not isinstance(zones, dict) or not zones or not set(zones) <= set(ZONE_NAMES)
                    or not all(_absolute_path(item) for item in zones.values())):
                raise BadRequest("Expected reference zones (" + ", ".join(ZONE_NAMES) + ") as absolute picture paths, "
                                 "only on a MOSS edit of the whole picture, without weights or redraw_from.")
        # Outfit change (outfit_zones): the engine finds the zones itself for replacing what the figure wears. `layers`: the
        # picture's slots, each alone and whole (RGBA of the reference's size, from the lowest up); those that are not
        # the figure tell what is behind the outfit.
        if "outfit" in reference:
            outfit = reference["outfit"]
            layers = outfit.get("layers", []) if isinstance(outfit, dict) else None
            # Whole-outfit change (outfit_base), two requests: `make: "base"` on a Qwen edit draws the base (the figure
            # in plain sportswear) and returns it with `outfit_base` {build, feet, own, carried, strap} (`own`: 255 the
            # original's own head, hair and props, 64 old clothes the base took off; `strap`: the rest of what `carried`
            # holds, over the body); `base` (that picture) on the MOSS edit has MOSS draw from it, with `feet` (its
            # mask) not copied. `build`: the figure's build, said in both. `strap: true` with a `base` that came with
            # `carried`: its strap is drawn over the new outfit.
            by_qwen = data.get("edit_model") == "qwen"
            if ("zones" in reference or ZONES_WITHOUT & set(data) or "weights" in reference
                    or not isinstance(outfit, dict) or not set(outfit) <= {"layers", "make", "build", "build_text", "base", "feet", "strap", "grown"}
                    or not isinstance(layers, list) or len(layers) > OUTFIT_LAYERS or ("layers" in outfit and not layers)
                    or not all(_absolute_path(item) for item in layers)
                    or by_qwen != (outfit.get("make") == "base") or ("make" in outfit and not by_qwen)
                    or outfit.get("build", "auto") not in OUTFIT_BUILDS
                    # the user's own words for the build, with `make` and `build: "custom"` only
                    or ("build_text" in outfit) != (by_qwen and outfit.get("build") == "custom")
                    or ("build_text" in outfit and not (isinstance(outfit["build_text"], str)
                                                        and 0 < len(outfit["build_text"].strip()) <= OUTFIT_BUILD_TEXT))
                    or (by_qwen and ({"base", "feet", "strap"} & set(outfit) or "extra" in reference or "paste_back" in data))
                    or (not by_qwen and ({"feet", "strap"} & set(outfit) and "base" not in outfit or "base" in outfit and layers))
                    or type(outfit.get("strap", False)) is not bool
                    # what grows on the figure and is no clothing, for the base to keep
                    or ("grown" in outfit and not (by_qwen and isinstance(outfit["grown"], list)
                                                   and all(part in ("wings", "tail") for part in outfit["grown"])))
                    or not all(_absolute_path(outfit[key]) for key in ("base", "feet") if key in outfit)):
                raise BadRequest(f"Expected reference.outfit as an object with at most {OUTFIT_LAYERS} absolute `layers` paths, "
                                 "without zones, weights or redraw_from, on an edit of the whole picture: on a MOSS edit, "
                                 "or with `make: \"base\"` on a Qwen edit; `base` and `feet` as absolute paths on a MOSS "
                                 "edit without layers, and `strap` true or false with them; `build` one of " + ", ".join(OUTFIT_BUILDS) + "; `build_text` (the words, at most "
                                 f"{OUTFIT_BUILD_TEXT} characters) with `make` and `build: \"custom\"`; `grown` a list of `wings` and `tail` with `make`.")
        strength = data.get("image_strength", 1.0)
        if not _numeric_setting(strength) or not 0 <= strength <= 100:
            raise BadRequest("Expected an image_strength from 0 to 100.")
        if "shift" in data and (not _numeric_setting(data["shift"]) or data["shift"] <= 0):
            raise BadRequest("Expected a positive numeric shift.")
    if "redraw_from" in data:
        # Editing a picture: start from the reference at this step, so only the later steps redraw it.
        value = data["redraw_from"]
        if not has_reference or "start_image" in data or type(value) is not int or not 1 <= value <= 8:
            raise BadRequest("Expected redraw_from from 1 to 8 on a MOSS reference edit without a start image.")
    if "start_image" in data:
        # Generation from a camera view, final render: the picture is drawn from this draft instead of from the reference.
        path = data["start_image"]
        if not has_reference:
            raise BadRequest("Only MOSS generate with a reference supports a start image.")
        if not isinstance(path, str) or "\0" in path or not Path(path).is_absolute():
            raise BadRequest("Expected an absolute start image path.")
    if "paste_back" in data:
        # Editing the whole picture by words: the edit model draws all of it, and the edit is pasted onto the
        # reference only where it changed it. (An edit whose place is known beforehand is `local` or `people`.)
        if not has_reference or "start_image" in data or type(data["paste_back"]) is not bool:
            raise BadRequest("Expected a boolean paste_back on a MOSS reference edit.")
    if "full_size" in data:
        # The drawing as the model made it, enlarged to the size of the part of the reference it shows: for a client
        # that takes the whole drawing (no paste-back) and needs it at the original's resolution.
        if (data["full_size"] is not True or not has_reference
                or {"paste_back", "start_image", "local", "people", "inpaint"} & set(data)):
            raise BadRequest("Expected full_size true on a reference edit of the whole picture without paste_back.")
    if "paste_people" in data:
        # The people as the user corrected them: used instead of the people the segmentation part finds.
        if data.get("paste_back") is not True or not _absolute_path(data["paste_people"]):
            raise BadRequest("Expected an absolute mask path as paste_people, with paste_back true.")
    if "paste_follow" in data:
        # A character on a flat colour (a game portrait): the edit is moved into place along the original's own
        # outlines before it is pasted back (`follow_back`), as there is no background to read the shift from.
        if (data["paste_follow"] is not True or data.get("paste_back") is not True
                or {"paste_people", "edit_model"} & set(data)):
            raise BadRequest("Expected paste_follow true with paste_back true, without paste_people or edit_model.")
    if "edit_model" in data:
        # Editing a picture with Qwen-Image-2.1-Turbo instead of MOSS's edit LoRA; it takes no LoRAs of MOSS.
        if (data["edit_model"] != "qwen" or not has_reference or data.get("loras")
                or {"start_image", "redraw_from", "refine", "inpaint"} & set(data)):
            raise BadRequest("Expected edit_model qwen on a MOSS reference edit without LoRAs, a start image, "
                             "redraw_from, refine or inpaint.")
        if type(data.get("steps")) is int and data["steps"] < 2:
            raise BadRequest("Expected at least 2 steps for edit_model qwen.")
    if "let_go" in data:
        # The reference is what is drawn on, as it is (the client has cut out what it wants drawn): held to itself
        # where the picture `let_go` is black, drawn freely from the first step where it is white, let go later the
        # darker between. True: free all over (a small draft).
        if (data.get("edit_model") != "qwen" or not has_reference or LET_GO_WITHOUT & set(data)
                or "outfit" in data["reference"] or data["let_go"] is not True and not _absolute_path(data["let_go"])):
            raise BadRequest("Expected let_go as true or an absolute picture path, on a reference edit with edit_model "
                             "qwen and none of " + ", ".join(sorted(LET_GO_WITHOUT)) + ".")
        size = [data.get(key) for key in ("width", "height")]
        if (any(type(value) is not int or value < qwen_edit.LEAST_SIDE for value in size)
                or not qwen_edit.LEAST_PIXELS <= size[0] * size[1] <= qwen_edit.MAX_BASE ** 2):
            raise BadRequest(f"Expected width and height of at least {qwen_edit.LEAST_SIDE} with let_go, from "
                             f"{qwen_edit.LEAST_PIXELS} to {qwen_edit.MAX_BASE ** 2} pixels together.")
    if "change" in data:
        # Change of pose, clothes, hair (`figure_change`): these parts of the figure (on a flat ground) drawn as their
        # words say, all else the reference's own pixels. `cover` and `moves`: pictures of where the client lays others
        # over the face, and of where those differ. `whole`: instead, a new picture of her by all the words, the face
        # too. `body` names what grows on her.
        change = data["change"]
        if (data.get("edit_model") != "qwen" or not has_reference or CHANGE_WITHOUT & set(data)
                or {"outfit", "extra"} & set(data["reference"])
                or not isinstance(change, dict) or not set(change) <= {*CHANGE_PARTS, *CHANGE_MASKS, "whole", "body"}
                or not set(change) & set(CHANGE_PARTS) or change.get("whole", True) is not True
                or "whole" in change and set(CHANGE_MASKS) & set(change)
                or not all(isinstance(change[part], str) and change[part].strip()
                           for part in (*CHANGE_PARTS, "body") if part in change)
                or not all(_absolute_path(change[mask]) for mask in CHANGE_MASKS if mask in change)):
            raise BadRequest("Expected change as {pose, clothes, hair: words for at least one; body: words; cover, moves: absolute "
                             "picture paths, or whole: true}, on a reference edit with edit_model qwen, without reference.outfit, reference.extra and "
                             + ", ".join(sorted(CHANGE_WITHOUT)) + ".")
    if "inpaint" in data:
        # Redraw selection: the region of this mask is drawn anew by the prompt with plain MOSS; the rest stays the
        # reference. A list of {mask, prompt} (marker edits, redraw): each region drawn anew by its own prompt, one
        # after another.
        several = isinstance(data["inpaint"], list)
        if several:
            fine = bool(data["inpaint"]) and len(data["inpaint"]) <= 8 and all(
                isinstance(item, dict) and set(item) == {"mask", "prompt"} and _absolute_path(item["mask"])
                and isinstance(item["prompt"], str) and item["prompt"].strip() for item in data["inpaint"])
        else:
            fine = _absolute_path(data["inpaint"])
        if not has_reference or not fine or {"start_image", "redraw_from", "paste_back", "refine"} & set(data):
            raise BadRequest("Expected an absolute mask path as inpaint, or up to 8 of {mask, prompt}, on a MOSS "
                             "reference edit without a start image, redraw_from, paste_back or refine.")
    if "local" in data:
        # Local edit by the edit model (MOSS's edit LoRA, or Qwen with edit_model): only the region of this mask is drawn,
        # by the instruction, in a box around it; the rest stays the reference (`local_edit`).
        # A list: several regions, each with its own instruction (markers), drawn one after another into one picture.
        regions = data["local"]
        if isinstance(regions, list):
            fine = 1 <= len(regions) <= 8 and all(
                isinstance(r, dict) and set(r) == {"mask", "prompt"} and _absolute_path(r["mask"])
                and isinstance(r["prompt"], str) and r["prompt"].strip() for r in regions)
        else:
            fine = _absolute_path(regions)
        if (not has_reference or not fine
                or {"start_image", "redraw_from", "paste_back", "refine", "inpaint"} & set(data)):
            raise BadRequest("Expected an absolute mask path, or one to eight of {mask, prompt}, as local, on a MOSS "
                             "reference edit without a start image, redraw_from, paste_back, refine or inpaint.")
    if "regrow" in data and (type(data["regrow"]) is not bool or "local" not in data
                             or data.get("edit_model") != "qwen"):
        # Redraw in a larger box: a local edit by Qwen that ran into its box is drawn once more in a larger one.
        raise BadRequest("Expected a boolean regrow, on a local edit with edit_model qwen.")
    if "people" in data:
        # Editing people (clothes change, the body sliders, one person only): only they are drawn, with room around
        # them, in a box around them; the rest stays the reference (`edit_region`, `local_edit`). True: the people the
        # engine finds; a mask: the ones the user picked or corrected. `keep_faces`: their faces, glasses and hair stay
        # as well.
        if ((data["people"] is not True and not _absolute_path(data["people"])) or not has_reference
                or {"start_image", "paste_back", "refine", "inpaint", "local"} & set(data)):
            raise BadRequest("Expected true or an absolute mask path as people, on a MOSS reference edit without a "
                             "start image, paste_back, refine, inpaint or local.")
    if "keep_faces" in data and (type(data["keep_faces"]) is not bool or "people" not in data):
        raise BadRequest("Expected a boolean keep_faces, with people.")
    # `also`: a place drawn with the people (height: the band a person made shorter left bare).
    if "also" in data and (not _absolute_path(data["also"]) or "people" not in data):
        raise BadRequest("Expected an absolute also, with people.")
    if "refine" in data:
        if not has_reference:
            raise BadRequest("Only MOSS generate with a reference supports refine.")
        _parse_refine(data["refine"])
    loras = ()
    if cmd in ("load", "generate"):
        if data.get("model") not in ("zit", "anima", "moss"):
            raise BadRequest("Unknown model.")
        if type(data.get("quality")) is not bool:
            raise BadRequest("Expected a boolean quality.")
        loras = _parse_loras(data.get("loras", []))
        if loras and data["model"] != "moss":
            raise BadRequest("Only MOSS supports LoRAs.")
        if "accel" in data:
            if type(data["accel"]) is not bool:
                raise BadRequest("Expected a boolean accel.")
            if data["model"] != "moss":
                raise BadRequest("Only MOSS supports accel.")
    if cmd == "generate":
        if not isinstance(data.get("prompt"), str) or not isinstance(data.get("negative", ""), str):
            raise BadRequest("Prompt and negative must be strings.")
        if "cfg" in data and not _numeric_setting(data["cfg"]):
            raise BadRequest("Expected a finite numeric cfg.")
        if data.get("model") == "moss" and not has_reference and data.get("cfg") is not None and data["cfg"] < 1:
            raise BadRequest("MOSS cfg must be at least 1.")
        for key in ("width", "height", "count", "seed", "steps"):
            value = data.get(key)
            if has_reference and key in ("width", "height", "steps") and value is None:
                continue
            if key in ("seed", "steps") and key in data and value is None:
                continue
            if type(value) is not int or (key != "seed" and value <= 0):
                raise BadRequest(f"Invalid {key}.")
        directory = data.get("output_dir")
        if not isinstance(directory, str) or not directory or "\0" in directory:
            raise BadRequest("Expected an output directory.")
    return Request(data["id"], cmd, data, loras=loras)


def _absolute_path(value):
    return isinstance(value, str) and "\0" not in value and Path(value).is_absolute()


def _parse_reshape(data):
    if not all(_absolute_path(data.get(key)) for key in ("path", "mask", "output_dir")):
        raise BadRequest("Expected absolute path, mask and output_dir.")
    joints = data.get("joints")
    if (not isinstance(joints, dict) or not joints and (data.get("scale") or data.get("chest"))
            or not all(isinstance(name, str) and isinstance(point, list) and len(point) >= 2
                       and all(_numeric_setting(v) for v in point[:2]) for name, point in joints.items())):
        raise BadRequest("Expected joints mapping names to [x, y].")
    if not _numeric_setting(data.get("scale")) or not -RESHAPE_LIMIT <= data["scale"] <= RESHAPE_LIMIT:
        raise BadRequest(f"Expected a scale from {-RESHAPE_LIMIT} to {RESHAPE_LIMIT}.")
    if "chest" in data and (type(data["chest"]) is not int or not 0 <= data["chest"] <= 3):
        raise BadRequest("Expected a chest level from 0 to 3.")
    if "skin" in data:
        skin = data["skin"]
        if (not isinstance(skin, dict) or not set(skin) <= {"skin", "face", "match", "shift"}
                or not _absolute_path(skin.get("skin")) or not _absolute_path(skin.get("face"))
                or not isinstance(skin.get("match", True), bool)
                or not _numeric_setting(skin.get("shift", 0)) or not -5 <= skin.get("shift", 0) <= 5):
            raise BadRequest("Expected skin and face mask paths, match and a shift from -5 to 5.")
    if "pieces" in data and (not isinstance(data["pieces"], list) or len(data["pieces"]) > 4
                             or not all(_absolute_path(p) for p in data["pieces"])):
        raise BadRequest("Expected at most 4 absolute mask paths in pieces.")


def _parse_joints(data):
    if not _absolute_path(data.get("path")) or "mask" in data and not _absolute_path(data["mask"]):
        raise BadRequest("Expected an absolute path, and an absolute mask when one is given.")


def _parse_outpaint(data):
    if not _absolute_path(data.get("image")):
        raise BadRequest("Expected an absolute image path.")
    # Where the picture goes: a folder (named by time and version, like generate) or the exact file.
    if ("output_dir" in data) == ("output" in data):
        raise BadRequest("Expected one of output_dir and output.")
    if not _absolute_path(data.get("output_dir", data.get("output"))) or (
            "output" in data and Path(data["output"]).suffix.lower() != ".png"):
        raise BadRequest("Expected an absolute output_dir, or an absolute output path ending in .png.")
    if not isinstance(data.get("prompt"), (str, type(None))):
        raise BadRequest("Expected a string prompt.")
    for key in ("klein_dir", "lora_path"):
        if data.get(key) is not None and not _absolute_path(data[key]):
            raise BadRequest(f"Expected an absolute {key}.")
    for key in ("width", "height"):
        value = data.get(key)
        if value is not None and (type(value) is not int or not outpaint.GRID <= value <= outpaint.MAX_SIDE
                                  or value % outpaint.GRID):
            raise BadRequest(f"Expected a {key} that is a multiple of {outpaint.GRID} up to {outpaint.MAX_SIDE}.")
    steps = data.get("steps")
    if steps is not None and (type(steps) is not int or not 1 <= steps <= 50):
        raise BadRequest("Expected steps from 1 to 50.")
    if "seed" in data and data["seed"] is not None and type(data["seed"]) is not int:
        raise BadRequest("Expected an integer seed.")
    scale = data.get("lora_scale")
    if scale is not None and (not _numeric_setting(scale) or not -2 <= scale <= 2):
        raise BadRequest("Expected a lora_scale from -2 to 2.")


def _parse_segment(data):
    if not all(_absolute_path(data.get(key)) for key in ("path", "output_dir")):
        raise BadRequest("Expected absolute path and output_dir.")
    phrases = data.get("phrases")
    if (not isinstance(phrases, list) or not 1 <= len(phrases) <= 6
            or not all(isinstance(p, str) and 0 < len(p) <= 60 and p.isascii() for p in phrases)):
        raise BadRequest("Expected one to six short English phrases.")


def _parse_ask(data):
    if not _absolute_path(data.get("path")):
        raise BadRequest("Expected an absolute path.")
    question = data.get("question")
    if not isinstance(question, str) or not 0 < len(question) <= 4000:
        raise BadRequest("Expected a question of at most 4000 characters.")
    tokens = data.get("max_tokens", 300)
    if type(tokens) is not int or not 1 <= tokens <= 800:
        raise BadRequest("Expected max_tokens from 1 to 800.")


def _read_zones(zones):
    """`reference.zones` of a request (paths) read into `ReferenceZones`, None without any."""
    if not zones:
        return None
    try:
        return ReferenceZones(**{name: ReferenceImage.read(Path(path)).image for name, path in zones.items()})
    except ValueError as exc:
        raise BadRequest(str(exc)) from exc


def _parse_smaller(data):
    if not all(_absolute_path(data.get(key)) for key in ("path", "output_dir")):
        raise BadRequest("Expected absolute path and output_dir.")
    if data.get("part") not in SMALLER_PARTS:
        raise BadRequest("Expected a part that can be made smaller.")
    level = data.get("level")
    if type(level) is not int or not 1 <= level <= SMALLER_LEVELS:
        raise BadRequest("Expected a level from 1 to 3.")


def _parse_select(data):
    if not all(_absolute_path(data.get(key)) for key in ("path", "output_dir")):
        raise BadRequest("Expected absolute path and output_dir.")
    points = data.get("points")
    if (not isinstance(points, list) or not 1 <= len(points) <= 16
            or not all(isinstance(p, list) and len(p) == 3 and _numeric_setting(p[0]) and _numeric_setting(p[1])
                       and isinstance(p[2], bool) for p in points)
            or not any(p[2] for p in points)):
        raise BadRequest("Expected one to sixteen [x, y, in] points, at least one in.")
    # Markers: what one point means as the whole item and as the whole person, instead of the three sizes around it.
    if "pin" in data and (type(data["pin"]) is not bool or (data["pin"] and len(points) != 1)):
        raise BadRequest("Expected a boolean pin, with one point.")


def save_png(image, directory, created, metadata):
    stem = f"{created:%Y%m%d-%H%M%S}_{metadata['version']}"
    for suffix in count(1):
        name = stem if suffix == 1 else f"{stem}-{suffix}"
        path = directory / f"{name}.png"
        try:
            save_png_to(image, path, metadata)
        except FileExistsError:
            continue
        return path


def save_png_to(image, path, metadata):
    """Writes a new PNG at `path` (FileExistsError when there is one) with `metadata` in its aigc chunk."""
    pnginfo = PngInfo()
    pnginfo.add_itxt("aigc", json.dumps(metadata))
    pixels = image.copy()
    pixels.info.clear()
    file = path.open("xb")
    try:
        with file:
            pixels.save(file, format="PNG", pnginfo=pnginfo)
    except Exception:
        path.unlink(missing_ok=True)
        raise


def engine_error(exc):
    if isinstance(exc, ModelMissing):
        return "model_missing", "Local model weights are missing."
    if isinstance(exc, BadLora):
        return "bad_lora", str(exc)
    if isinstance(exc, backends.NoDevice):
        return "no_device", "No NVIDIA or AMD graphics card the engine can use was found."
    if out_of_memory(exc):
        return "oom", "The model ran out of memory."
    if isinstance(exc, (ValueError, OverflowError)):
        return "bad_request", "Invalid model settings or output path."
    return "internal", "The engine could not complete the request."


class Worker:
    def __init__(self, backend, write_event, *, now=lambda: datetime.now().astimezone(), model_lock=None,
                 yield_interval=1.0, outpainter=outpaint.outpainter, exit=os._exit):
        self.backend = backend
        # Ends the process, when it cannot go on (`give_up`); a test passes a fake.
        self.exit = exit
        # Builds the outpaint pipeline for (klein folder, LoRA file, LoRA scale); a test passes a fake.
        self.outpainter_class = outpainter
        self.outpainter = None
        # None: no cross-process lock (tests, a caller that arranges exclusion itself).
        self.model_lock = model_lock
        self.residency = Lock()
        self.yield_interval = yield_interval
        self.write_event = write_event
        self.now = now
        self.condition = Condition()
        self.pending = deque()
        self.current = None
        self.loaded = None
        self.segmenter = None
        self._segmenter_owned = False
        self.selection = None
        # Chest reduction: (the picture's hash, what `bust.find` found in it), of the last picture asked.
        self.bust = None
        self.filler = None
        self.stopping = False
        self.input_closed = False

    def emit(self, event, **fields):
        with self.condition:
            if not self.stopping:
                self.write_event(dict(event=event, **fields))

    def receive(self, line):
        request_id = None
        try:
            data = json.loads(line)
            if isinstance(data, dict) and isinstance(data.get("id"), str):
                request_id = data["id"]
            request = parse_request(data)
            self.submit(request)
        except BadRequest as exc:
            self.emit("error", id=request_id, type="bad_request", message=str(exc))
        except (ValueError, RecursionError):
            self.emit("error", id=request_id, type="bad_request", message="Invalid JSON.")
        return not self.stopping

    def submit(self, request):
        if request.cmd == "list_loras":
            self.emit("loras", id=request.id, items=list_loras())
            return
        if request.cmd in AT_ONCE:
            # A second or so on the CPU: done at once, also while a generate job runs.
            try:
                fields = getattr(self, request.cmd)(request.args)
            except BadRequest:
                raise
            except Exception as exc:
                logging.exception("%s failed", request.cmd)
                kind, message = engine_error(exc)
                if kind == "oom":
                    self.filler = None
                self.emit("error", id=request.id, type=kind, message=message)
                return
            self.emit(AT_ONCE[request.cmd], id=request.id, **fields)
            return
        with self.condition:
            if request.cmd in NEXT_COMMANDS and self.current is not None:
                self.pending.appendleft(request)
                return
            if request.cmd == "shutdown":
                self.stopping = True
                self.pending.clear()
                if self.current is not None:
                    self.current.cancellation.set()
                self.condition.notify_all()
            elif request.cmd == "cancel":
                self.cancel(request.args["target"])
            elif self.current is None:
                self.current = request
                self.condition.notify_all()
            else:
                if request.cmd in JOB_COMMANDS:
                    jobs = [job for job in self.pending if job.cmd in JOB_COMMANDS]
                    if any(request.id == job.id for job in [self.current, *jobs] if job.cmd in JOB_COMMANDS):
                        raise BadRequest("A job already uses this id.")
                    self.emit("queued", id=request.id, position=len(jobs) + 1)
                self.pending.append(request)

    def joints(self, args):
        import numpy as np

        from aigc_engine.pose import Pose, person_box

        if not POSE_MODEL.is_file():
            raise ModelMissing()
        try:
            image = ReferenceImage.read(Path(args["path"])).image.convert("RGB")
            mask = ReferenceImage.read(Path(args["mask"])).image.convert("L") if "mask" in args else None
        except ValueError as exc:
            raise BadRequest(str(exc)) from exc
        if mask is not None and mask.size != image.size:
            raise BadRequest("The mask must be as large as the picture.")
        box = None if mask is None else person_box(np.asarray(mask) > 127)
        points, scores = Pose(POSE_MODEL).closer(image, box or (0.0, 0.0, float(image.width), float(image.height)))
        return dict(joints=[[round(float(x), 1), round(float(y), 1), round(float(sure), 3)]
                            for (x, y), sure in zip(points, scores)], width=image.width, height=image.height)

    def reshape(self, args):
        try:
            source = ReferenceImage.read(Path(args["path"]))
            mask = ReferenceImage.read(Path(args["mask"])).image
            skin = None
            if "skin" in args:
                skin = dict(skin=ReferenceImage.read(Path(args["skin"]["skin"])).image,
                            face=ReferenceImage.read(Path(args["skin"]["face"])).image,
                            match=args["skin"].get("match", True), shift=float(args["skin"].get("shift", 0)))
            pieces = [ReferenceImage.read(Path(p)).image for p in args.get("pieces", [])]
            result = reshape_each(source.image, mask, args["joints"], float(args["scale"]), args.get("chest", 0), skin,
                             pieces, self.background_fill() if float(args["scale"]) < 0 else None)
        except ValueError as exc:
            raise BadRequest(str(exc)) from exc
        directory = Path(args["output_dir"])
        directory.mkdir(parents=True, exist_ok=True)
        created = self.now()
        metadata = dict(version="reshape", reshape=args["scale"], chest=args.get("chest", 0),
                        filled="lama" if self.filler is not None and float(args["scale"]) < 0 else None,
                        skin=bool(args.get("skin")), reference=source.metadata(),
                        width=result.image.width, height=result.image.height, created=created.isoformat())
        path = save_png(result.image, directory, created, metadata)
        bare_path = None
        if result.bare is not None:
            bare_path = path.with_name(f"{path.stem}.bare.png")
            save_png_to(result.bare, bare_path, dict(metadata, version="reshape-bare"))
        return dict(path=str(path), bare_path=bare_path and str(bare_path), width=result.image.width,
                    height=result.image.height)

    def background_fill(self):
        """LaMa's fill when its weights are there, else None (the smooth fill)."""
        if not FILL_MODEL.is_file():
            return None
        if self.filler is None:
            from aigc_engine.lama import Filler

            with self.residency:
                # Not waited for (this runs beside a job): when another process holds the model lock the fill is smooth.
                if self.model_lock is not None and not self.model_lock.try_acquire():
                    return None
                self.filler = Filler(FILL_MODEL)
        # A job on a PC's card has counted on the room that looks free there meanwhile.
        return partial(self.filler.fill, beside_a_job=self.current is not None)

    def ensure_segmenter(self):
        if self.segmenter is None:
            from aigc_engine.segment import Segmenter

            clear_mlx_cache()
            self.segmenter = Segmenter(SEGMENT_MODEL)
            self._segmenter_owned = True
            log_phase("sam3_loaded")
        return self.segmenter

    def segment(self, args):
        """Masks by words for editing a picture (SAM 3): one PNG per phrase, white where the phrase is found."""
        _segment_model_ready(required=True)
        try:
            source = ReferenceImage.read(Path(args["path"]))
        except ValueError as exc:
            raise BadRequest(str(exc)) from exc
        segmenter = self.ensure_segmenter()
        directory = Path(args["output_dir"])
        directory.mkdir(parents=True, exist_ok=True)
        created = self.now()
        masks = []
        for phrase in args["phrases"]:
            mask = segmenter.mask(source.image, phrase)
            metadata = dict(version="segment", reference=source.metadata(), width=mask.width, height=mask.height,
                            created=created.isoformat())
            path = save_png(mask, directory, created, metadata)
            share = sum(i * n for i, n in enumerate(mask.histogram())) / 255 / (mask.width * mask.height)
            masks.append(dict(phrase=phrase, path=str(path), share=round(share, 4)))
        return dict(masks=masks)

    def ask(self, args):
        """A question about a picture, answered by the edit model's own Qwen3-VL (`qwen_edit.ask`): what to change
        before an edit is drawn. Everything else is let go first, since that model alone fills most of the memory."""
        if not qwen_edit.present():
            raise BadRequest("The Qwen edit model is not installed.")
        try:
            ReferenceImage.read(Path(args["path"]))
        except ValueError as exc:
            raise BadRequest(str(exc)) from exc
        self.make_room()
        return dict(reply=qwen_edit.ask(args["path"], args["question"], args.get("max_tokens", 300)))

    def smaller(self, args):
        """Chest reduction: the person's bust made smaller by moving the picture's own pixels (`aigc_engine.bust`), the parts
        found by the segmentation model. Without a bust in the picture, or with one that cannot move, no picture is
        written."""
        _segment_model_ready(required=True)
        try:
            source = ReferenceImage.read(Path(args["path"]))
        except ValueError as exc:
            raise BadRequest(str(exc)) from exc
        from aigc_engine import bust

        image = source.image.convert("RGB")
        # What is found in a picture is kept while the same picture is asked again: another level takes no second look.
        if self.bust is None or self.bust[0] != source.sha256:
            segmenter = self.ensure_segmenter()
            self.bust = (source.sha256, bust.find(lambda phrase, threshold: segmenter.scored(image, phrase, threshold)))
        result = bust.smaller(image, self.bust[1], args["level"])
        fields = dict(part=args["part"], level=args["level"], found=result is not None, path=None, moved=0.0,
                      box=None, width=image.width, height=image.height)
        if result is None or result.moved <= 0:
            return fields
        directory = Path(args["output_dir"])
        directory.mkdir(parents=True, exist_ok=True)
        created = self.now()
        metadata = dict(version="smaller", part=args["part"], level=args["level"], moved=result.moved,
                        box=list(result.box), reference=source.metadata(), width=image.width, height=image.height,
                        created=created.isoformat())
        path = save_png(result.image, directory, created, metadata)
        return dict(fields, path=str(path), moved=result.moved, box=list(result.box))

    def outfit_zones(self, image, outfit, check=lambda: None, base=None):
        """Outfit change: the zones of `image` for replacing what its figure wears (`aigc_engine.outfit_zones`), None when no
        outfit is found. The body is drawn from the pose model's keypoints when that model is here (`POSE_MODEL`);
        without it, from what the segmenter finds as arms, legs and trunk, which follows the clothing.
        `base`: the size (width, height) of the base of a whole change of outfit; instead, what that base is drawn
        from (`aigc_engine.outfit_base`): the `picture` it is drawn from, or its `start` over the measured body
        (`aigc_engine.base_hold`, None when the figure cannot be measured or another build is asked for), the `region` to draw, what to `keep`, what of that is the original's
        `own` (with what was `named` as such and the `still` itself, for `own_after`), the `feet` and how far the
        `hair` hangs; None when no outfit is found."""
        import numpy as np

        from aigc_engine.outfit_zones import BODY, CARRIED, FIGURE, PHRASES, SLING, SLINGS, behind_of, carried, outfit_zones

        _segment_model_ready(required=True)
        layers = []
        for path in outfit.get("layers", []):
            try:
                with Image.open(path, formats=["PNG"]) as opened:
                    layers.append(opened.convert("RGBA"))
            except Exception as exc:  # Pillow raises many kinds for a file that is no picture
                if out_of_memory(exc):
                    raise
                raise BadRequest("Could not read a layer of the outfit's picture.") from exc
            if layers[-1].size != image.size:
                raise BadRequest("A layer of the outfit's picture is not of the reference's size.")
        clear_mlx_cache()
        log_phase("zones_start", base=base is not None)
        segmenter = self.ensure_segmenter()

        def found(phrase):
            check()
            return np.asarray(segmenter.mask(image, phrase).convert("L")) > 127

        parts = {FIGURE: found(FIGURE)}
        pose = None
        if POSE_MODEL.is_file():
            from aigc_engine.body_outline import scale_of
            from aigc_engine.pose import Pose, person_box

            box = person_box(parts[FIGURE])
            if box is not None:
                pose = Pose(POSE_MODEL).keypoints(image, box)
                if scale_of(*pose) is None:
                    pose = None
        nothing = np.zeros_like(parts[FIGURE])
        for phrase in PHRASES[1:]:
            # With a pose the body is drawn from it; only the arms are still asked for, for a hand whose wrist is not found.
            parts[phrase] = nothing if pose is not None and phrase in BODY[1:] else found(phrase)
        # the sling or bag strap, worked out once with the pose for every step that keeps it
        if carried(parts, pose, image).any():
            parts[SLING] = np.logical_or.reduce([found(phrase) for phrase in SLINGS])
        parts[CARRIED] = carried(parts, pose, image)
        behind = behind_of(layers, parts[FIGURE]) if layers else None
        if base is None:
            zones = outfit_zones(image, parts, behind, pose)
            return None if zones is None else zones[0]
        from aigc_engine import outfit_base
        from aigc_engine.leg_fit import SKIN

        found_parts = {phrase: mask for phrase, mask in parts.items() if phrase not in (CARRIED, SLING)}
        # Hair below the shoulders is found only as "long hair": it is hair, not outfit.
        parts[outfit_base.LONG_HAIR] = found(outfit_base.LONG_HAIR)
        parts["hair"] = parts["hair"] | parts[outfit_base.LONG_HAIR]
        zones = outfit_zones(image, parts, behind, pose)
        if zones is None:
            return None
        skin, start, own = None, None, self.grown_on(image, parts, outfit.get("grown", ()), found, segmenter)
        if pose is not None and outfit.get("build", "auto") == "auto":
            skin = found(SKIN)
            start = self.base_start(image, dict(found_parts, **{outfit_base.LONG_HAIR: parts[outfit_base.LONG_HAIR], SKIN: skin}),
                                    pose, base, layers, outfit_base.strap_parts(parts, image), own, found)
        picture, region = outfit_base.source(zones[0], behind)
        keep = outfit_base.kept(parts, region, behind)
        return dict(picture=picture, start=start, grown=own, region=region, keep=keep, own=outfit_base.own_parts(parts, keep),
                    named=outfit_base.named_parts(parts), props=outfit_base.prop_parts(parts, behind), still=image,
                    carried=outfit_base.carried_zone(parts), near=outfit_base.near_zone(parts, image),
                    far=outfit_base.far_zone(parts),
                    feet=outfit_base.feet_zone(parts, pose, behind),
                    legs=dict(person=parts[FIGURE], skin=skin, hair=parts["hair"] | parts["held object"])
                    if skin is not None else None,
                    hair=outfit_base.hair_reach(parts["hair"], parts[FIGURE]))

    def grown_on(self, image, parts, asked, found, segmenter):
        """The figure's own wings and tail (`asked`: which of them it has) in the original, None without any: the `parts`
        found, by phrase, all of it as one `mask`, what of it was only found close (`thin`), and what is `held`
        (bool; `aigc_engine.grown_root`)."""
        import numpy as np

        from aigc_engine import grown_root
        from aigc_engine.outfit_zones import FIGURE

        finds = {phrase: found(phrase) for phrase in asked}
        if not any(mask.any() for mask in finds.values()):
            return None
        held = found("weapon")
        mask, thin = grown_root.grown_in(image, parts[FIGURE], finds, held,
                                         lambda part, phrase: np.asarray(segmenter.mask(part, phrase).convert("L")) > 127)
        return dict(parts={phrase: find for phrase, find in finds.items() if find.any()}, mask=mask, thin=thin, held=held)

    def grown_back(self, image, dressed, seed, check=lambda: None):
        """The base `image` with the original's wings and tail back, and the root the old clothes hid drawn on in a pass of
        its own (`aigc_engine.grown_root`)."""
        import numpy as np

        from aigc_engine import grown_root, outfit_base

        grown = dressed["grown"]

        def sized(mask):
            return None if mask is None else np.asarray(Image.fromarray(np.uint8(mask) * 255).resize(image.size, Image.BILINEAR)) > 127

        segmenter = self.ensure_segmenter()
        try:
            drawn = []
            for phrase in outfit_base.GROWN_ON:
                check()
                drawn.append(np.asarray(segmenter.mask(image, phrase).convert("L")) > 127)
        finally:
            self.release_segmenter()
        root = grown_root.plan(dressed["still"], image, sized(grown["mask"]), np.any(drawn, axis=0), sized(grown["held"]),
                               sized(grown["thin"]))
        log_phase("grown_root", put_back=root is not None, drawn=root is not None and root.weights is not None)
        if root is None or root.weights is None:
            return image if root is None else root.picture
        return qwen_edit.edit(root.picture, grown_root.prompt(grown["parts"]), *image.size, seed + grown_root.SEED_STEP,
                              check_cancelled=check, hold=root.weights, exact=True).image

    def base_start(self, image, finds, pose, size, layers, strap, grown, found):
        """The `aigc_engine.base_hold.Start` of a base, None when the figure cannot be measured. `finds`: what was asked
        for so far, by phrase; `grown`: the figure's own wings and tail (`grown_on`); `found`: asks for a phrase."""
        from aigc_engine import base_hold, qwen_levels
        from aigc_engine.outfit_zones import BODY

        finds = dict(finds, **{phrase: found(phrase) for phrase in (*BODY, "face", "wheelchair")})
        finds["weapon"] = found("weapon") if grown is None else grown["held"]
        if grown is not None:
            finds.update(grown["parts"])
        started = base_hold.start(image, finds, *pose, qwen_levels.sigmas(qwen_edit.STEPS), size, layers or None, strap,
                                  None if grown is None else grown["mask"])
        log_phase("base_start", measured=started is not None)
        return started

    def outfit_base(self, request, reference, source):
        """Whole-outfit change, the base (`aigc_engine.outfit_base`): the Qwen edit of this request is made the drawing
        of the
        figure in plain sportswear, in place of its old outfit. Returns the picture it is drawn from (the reference
        without what hangs beside the body); the request gets the instruction, `_outfit_base` (region, keep, feet, build)
        and, where the figure could be measured, the `_start` it is drawn over (`aigc_engine.base_hold`)."""
        from aigc_engine import outfit_base

        if not qwen_edit.present():
            raise ModelMissing()
        args, outfit = request.args, source["outfit"]
        # One model in memory at a time: whatever is loaded goes before the segmenter comes.
        self.make_room()
        try:
            found = self.outfit_zones(reference.image, outfit, request.check_cancelled, base=(args["width"], args["height"]))
        finally:
            self.release_segmenter()
        if found is None:
            raise BadRequest("No outfit was found in the picture.")
        request.check_cancelled()
        build = outfit.get("build", "auto")
        args["prompt"] = outfit_base.base_instruction(build, found["hair"], outfit.get("build_text", ""),
                                                      strap=found["carried"] is not None, measured=found["start"] is not None)
        if found["start"] is not None:
            args["_start"] = found["start"]
        args["_outfit_base"] = dict(found, build=build)
        return ReferenceImage.from_image(found["picture"], "outfit-base-source.png")

    def base_finds(self, image, check=lambda: None, strap=False):
        """What the base `image` shows: the `feet` (L, `outfit_base.feet_zone`, None without any), where hair, head wear
        and a held thing are (`named`, bool, `outfit_base.named_parts`), the figure without its wings and its tail
        (`body`, bool, `outfit_base.body_of`), its hands (`hand`, bool) and, asked for, what is a strap (`strap`, bool) and
        the arms with the hands (`arm`, bool); the segmenter comes and goes."""
        import numpy as np

        from aigc_engine import outfit_base
        from aigc_engine.outfit_zones import BODY, CARRIED, FIGURE, HAND, STRAP

        segmenter = self.ensure_segmenter()
        try:
            parts = {}
            asked = (STRAP, BODY[0]) if strap else ()
            for phrase in (FIGURE, HAND, outfit_base.FOOT, *outfit_base.NAMED, *outfit_base.GROWN_ON, *asked):
                check()
                parts[phrase] = np.asarray(segmenter.mask(image, phrase).convert("L")) > 127
            parts[CARRIED] = np.zeros_like(parts[FIGURE])
            return dict(feet=outfit_base.feet_zone(parts), named=outfit_base.named_parts(parts),
                        body=outfit_base.body_of(parts), hand=parts[HAND], strap=parts.get(STRAP),
                        arm=parts[HAND] | parts[BODY[0]] if strap else None)
        finally:
            self.release_segmenter()

    def legs_as_shown(self, image, legs, still, check=lambda: None):
        """The base `image` with its legs as thick as the original `still` shows them bare (`aigc_engine.leg_fit`), and by how
        much ({} for unchanged); `legs`: what was found in the original. A base whose legs cannot be read stays as drawn."""
        import numpy as np

        from aigc_engine import leg_fit
        from aigc_engine.outfit_zones import FIGURE
        from aigc_engine.pose import Pose, person_box

        def fitted(mask):
            return np.asarray(Image.fromarray(np.uint8(mask) * 255).resize(image.size, Image.NEAREST)) > 127

        # both looked at in the drawing's size: out of a still several times as large the pose model's input loses the lines
        net, still = Pose(POSE_MODEL), still.convert("RGB").resize(image.size, Image.LANCZOS)
        box = person_box(fitted(legs["person"]))
        if box is None:
            return image, {}
        pose = net.closer(still, box)
        if not leg_fit.readable(pose, fitted(legs["skin"] & legs["person"])):
            return image, {}  # nothing to measure by: the finds in the drawing need not be made
        segmenter = self.ensure_segmenter()
        try:
            shown = {}
            for phrase in (FIGURE, leg_fit.SKIN):
                check()
                shown[phrase] = np.asarray(segmenter.mask(image, phrase).convert("L")) > 127
        finally:
            self.release_segmenter()
        box = person_box(shown[FIGURE])
        if box is None:
            return image, {}
        now, drawn = net.closer(image, box), np.asarray(image.convert("RGB"))
        skin = shown[leg_fit.SKIN]
        by = leg_fit.changes(np.asarray(still), fitted(legs["skin"] & legs["person"]), pose, drawn, skin, now)
        if set(by.values()) == {1.0}:
            return image, {}
        return Image.fromarray(leg_fit.reshaped(drawn, skin, now, fitted(legs["hair"]), by)), by

    def people_region(self, image, args, check=lambda: None):
        """Editing people: the region the edit model may draw, what it must keep and what the edit is of
        (`edit_region`), three L of `image`'s size. The people as `args["people"]` gives them or as found; with
        `keep_faces` their faces, glasses, hair and what they wear on the head are found and kept; with `keep_faces`
        false, those of them the instruction does not ask to change (`head_kept`); `args["also"]` is drawn with them."""
        from aigc_engine.edit_region import WORN_PHRASES, below_brow, people_region, worn_on_head

        _segment_model_ready(required=True)
        given = None
        also = None
        try:
            if args["people"] is not True:
                given = ReferenceImage.read(Path(args["people"])).image.convert("L")
            if "also" in args:
                also = ReferenceImage.read(Path(args["also"])).image.convert("L")
        except ValueError as exc:
            raise BadRequest(str(exc)) from exc
        segmenter = self.ensure_segmenter()

        def found(phrase):
            check()
            return segmenter.mask(image, phrase).convert("L")

        face, hair = (True, True) if args.get("keep_faces") else args.get("_head_kept", (False, False))
        parts = {}
        if face or hair:
            faces = found("face")
        if face:
            # Below the brow only when the hair or what is worn on the head changes: a fringe, a brim comes over it.
            parts.update(faces=faces if hair else below_brow(faces, image.size), glasses=found("glasses"))
        if hair:
            parts.update(hair=found("hair"), clothes=found("clothes"))
            parts["worn"] = worn_on_head(image.size, [found(phrase) for phrase in WORN_PHRASES], faces, parts["hair"],
                                         parts["clothes"], None if face else faces)
        check()
        people = segmenter.instances(image, "person")
        try:
            return people_region(image.size, people, given, also=also, **parts)
        except ValueError as exc:
            if parts and not args.get("keep_faces"):
                # The head is all there is of them (a close portrait): kept, nothing would be left to draw.
                args["_head_kept"] = (False, False)
                try:
                    return people_region(image.size, people, given, also=also)
                except ValueError as again:
                    raise BadRequest(str(again)) from again
            raise BadRequest(str(exc)) from exc

    def head_kept(self, path, prompt):
        """(face, hair): which of the face (with glasses) and the hair (with what is worn on the head) an edit by the
        words `prompt` of the picture at `path` keeps as the original's: those the instruction does not ask to change,
        as the edit model's own Qwen3-VL reads it (`edit_region.head_question`). (False, False) without that model:
        nothing is kept that cannot be told. Everything else is let go first, as for `ask`."""
        from aigc_engine.edit_region import head_asked, head_question

        if not prompt.strip() or not qwen_edit.present():
            return False, False
        self.make_room()
        face, hair = head_asked(qwen_edit.ask(path, head_question(prompt.strip()), 40))
        return not face, not hair

    def head_held(self, reference, drawn, kept, check=lambda: None):
        """Where an edit of the whole picture `drawn` (in the original's place) is never taken, the original's pixels
        staying (`edit_region.head_held`): of each person whose head the edit shows where it was, the face with its
        glasses and the hair with what is worn on the head, each as `kept` (`head_kept`) says; L at `drawn`'s size, or
        None (also without the segmentation part). `self.head_applied`: the parts held, for the picture's record."""
        self.head_applied = []
        face, hair = kept
        if not (face or hair) or not _segment_model_ready():
            return None
        from aigc_engine.edit_region import WORN_PHRASES, head_held
        from aigc_engine.paste_back import fit

        segmenter = self.ensure_segmenter()
        size = drawn.size
        original, drawn = fit(reference, size), drawn.convert("RGB")

        def found(image, part):
            check()
            return segmenter.mask(image, part).convert("L").resize(size)

        was = dict(face=found(original, "face"), glasses=found(original, "glasses") if face else None,
                   hair=found(original, "hair"), clothes=found(original, "clothes"),
                   worn=[found(original, phrase) for phrase in WORN_PHRASES] if hair else [])
        now = dict(face=found(drawn, "face"), hair=found(drawn, "hair"), clothes=found(drawn, "clothes"))
        check()
        people = [person.convert("L").resize(size) for person in segmenter.instances(original, "person")]
        held = head_held(size, kept, people, was, now)
        if held is not None:
            self.head_applied = [part for part, on in zip(("face", "hair"), kept) if on]
        return held

    def faces_kept(self, image, regions, check=lambda: None):
        """Local edit: for each of `regions` (L) the faces it does not point at, with their glasses
        (`edit_region.faces_kept`): never drawn, whatever is drawn beside them. Each an L of `image`'s size, or None."""
        from aigc_engine.edit_region import faces_kept

        _segment_model_ready(required=True)
        segmenter = self.ensure_segmenter()
        check()
        faces = segmenter.instances(image, "face")
        check()
        glasses = segmenter.mask(image, "glasses").convert("L")
        return [faces_kept(image.size, region, faces, glasses) for region in regions]

    def qwen_people(self, reference, edited, people=None):
        """Qwen redraws the whole picture, a little shifted and zoomed: the edit moved back into the original's place
        (`align`), and the region to take from it: only the people, as they were and as drawn (a longer dress reaches
        past the old legs), all of them (a plain dress over a flowered shirt changes little at a coarse look); None
        when no person changed. `people`, the people as the user corrected them, stands for the ones found in the
        original; of those found in the edit only what lies near them counts. Without the segmentation part, the edit
        aligned by all of the picture and no region (or around `people`, and them)."""
        from aigc_engine.paste_back import align, fit, ground_matched

        original = fit(reference, edited.size)
        given = people.convert("L").resize(edited.size) if people is not None else None
        self.seen_people = (None, None)
        if not _segment_model_ready():
            if given is None:
                return ground_matched(original, align(original, edited)), None
            before = given
            edited = ground_matched(original, align(original, edited, before))
            people = before
        else:
            segmenter = self.ensure_segmenter()
            before = given if given is not None else segmenter.mask(original, "person")
            edited = ground_matched(original, align(original, edited, before))
            after = segmenter.mask(edited, "person").resize(edited.size)
            if given is not None:
                # Near the people the user marked, and not where the user took something out of those found.
                import cv2
                import numpy as np
                from PIL import Image

                near = max(3, round(0.04 * edited.width)) | 1
                mine = np.asarray(given) > 127
                reach = cv2.dilate(mine.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (near, near))) > 0
                removed = (np.asarray(segmenter.mask(original, "person").convert("L").resize(edited.size)) > 127) & ~mine
                after = ImageChops.darker(after, Image.fromarray(((reach & ~removed) * 255).astype(np.uint8)))
            people = ImageChops.lighter(before, after)
            # the people as they were and the figure the edit drew, for the props kept beside it (`qwen_paste`)
            self.seen_people = (before, after)
        # Only the people the edit changed: passers-by behind, redrawn a little off, stay the original's.
        from aigc_engine.paste_back import changed_parts
        from PIL import Image

        people = changed_parts(people, original, edited)
        return edited, people if people is not None and people.getbbox() else None

    def hair_warnings(self, reference, drawn):
        """`[region_changed("hair", boxes)]` when the edit `drawn` (aligned to `reference`) cut the character's hair short
        (`hair_check.shortened`), else []; [] without the segmentation part."""
        if not _segment_model_ready():
            return []
        import numpy as np
        from aigc_engine import hair_check
        from aigc_engine.paste_back import fit

        segmenter = self.ensure_segmenter()
        original = fit(reference, drawn.size)

        def found(image, part):
            return np.asarray(segmenter.mask(image, part).convert("L").resize(drawn.size)) > 127

        before, after = getattr(self, "seen_people", (None, None))
        figure = None if before is None else np.asarray(before.convert("L").resize(drawn.size)) > 127
        drawn_figure = None if after is None else np.asarray(after.convert("L").resize(drawn.size)) > 127
        hair_o, hair_d = found(original, "hair"), found(drawn.convert("RGB"), "hair")
        self.seen_hair = (hair_o, hair_d, figure, drawn_figure)
        item = hair_check.warning(hair_o, hair_d, figure)
        return [item] if item else []

    def final_hair_warnings(self, picture):
        """The hair warning for the picture the user gets (`picture`, after `reattach_hair`), against the original's
        hair from `hair_warnings`: [] when the hair is back to its extent, the boxes of what is still lost or added
        otherwise."""
        import numpy as np
        from aigc_engine import hair_check

        hair_o, _, figure, _ = self.seen_hair
        size = (hair_o.shape[1], hair_o.shape[0])
        segmenter = self.ensure_segmenter()
        final = np.asarray(segmenter.mask(picture.convert("RGB"), "hair").convert("L").resize(size)) > 127
        item = hair_check.warning(hair_o, final, figure)
        return [item] if item else []

    def reattach_hair(self, reference, drawn, pasted, redraw=None):
        """`pasted` (the paste of the edit `drawn`, aligned to `reference`) with the original's long hair put back
        where the edit cut it short (`hair_restore`): (the picture, the number of Qwen passes). Needs `hair_warnings`
        to have run for this edit, with the people found (`qwen_people`), and found the hair cut. `redraw(picture,
        prompt, weights)`: the held Qwen pass over a crop (`qwen_redraw`) unless a test gives its own."""
        import numpy as np
        from aigc_engine import hair_restore
        from aigc_engine.paste_back import pasted_over

        hair_o, hair_d, figure, drawn_figure = self.seen_hair
        if figure is None or drawn_figure is None:
            return pasted, 0
        original = pasted_over(reference, drawn.size).convert("RGB")
        if original.size != pasted.size:
            original = original.resize(pasted.size, Image.LANCZOS)

        def sized(mask):
            image = Image.fromarray(mask.astype(np.uint8) * 255).resize(pasted.size, Image.BILINEAR)
            return np.asarray(image) > 127

        person_o, person_d = sized(figure), sized(drawn_figure)
        rows = np.flatnonzero(person_o.any(axis=1))
        figure_height = int(rows[-1] - rows[0] + 1) if len(rows) else pasted.height
        return hair_restore.restore(original, pasted.convert("RGB"), sized(hair_o), sized(hair_d), person_o, person_d,
                                    figure_height, redraw or self.qwen_redraw)

    def qwen_redraw(self, picture, prompt, weights):
        """`picture` drawn again by Qwen as `prompt` says, held to it as `weights` say (local edit, `qwen_edit.edit`
        `hold`); the same size."""
        import tempfile

        from aigc_engine import hair_restore

        if getattr(self, "_segmenter_owned", False):
            self.release_segmenter()
        else:
            clear_mlx_cache()
        with tempfile.TemporaryDirectory(prefix="aigc-hair-") as folder:
            first = Path(folder) / "picture.png"
            picture.save(first)
            result = qwen_edit.edit(first, prompt, picture.width, picture.height, hair_restore.SEED, hold=weights)
        return result.image

    def qwen_faces(self, reference, size, drawn=None):
        """The faces, glasses and hair in `reference` as an edit of `size` saw it, and the faces with their glasses alone
        (two L): there a Qwen edit is taken only where it really changed, each face whole or not at all; (None, None)
        without the segmentation part. With the edit `drawn`, the faces are only the part of them it still shows as
        faces (`faces_shown`): what it lays over them (a cap's brim) is its own."""
        if not _segment_model_ready():
            return None, None
        from aigc_engine.paste_back import faces_shown, fit, hands_apart

        segmenter = self.ensure_segmenter()
        import cv2
        import numpy as np
        from PIL import Image

        original = fit(reference, size)

        def found(image, part):
            return np.asarray(segmenter.mask(image, part).convert("L").resize(size)) > 127

        def mask_of(a):
            return Image.fromarray(a.astype(np.uint8) * 255)

        def filled(a):
            # Closed and its holes filled: the lenses, an eye the segmenter missed.
            reach = max(3, round(0.015 * size[0])) | 1
            a = cv2.morphologyEx(a.astype(np.uint8), cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach)))
            outside = np.pad(a, 1, constant_values=0)
            cv2.floodFill(outside, None, (0, 0), 1)
            return Image.fromarray(((a > 0) | (outside[1:-1, 1:-1] == 0)).astype(np.uint8) * 255)

        # Glasses are not part of the face to the segmenter: left out, their rims and the eyes behind would be taken
        # from the edit, drawn a few pixels off.
        faces = found(original, "face") | found(original, "glasses")
        hair = found(original, "hair")
        if not (faces.any() or hair.any()):
            return None, None
        if not faces.any():
            return filled(faces | hair), None
        shown = filled(faces)
        if drawn is not None:
            drawn = drawn.convert("RGB").resize(size) if drawn.size != size else drawn.convert("RGB")
            shown = faces_shown(shown, filled(found(drawn, "face") | found(drawn, "glasses")), original, drawn)
            # A hand held to the face is a part of its own, whole from one source (`hands_apart`), not cut through its
            # knuckles along the face's outline.
            shown, self.seen_hands = hands_apart(shown, mask_of(found(original, "hand")), mask_of(found(drawn, "hand")),
                                                 size)
            return ImageChops.lighter(filled(faces | hair), shown), shown
        return filled(faces | hair), shown

    def original_restored(self, reference, drawn, pasted, faces):
        """`pasted` (the picture a whole new outfit became, as `paste_back` made it of the drawing `drawn`) with the
        original's own pixels back wherever the edit did not really change them (`original_back`): the edit model
        redraws all of the figure softer, a little off in colour and a few pixels aside, hair and everything else it left
        as it was included. Unchanged when the segmentation part is not there."""
        if not _segment_model_ready():
            return pasted
        from aigc_engine.paste_back import fit, original_back, pasted_over

        segmenter = self.ensure_segmenter()
        original = fit(reference, drawn.size)
        hair = segmenter.mask(original, "hair").convert("L").resize(drawn.size)
        clothes = segmenter.mask(original, "clothes").convert("L").resize(drawn.size)
        # The original as `paste_back` pasted onto, so at `pasted`'s size: at its own resolution only when that is
        # wider than the drawing, at the drawing's otherwise (a drawing a pixel or two larger than the original).
        return original_back(pasted_over(reference, drawn.size), pasted, faces, clothes, hair)[0]

    def qwen_paste(self, reference, whole, people=None, rebuilt_only=False, head=(False, False), check=lambda: None):
        """What a Qwen whole-picture edit `whole` becomes over `reference`: (the paste back, the edit moved into the
        original's place, the region taken from it or None). On a flat ground, where the edit drew the people again as a
        whole (a new outfit), all of them are taken as drawn, hair included, except the faces, which stay the
        original's unless the edit really changed them; otherwise hair and faces keep the original's pixels where the
        edit did not change them. `rebuilt_only`: None unless the edit was taken that way (a whole new outfit on the
        original's flat ground). `head` (`head_kept`): the face and the hair the instruction does not ask to change
        stay the original's (`head_held`), except on the original's flat ground with a whole new outfit, where the figure
        is taken whole."""
        from aigc_engine.paste_back import erased_parts, fit, kept_props, paste_back, redrawn_whole, same_ground

        drawn, only = self.qwen_people(reference, whole, people)
        self.warnings = self.hair_warnings(reference, drawn)
        keep = faces = None
        self.seen_hands = None
        redrawn = False
        if only is not None:
            original = fit(reference, drawn.size)
            redrawn = redrawn_whole(only, original, drawn)
            keep, faces = self.qwen_faces(reference, drawn.size, drawn)
            if redrawn and same_ground(original, drawn):
                # All of the picture is taken as drawn but the props the old figure was not (a case, a weapon): what the
                # old figure left beside the new one, hair ends and faint remnants included, is gone, and the props
                # keep the original's own pixels. Then whatever the edit did not really change goes back to the
                # original's (`original_restored`).
                old, figure = getattr(self, "seen_people", (None, None))
                props = kept_props(only, original, drawn, old, figure)
                pasted = paste_back(reference, drawn, None, None, None, as_drawn=Image.new("L", drawn.size, 255),
                                    faces=faces, ring=False, rebuilt=True, props=props, front=figure,
                                    hands=self.seen_hands, old=old, enlarge=enlarged)
                pasted.image = self.original_restored(reference, drawn, pasted.image, faces)
                return pasted, drawn, ImageChops.invert(props)
            if rebuilt_only:
                return None
            if redrawn:
                # A ground of another colour: only the people are taken, and what the edit left out of the figure
                # beyond them (hair ends and ribbons the segmentation did not find).
                keep = None
                only = ImageChops.lighter(only, erased_parts(original, drawn))
        if rebuilt_only:
            return None
        pasted = paste_back(reference, drawn, None, only, only, as_drawn=only, keep=keep, faces=faces, ring=False,
                            rebuilt=redrawn, hands=self.seen_hands, enlarge=enlarged,
                            hold=self.head_held(reference, drawn, head, check))
        if pasted.whole:
            self.head_applied = []
        if only is not None:
            # What stood in front of the people (a railing across a skirt) stays in front of what the edit drew.
            pasted.image = self.front_kept(reference, drawn, pasted.image)
        return pasted, drawn, only

    def front_kept(self, reference, drawn, pasted, ask=None):
        """`pasted` (the paste of the edit `drawn` over `reference`) with the original's own pixels back over what the
        original shows in front of the people where the edit drew them over it (`front_pieces`, `front_back`): a band
        across the person, the person on both sides of it, that the edit's own vision model names as in front of them.
        The model is asked only when there is such a band. `ask(path, question)`: the question, by default to Qwen's
        vision-language part (`qwen_edit.ask`)."""
        before, after = getattr(self, "seen_people", (None, None))
        if before is None or after is None or self.segmenter is None:
            return pasted
        from aigc_engine.paste_back import fit, front_back, front_pieces, pasted_over

        pieces = front_pieces(before.convert("L").resize(drawn.size), after)
        if not pieces.getbbox():
            return pasted
        import tempfile

        reclaim = getattr(self, "_segmenter_owned", False)
        if reclaim:
            self.release_segmenter()
        else:
            clear_mlx_cache()
        original = fit(reference, drawn.size)
        with tempfile.TemporaryDirectory(prefix="aigc-front-") as folder:
            path = Path(folder) / "picture.png"
            original.save(path)
            answer = (ask or qwen_edit.ask)(path, texts.get("frontQuestion"))
        names = front_names(answer)
        if not names:
            return pasted
        segmenter = self.ensure_segmenter() if reclaim else self.segmenter
        objects = Image.new("L", drawn.size, 0)
        for name in names:
            objects = ImageChops.lighter(objects, segmenter.mask(original, name).convert("L").resize(drawn.size))
        full = pasted_over(reference, drawn.size)
        return front_back(full, pasted.convert("RGB"), pieces, objects)

    def follow_paste(self, reference, whole):
        """What a MOSS whole-picture edit `whole` of a character on a flat colour becomes over `reference`. One rule for
        either editor: a figure redrawn as a whole (a whole new outfit) is taken whole, the way a Qwen one is
        (`qwen_paste`): the whole new figure with the original's props and nothing of the old one beside it, as block
        by block leaves old fragments (a shoulder frill, a bent knee) next to the new clothes. Otherwise only what
        changed is taken, moved into place along the original's outlines (`follow_back`); so too when the
        segmentation part is not there."""
        if _segment_model_ready():
            # Not moved along the original's outlines (`follow_aligned`): the old clothes' folds and hems are no outline
            # of the new ones, and following them bends a knee, a sock top, a boot; the shift is read from what is
            # still there (`align`, in `qwen_people`).
            taken = self.qwen_paste(reference, ground_matched(fit(reference, whole.size), whole), None,
                                    rebuilt_only=True)
            if taken is not None:
                return taken[0]
        return follow_back(reference, whole)

    def select(self, args):
        """Click selection: three masks around the clicked points, small to large. With `pin` (a marker): what the one
        point means
        as the whole item (`scope` "thing") and as the whole person ("person"), each only when something is found there."""
        _segment_model_ready(required=True)
        try:
            path = Path(args["path"])
            source = ReferenceImage.read(path)
            stat = path.stat()
        except (ValueError, OSError) as exc:
            raise BadRequest(str(exc)) from exc
        width, height = source.image.size
        if not all(0 <= x < width and 0 <= y < height for x, y, _ in args["points"]):
            raise BadRequest("Expected points inside the picture.")
        segmenter = self.ensure_segmenter()
        if self.selection is None or self.selection.segmenter is not segmenter:
            from aigc_engine.segment import Selection

            self.selection = Selection(segmenter)
        import numpy as np

        found = self.selection.masks(source.image, (str(path), stat.st_mtime_ns, stat.st_size), args["points"])
        if args.get("pin"):
            from aigc_engine.edit_region import person_at, thing_at

            point, people = args["points"][0][:2], segmenter.instances(source.image, "person")
            found = [(scope, mask) for scope, mask in (
                ("thing", thing_at(point, found, people)), ("person", person_at(point, people))) if mask is not None]
        directory = Path(args["output_dir"])
        directory.mkdir(parents=True, exist_ok=True)
        created = self.now()
        masks = []
        for first, second in found:
            mask = second if args.get("pin") else first
            metadata = dict(version="select", reference=source.metadata(), width=mask.width, height=mask.height,
                            created=created.isoformat())
            saved = save_png(mask, directory, created, metadata)
            share = np.count_nonzero(np.asarray(mask)) / (mask.width * mask.height)
            masks.append(dict(path=str(saved), share=round(share, 4),
                              **(dict(scope=first) if args.get("pin") else dict(score=round(second, 3)))))
        return dict(masks=masks)

    def cancel(self, target):
        if self.current and self.current.cmd in JOB_COMMANDS and self.current.id == target:
            self.current.cancellation.set()
            return
        for request in self.pending:
            if request.cmd in JOB_COMMANDS and request.id == target:
                self.pending.remove(request)
                self.emit("cancelled", id=target)
                return
        raise BadRequest("No job has that id.")

    def close_input(self):
        with self.condition:
            self.input_closed = True
            self.condition.notify_all()

    def run(self):
        try:
            while True:
                with self.condition:
                    # With a model lock, wake up every `yield_interval` s while idle to see whether to let go of it.
                    woken = self.condition.wait_for(lambda: self.current or self.stopping or self.input_closed,
                                                    self.yield_interval if self.model_lock is not None else None)
                    if woken and (self.stopping or self.current is None):
                        return
                    request = self.current
                if not woken:
                    self.yield_to_waiter()
                    continue

                terminal = failed = None
                try:
                    request.check_cancelled()
                    # The request's own words for the engine's sentences, gone with it.
                    with texts.overriding(request.args.get("texts")):
                        terminal = self.execute(request)
                except Cancelled:
                    terminal = ("cancelled", {})
                except BadRequest as exc:
                    terminal = ("error", {"type": "bad_request", "message": str(exc)})
                except (Exception, SystemExit) as exc:
                    failed, message = engine_error(exc)
                    terminal = ("error", {"type": failed, "message": message})
                # Out here the error, and with it every tensor of the failed job, is gone.
                broken = self.recover(failed) if failed else None
                if broken:
                    self.give_up(request, *broken)
                    return
                self.release_model_lock_if_idle()

                with self.condition:
                    if request.cancellation.is_set():
                        terminal = ("cancelled", {})
                    if terminal:
                        event, fields = terminal
                        self.emit(event, id=request.id, **fields)
                    self.current = self.pending.popleft() if self.pending else None
        finally:
            self.unload()
            self.release_model_lock_if_idle()

    def recover(self, failed):
        """After a job failed with an error of type `failed`: without memory, everything is let go of, so that the next
        job starts as the first did. Returns (type, message) when this process cannot go on, else None."""
        try:
            if backends.card_lost():
                log_phase("card_lost")
                return "no_device", "The graphics card stopped answering. The engine has closed."
            if failed == "oom":
                self.unload()
        except Exception:
            log_phase("not_freed")
            return failed, "The engine could not let go of its models after a failed job. It has closed."
        return None

    def give_up(self, request, kind, message):
        """The failed job and those waiting get the error, and the process ends: the client starts a new one."""
        with self.condition:
            if request.cancellation.is_set():
                self.emit("cancelled", id=request.id)
            else:
                self.emit("error", id=request.id, type=kind, message=message)
            for waiting in self.pending:
                self.emit("error", id=waiting.id, type=kind, message=message)
            self.pending.clear()
            self.current = None
            self.stopping = True
            self.exit(3)

    def release_outpainter(self):
        outpainter, self.outpainter = self.outpainter, None
        if outpainter is not None:
            close = getattr(outpainter, "close", None)
            if close is not None:
                close()
            del outpainter
            clear_mlx_cache()
            log_phase("outpaint_released")

    def release_segmenter(self):
        had = self.segmenter is not None or self.selection is not None
        close = getattr(self.segmenter, "close", None)
        if close is not None:
            close()
        self.segmenter = None
        self.selection = None
        self._segmenter_owned = False
        clear_mlx_cache()
        empty_torch_cache()
        if had:
            log_phase("sam3_released")

    def make_room(self):
        """Before another model comes the one in memory goes. On a PC the models share the card by themselves and stay
        there as far as they fit (`pytorch.residency`)."""
        if not backends.on_torch():
            self.unload()

    def unload(self):
        """Lets go of everything."""
        had = (self.loaded is not None or self.segmenter is not None or self.outpainter is not None
               or self.filler is not None or backends.holding())
        self.filler = None
        self.bust = None
        self.release_outpainter()
        if self.loaded is not None:
            self.loaded = None
            self.backend.unload()
        self.release_segmenter()
        backends.let_go()
        clear_mlx_cache()
        empty_torch_cache()
        if had:
            log_phase("unloaded")

    def take_model_lock(self, request):
        """Before anything is loaded: waits for the model lock, saying `waiting` while it is busy and `resumed` once it
        is free; a cancel ends it."""
        if self.model_lock is None:
            return
        waited = []

        def on_wait(seconds):
            waited.append(seconds)
            self.emit("waiting", id=request.id, seconds=round(seconds, 1))

        taken = self.model_lock.acquire(
            cancelled=request.cancellation.is_set,
            on_wait=on_wait)
        if not taken:
            raise Cancelled()
        if waited:  # finding the zones comes before `loading` and can take minutes: the job no longer waits
            self.emit("resumed", id=request.id)

    def release_model_lock_if_idle(self):
        """The lock is held while a model is loaded, not longer: after a job, an unload and at exit."""
        if self.model_lock is None:
            return
        with self.residency:
            if (self.loaded is None and self.segmenter is None and self.filler is None
                    and self.outpainter is None and not backends.holding()):
                self.model_lock.release()

    def yield_to_waiter(self):
        """An idle worker that holds the model lock lets go of it, models included, when another process waits for it.
        Never while a job runs or is queued (the caller is the job loop, between jobs; the queue is checked again), and
        never for an inherited lock."""
        lock = self.model_lock
        if lock is None or not lock.owned or not lock.waiter_present():
            return
        with self.condition:
            if self.current is not None or self.pending:
                return
        with self.residency:
            if not lock.owned:
                return
            try:
                self.unload()
            except Exception:  # idle: the client finds the engine gone and starts it again
                log_phase("not_freed")
                self.exit(3)
                return
            lock.release()
        self.emit("unloaded", reason="yielded")

    def execute(self, request):
        if request.cmd == "unload":
            self.unload()
            return "unloaded", {}
        if request.cmd in LOCKED_COMMANDS:
            backends.need_card()
        outpaint_job = self.prepare_outpaint(request.args) if request.cmd == "outpaint" else None
        if request.cmd in LOCKED_COMMANDS:
            self.take_model_lock(request)
        if request.cmd == "outpaint":
            self.outpaint(request, *outpaint_job)
            return "done", {}
        # Memory holds one model: what another job loads goes after the outpaint pipeline.
        self.release_outpainter()
        if request.cmd == "segment":
            return "segmented", self.segment(request.args)
        if request.cmd == "ask":
            return "answered", self.ask(request.args)
        if request.cmd == "select":
            return "selected", self.select(request.args)
        if request.cmd == "smaller":
            return "reshaped", self.smaller(request.args)
        args = request.args
        edit_lora = None
        if "reference" in args:
            source = args["reference"]
            try:
                reference = ReferenceImage.read(Path(source["path"]))
            except ValueError as exc:
                raise BadRequest(str(exc)) from exc
            for extra in source.get("extra", ()):
                try:
                    ReferenceImage.read(Path(extra))
                except ValueError as exc:
                    raise BadRequest(str(exc)) from exc
            start_image = None
            if "start_image" in args:
                try:
                    start_image = ReferenceImage.read(Path(args["start_image"]))
                except ValueError as exc:
                    raise BadRequest(str(exc)) from exc
            if _absolute_path(args.get("let_go")):
                try:
                    let_go = ReferenceImage.read(Path(args["let_go"])).image.convert("L")
                except ValueError as exc:
                    raise BadRequest(str(exc)) from exc
                if let_go.size != reference.image.size:
                    raise BadRequest("The let_go picture is not of the reference's size.")
                if let_go.getbbox() is None:
                    raise BadRequest("The let_go picture lets nothing go.")
                request.args["_let_go"] = let_go
            if "change" in args:
                from aigc_engine.pose_change import has_ground

                _segment_model_ready(required=True)
                if not POSE_MODEL.is_file():
                    raise ModelMissing()
                if not has_ground(reference.image):
                    raise BadRequest("A change by parts needs a figure on a flat ground.")
                request.args["_change"] = {}
                for name in set(CHANGE_MASKS) & set(args["change"]):
                    try:
                        mask = ReferenceImage.read(Path(args["change"][name])).image.convert("L")
                    except ValueError as exc:
                        raise BadRequest(str(exc)) from exc
                    if mask.size != reference.image.size:
                        raise BadRequest(f"The picture {name} of a change by parts is not of the reference's size.")
                    request.args["_change"][name] = mask
            strength = args.get("image_strength", 1.0)
            qwen = "edit_model" in args  # Qwen-Image-2.1-Turbo instead of MOSS's edit LoRA
            inpaint = "inpaint" in args
            outfit, draw, feet = source.get("outfit"), None, None
            if outfit is not None and outfit.get("make") == "base":
                reference = self.outfit_base(request, reference, source)
            elif outfit is not None and "base" in outfit:
                from aigc_engine.outfit_base import outfit_instruction

                try:
                    draw = ReferenceImage.read(Path(outfit["base"]))
                    feet = ReferenceImage.read(Path(outfit["feet"])).image.convert("L") if "feet" in outfit else None
                except ValueError as exc:
                    raise BadRequest(str(exc)) from exc
                if feet is not None and feet.size != reference.image.size:
                    raise BadRequest("The outfit's feet are not of the reference's size.")
                if draw.image.size != reference.image.size:
                    # the base is one whole drawing by Qwen at its own size: nothing of the original is pasted into it
                    draw = ReferenceImage.from_image(draw.image.resize(reference.image.size, Image.LANCZOS), "outfit-base.png")
                args["prompt"] = outfit_instruction(args["prompt"], outfit.get("build", "auto"), outfit.get("strap", False))
            if not qwen and not inpaint:
                edit_lora = resolve_edit_lora(source["edit_lora"])
                if "edit_scale" in source:
                    # A variant of another scale is another model to load.
                    edit_lora = replace(edit_lora, default_scale=float(source["edit_scale"]))
                if EDIT_FORMATS[edit_lora.edit_format][1] and strength > 0 and not VISION_WEIGHTS.is_file():
                    raise ModelMissing()
        if "edit_model" in args:
            variant = qwen_edit_variant()
        else:
            # Redraw selection (moss_inpaint) draws without guidance, which expects the step LoRA.
            accel = True if "inpaint" in args else args.get("accel", True)
            variant = model_variant(args["model"], args["quality"], request.loras, edit_lora, accel)
        if "reference" in args:
            width, height = reference.megapixel_size
            # The edit LoRA's own steps go with the 4-step LoRA; the 8-step tier (`quality`) draws its 8.
            steps = (args.get("steps") if edit_lora is None
                     else args.get("steps") or (8 if args.get("quality") is True else edit_lora.steps))
            cfg = None if qwen else args.get("cfg") if inpaint else args.get("cfg", edit_lora.cfg)
            shift = args.get("shift") if edit_lora is None else args.get("shift", edit_lora.shift)
            request.args = dict(
                args, width=args.get("width") or width, height=args.get("height") or height,
                steps=steps, cfg=cfg, negative="",
                _edit=ReferenceEdit(reference, strength, shift,
                                    tuple(source["weights"]) if "weights" in source else None,
                                    start_image, args.get("redraw_from", 0), _read_zones(source.get("zones"))),
            )
            if draw is not None:
                request.args["_edit"].draw = draw
                if feet is not None:
                    request.args["_edit"].zones = ReferenceZones(hidden=feet)
            elif "outfit" in source and not qwen:
                # One model in memory at a time: another model goes before the segmenter comes, the segmenter before
                # this request's model is loaded.
                if self.loaded is not None and self.loaded != variant:
                    self.make_room()
                try:
                    request.args["_edit"].zones = self.outfit_zones(reference.image, source["outfit"], request.check_cancelled)
                finally:
                    self.release_segmenter()
                    log_phase("zones_done")
            if "paste_people" in args:
                try:
                    request.args["_paste_people"] = ReferenceImage.read(Path(args["paste_people"])).image.convert("L")
                except ValueError as exc:
                    raise BadRequest(str(exc)) from exc
            if (("people" in args and not args.get("keep_faces"))
                    or (args.get("paste_back") is True and not {"paste_follow", "refine"} & set(args)
                        and _segment_model_ready())):
                # An edit of people by words, or of the whole picture: what of the head the words do not ask to change.
                if "people" in args:
                    _segment_model_ready(required=True)
                request.check_cancelled()
                request.args["_head_kept"] = self.head_kept(source["path"], args["prompt"])
            if ("local" in args or "people" in args) and self.loaded is not None and self.loaded != variant:
                self.make_room()
            # What is drawn, decided before drawing: (region, what to keep, what of the region the edit is of or None
            # for all of it, its own instruction or None for the request's), one after another.
            if "local" in args or "people" in args:
                try:
                    regions = []
                    if "local" in args:
                        several = isinstance(args["local"], list)
                        trigger = f"{edit_lora.trigger}. " if not qwen and edit_lora.trigger else ""
                        given = args["local"] if several else [dict(mask=args["local"], prompt=None)]
                        try:
                            masks = [ReferenceImage.read(Path(item["mask"])).image.convert("L") for item in given]
                        except ValueError as exc:
                            raise BadRequest(str(exc)) from exc
                        if any(mask.point(lambda v: 255 if v > 127 else 0).getbbox() is None for mask in masks):
                            raise BadRequest("The local region is empty.")
                        kept = self.faces_kept(reference.image, masks, request.check_cancelled)
                        regions = [(mask, keep, None, trigger + item["prompt"] if several else None)
                                   for mask, keep, item in zip(masks, kept, given)]
                    elif "people" in args:
                        regions = [(*self.people_region(reference.image, request.args, request.check_cancelled), None)]
                    from aigc_engine.local_edit import plan

                    # Each drawn in a box around it, at the size that box is worked at; the picture's own size and the
                    # request's do not matter. Qwen redraws all of the box it is let go, a little differently, and is
                    # eased back to the picture towards the box's cut edges (`local_edit.eased`).
                    by_qwen = args.get("edit_model") == "qwen"

                    def planned(region, keep, core):
                        # `box`: another box than the one around the region (redraw in a larger box); `image`: the
                        # picture as it is by then.
                        return lambda image=reference.image, box=None: plan(
                            image, region, multiple=32 if by_qwen else 16, keep=keep,
                            carry="local" in args, core=core,
                            ease=by_qwen, box=box)

                    plans = [planned(region, keep, core) for region, keep, core, _ in regions]
                    try:
                        request.args["_regions"] = [(again(), prompt) for again, (*_, prompt) in zip(plans, regions)]
                    except ValueError as exc:
                        raise BadRequest(str(exc)) from exc
                    if args.get("regrow"):
                        request.args["_regrow"] = plans
                    request.args.update(zip(("width", "height"), request.args["_regions"][0][0].size))
                finally:
                    self.release_segmenter()
            if inpaint:
                given = args["inpaint"] if isinstance(args["inpaint"], list) else [dict(mask=args["inpaint"], prompt=None)]
                try:
                    drawn = [(ReferenceImage.read(Path(item["mask"])).image.convert("L"), item["prompt"])
                             for item in given]
                except ValueError as exc:
                    raise BadRequest(str(exc)) from exc
                if any(mask.point(lambda v: 255 if v > 127 else 0).getbbox() is None for mask, _ in drawn):
                    raise BadRequest("The inpaint region is empty.")
                request.args["_inpaint"] = drawn
            elif not qwen and edit_lora.trigger:
                request.args["prompt"] = f"{edit_lora.trigger}. {args['prompt']}"
            if args.get("refine"):
                request.args["refine"] = [
                    dict(
                        box=[float(v) for v in region["box"]],
                        prompt=(f"{edit_lora.trigger}. {region['prompt']}"
                                if edit_lora and edit_lora.trigger else region["prompt"]),
                    )
                    for region in args["refine"]
                ]
        request.check_cancelled()
        if request.cmd == "load" or self.loaded != variant:
            self.ensure_loaded(request, variant)
        if request.cmd == "generate":
            try:
                self.generate(request, variant)
            finally:
                # The worker may keep the last Request alive while waiting for stdin.
                if "_edit" in request.args:
                    request.args["_edit"].conditioning = None
                    clear_mlx_cache()
            return "done", {}
        return None

    def prepare_outpaint(self, args):
        """What an outpaint job needs, checked before the model lock is asked for: the picture read, the two weights
        parts there. BadRequest for a picture that cannot be read, ModelMissing for a part that is not there."""
        try:
            source = ReferenceImage.read(Path(args["image"]))
        except ValueError as exc:
            raise BadRequest(str(exc)) from exc
        klein, lora = outpaint.weights(args.get("klein_dir"), args.get("lora_path"))
        if klein is None or lora is None:
            raise ModelMissing()
        return source, klein, lora

    def outpaint(self, request, source, klein, lora):
        """Fills the green of `source` (FLUX.2 klein with the outpaint LoRA), one picture; events as a one-image
        generate: loading, loaded, started, progress, image."""
        args = request.args
        scale = float(args["lora_scale"]) if args.get("lora_scale") is not None else outpaint.LORA_SCALE
        steps = args["steps"] if args.get("steps") is not None else outpaint.STEPS
        seed = outpaint.SEED if "seed" not in args else (
            random.randrange(10**9) if args["seed"] is None else args["seed"])
        size = outpaint.grid_size(source.image.size)
        width, height = args.get("width") or size[0], args.get("height") or size[1]
        prompt = args.get("prompt") or texts.get("outpaint")
        key = (str(klein), str(lora), scale)
        fields = dict(id=request.id, model="outpaint", version=outpaint.VERSION)
        request.check_cancelled()
        self.emit("loading", **fields)
        start = perf_counter()
        if self.outpainter is None or self.outpainter.key != key:
            # Another model, or this one with other settings, goes first.
            self.release_outpainter()
            self.make_room()
            try:
                self.outpainter = self.outpainter_class(klein, lora, scale)
            except FileNotFoundError as exc:
                self.release_outpainter()
                raise ModelMissing() from exc
            except (Exception, SystemExit):
                self.release_outpainter()
                raise
        log_phase("loaded", model="outpaint", version=outpaint.VERSION)
        self.emit("loaded", seconds=perf_counter() - start, **fields)
        request.check_cancelled()
        self.emit("started", id=request.id, count=1)
        start = perf_counter()
        step_seconds = 0.0
        measured = 0

        def progress(step, total, duration):
            nonlocal step_seconds, measured
            step_seconds += duration
            measured += 1
            self.emit("progress", id=request.id, index=1, count=1, step=step, steps=total,
                      elapsed=perf_counter() - start, eta=(total - step) * step_seconds / measured,
                      **process_memory())
            request.check_cancelled()

        try:
            image = self.outpainter.render(args["image"], width, height, prompt, steps, seed, progress,
                                           request.check_cancelled)
        except Cancelled:
            raise
        except BaseException:
            # A failed draw (out of memory most likely) leaves no half-used pipeline in memory.
            self.release_outpainter()
            raise
        log_phase("generated", model="outpaint", version=outpaint.VERSION)
        request.check_cancelled()
        created = self.now()
        seconds = perf_counter() - start
        details = dict(seed=seed, seconds=seconds, width=image.width, height=image.height, steps=steps,
                       model="outpaint", version=outpaint.VERSION, lora_scale=scale, reference=source.metadata())
        kept = args.get("keep_prompt", True)
        metadata = dict(details, prompt=prompt if kept else None, negative=None, cfg=outpaint.GUIDANCE,
                        created=created.isoformat())
        if "output" in args:
            path = Path(args["output"])
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(f".{path.name}.{os.getpid()}.part")
            partial.unlink(missing_ok=True)
            save_png_to(image, partial, metadata)
            os.replace(partial, path)
        else:
            directory = Path(args["output_dir"])
            directory.mkdir(parents=True, exist_ok=True)
            path = save_png(image, directory, created, metadata)
        with self.condition:
            if request.cancellation.is_set():
                path.unlink(missing_ok=True)
                raise Cancelled()
            self.emit("image", id=request.id, index=1, path=str(path), **details)

    def ensure_loaded(self, request, variant):
        fields = dict(id=request.id, model=variant.model, version=variant.version)
        self.emit("loading", **fields)
        start = perf_counter()
        if self.loaded != variant:
            self.make_room()
            if self.loaded is not None:  # a PC: only what this one replaces
                self.loaded = None
                self.backend.unload()
            try:
                self.backend.load(variant)
            except (Exception, SystemExit):
                self.backend.unload()
                raise
            self.loaded = variant
        log_phase("loaded", model=variant.model, version=variant.version)
        self.emit("loaded", seconds=perf_counter() - start, **fields)

    def generate(self, request, variant):
        request.check_cancelled()
        args = request.args
        directory = Path(args["output_dir"])
        directory.mkdir(parents=True, exist_ok=True)
        image_count = args["count"]
        self.emit("started", id=request.id, count=image_count)
        for index in range(1, image_count + 1):
            seed = random.randrange(10**9) if args["seed"] is None else args["seed"] + index - 1
            self.generate_image(request, variant, directory, index, image_count, seed)

    def generate_image(self, request, variant, directory, index, image_count, seed):
        start = perf_counter()
        step_seconds = 0.0
        measured_steps = 0

        args = request.args
        # Regions drawn one after another count as one picture of that many times the steps.
        parts = len(args.get("_regions", [None]))
        part = 1
        # Redraw in a larger box: regions drawn once more in a larger box, each one more drawing's steps; `again` while
        # one is drawn.
        regrown, again = 0, False

        def progress(step, steps, duration):
            nonlocal step_seconds, measured_steps
            step_seconds += duration
            measured_steps += 1
            step, steps = (part - 1 + regrown) * steps + step, (parts + regrown) * steps
            remaining = steps - step + (image_count - index) * steps
            self.emit("progress", id=request.id, index=index, count=image_count, step=step, steps=steps,
                      elapsed=perf_counter() - start, eta=remaining * step_seconds / measured_steps,
                      **(dict(part=part, parts=parts) if parts > 1 else {}), **(dict(regrow=True) if again else {}),
                      **process_memory())
            request.check_cancelled()

        qwen = variant.base == QWEN_EDIT_BASE
        # A Qwen edit of the people the user marked is drawn in a box around them by itself, at as many pixels as the
        # whole request would be drawn at (`qwen_edit.base`), and stitched back: they get more of its resolution.
        crop = None
        if qwen and args.get("paste_back") is True:
            region = args.get("_paste_people")
            if region is not None:
                crop = crop_box(region, args["_edit"].reference.image.size)
        crop_dir = None
        if crop is not None:
            import tempfile

            crop_dir = tempfile.TemporaryDirectory(prefix="aigc-qwen-crop-")
            crop_image = args["_edit"].reference.image.crop(crop)
            crop_path = Path(crop_dir.name) / "crop.png"
            crop_image.save(crop_path)
            side = qwen_edit.base(args["width"], args["height"])
            scale = min(1.0, math.sqrt(side * side / (crop_image.width * crop_image.height)))
            args = dict(args, reference=dict(args["reference"], path=str(crop_path)),
                        width=max(256, round(crop_image.width * scale / 16) * 16),
                        height=max(256, round(crop_image.height * scale / 16) * 16))

        def render(attempt_seed):
            request.check_cancelled()
            return self.backend.generate(variant, args, attempt_seed, progress, request.check_cancelled)

        try:
            if "_regions" in args:
                from aigc_engine.local_edit import over, stitch

                # The box around each region is what the model is given and what it draws; put back into the
                # picture, which the next region is drawn on.
                whole, edit = args, args["_edit"]
                picture = edit.reference.image
                def held(local, prompt):
                    drawn = dict(whole, width=local.size[0], height=local.size[1], _hold=local,
                                 _edit=ReferenceEdit(ReferenceImage.from_image(local.crop if qwen else local.seen),
                                                     edit.image_strength, edit.shift, edit.ref_weights, None,
                                                     edit.redraw_from))
                    if prompt is not None:
                        drawn["prompt"] = prompt
                    return drawn

                for part, (local, prompt) in enumerate(whole["_regions"], 1):
                    local = local if part == 1 else over(local, picture)
                    args = held(local, prompt)
                    result, seed = self.render_checked(request, render, seed, index)
                    if "_regrow" in whole:
                        from aigc_engine.local_edit import grown, reached

                        # Redraw in a larger box: the drawing ran into a cut edge of its box, where it is eased out:
                        # what was asked for is larger than the box. Drawn once more, in the box grown towards that
                        # edge.
                        edges = reached(local, result.image, picture.size)
                        if any(edges):
                            try:
                                local = whole["_regrow"][part - 1](picture, grown(local.box, edges, picture.size))
                            except ValueError:
                                pass  # nothing of the larger box to draw: the first drawing stands
                            else:
                                regrown, again = regrown + 1, True
                                args = held(local, prompt)
                                result, seed = self.render_checked(request, render, seed, index)
                                again = False
                    picture = stitch(picture, result.image, local, result.let_go)
                result.image = picture
                if regrown:
                    result.regrown = regrown
            elif "change" in args:
                whole = args

                def draw(number, count, another=False, **asked):
                    nonlocal args, part, parts, seed
                    args, part, parts = dict(whole, **asked), number, count
                    drawing, used = self.render_checked(request, render, seed + 1000 * another, index)
                    if number == 1:   # a place drawn anew after a NaN comes out the same from the recorded seed
                        seed = used
                    return drawing

                result = self.changed(request, draw)
            else:
                result, seed = self.render_checked(request, render, seed, index)
        finally:
            if crop_dir is not None:
                crop_dir.cleanup()
        if index == image_count and "_edit" in request.args:
            request.args["_edit"].conditioning = None
            clear_mlx_cache()
        self.finish_image(request, variant, directory, index, result, seed, start, crop)

    def changed(self, request, draw):
        """The reference with the parts of its figure changed that `change` names (`aigc_engine.figure_change`). `draw(number,
        count, another, **asked)` makes one drawing, number `number` of `count`, with those fields changed in the request, and
        from another seed when `another`. The result is the first drawing's, its picture the reference as changed; `.change`
        holds what else is known of it (`figure_change.Changed`)."""
        import numpy as np
        import tempfile

        from aigc_engine import figure_change, pose_change
        from aigc_engine.pose import Pose

        still, joints, drawings = request.args["_edit"].reference.image, Pose(POSE_MODEL), []

        def found(image, phrases):
            segmenter, masks = self.ensure_segmenter(), {}
            for phrase in phrases:
                request.check_cancelled()
                masks[phrase] = np.asarray(segmenter.mask(image, phrase).convert("L")) > 127
            return masks

        def figure(image):
            box = pose_change.figure_box(np.asarray(image))
            return None if box is None else joints.closer(image, box)

        with tempfile.TemporaryDirectory(prefix="aigc-change-") as folder:
            def file(picture):
                path = Path(folder) / f"{len(list(Path(folder).iterdir()))}.png"
                picture.save(path)
                return str(path)

            def drawn(number, count, prompt, picture, weights=None, extra=(), size=None, another=False):
                asked = dict(prompt=prompt)
                if picture is not still:
                    asked["reference"] = dict(path=file(picture), **(dict(extra=[file(each) for each in extra]) if extra else {}))
                if weights is not None:
                    asked.update(width=weights.width, height=weights.height, let_go=True, _let_go=weights)
                elif size is not None:
                    asked.update(width=size[0], height=size[1])
                drawings.append(draw(number, count, another, **asked))
                return drawings[-1].image

            asked, masks = request.args["change"], request.args["_change"]
            words = {part: asked[part] for part in CHANGE_PARTS if part in asked}
            tools = figure_change.Tools(drawn, found, self.release_segmenter, figure)
            if "whole" in asked:
                change = figure_change.portrait(still, words, tools, asked.get("body", ""))
            else:
                change = figure_change.change(still, words, tools, body=asked.get("body", ""),
                                              **{name: np.asarray(mask) > 127 for name, mask in masks.items()})
        result = drawings[0]
        result.image, result.change = change.image, change
        return result

    def render_checked(self, request, render, seed, index):
        for attempt in range(MAX_NAN_RETRIES + 1):
            result, has_nan = detect_nan(render, seed)
            request.check_cancelled()
            if not has_nan:
                break
            if attempt == MAX_NAN_RETRIES:
                raise RuntimeError("NaN retry limit reached.")
            self.emit("retry", id=request.id, index=index, reason="nan", old_seed=seed, new_seed=seed + 1000)
            seed += 1000
        return result, seed

    def finish_image(self, request, variant, directory, index, result, seed, start, crop=None):
        files = []
        try:
            if request.args.get("paste_back"):
                whole = result.image
                # A Qwen drawing finer than the request (`qwen_edit.edit`), handed to paste-back as drawn: it is scaled
                # only once, onto the original.
                drawn = getattr(result, "drawn", None)
                source = request.args["_edit"].reference.image
                people = request.args.get("_paste_people")
                reference = source
                if crop is not None:
                    # Drawn in `crop` alone: pasted back there, the people cut to it.
                    reference = source.crop(crop)
                    people = people and people.convert("L").resize(source.size).crop(crop)
                qwen = variant.base == QWEN_EDIT_BASE
                head = request.args.get("_head_kept", (False, False))
                self.head_applied = []
                self.warnings = []
                self.hair_reattached = None
                if request.args.get("paste_follow"):
                    pasted = self.follow_paste(reference, whole)
                elif qwen:
                    # Qwen redraws all of the picture, softer and with faces a little changed. The people are taken
                    # whole as drawn (a plain dress over a flowered shirt changes little at a coarse look), except their
                    # faces and hair, which keep the original's pixels unless the edit really changed them.
                    pasted, aligned, _ = self.qwen_paste(reference, whole if drawn is None else drawn, people,
                                                         head=head, check=request.check_cancelled)
                    if any(w.get("part") == "hair" for w in self.warnings) and getattr(self, "seen_hair", None) is not None:
                        # Qwen took her long hair away with the old clothes: the original's hair goes back.
                        pasted.image, passes = self.reattach_hair(reference, aligned, pasted.image)
                        self.hair_reattached = passes
                        # the warning describes the picture the user gets: the hair as put back, not as Qwen drew it
                        self.warnings = self.final_hair_warnings(pasted.image)
                else:
                    # MOSS keeps to the people the user marked.
                    pasted = paste_back(reference, whole, None, None, people.resize(whole.size) if people is not None else None,
                                        hold=self.head_held(reference, whole, head, request.check_cancelled))
                    if pasted.whole:
                        self.head_applied = []
                if crop is not None:
                    # Back where the model saw it: the middle of the box, in the drawn picture's shape.
                    left, top, right, bottom = seen_box(reference.size, whole.size)
                    at = (crop[0] + left, crop[1] + top)
                    image = source.copy()
                    image.paste(pasted.image.resize((right - left, bottom - top), Image.LANCZOS)
                                if pasted.image.size != (right - left, bottom - top) else pasted.image, at)
                    share = (right - left) * (bottom - top) / (source.width * source.height)
                    whole_image = source.copy()
                    whole_image.paste(whole.resize((right - left, bottom - top), Image.LANCZOS), at)
                    result.image, whole = image, whole_image
                    pasted_back = dict(changed=round(pasted.changed * share, 4), whole=False)
                else:
                    result.image = pasted.image
                    pasted_back = dict(changed=round(pasted.changed, 4), whole=pasted.whole)
            else:
                pasted_back = None
                if request.args.get("full_size") and crop is None:
                    # The whole drawing at the original's resolution: the finer drawing when there is one, scaled once.
                    source = request.args["_edit"].reference.image
                    left, top, right, bottom = seen_box(source.size, result.image.size)
                    drawn = getattr(result, "drawn", None)
                    result.image = enlarged(result.image if drawn is None else drawn, (right - left, bottom - top))
                    # What the model kept (a head, a prop) back on the reference's own place: it draws the whole a little
                    # zoomed and shifted, and a client that lays the reference's parts over the drawing needs them to meet.
                    result.image = settled(source.crop((left, top, right, bottom)), result.image)
            shown = None
            if (dressed := request.args.get("_outfit_base")) is not None:
                # What the base shows, and the strap it was drawn without back on it before anything is drawn from it.
                from aigc_engine.outfit_base import strap_back, strap_rest, strap_shown

                if dressed["legs"] is not None:
                    result.image, dressed["fitted"] = self.legs_as_shown(result.image, dressed["legs"], dressed["still"],
                                                                         request.check_cancelled)
                if dressed["grown"] is not None:
                    result.image = self.grown_back(result.image, dressed, seed, request.check_cancelled)
                shown = self.base_finds(result.image.resize(dressed["picture"].size, Image.LANCZOS),
                                        request.check_cancelled, strap=dressed["carried"] is not None)
                rest = strap_rest(result.image, dressed["still"], dressed["carried"], shown["strap"], shown["hand"], shown["body"])
                dressed["strap"] = strap_shown(rest, dressed["near"], shown["arm"])
                for strap, before in (("carried", "hand"), ("near", "arm"), ("far", "body")):
                    result.image = strap_back(result.image, dressed["still"], dressed[strap], shown[before])
            created = self.now()
            width, height = result.image.size
            details = dict(seed=seed, seconds=perf_counter() - start, width=width, height=height,
                           steps=result.steps, model=variant.model, version=variant.version)
            if variant.loras:
                details["loras"] = [dict(name=name, scale=scale) for name, scale in variant.loras]
            if variant.edit_lora:
                details.update(reference=request.args["_edit"].reference.metadata(), edit_lora=variant.edit_lora.name)
            elif variant.base == QWEN_EDIT_BASE:
                details.update(reference=request.args["_edit"].reference.metadata(), edit_model=request.args["edit_model"])
            elif "_inpaint" in request.args:
                details.update(reference=request.args["_edit"].reference.metadata(), inpaint=True)
                if len(request.args["_inpaint"]) > 1:
                    details["regions"] = len(request.args["_inpaint"])
            if "let_go" in request.args:
                details["let_go"] = True
            if "change" in request.args:
                details["change"] = result.change.told
            if "people" in request.args:
                details.update(people=True, keep_faces=bool(request.args.get("keep_faces")))
            elif "_regions" in request.args:
                details["local"] = True
                if len(request.args["_regions"]) > 1:
                    details["regions"] = len(request.args["_regions"])
                if getattr(result, "regrown", 0):
                    details["regrown"] = result.regrown
            # What of the head the instruction was read as not asking to change, and that kept the original's pixels.
            head_kept = (self.head_applied if pasted_back is not None else
                         [part for part, kept in zip(("face", "hair"), request.args.get("_head_kept", ())) if kept])
            if head_kept:
                details["head_kept"] = list(head_kept)
            if getattr(result, "refine", None):
                details["refine"] = result.refine
            if pasted_back is not None:
                details["paste_back"] = pasted_back
                if getattr(self, "warnings", None) and variant.base == QWEN_EDIT_BASE:
                    # What the App can tell the user about this image (`hair_check`): the edit cut the hair short.
                    details["warnings"] = list(self.warnings)
                    if getattr(self, "hair_reattached", None) is not None:
                        details["hair_reattached"] = True
            # `keep_prompt: false`: none of the request's words in any file (the `.whole.png` takes these too).
            kept = request.args.get("keep_prompt", True)
            metadata = dict(details, prompt=request.args["prompt"] if kept else None,
                            negative=result.negative_prompt if kept and variant.uses_cfg else None,
                            cfg=result.guidance, created=created.isoformat())
            path = save_png(result.image, directory, created, metadata)
            files = [path]
            if pasted_back is not None:
                # The edit as the model drew it, so "replace the whole picture" can be chosen later without drawing it again.
                whole_path = path.with_name(f"{path.stem}.whole.png")
                try:
                    save_png_to(whole, whole_path, dict({key: value for key, value in metadata.items() if key != "head_kept"},
                                                        paste_back=None, width=whole.width, height=whole.height))
                except Exception:
                    path.unlink(missing_ok=True)
                    raise
                files.append(whole_path)
                details["paste_back"] = dict(pasted_back, whole_path=str(whole_path))
            for name in ("over", "tint", "before") if "change" in request.args else ():
                picture = getattr(result.change, name)
                if picture is None:
                    continue
                beside = path.with_name(f"{path.stem}.{name}.png")
                try:
                    picture.save(beside)
                except Exception:
                    for written in files:
                        written.unlink(missing_ok=True)
                    raise
                files.append(beside)
                details["change"] = dict(details["change"], **{name: str(beside)})
            base = request.args.get("_outfit_base")
            if base is not None:
                details["outfit_base"] = dict(build=base["build"])
                if base["start"] is not None:
                    details["outfit_base"]["measured"] = True
                if base.get("fitted"):
                    details["outfit_base"]["legs"] = {part: round(level, 3) for part, level in base["fitted"].items()}
                # The feet as the base has them: Qwen draws the whole picture anew, so they are not where the original's were.
                drawn = result.image.resize(base["picture"].size, Image.LANCZOS)
                base["feet"], named, person = shown["feet"], shown["named"], shown["body"]
                # `own`: the original's head, hair and props, for a caller that puts its own pixels back there, with
                # what the drawing took off marked;
                # `carried`: the strap a held thing hangs from, which the caller lays back whatever is drawn there;
                # `strap`: the rest of it, over the body, which only this drawing shows, for the caller to lay over what is
                # drawn from it.
                masks = {name: base.get(name) for name in ("feet", "own", "carried", "strap")}
                if masks["own"] is not None:
                    import numpy as np

                    from aigc_engine.outfit_base import own_after

                    # a collar found as hair in the original is none in the drawing
                    certain = base["props"] | base["named"] & named
                    if base["carried"] is not None:  # the strap is laid back by itself
                        person = person | (np.asarray(base["carried"]) > 127)
                    masks["own"] = own_after(masks["own"], certain, base["still"], drawn, person)
                for name, mask in masks.items():
                    if mask is None:
                        continue
                    mask_path = path.with_name(f"{path.stem}.{name}.png")
                    try:
                        mask.save(mask_path)
                    except Exception:
                        for saved in (path, *files):
                            Path(saved).unlink(missing_ok=True)
                        raise
                    files.append(mask_path)
                    details["outfit_base"][name] = str(mask_path)
        finally:
            if getattr(self, "_segmenter_owned", False):
                self.release_segmenter()
            self.seen_people = None
            self.seen_hair = None
            self.seen_hands = None
        log_phase("image_done", model=variant.model, version=variant.version)
        with self.condition:
            if request.cancellation.is_set():
                for file in files:
                    file.unlink(missing_ok=True)
                raise Cancelled()
            self.emit("image", id=request.id, index=index, path=str(path), **details)


def serve(source, output, backend, model_lock=None):
    def write_event(event):
        print(json.dumps(event), file=output, flush=True)

    worker = Worker(backend, write_event, model_lock=model_lock)
    try:
        mflux_version = version("mflux")
    except PackageNotFoundError:
        mflux_version = None
    worker.emit("ready", engine_version=ENGINE_VERSION, mflux_version=mflux_version, python_version=platform.python_version(),
                protocol_version=PROTOCOL_VERSION, capabilities=[*COMMANDS, *FEATURES], **backends.hardware())

    def read_requests():
        try:
            for line in source:
                if not worker.receive(line):
                    break
        finally:
            worker.close_input()

    reader = Thread(target=read_requests, name="engine stdin", daemon=True)
    reader.start()
    worker.run()
    reader.join()


def main():
    # Keep a dedicated descriptor for JSON Lines. Libraries and native code may
    # print arbitrary diagnostics that include user input.
    # Requests too: on Windows a command that inherited the pipe this process reads from would not even start.
    with (os.fdopen(os.dup(sys.stdin.fileno()), "rb") as source,
          os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", newline="\n") as output,
          os.fdopen(os.dup(sys.stderr.fileno()), "w", encoding="utf-8", newline="\n") as diagnostics,
          open(os.devnull, "r+b", buffering=0) as quiet):
        for stream in (sys.stdin, sys.stdout, sys.stderr):
            os.dup2(quiet.fileno(), stream.fileno())
        # Only the engine's LoRA conversion, its memory diagnostics and, on a PC, what it says about the graphics card use
        # the original stderr.
        handler = logging.StreamHandler(diagnostics)
        for name, level in (("loras", logging.NOTSET), ("memory", logging.INFO), ("pytorch", logging.INFO)):
            logger = logging.getLogger(f"aigc_engine.{name}")
            logger.setLevel(level)
            logger.addHandler(handler)
            logger.propagate = False
        serve(source, output, backends.image_backend(), ModelLock())


if __name__ == "__main__":
    main()
