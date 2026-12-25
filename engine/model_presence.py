"""Which model files are on disk, and downloading the missing ones. Run with the engine venv.

  python model_presence.py status [--engine-dir DIR] [--parts FILE]
  python model_presence.py download [--engine-dir DIR] [--stop-with-stdin] [--parts FILE] PART...

`status` prints one JSON object with every model's parts. `download` fetches parts one after another into
`models/.download/<part>/` and renames each finished part into place, so `models/` never holds a half-written part.
It prints JSON lines: `{"part", "done", "total"}` about once a second, then `{"part", "ok": true}` or
`{"part", "ok": false, "error"}`. SIGTERM stops the download and removes its staging folder. On Windows, where a process
cannot be asked to stop, `--stop-with-stdin` does the same when the caller closes this one's standard input (or ends).

A part with `archive_url` (a release zip, SHA-256 pinned) is fetched by `fetch` instead of `hf`, and only the
members its files name are unpacked.

`--parts FILE` adds a client's own LoRA parts, in group `moss`, to the built-in ones (the format is in
design/engine-protocol.md, `parse_parts` checks it). The file is only read.

Tests point `MODEL_PRESENCE_HF` at a fake `hf`, and shorten `MODEL_PRESENCE_POLL`, `MODEL_PRESENCE_RETRY_DELAY`
and `MODEL_PRESENCE_ATTEMPTS`.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISREG

# Run as a script (`python -I`) the script's folder is not on the path: put it there for the shared layout.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from aigc_engine import paths, system  # noqa: E402

ENGINE_DIR = Path(__file__).resolve().parent
LOCK_NAME = "versions.lock.json"
ATTEMPTS = int(os.environ.get("MODEL_PRESENCE_ATTEMPTS", "10"))
MOSS_ARCHIVE = "mossloras/moss-image-lora-archive"
MOSS_ARCHIVE_REVISION = "a26592b8cc2f84760089dbfb70f9677d21efae48"
VISION_SOURCE = "text_encoders/qwen3.5_9b_int8_convrot.safetensors"
VISION_SOURCE_BYTES = 9_748_121_532
CROWN_SIDECAR = ('{"kind": "edit", "edit_format": "ai-toolkit", "trigger": "crown_anime2real, A2R", '
                 '"default_scale": 0.95, "steps": 29, "cfg": 3.3, "shift": 5.0}\n')
# Camera angle control: the depth control LoRA at 0.6 on the 4-step LoRA, 4 steps, CFG 1.
DEPTH_SIDECAR = ('{"kind": "edit", "edit_format": "ai-toolkit", "trigger": null, "default_scale": 0.6, '
                 '"step_lora": true, "steps": 4, "cfg": 1.0}\n')
# Instruction edit: the instruction edit LoRA (MOSS-Image-Edit-HQ v5, 512 px vision) on the 4-step LoRA, 4 steps, CFG 1. Measured: it
# keeps the face and the framing and does what it is told, where Moss-Image-Edit redrew the person.
EDIT_HQ_SIDECAR = ('{"kind": "edit", "edit_format": "ai-toolkit (512 px vision)", "trigger": null, "default_scale": 1.0, '
                   '"step_lora": true, "steps": 4, "cfg": 1.0}\n')


@dataclass(frozen=True)
class File:
    dest: str  # relative to the engine directory
    size: int  # used when the lock does not list the file
    source: str | None = None  # path inside the repository; None: written here, with `content`
    content: str = ""
    sha256: str = ""  # checked before installing, where given


@dataclass(frozen=True)
class Part:
    id: str
    model: str
    label: str
    repo: str
    revision: str
    component: str  # name in versions.lock.json
    target: str = ""  # a whole repository lands in this folder
    files: tuple[File, ...] = ()  # else these files land where `dest` says
    download_bytes: int | None = None
    vision: bool = False
    # A release asset (a GitHub release, a project's own download host) instead of a Hugging Face repository: the zip at `archive_url` (https, SHA-256 and size
    # pinned) is fetched whole into the staging folder, and only the members named by the files' `source` are unpacked.
    archive_url: str = ""
    archive_sha256: str = ""
    archive_bytes: int = 0


PARTS = (
    Part("moss/main", "moss", "Main model", "mflux-community/moss-image-sft-mflux-q8",
         "c7c9f94ad909beee13d70a9358ed961e86aa35c9", "moss", target="models/q8"),
    Part("moss/turbo4", "moss", "4-step speed-up", "akhaliq/MOSS-Image-SFT-4-steps",
         "2ded95c37a029360245926fe72e475e30039bbfb", "moss-turbo4",
         files=(File("models/turbo4/lora.safetensors", 1_189_176_752, "lora.safetensors"),)),
    Part("moss/dmd8", "moss", "8-step high quality", "lodestones/MOSS-Image-SFT-8-steps-dmd",
         "f95df83b5e90ae91ea412434b3f9b7f1c8c6314f", "moss-dmd8",
         files=(File("models/dmd8/lora_latest.safetensors", 1_189_176_800, "lora_latest.safetensors"),)),
    Part("moss/vision", "moss", "Reference picture vision", "Comfy-Org/MOSS-Image",
         "2929efe3cdd506c0a430bcfca70a9a8d805cc095", "moss-vision",
         files=(File("models/q8-vision/model.safetensors", 912_053_632, VISION_SOURCE),),
         download_bytes=VISION_SOURCE_BYTES, vision=True),
    Part("moss/crown", "moss", "Anime to photo", "S3ckn11g0r/CROWN-MOSS-Image-Edit-Anime2Real-1to1",
         "34a3835ffaa3ceb1eebe2916b0450b432d6f41b6", "lora/crown_anime2real_v1_r64",
         files=(File("models/loras/crown_anime2real_v1_r64.safetensors", 297_361_136,
                     "CROWN_MOSS_Image_Edit_Anime2Real_1to1_V1_r64.safetensors"),
                File("models/loras/crown_anime2real_v1_r64.json", len(CROWN_SIDECAR.encode()), content=CROWN_SIDECAR))),
    Part("moss/depth", "moss", "Camera angle control", "thedeoxen/MOSS-Image-depth-control-lora",
         "a955f9662e967736e15edd528c19b2dd79a18b61", "lora/moss_depth_camera",
         files=(File("models/loras/moss_depth_camera.safetensors", 290_254_336,
                     "moss_image_sft_depth_control_lora.safetensors"),
                File("models/loras/moss_depth_camera.json", len(DEPTH_SIDECAR.encode()), content=DEPTH_SIDECAR))),
    Part("moss/edit-hq", "moss", "Instruction edit", "akhaliq/MOSS-Image-Edit-HQ",
         "ee1493ba577437e70b88bc4499b85cc7aa4594ca", "lora/moss_edit_hq",
         files=(File("models/loras/moss_edit_hq.safetensors", 495_514_936, "weights/armV5/armV5.safetensors"),
                File("models/loras/moss_edit_hq.json", len(EDIT_HQ_SIDECAR.encode()), content=EDIT_HQ_SIDECAR))),
    Part("moss/realism", "moss", "Realism boost", MOSS_ARCHIVE, MOSS_ARCHIVE_REVISION, "lora/Moss-RealismEnhancer-V1",
         files=(File("models/loras/Moss-RealismEnhancer-V1.safetensors", 72_608_464,
                     "2026-10-27/MOSS-Image/3023438_Moss--Realism-Enhancer/3433342/"
                     "Moss-RealismEnhancer-V1.safetensors"),)),
    Part("moss/skin", "moss", "Skin tone", MOSS_ARCHIVE, MOSS_ARCHIVE_REVISION, "lora/MOSS_skin-tone_slider",
         files=(File("models/loras/MOSS_skin-tone_slider.safetensors", 12_442_032,
                     "2026-11-17/MOSS-Image/3056430_MOSS-skin-tone_slider/3476947/"
                     "MOSS_skin-tone_slider.safetensors"),)),
    # Picture editing's body sliders: style LoRAs whose scale (-2 to 2) moves one measure. Waist and hips are LoKr.
    Part("moss/body-weight", "moss", "Body weight slider", MOSS_ARCHIVE, MOSS_ARCHIVE_REVISION, "lora/moss_body_weight",
         files=(File("models/loras/moss_body_weight.safetensors", 18_196_304,
                     "2026-10-19/MOSS-Image/3009566_Moss-Weight-Slider/3415231/"
                     "weight_slider_moss_v5_100.safetensors"),)),
    Part("moss/body-breast", "moss", "Bust slider", MOSS_ARCHIVE, MOSS_ARCHIVE_REVISION, "lora/moss_body_breast",
         files=(File("models/loras/moss_body_breast.safetensors", 37_269_136,
                     "2026-10-22/MOSS-Image/3011309_Breast-Size-Slider--MOSS/3422994/"
                     "breast_size_slider-moss-v1.safetensors"),)),
    Part("moss/body-waist", "moss", "Waist slider", MOSS_ARCHIVE, MOSS_ARCHIVE_REVISION, "lora/moss_body_waist",
         files=(File("models/loras/moss_body_waist.safetensors", 36_423_204,
                     "2026-10-19/MOSS-Image/2777139_Waist-slider----MOSS--Krea-2/3415839/"
                     "waist_slider_moss_NW.safetensors"),)),
    Part("moss/body-hips", "moss", "Hip slider", MOSS_ARCHIVE, MOSS_ARCHIVE_REVISION, "lora/moss_body_hips",
         files=(File("models/loras/moss_body_hips.safetensors", 12_169_024,
                     "2026-10-19/MOSS-Image/3010764_Bottom-slider--Ass-hips-thighs-----MOSS/3416806/"
                     "ass_hips_slider_moss_NW.safetensors"),)),
    # The lines' weight (a scale below 0 draws them thinner).
    Part("moss/boldline", "moss", "Line weight", MOSS_ARCHIVE, MOSS_ARCHIVE_REVISION, "lora/moss_boldline",
         files=(File("models/loras/moss_boldline.safetensors", 148_720_768,
                     "2026-10-25/MOSS-Image/3020444_moss_boldline-v1.0/3429429/moss_boldline-v10.safetensors"),)),
    # Picture editing's segmentation by words (the person, clothes, skin): SAM 3, 8-bit MLX.
    Part("moss/segment", "moss", "Person segmentation", "mlx-community/sam3-8bit",
         "bcd63fddcd2082f3841c7f25dc67a1bcb9e95dcf", "sam3",
         files=tuple(File(f"models/sam3/{name}", size, name) for name, size in (
             ("config.json", 31_702), ("model.safetensors", 1_038_135_905), ("model.safetensors.index.json", 302_575),
             ("processor_config.json", 436), ("special_tokens_map.json", 588), ("tokenizer.json", 3_642_073),
             ("tokenizer_config.json", 322), ("vocab.json", 862_328)))),
    # Outfit change's body outline (`aigc_engine/pose.py`): RTMPose-l body7 384x288 (Apache-2.0, MMPose), the ONNX export. The
    # zip holds the export's other files too; only the model is unpacked.
    Part("moss/pose", "moss", "Body outline", "open-mmlab/mmpose", "rtmposev1", "pose-rtmpose-l",
         files=(File("models/pose/rtmpose-l.onnx", 111_117_190,
                     "20230831/rtmpose_onnx/rtmpose-l_simcc-body7_pt-body7_420e-384x288-3f5a1437_20230504/end2end.onnx"),),
         archive_url=("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                      "rtmpose-l_simcc-body7_pt-body7_420e-384x288-3f5a1437_20230504.zip"),
         archive_sha256="fed40dcfafdbadaebaa9681569f6594220313bd90f29d8ff039256076745f349",
         archive_bytes=103_712_404, download_bytes=103_712_404),
    # Picture editing's background fill where a shorter person stood: Big-LaMa (Apache-2.0), a safetensors copy.
    Part("moss/fill", "moss", "Background fill", "AEmotionStudio/lama-inpainting", "d194c0932b1b022f0e34b9e574dc25e24db27c27",
         "lama", files=(File("models/lama/big-lama.safetensors", 204_348_820, "big-lama.safetensors"),)),
    # Picture editing's other edit model: Qwen-Image-2.1-Turbo (Qwen Research License), 8 steps, transformer and text encoder at
    # 8 bits. Slower than MOSS, follows the words better (measured).
    Part("qwen/edit", "moss", "Qwen edit", "mflux-community/qwen-image-2-1-turbo-mflux-q8",
         "1995ec1590115ef6d27c9e8b3930afa6412a5fb2", "qwen21-edit",
         files=tuple(File(f"models/qwen21-edit/{name}", size, name) for name, size in (
             ("manifest.json", 78), ("model_index.json", 578),
             ("processor/chat_template.jinja", 5_292), ("processor/preprocessor_config.json", 478),
             ("processor/tokenizer.json", 11_422_650), ("processor/tokenizer_config.json", 733),
             ("scheduler/scheduler_config.json", 486),
             *((f"text_encoder/{i}.safetensors", size) for i, size in enumerate((
                 2_140_925_053, 2_103_643_466, 2_103_643_635, 2_143_616_610, 951_295_054))),
             ("text_encoder/config.json", 1_541), ("text_encoder/model.safetensors.index.json", 95_963),
             *((f"transformer/{i}.safetensors", size) for i, size in enumerate((
                 2_131_022_045, 2_139_124_213, 2_139_124_255, 1_246_003_507))),
             ("transformer/config.json", 369), ("transformer/model.safetensors.index.json", 48_913),
             ("vae/0.safetensors", 675_508_216), ("vae/config.json", 2_171),
             ("vae/model.safetensors.index.json", 15_902)))),
    # Picture editing's enlarging of a Qwen drawing onto a larger original (`aigc_engine/upscale.py`): waifu2x swin_unet v3, "art"
    # 2x (MIT, nunif). The release asset is a zip of every nunif v3 art model; only scale2x.pth is unpacked.
    Part("qwen/upscale", "moss", "Upscaler", "nagadomi/nunif", "0.0.0", "waifu2x-swin-unet-v3",
         files=(File("models/waifu2x-swin-unet-v3/art/scale2x.pth", 14_522_119,
                     "pretrained_models/swin_unet_v3/art/scale2x.pth"),),
         archive_url=("https://github.com/nagadomi/nunif/releases/download/0.0.0/"
                      "waifu2x_pretrained_models_swin_unet_v3_art_20260816.zip"),
         archive_sha256="d623590525e4438b92d8cc0404ff58c427ab79b79c4b02de12ce132e6d89e82e",
         archive_bytes=115_825_363, download_bytes=115_825_363),
    # Outpaint: FLUX.2 klein 4B (diffusers checkpoint, bf16) with fal's outpaint LoRA
    # (`aigc_engine/outpaint.py` checks the same set of files).
    Part("outpaint/klein", "outpaint", "FLUX.2 klein", "black-forest-labs/FLUX.2-klein-4B",
         "e7b7dc27f91deacad38e78976d1f2b499d76a294", "outpaint-klein",
         files=tuple(File(f"models/outpaint/klein/{name}", size, name) for name, size in (
             ("model_index.json", 446), ("scheduler/scheduler_config.json", 486),
             ("text_encoder/config.json", 1_536), ("text_encoder/generation_config.json", 214),
             ("text_encoder/model-00001-of-00002.safetensors", 4_967_215_360),
             ("text_encoder/model-00002-of-00002.safetensors", 3_077_766_632),
             ("text_encoder/model.safetensors.index.json", 32_855),
             ("tokenizer/added_tokens.json", 707), ("tokenizer/chat_template.jinja", 4_168),
             ("tokenizer/merges.txt", 1_671_853), ("tokenizer/special_tokens_map.json", 613),
             ("tokenizer/tokenizer.json", 11_422_654), ("tokenizer/tokenizer_config.json", 5_404),
             ("tokenizer/vocab.json", 2_776_833), ("transformer/config.json", 541),
             ("transformer/diffusion_pytorch_model.safetensors", 7_751_109_744), ("vae/config.json", 821),
             ("vae/diffusion_pytorch_model.safetensors", 168_120_878)))),
    Part("outpaint/lora", "outpaint", "Outpaint LoRA", "fal/flux-2-klein-4B-outpaint-lora",
         "b11770ac6a3cf9325dcf81742c12b1c4e257880f", "outpaint-lora",
         files=(File("models/outpaint/lora/flux-outpaint-lora.safetensors", 76_039_072,
                     "flux-outpaint-lora.safetensors"),)),
    # Cut-out: anime-seg's character matte (isnet, ONNX). Nothing in the engine runs it yet; the part is here so a
    # client can download it with the rest.
    Part("matte/anime-seg", "matte", "Cut-out", "skytnt/anime-seg", "493cb60893f47441b26ec4fb9a306bce9e342982",
         "matte-anime-seg", files=(File("models/matte/isnetis.onnx", 176_069_933, "isnetis.onnx"),)),
    Part("zit/main", "zit", "Main model", "mflux-community/z-image-turbo-mflux-q8",
         "4ccff28917346aa9daae49cd3c477cf5260a242c", "zit", target="models/zit-q8"),
    Part("anima/main", "anima", "Standard", "mflux-community/anima-turbo-mflux-q8",
         "02978337f7bd0b32d5e0ce6c189b79300fe81ff2", "anima-turbo", target="models/anima-turbo-q8"),
    Part("anima/aesthetic", "anima", "High quality", "mflux-community/anima-aesthetic-mflux-q8",
         "bcc608bfb661932193afd82f38d96039db74aa78", "anima-aesthetic", target="models/anima-aesthetic-q8"),
)
MODELS = ("moss", "zit", "anima", "outpaint", "matte")
BY_ID = {part.id: part for part in PARTS}


# MARK: a client's own parts

PARTS_FILE_BYTES = 64 * 1024
MOST_PARTS, MOST_FILES = 20, 4
PART_ID = re.compile(r"moss/[a-z0-9-]{1,40}")
REPOSITORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
REVISION = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
RESERVED = frozenset('<>:"/\\|?*[')  # Windows' own, and what `hf download` reads as a pattern
DEVICES = frozenset(("con", "prn", "aux", "nul", "conin$", "conout$",
                     *(f"{port}{number}" for port in ("com", "lpt") for number in "0123456789¹²³")))


class BadParts(Exception):
    pass


def safe_segment(name: str) -> bool:
    """One name of a path, safe on every system: nothing hidden, no `..`, no separator, reserved or device name."""
    return (0 < len(name) <= 200 and name.isprintable() and not RESERVED & set(name) and ".." not in name
            and name[0] not in ".- " and name[-1] not in ". "
            and name.split(".")[0].rstrip(" ").casefold() not in DEVICES)


def _object(value, keys: tuple[str, ...], where: str) -> dict:
    if not isinstance(value, dict) or set(value) != set(keys):
        raise BadParts(f"{where} must be an object with exactly {', '.join(keys)}")
    return value


def _matching(value, pattern: re.Pattern, where: str) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise BadParts(f"{where} is not valid")
    return value


def _parse_file(value, where: str) -> File:
    entry = _object(value, ("path", "size", "name", "sha256"), where)
    path, size, name = entry["path"], entry["size"], entry["name"]
    folder, _, leaf = path.rpartition("/") if isinstance(path, str) else ("", "", "")
    if folder != "models/loras" or not safe_segment(leaf) or not leaf.endswith(".safetensors"):
        raise BadParts(f"{where}.path must be models/loras/<file>.safetensors with a safe file name")
    if type(size) is not int or size <= 0:
        raise BadParts(f"{where}.size must be a positive integer")
    if not isinstance(name, str) or len(name) > 512 or not all(map(safe_segment, name.split("/"))):
        raise BadParts(f"{where}.name must be a relative path in the repository")
    return File(path, size, name, sha256=_matching(entry["sha256"], SHA256, f"{where}.sha256"))


def _no_repeats(pairs):
    if len({key for key, _ in pairs}) != len(pairs):
        raise BadParts("a key is repeated")
    return dict(pairs)


def parse_parts(data: bytes) -> tuple[Part, ...]:
    """The parts a client's JSON file names. Anything unexpected raises BadParts: nothing is taken in part."""
    if len(data) > PARTS_FILE_BYTES:
        raise BadParts(f"larger than {PARTS_FILE_BYTES} bytes")
    try:
        document = json.loads(data.decode("utf-8"), object_pairs_hook=_no_repeats)
    except (ValueError, RecursionError):
        raise BadParts("not UTF-8 JSON")
    top = _object(document, ("version", "parts"), "the file")
    if type(top["version"]) is not int or top["version"] != 1:
        raise BadParts("version must be 1")
    if not isinstance(top["parts"], list) or len(top["parts"]) > MOST_PARTS:
        raise BadParts(f"parts must be a list of at most {MOST_PARTS}")
    ids = {part.id for part in PARTS}
    # Compared without case: the usual Mac and Windows disks tell no two such names apart.
    taken = {file.dest.casefold() for part in PARTS for file in part.files}
    parts = []
    for index, value in enumerate(top["parts"]):
        where = f"parts[{index}]"
        entry = _object(value, ("id", "label", "repo", "revision", "files"), where)
        part_id = _matching(entry["id"], PART_ID, f"{where}.id")
        if part_id in ids:
            raise BadParts(f"{where}.id {part_id} is built in or given twice")
        ids.add(part_id)
        label = entry["label"]
        if not isinstance(label, str) or not label.strip() or len(label) > 100 or not label.isprintable():
            raise BadParts(f"{where}.label must be a short line of text")
        repo = _matching(entry["repo"], REPOSITORY, f"{where}.repo")
        if ".." in repo:
            raise BadParts(f"{where}.repo is not valid")
        revision = _matching(entry["revision"], REVISION, f"{where}.revision")
        if not isinstance(entry["files"], list) or not 1 <= len(entry["files"]) <= MOST_FILES:
            raise BadParts(f"{where}.files must be a list of 1 to {MOST_FILES}")
        files = tuple(_parse_file(each, f"{where}.files[{number}]") for number, each in enumerate(entry["files"]))
        for file in files:
            if file.dest.casefold() in taken:
                raise BadParts(f"{where}: {file.dest} belongs to another part or is given twice")
            taken.add(file.dest.casefold())
        if len({file.source for file in files}) != len(files):
            raise BadParts(f"{where}: a name is given twice")
        parts.append(Part(part_id, "moss", label, repo, revision, component="", files=files))
    return tuple(parts)


def read_parts(path: Path) -> tuple[Part, ...]:
    try:
        if not S_ISREG(path.stat().st_mode):  # a pipe would be waited for
            raise BadParts("not a file")
        with open(path, "rb") as file:
            data = file.read(PARTS_FILE_BYTES + 1)
    except (OSError, ValueError):
        raise BadParts("cannot be read")
    return parse_parts(data)


# MARK: status

def read_lock(engine_dir: Path) -> dict:
    try:
        return json.loads((engine_dir / LOCK_NAME).read_text(encoding="utf-8")).get("components", {})
    except (OSError, ValueError):
        return {}


def expected_files(part: Part, lock: dict) -> list[tuple[str, int]]:
    """(path relative to the engine directory, size) of everything the part is made of."""
    component = lock.get(part.component, {})
    listed = {name: entry["size"] for name, entry in (component.get("files") or {}).items()}
    if part.target:
        return [(f"{part.target}/{name}", size) for name, size in sorted(listed.items())]
    base = component.get("path")

    def size_of(file):
        # The lock names a file by its place inside the component's folder, else by its file name.
        inside = file.dest.removeprefix(base + "/") if base else Path(file.dest).name
        return listed.get(inside, listed.get(Path(file.dest).name, file.size))

    return [(file.dest, size_of(file)) for file in part.files]


def download_bytes(part: Part, lock: dict) -> int:
    if part.download_bytes is not None:
        return part.download_bytes
    sizes = dict(expected_files(part, lock))
    return sum(sizes[file.dest] for file in part.files if file.source) if part.files else sum(sizes.values())


def lstat_size(path: Path) -> int | None:
    """The size of a regular file; None for anything else, a symbolic link too (the loaders refuse those)."""
    try:
        info = path.lstat()
    except OSError:
        return None
    return info.st_size if S_ISREG(info.st_mode) else None


def inspect(part: Part, engine_dir: Path, lock: dict) -> dict:
    """Sizes only (no hashing), so this returns at once. A part without a file list is not present."""
    expected = expected_files(part, lock)
    on_disk, complete = 0, bool(expected)
    for relative, size in expected:
        actual = lstat_size(engine_dir / relative)
        if actual is None:
            complete = False
            continue
        on_disk += actual
        complete = complete and actual == size
    return {"id": part.id, "label": part.label, "present": complete, "bytes": on_disk,
            "download_bytes": download_bytes(part, lock)}


def status(engine_dir: Path, lock_dir: Path | None = None, extra: tuple[Part, ...] = ()) -> dict:
    """`lock_dir`: where versions.lock.json is read from when it is not `engine_dir` (the code, not the data)."""
    lock = read_lock(lock_dir or engine_dir)
    return {"models": [{"model": model, "parts": [inspect(part, engine_dir, lock) for part in PARTS + extra
                                                  if part.model == model]} for model in MODELS]}


# MARK: download

class Cancelled(Exception):
    pass


class Run:
    """SIGTERM only sets `cancelled`; whoever holds the child and the staging folder stops and cleans up."""
    cancelled = False
    signum = signal.SIGTERM
    child: subprocess.Popen | None = None
    progress = None  # called about once a second while a child runs


def emit(**event):
    print(json.dumps(event, ensure_ascii=False), flush=True)


def on_terminate(signum, frame):
    Run.cancelled = True
    Run.signum = signum


def stop_with_stdin():
    try:
        while os.read(0, 1 << 10):  # nothing is said there: only its end counts
            pass
    except OSError:
        pass  # a broken pipe is an end as well
    Run.cancelled = True


def check_cancelled():
    if Run.cancelled:
        raise Cancelled()


def wait_a_while(seconds: float):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        check_cancelled()
        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))


def folder_size(folder: Path) -> int:
    total = 0
    for root, _, names in os.walk(folder):
        for name in names:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


def stop_child(child: subprocess.Popen):
    if child.poll() is not None:
        return
    if system.WINDOWS:
        system.end(child)  # `hf.exe` only starts the program that has the files open
    else:
        child.terminate()
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


def run_child(command: list[str], env: dict) -> tuple[int, str]:
    """Runs a command to its end, stopping it (and raising Cancelled) as soon as a cancel is recorded.
    Returns its exit code and the tail of its output."""
    poll = float(os.environ.get("MODEL_PRESENCE_POLL", "1"))
    with tempfile.TemporaryFile() as log:
        # In this process's own group on the Mac; on Windows without a console window.
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env,
                                 **(system.APART if system.WINDOWS else {}))
        Run.child = child
        try:
            next_tick = time.monotonic() + poll
            while child.poll() is None:
                check_cancelled()
                time.sleep(0.05)
                if time.monotonic() >= next_tick:
                    next_tick += poll
                    if Run.progress:
                        Run.progress()
            check_cancelled()
        finally:
            stop_child(child)
            Run.child = None
        log.seek(0)
        return child.returncode, log.read()[-400:].decode("utf-8", "replace").strip()


def hf_command(engine_dir: Path) -> str:
    name = "hf.exe" if system.WINDOWS else "hf"
    for candidate in (os.environ.get("MODEL_PRESENCE_HF"), str(Path(sys.executable).parent / name),
                      str((ENGINE_DIR / paths.VENV_PYTHON).parent / name)):
        if candidate and Path(candidate).is_file():
            return candidate
    return shutil.which("hf") or "hf"


def run_hf(part: Part, sources: list[str], staging: Path, engine_dir: Path):
    """`hf download` with retries; each attempt resumes what the earlier ones left in the staging folder."""
    delay = float(os.environ.get("MODEL_PRESENCE_RETRY_DELAY", "15"))
    env = dict(os.environ, HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_TELEMETRY="1")
    env.setdefault("HF_HOME", str(paths.hf_home(engine_dir)))
    command = [hf_command(engine_dir), "download", part.repo, *sources, "--revision", part.revision,
               "--local-dir", str(staging), "--max-workers", "2"]
    tail = ""
    for attempt in range(ATTEMPTS):
        code, tail = run_child(command, env)
        if code == 0:
            return
        if attempt < ATTEMPTS - 1:
            wait_a_while(delay)
    raise RuntimeError(f"hf download failed: {tail}")


def extract_vision(source: Path, destination: Path):
    """Runs tools_vision_extract.py as a child, so a cancel can stop it."""
    code, tail = run_child([sys.executable, str(ENGINE_DIR / "tools_vision_extract.py"), str(source), "--output",
                            str(destination)], dict(os.environ))
    if code != 0:
        raise RuntimeError(f"vision extraction failed: {tail}")


# MARK: staging and installing

def remove_tree(path: Path):
    """Deletes a folder, or just the link when it is one: never what a link points to."""
    if path.is_symlink():
        path.unlink(missing_ok=True)
    else:
        shutil.rmtree(path, ignore_errors=True)


def new_staging_root(engine_dir: Path) -> Path:
    """An empty `models/.download`. A link or a file in its place is refused, never followed."""
    root = paths.staging_dir(engine_dir)
    if root.is_symlink() or (root.exists() and not root.is_dir()):
        raise RuntimeError(f"{root} is a link or a file, not a folder")
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    return root


def new_staging(root: Path, part: Part) -> Path:
    staging = root / part.id
    staging.mkdir(parents=True)
    for folder in (staging, staging.parent):
        if folder.is_symlink() or not folder.is_dir():
            raise RuntimeError(f"{folder} is not a plain folder")
    return staging


RENAME_SWAP = 0x2


def swap_directories(first: Path, second: Path) -> bool:
    """macOS renamex_np with RENAME_SWAP: both names exist at every moment. False when it is not available."""
    if sys.platform != "darwin":
        return False
    try:
        function = ctypes.CDLL(None, use_errno=True).renamex_np
        function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        return function(os.fsencode(first), os.fsencode(second), RENAME_SWAP) == 0
    except (OSError, AttributeError):
        return False


def replace_folder(staging: Path, target: Path):
    """Puts a finished folder where the part lives. An older folder there is swapped out atomically; it ends up at
    `staging`, which the caller deletes afterwards, so an interruption never leaves `target` missing."""
    if not target.exists() and not target.is_symlink():
        os.replace(staging, target)
        return
    if swap_directories(staging, target):
        return
    aside = target.with_name(target.name + ".replaced")
    remove_tree(aside)
    try:
        os.replace(target, aside)
    except PermissionError as error:  # Windows moves no folder with an open file in it
        raise RuntimeError(f"{target} is in use: close what has the model loaded, then try again") from error
    try:
        os.replace(staging, target)
    except BaseException:
        os.replace(aside, target)
        raise
    remove_tree(aside)


def install_files(ready: list[tuple[Path, Path]], backup: Path):
    """Moves finished files to their places together. Files already there go to `backup` first; if anything fails,
    every file placed is removed and every backup put back, so the part is never half old, half new."""
    placed: list[Path] = []
    backed: list[tuple[Path, Path]] = []
    try:
        for made, dest in ready:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if os.path.lexists(dest):
                backup.mkdir(parents=True, exist_ok=True)
                saved = backup / dest.name
                os.replace(dest, saved)
                backed.append((dest, saved))
            os.replace(made, dest)
            placed.append(dest)
    except BaseException:
        for dest in reversed(placed):
            dest.unlink(missing_ok=True)
        for dest, saved in reversed(backed):
            os.replace(saved, dest)
        raise


def check_sizes(expected: list[tuple[str, int]], found: dict[str, Path]):
    """Every file of the part is there with the size `status` expects, before anything is installed."""
    for relative, size in expected:
        path = found.get(relative)
        actual = lstat_size(path) if path else None
        if actual is None:
            raise RuntimeError(f"{relative} is missing after the download")
        if actual != size:
            raise RuntimeError(f"{relative} has {actual} bytes, expected {size}")


def fetch(url: str, destination: Path, sha256: str, size: int):
    """Downloads `url` (https, public addresses only) into `destination` and checks its size and SHA-256. A cancel is
    seen between chunks. Tests replace this function."""
    from aigc_engine import safe_http

    opener = safe_http.build_opener()
    request = urllib.request.Request(url, headers={"User-Agent": "aigc-engine"})
    digest, done, tick = hashlib.sha256(), 0, time.monotonic()
    with opener.open(request, timeout=60) as response, open(destination, "wb") as out:
        while True:
            check_cancelled()
            chunk = response.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
            out.write(chunk)
            done += len(chunk)
            if Run.progress and time.monotonic() - tick >= float(os.environ.get("MODEL_PRESENCE_POLL", "1")):
                tick = time.monotonic()
                Run.progress()
            if done > size:
                raise RuntimeError(f"{url} is larger than the {size} bytes expected")
    if done != size:
        raise RuntimeError(f"{url} has {done} bytes, expected {size}")
    if digest.hexdigest() != sha256:
        raise RuntimeError(f"{url} does not match its pinned SHA-256")


def check_hashes(files: tuple[File, ...], found: dict[str, Path]):
    for file in files:
        if not file.sha256:
            continue
        digest = hashlib.sha256()
        with open(found[file.dest], "rb") as data:
            while chunk := data.read(1 << 20):
                check_cancelled()
                digest.update(chunk)
        if digest.hexdigest() != file.sha256:
            raise RuntimeError(f"{file.dest} does not match its pinned SHA-256")


def fetch_archive(part: Part, staging: Path) -> Path:
    """The part's zip in the staging folder, fetched with retries."""
    archive = staging / "archive.zip"
    delay = float(os.environ.get("MODEL_PRESENCE_RETRY_DELAY", "15"))
    for attempt in range(ATTEMPTS):
        try:
            fetch(part.archive_url, archive, part.archive_sha256, part.archive_bytes)
            return archive
        except Cancelled:
            raise
        except Exception as error:
            archive.unlink(missing_ok=True)
            if attempt == ATTEMPTS - 1:
                raise RuntimeError(f"download failed: {error}")
            wait_a_while(delay)
    raise RuntimeError("download failed")


def unpack_member(archive: Path, member: str, size: int, destination: Path):
    """Writes the one member `member` of the zip to `destination`; nothing else of the zip is read or written. It must be
    a plain file of exactly `size` bytes (a name is never turned into a path: the member is looked up by its exact name)."""
    with zipfile.ZipFile(archive) as zipped:
        try:
            info = zipped.getinfo(member)
        except KeyError:
            raise RuntimeError(f"{member} is not in the archive")
        if info.is_dir() or (info.external_attr >> 16) & 0o170000 == 0o120000:
            raise RuntimeError(f"{member} is not a plain file")
        if info.file_size != size:
            raise RuntimeError(f"{member} has {info.file_size} bytes, expected {size}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with zipped.open(info) as source, open(destination, "wb") as out:
            shutil.copyfileobj(source, out, 1 << 20)


def download_part(part: Part, engine_dir: Path, lock: dict, root: Path):
    expected = expected_files(part, lock)
    if not expected:
        raise RuntimeError(f"{LOCK_NAME} lists no files for {part.id}")
    staging = new_staging(root, part)
    backup = staging.with_name(staging.name + ".backup")
    total = download_bytes(part, lock)
    Run.progress = lambda: emit(part=part.id, done=min(folder_size(staging), total), total=total)
    emit(part=part.id, done=0, total=total)
    try:
        if part.target:
            run_hf(part, [], staging, engine_dir)
            check_sizes(expected, {relative: staging / relative.removeprefix(part.target + "/") for relative, _ in expected})
            check_cancelled()
            replace_folder(staging, engine_dir / part.target)
        else:
            sources = [file.source for file in part.files if file.source]
            archive = fetch_archive(part, staging) if part.archive_url else None
            if archive is None:
                run_hf(part, sources, staging, engine_dir)
            ready: dict[str, Path] = {}
            for file in part.files:
                if archive is not None:
                    made = staging / "unpacked" / Path(file.dest).name
                    unpack_member(archive, file.source, dict(expected_files(part, lock))[file.dest], made)
                elif part.vision:
                    made = staging / "extracted" / Path(file.dest).name
                    extract_vision(staging / file.source, made)
                    # The 9.7 GB source is not kept.
                    remove_tree(staging / "text_encoders")
                    remove_tree(staging / ".cache")
                elif file.source:
                    made = staging / file.source
                else:
                    made = staging / "generated" / Path(file.dest).name
                    made.parent.mkdir(parents=True, exist_ok=True)
                    made.write_bytes(file.content.encode())
                ready[file.dest] = made
            check_sizes(expected, ready)
            check_hashes(part.files, ready)
            check_cancelled()
            # The sidecar goes first: a weights file without it would look like a style LoRA.
            order = sorted(ready, key=lambda dest: dest.endswith(".safetensors"))
            install_files([(ready[dest], engine_dir / dest) for dest in order], backup)
        if not inspect(part, engine_dir, lock)["present"]:
            raise RuntimeError(f"{part.id} is not complete after installing")
        emit(part=part.id, done=total, total=total)
    finally:
        Run.progress = None
        remove_tree(staging)
        remove_tree(backup)


def download(engine_dir: Path, ids: list[str], lock_dir: Path | None = None, with_stdin=False,
             extra: tuple[Part, ...] = ()) -> int:
    known = BY_ID | {part.id: part for part in extra}
    unknown = [part_id for part_id in ids if part_id not in known]
    for part_id in unknown:
        emit(part=part_id, ok=False, error="unknown part")
    if unknown:
        return 2
    Run.cancelled = False
    if with_stdin:
        threading.Thread(target=stop_with_stdin, name="stdin", daemon=True).start()
    previous = {number: signal.signal(number, on_terminate) for number in (signal.SIGTERM, signal.SIGINT)}
    try:
        return download_locked(engine_dir, [known[part_id] for part_id in ids], lock_dir)
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def download_locked(engine_dir: Path, parts: list[Part], lock_dir: Path | None = None) -> int:
    guard_path = paths.download_lock(engine_dir)
    guard_path.parent.mkdir(parents=True, exist_ok=True)
    guard = os.open(guard_path, os.O_RDWR | os.O_CREAT, 0o666)
    if not system.lock(guard):
        os.close(guard)
        emit(part=parts[0].id, ok=False, error="another download is running")
        return 1
    root = None
    try:
        lock = read_lock(lock_dir or engine_dir)
        root = new_staging_root(engine_dir)
        for part in parts:
            check_cancelled()
            part_id = part.id
            if inspect(part, engine_dir, lock)["present"]:
                emit(part=part_id, ok=True)
                continue
            try:
                download_part(part, engine_dir, lock, root)
            except Cancelled:
                raise
            except Exception as error:  # a failed part ends the run; the app offers to retry
                emit(part=part_id, ok=False, error=str(error) or type(error).__name__)
                return 1
            emit(part=part_id, ok=True)
        return 0
    except Cancelled:
        return 128 + Run.signum
    except (RuntimeError, OSError) as error:  # the staging folder itself was refused
        emit(part=parts[0].id, ok=False, error=str(error))
        return 1
    finally:
        if root is not None:
            remove_tree(root)
        system.unlock(guard)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine-dir", type=Path, default=None,
                        help="where models/ and .state/ live (default: $AIGC_ENGINE_HOME, else the engine folder)")
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("status")
    fetch = commands.add_parser("download")
    fetch.add_argument("--stop-with-stdin", action="store_true", help="stop as on SIGTERM once standard input is closed")
    fetch.add_argument("parts", nargs="+")
    for command in (listing, fetch):
        command.add_argument("--parts", dest="parts_file", metavar="FILE", type=Path,
                             help="a JSON file with more LoRA parts")
    args = parser.parse_args(argv)
    system.speak_utf8()
    # versions.lock.json belongs to the code: with a data folder of its own it is still read from the engine folder.
    engine_dir = args.engine_dir.resolve() if args.engine_dir else paths.HOME
    lock_dir = None if args.engine_dir else ENGINE_DIR
    try:
        extra = read_parts(args.parts_file) if args.parts_file else ()
    except BadParts as error:
        about = {"part": args.parts[0]} if args.command == "download" else {}
        emit(**about, ok=False, error=f"parts file: {error}")
        return 2
    if args.command == "status":
        print(json.dumps(status(engine_dir, lock_dir, extra), ensure_ascii=False))
        return 0
    system.take_children_along()
    return download(engine_dir, args.parts, lock_dir, args.stop_with_stdin, extra)


if __name__ == "__main__":
    sys.exit(main())
