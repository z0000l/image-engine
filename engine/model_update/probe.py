"""Checks that run inside one engine's own interpreter; started by verify as a script, results go to --result.

  probe.py adapt --engine-dir DIR --result FILE           mflux symbols and patch targets (no model load)
  probe.py loras --engine-dir DIR --result FILE           LoRA keys that map onto the MOSS transformer
  probe.py case  --engine-dir DIR --result FILE --case JSON --out DIR    one image through the worker path
  probe.py nan   --engine-dir DIR --result FILE --prompt-file F [--no-fix] --out DIR

Self-contained on purpose: it only imports the standard library and the engine under test.
"""

import argparse
import ast
import hashlib
import importlib
import inspect
import json
import textwrap
import os
import re
import resource
import sys
from pathlib import Path
from time import perf_counter

M = "mflux.models"
INIT = f"{M}.moss_image.moss_image_initializer:MOSSImageInitializer"
GDN = f"{M}.common_models.qwen3_5.qwen3_5_gated_delta_net:Qwen35GatedDeltaNet"
VL = f"{M}.common_models.qwen3_vl"

# Replaced at run time: the original must still be a staticmethod defined on that class, with these parameters.
PATCH_TARGETS = [
    dict(target=f"{M}.moss_image.weights.moss_image_weight_definition:MOSSImageWeightDefinition.get_components",
         params=[], patched_by="aigc_engine/models.py _without_moss_text_encoder"),
    dict(target=f"{INIT}._init_models", params=["model", "model_config"],
         patched_by="aigc_engine/models.py _without_moss_text_encoder"),
    dict(target=f"{INIT}._apply_weights", params=["model", "weights", "quantize"],
         patched_by="aigc_engine/models.py _without_moss_text_encoder"),
    dict(target=f"{GDN}._gated_delta_rule", params=["query", "key", "value", "g", "beta"],
         patched_by="mflux_fixes.py"),
]
# A patch only works while mflux still calls the patched function through the class.
CALL_SITES = [
    dict(target=f"{INIT}.init", contains=["MOSSImageInitializer._init_models(", "MOSSImageInitializer._apply_weights("]),
    dict(target=f"{M}.common.weights.loading.weight_loader:WeightLoader.load", contains=["get_components()"]),
    dict(target=f"{GDN}.__call__", contains=["Qwen35GatedDeltaNet._gated_delta_rule("]),
    # load_moss replaces _encode_prompt on the instance; generation must still go through self.
    dict(target=f"{M}.moss_image.variants:MOSSImage.generate_image", contains=["self._encode_prompt("]),
]
LOADER = "aigc_engine/models.py _without_moss_text_encoder"
# The local replacements must accept every call upstream makes to the function they replace.
REPLACEMENTS = [
    dict(target=PATCH_TARGETS[0]["target"], caller=f"{M}.common.weights.loading.weight_loader:WeightLoader.load",
         patched_by=LOADER),
    dict(target=f"{INIT}._init_models", caller=f"{INIT}.init", patched_by=LOADER),
    dict(target=f"{INIT}._apply_weights", caller=f"{INIT}.init", patched_by=LOADER),
    dict(target=f"{GDN}._gated_delta_rule", caller=f"{GDN}.__call__", patched_by="mflux_fixes.py"),
]
# Calls the engine makes into mflux: (target, positional placeholders, keyword names).
CALLS = [
    (f"{M}.moss_image.variants:MOSSImage", 0, ["model_config", "model_path", "lora_paths", "lora_scales"]),
    (f"{M}.moss_image.variants:MOSSImage.generate_image", 1,
     ["seed", "prompt", "width", "height", "num_inference_steps", "guidance"]),
    (f"{M}.moss_image.variants:MOSSImage._encode_prompt", 2, []),
    # aigc_engine/outpaint.py: the klein pipeline with the outpaint LoRA.
    (f"{M}.flux2.variants.edit.flux2_klein_edit:Flux2KleinEdit", 0, ["model_path", "lora_paths", "lora_scales"]),
    (f"{M}.flux2.variants.edit.flux2_klein_edit:Flux2KleinEdit.generate_image", 1,
     ["seed", "prompt", "num_inference_steps", "width", "height", "guidance", "image_paths"]),
    (f"{M}.common.config:ModelConfig.moss_image_sft", 0, []),
    (f"{M}.common.vae.tiling_config:TilingConfig", 0, ["vae_decode_tile_size"]),
    (f"{M}.common.weights.loading.weight_applier:WeightApplier.apply_and_quantize", 0,
     ["weights", "quantize_arg", "weight_definition", "models"]),
    (f"{M}.common.weights.loading.weight_applier:WeightApplier.apply_and_quantize_single", 0,
     ["weights", "model", "component", "quantize_arg"]),
    (f"{M}.common.weights.loading.weight_loader:WeightLoader.load_single_local", 0, ["component", "root_path"]),
    (f"{M}.flux2.model.flux2_vae.vae:Flux2VAE", 0, ["decoder_block_out_channels"]),
    (f"{M}.moss_image.model.moss_image_transformer.moss_image_block:MOSSImageAttention.situ", 2, []),
    # aigc_engine/moss_edit_transformer.py: transformer._modulation(timestep, batch)
    (f"{M}.moss_image.model.moss_image_transformer.moss_image_transformer:MOSSImageTransformer._modulation", 3, []),
    (f"{M}.moss_image.latent_creator.moss_image_latent_creator:MOSSImageLatentCreator.create_noise", 0,
     ["seed", "height", "width"]),
    (f"{M}.flux2.latent_creator.flux2_latent_creator:Flux2LatentCreator.patchify_latents", 1, []),
    (f"{M}.common.config.config:Config", 0,
     ["width", "height", "guidance", "scheduler", "model_config", "num_inference_steps"]),
    ("mflux.utils.image_util:ImageUtil.to_image", 0,
     ["decoded_latents", "config", "seed", "prompt", "quantization", "lora_paths", "lora_scales",
      "negative_prompt", "generation_time"]),
    ("mflux.callbacks.callback_registry:CallbackRegistry.start", 1, ["seed", "prompt", "config"]),
    ("mflux.callbacks.callback_registry:CallbackRegistry.register", 2, []),
    ("mflux.callbacks.callback_registry:CallbackRegistry.before_loop_callbacks", 1, []),
    ("mflux.callbacks.callback_registry:CallbackRegistry.in_loop_callbacks", 1, []),
    (f"{GDN}._l2_normalize", 1, []),
    (f"{VL}.qwen3_vl_vision_patch_embed:Qwen3VLVisionPatchEmbed", 4, []),
    (f"{VL}.qwen3_vl_vision_rotary_embedding:Qwen3VLVisionRotaryEmbedding", 1, []),
    (f"{VL}.qwen3_vl_vision_block:Qwen3VLVisionBlock", 3, ["preserve_input_dtype"]),
    (f"{VL}.qwen3_vl_vision_model:Qwen3VLVisionModel._rot_pos_emb", 3, []),
    (f"{M}.anima.cli.anima_generate:AnimaCommand.load", 1, []),
    (f"{M}.anima.cli.anima_generate:AnimaCommand.generate", 4, []),
    (f"{M}.z_image.cli.z_image_turbo_generate:ZImageTurboCommand.load", 1, []),
    (f"{M}.z_image.cli.z_image_turbo_generate:ZImageTurboCommand.generate", 4, []),
]
ATTRIBUTES = [
    f"{GDN}.CHUNK_SIZE",
    f"{M}.moss_image.moss_image_initializer:MOSS_IMAGE_DECODER_BLOCK_OUT_CHANNELS",
    f"{M}.moss_image.variants:MOSSImage.DEFAULT_STEPS",
    f"{M}.moss_image.variants:MOSSImage.DEFAULT_GUIDANCE",
]
LORA_MODULE = re.compile(r"layers\.(\d+)\.proj\.([a-z_]+)\.(?:lora_|alpha)")
PROJECTION = re.compile(r"layers\.\d+\.proj\.[a-z_]+")


def setup(engine_dir: Path):
    here = str(Path(__file__).resolve().parent)
    sys.path[:] = [path for path in sys.path if path != here]
    sys.path.insert(0, str(engine_dir))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")


def resolve(target: str):
    module_name, _, attributes = target.partition(":")
    value = importlib.import_module(module_name)
    owner = None
    for name in attributes.split(".") if attributes else ():
        owner, value = value, getattr(value, name)
    return owner, value


def entry(check, target, ok, detail="", where=None):
    return dict(check=check, target=target, ok=bool(ok), detail=detail, where=where)


def source_hash(value) -> str | None:
    try:
        return hashlib.sha256(inspect.getsource(value).encode()).hexdigest()[:16]
    except (OSError, TypeError):
        return None


def engine_sources(engine_dir: Path):
    return sorted([*engine_dir.glob("*.py"), *(engine_dir / "aigc_engine").glob("*.py")])


def mflux_imports(engine_dir: Path):
    found = []
    for path in engine_sources(engine_dir):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            where = f"{path.relative_to(engine_dir).as_posix()}:{getattr(node, 'lineno', 0)}"
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "mflux" and not node.level:
                found.extend((node.module, alias.name, where) for alias in node.names)
            elif isinstance(node, ast.Import):
                found.extend((alias.name, None, where) for alias in node.names if alias.name.split(".")[0] == "mflux")
    return found


def check_import(module, name, where):
    target = f"{module}:{name}" if name else module
    try:
        imported = importlib.import_module(module)
        if name and not hasattr(imported, name):
            importlib.import_module(f"{module}.{name}")
        return entry("import", target, True, where=where)
    except Exception as exc:  # noqa: BLE001 - every failure is a finding
        return entry("import", target, False, f"{type(exc).__name__}: {exc}", where)


def check_patch(spec):
    target = spec["target"]
    try:
        owner, value = resolve(target)
        name = target.rsplit(".", 1)[1]
        raw = owner.__dict__.get(name) if isinstance(owner, type) else None
        if not isinstance(raw, staticmethod):
            return entry("patch", target, False, f"no longer a staticmethod defined on {owner.__name__}",
                         spec["patched_by"])
        params = list(inspect.signature(value).parameters)
        if spec["patched_by"] == "mflux_fixes.py" and not nan_fix_needed(params):
            return entry("patch", target, True, f"({', '.join(params)}): fixed upstream, not patched",
                         spec["patched_by"])
        if params != spec["params"]:
            return entry("patch", target, False, f"parameters {params}, the patch expects {spec['params']}",
                         spec["patched_by"])
        return entry("patch", target, True, f"({', '.join(params)})", spec["patched_by"])
    except Exception as exc:  # noqa: BLE001
        return entry("patch", target, False, f"{type(exc).__name__}: {exc}", spec["patched_by"])


def check_call_site(spec):
    target = spec["target"]
    try:
        _, value = resolve(target)
        source = inspect.getsource(value)
        missing = [text for text in spec["contains"] if text not in source]
        return entry("call-site", target, not missing, f"no longer calls {', '.join(missing)}" if missing else "")
    except Exception as exc:  # noqa: BLE001
        return entry("call-site", target, False, f"{type(exc).__name__}: {exc}")


def check_call(target, positional, keywords):
    try:
        _, value = resolve(target)
        inspect.signature(value).bind(*([None] * positional), **dict.fromkeys(keywords))
        return entry("signature", target, True)
    except TypeError as exc:
        return entry("signature", target, False, f"incompatible call: {exc}")
    except Exception as exc:  # noqa: BLE001
        return entry("signature", target, False, f"{type(exc).__name__}: {exc}")


def check_attribute(target):
    try:
        resolve(target)
        return entry("attribute", target, True)
    except Exception as exc:  # noqa: BLE001
        return entry("attribute", target, False, f"{type(exc).__name__}: {exc}")


def call_forms(function, attribute: str) -> list[tuple[int, list[str], bool]]:
    """(positional count, keyword names, uses *args/**kwargs) of every call to .attribute inside function."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    forms = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == attribute:
            dynamic = any(isinstance(arg, ast.Starred) for arg in node.args) or any(k.arg is None for k in node.keywords)
            forms.append((len(node.args), [k.arg for k in node.keywords if k.arg], dynamic))
    return forms


def raw_attribute(target: str):
    owner, _ = resolve(target)
    value = owner.__dict__[target.rsplit(".", 1)[1]]
    return value.__func__ if isinstance(value, staticmethod) else value


def local_replacements() -> dict:
    """The functions the engine swaps in, taken without leaving any patch applied."""
    found = {}
    try:
        from aigc_engine.models import _without_moss_text_encoder

        with _without_moss_text_encoder(skip=True):
            for spec in REPLACEMENTS:
                if spec["patched_by"] == LOADER:
                    found[spec["target"]] = raw_attribute(spec["target"])
    except Exception as exc:  # noqa: BLE001
        found.update({spec["target"]: exc for spec in REPLACEMENTS if spec["patched_by"] == LOADER})
    target = f"{GDN}._gated_delta_rule"
    try:
        owner, _ = resolve(target)
        original = owner.__dict__["_gated_delta_rule"]
        try:
            importlib.import_module("mflux_fixes")
            found[target] = raw_attribute(target)
        finally:
            owner._gated_delta_rule = original
    except Exception as exc:  # noqa: BLE001
        found[target] = exc
    return found


def nan_fix_needed(params) -> bool:
    try:
        from mflux_fixes import needed
    except Exception:  # noqa: BLE001 - an engine without the module still gets the full check
        return True
    return needed(params)


def check_replacement(spec, function):
    target = spec["target"]
    if spec["patched_by"] == "mflux_fixes.py":
        try:
            _, upstream = resolve(target)
            if not nan_fix_needed(list(inspect.signature(upstream).parameters)):
                return entry("replacement", target, True, "fixed upstream, not patched", spec["patched_by"])
        except Exception:  # noqa: BLE001 - fall through to the normal check
            pass
    if isinstance(function, Exception):
        return entry("replacement", target, False, f"{type(function).__name__}: {function}", spec["patched_by"])
    try:
        _, caller = resolve(spec["caller"])
        forms = call_forms(caller, target.rsplit(".", 1)[1])
        if not forms:
            return entry("replacement", target, False, f"{spec['caller']} no longer calls it", spec["patched_by"])
        signature = inspect.signature(function)
        for positional, keywords, dynamic in forms:
            if not dynamic:
                signature.bind(*([None] * positional), **dict.fromkeys(keywords))
        return entry("replacement", target, True, f"{len(forms)} upstream call(s) fit {signature}", spec["patched_by"])
    except TypeError as exc:
        return entry("replacement", target, False, f"an upstream call does not fit the replacement: {exc}",
                     spec["patched_by"])
    except Exception as exc:  # noqa: BLE001
        return entry("replacement", target, False, f"{type(exc).__name__}: {exc}", spec["patched_by"])


def adapt(engine_dir: Path) -> dict:
    results = [check_import(*item) for item in mflux_imports(engine_dir)]
    results += [check_patch(spec) for spec in PATCH_TARGETS]
    results += [check_call_site(spec) for spec in CALL_SITES]
    results += [check_call(*spec) for spec in CALLS]
    results += [check_attribute(target) for target in ATTRIBUTES]
    sources = {}
    for target in [spec["target"] for spec in PATCH_TARGETS + CALL_SITES]:
        try:
            sources[target] = source_hash(resolve(target)[1])
        except Exception:  # noqa: BLE001
            sources[target] = None
    replacements = local_replacements()
    results += [check_replacement(spec, replacements[spec["target"]]) for spec in REPLACEMENTS]
    try:
        from importlib.metadata import version
        mflux_version = version("mflux")
    except Exception:  # noqa: BLE001
        mflux_version = None
    return dict(results=results, sources=sources, mflux_version=mflux_version)


def transformer_shapes(model_dir: Path) -> dict:
    """(out, in) features of every MOSS transformer projection, read from the checkpoint headers only."""
    from safetensors import safe_open

    transformer = model_dir / "transformer"
    index = json.loads((transformer / "model.safetensors.index.json").read_text(encoding="utf-8"))
    try:
        bits = json.loads((model_dir / "mflux_model.json").read_text(encoding="utf-8")).get("quantize")
    except (OSError, ValueError):
        bits = None
    shards = {}
    for key, shard in index["weight_map"].items():
        if PROJECTION.fullmatch(key.removesuffix(".weight")) and key.endswith(".weight"):
            shards.setdefault(shard, []).append(key)
    shapes = {}
    for shard, keys in sorted(shards.items()):
        with safe_open(transformer / shard, framework="np") as file:
            for key in keys:
                tensor = file.get_slice(key)
                out_features, columns = tensor.get_shape()
                # mlx packs quantized weights into uint32 words.
                packed = tensor.get_dtype() in ("U32", "uint32") and bits
                shapes[key.removesuffix(".weight")] = (out_features, columns * 32 // bits if packed else columns)
    return shapes


def lora_mapping(path: Path, shapes: dict, conversion_plan) -> dict:
    """A source key counts as mapped only when every projection it feeds exists and gets a down/up pair whose
    shapes fit that projection."""
    from safetensors import safe_open

    item = dict(file=path.name, keys=0, mapped=0, fraction=0.0, error=None, problems=[])
    try:
        with safe_open(path, framework="np") as file:
            item["keys"] = len(list(file.keys()))
            tensors, _, _ = conversion_plan(file)
            source_shapes = {source: file.get_slice(source).get_shape() for source, _ in tensors.values()}
        modules, feeds = {}, {}
        for destination, (source, block) in tensors.items():
            match = LORA_MODULE.search(destination)
            module = f"layers.{match[1]}.proj.{match[2]}" if match else destination
            shape = list(source_shapes[source])
            if block is not None:
                shape[0] //= 3
            # kohya names the pair lora_down/lora_up, PEFT lora_A/lora_B.
            kind = ("alpha" if destination.endswith("alpha")
                    else "down" if "lora_down" in destination or "lora_A" in destination else "up")
            modules.setdefault(module, {})[kind] = shape
            feeds.setdefault(source, set()).add(module)
        valid = {}
        for module, parts in modules.items():
            problem = lora_module_problem(module, parts, shapes)
            valid[module] = problem is None
            if problem:
                item["problems"].append(problem)
        mapped = [source for source, targets in feeds.items() if all(valid[module] for module in targets)]
        item["mapped"] = len(mapped)
        item["fraction"] = len(mapped) / item["keys"] if item["keys"] else 0.0
        item["problems"] = sorted(item["problems"])[:20]
    except Exception as exc:  # noqa: BLE001
        item["error"] = f"{type(exc).__name__}: {exc}"
    return item


def lora_module_problem(module: str, parts: dict, shapes: dict) -> str | None:
    if module not in shapes:
        return f"{module}: no such projection in the MOSS transformer"
    if "down" not in parts or "up" not in parts:
        return f"{module}: lora_down/lora_up pair incomplete"
    out_features, in_features = shapes[module]
    down, up = parts["down"], parts["up"]
    if len(down) != 2 or len(up) != 2 or down[1] != in_features or up[0] != out_features or down[0] != up[1]:
        return f"{module}: down {down} / up {up} do not fit a {in_features} -> {out_features} projection"
    return None


def loras(engine_dir: Path) -> dict:
    from aigc_engine.loras import LORA_DIR, _conversion_plan
    from aigc_engine.models import MOSS_LORAS, MOSS_MODEL

    shapes = transformer_shapes(MOSS_MODEL)
    paths = [MOSS_LORAS[name][0] for name in sorted(MOSS_LORAS)]
    paths += [path for path in sorted(LORA_DIR.glob("*.safetensors"))
              if not path.name.startswith(".") and path.is_file() and not path.is_symlink()]
    items = []
    for path in paths:
        if path.is_file():
            items.append(dict(lora_mapping(path, shapes, _conversion_plan), kind=kind_of(path, LORA_DIR)))
        else:
            items.append(dict(file=path.name, keys=0, mapped=0, fraction=0.0, error="missing", kind="step",
                              problems=[]))
    return dict(items=items)


def kind_of(path: Path, lora_dir: Path) -> str:
    return "user" if path.parent == lora_dir else "step"


def memory_stats(mx):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(peak_memory_bytes=int(mx.get_peak_memory()),
                peak_rss_bytes=int(rss if sys.platform == "darwin" else rss * 1024))


def step_seconds(progress):
    if len(progress) > 1:
        return (progress[-1]["elapsed"] - progress[0]["elapsed"]) / (len(progress) - 1)
    return progress[0]["elapsed"] if progress else None


def summarize_events(events):
    last_retry = max((i for i, event in enumerate(events) if event["event"] == "retry"), default=-1)
    progress = [event for event in events[last_retry + 1:] if event["event"] == "progress"]
    image = next((event for event in events if event["event"] == "image"), None)
    loaded = next((event for event in events if event["event"] == "loaded"), None)
    return dict(
        image=image["path"] if image else None,
        seed=image["seed"] if image else None,
        steps=image["steps"] if image else None,
        width=image.get("width") if image else None,
        height=image.get("height") if image else None,
        generate_seconds=image["seconds"] if image else None,
        load_seconds=loaded["seconds"] if loaded else None,
        sec_per_step=step_seconds(progress),
        nan_retries=sum(1 for event in events if event["event"] == "retry" and event.get("reason") == "nan"),
    )


def build_request(case: dict, out: Path) -> dict:
    request = dict(id=case["id"], cmd="generate", model=case["model"], quality=case.get("quality", False),
                   prompt=case["prompt"], count=1, seed=case["seed"], steps=case.get("steps"),
                   width=case.get("width"), height=case.get("height"), output_dir=str(out),
                   loras=case.get("loras", []))
    for key in ("negative", "cfg", "image_strength", "shift"):
        if key in case:
            request[key] = case[key]
    if case.get("reference"):
        request["reference"] = dict(path=str(Path(case["reference"]["path"]).resolve()),
                                    edit_lora=case["reference"]["edit_lora"])
    return request


def redirect_lora_cache(cache_root: str | None):
    """Converted LoRAs normally go to <engine>/models/loras/.mflux; during verification they go under --out."""
    if not cache_root:
        return
    from aigc_engine import loras, mflux_backend

    prepare = loras.prepare_lora
    Path(cache_root).mkdir(parents=True, exist_ok=True)

    def prepare_in_cache(path):
        lora_dir = loras.LORA_DIR
        loras.LORA_DIR = Path(cache_root)  # prepare_lora only uses it for <LORA_DIR>/.mflux
        try:
            return prepare(path)
        finally:
            loras.LORA_DIR = lora_dir

    mflux_backend.prepare_lora = prepare_in_cache


def run_case(engine_dir: Path, case: dict, out: Path) -> dict:
    import mlx.core as mx
    import worker
    from aigc_engine.mflux_backend import MfluxBackend

    redirect_lora_cache(os.environ.get("AIGC_VERIFY_LORA_CACHE"))
    out.mkdir(parents=True, exist_ok=True)
    events = []
    engine = worker.Worker(MfluxBackend(), events.append)
    start = perf_counter()
    error = None
    try:
        engine.execute(worker.parse_request(build_request(case, out)))
    except Exception as exc:  # noqa: BLE001 - reported per case
        kind, message = worker.engine_error(exc)
        error = f"{kind}: {message} ({type(exc).__name__}: {exc})"
    finally:
        engine.unload()
    return dict(summarize_events(events), wall_seconds=perf_counter() - start, error=error, **memory_stats(mx))


def encoder_length(model, prompt: str):
    """The sequence length the text encoder actually produced for prompt (after any truncation)."""
    try:
        return int(model.prompt_cache[prompt].shape[-2])
    except Exception:  # noqa: BLE001
        return None


def run_nan(engine_dir: Path, prompt: str, fix: bool, width: int, height: int, seed: int, steps: int,
            out: Path) -> dict:
    import mlx.core as mx
    from aigc_engine.memory import configure_mlx_cache
    from aigc_engine.models import detect_nan, generate_moss, load_moss

    out.mkdir(parents=True, exist_ok=True)
    configure_mlx_cache(mx)
    start = perf_counter()
    model = load_moss("turbo4", apply_fix=fix)
    image, has_nan = detect_nan(lambda s: generate_moss(model, s, prompt, width, height, steps), seed)
    path = out / f"nan-{'fix' if fix else 'nofix'}.png"
    image.image.save(path)
    return dict(fix=fix, nan=has_nan, tokens=encoder_length(model, prompt), image=str(path),
                wall_seconds=perf_counter() - start, **memory_stats(mx))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["adapt", "loras", "case", "nan"])
    parser.add_argument("--engine-dir", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--case")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--no-fix", action="store_true")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args(argv)
    engine_dir = args.engine_dir.resolve()
    setup(engine_dir)
    if args.command == "adapt":
        result = adapt(engine_dir)
    elif args.command == "loras":
        result = loras(engine_dir)
    elif args.command == "case":
        result = run_case(engine_dir, json.loads(args.case), args.out)
    else:
        prompt = args.prompt_file.read_text(encoding="utf-8").strip()
        result = run_nan(engine_dir, prompt, not args.no_fix, args.width, args.height, args.seed, args.steps,
                         args.out)
    args.result.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
