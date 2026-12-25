"""Write versions.lock.json and requirements.lock: exactly what an engine directory is made of.

  python -m model_update.inventory [--engine-dir DIR] [--output-dir DIR]

Weight hashes come from the Hugging Face download metadata where it is still valid (the LFS etag is the
file's sha256); only files without it are hashed, and smoke-scope files only when they are small.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from stat import S_ISREG

from . import ENGINE_DIR, LOCK_NAME, REQUIREMENTS_NAME, dump_json, engine_python

LOCK_FORMAT = 1
SMALL_FILE = 64 * 2**20
SHA256 = re.compile(r"[0-9a-f]{64}")
SKIPPED_NAMES = {".cache", ".DS_Store", ".mflux"}

# The engine's fixed model files (see aigc_engine/models.py). "mirror" components are whole Hugging Face
# repositories; the others track only the listed files.
COMPONENTS = {
    "moss": dict(scope="moss", kind="hf", path="models/q8", repo="mflux-community/moss-image-sft-mflux-q8",
                 mirror=True),
    "moss-dmd8": dict(scope="moss", kind="hf", path="models/dmd8", repo="lodestones/MOSS-Image-SFT-8-steps-dmd",
                      mirror=False, files=["lora_latest.safetensors"]),
    "moss-turbo4": dict(scope="moss", kind="hf", path="models/turbo4", repo="akhaliq/MOSS-Image-SFT-4-steps",
                        mirror=False, files=["lora.safetensors"]),
    "moss-vision": dict(scope="moss", kind="local", path="models/q8-vision", files=["model.safetensors"],
                        source="tools_vision_extract.py (Qwen3.5 vision tower from a ComfyUI INT8 checkpoint)"),
    "anima-turbo": dict(scope="smoke", kind="hf", path="models/anima-turbo-q8",
                        repo="mflux-community/anima-turbo-mflux-q8", mirror=True),
    "anima-aesthetic": dict(scope="smoke", kind="hf", path="models/anima-aesthetic-q8",
                            repo="mflux-community/anima-aesthetic-mflux-q8", mirror=True),
    "zit": dict(scope="smoke", kind="hf", path="models/zit-q8", repo="mflux-community/z-image-turbo-mflux-q8",
                mirror=True, upstream_repo="Tongyi-MAI/Z-Image-Turbo"),
}
LORA_DIR = "models/loras"
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".gguf", ".pt", ".pth", ".ckpt", ".npz")

RUNTIME_PROBE = r"""
import json, platform
from importlib import metadata

def dist(name):
    try:
        found = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return None
    url = found.read_text("direct_url.json")
    return {"version": found.version, "direct_url": json.loads(url) if url else None}

print(json.dumps({"python": platform.python_version(), "mflux": dist("mflux"), "mlx": dist("mlx"),
                  "mlx-metal": dist("mlx-metal")}))
"""
ARCHIVE_COMMIT = re.compile(r"/archive/([0-9a-f]{40})\.(?:tar\.gz|zip)$")


def is_weight(path: str) -> bool:
    return path.endswith(WEIGHT_SUFFIXES)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_id(path: Path) -> str:
    """The Git blob id Hugging Face lists for files stored without LFS."""
    digest = hashlib.sha1(b"blob %d\0" % path.stat().st_size)
    with path.open("rb") as file:
        while chunk := file.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def read_hf_metadata(component_dir: Path, relative: str) -> dict | None:
    """The commit and etag hf wrote next to a download, if the file has not changed since."""
    path = component_dir / ".cache/huggingface/download" / f"{relative}.metadata"
    try:
        lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
        commit, etag = lines[:2]
        # Newer hf versions add a timestamp: a file modified after it no longer matches the etag.
        if len(lines) > 2 and lines[2] and (component_dir / relative).stat().st_mtime - 1 > float(lines[2]):
            return None
    except (OSError, ValueError):
        return None
    if not commit or not etag:
        return None
    return dict(commit=commit.strip(), etag=etag.strip())


def list_files(component_dir: Path, names=None) -> list[str]:
    if names is not None:
        return [name for name in names if (component_dir / name).is_file()]
    found = []
    for path in sorted(component_dir.rglob("*")):
        relative = path.relative_to(component_dir)
        if any(part in SKIPPED_NAMES for part in relative.parts) or not S_ISREG(path.lstat().st_mode):
            continue
        found.append(relative.as_posix())
    return found


def file_entries(component_dir: Path, names, *, hash_large: bool):
    files, commits = {}, set()
    for relative in names:
        path = component_dir / relative
        size = path.stat().st_size
        metadata = read_hf_metadata(component_dir, relative)
        if metadata:
            commits.add(metadata["commit"])
        if metadata and SHA256.fullmatch(metadata["etag"]):
            files[relative] = dict(size=size, sha256=metadata["etag"], sha256_source="hf-metadata")
        elif hash_large or size <= SMALL_FILE:
            files[relative] = dict(size=size, sha256=sha256_file(path), sha256_source="hashed")
        else:
            files[relative] = dict(size=size, sha256=None, sha256_source="not-hashed")
    return files, commits


def weight_component(engine_dir: Path, name: str, definition: dict) -> dict:
    component_dir = engine_dir / definition["path"]
    entry = {key: value for key, value in definition.items() if key not in ("files", "upstream_repo")}
    entry["flags"] = []
    if not component_dir.is_dir():
        entry.update(present=False, files={}, revision=None)
        entry["flags"].append("missing on disk")
        return entry
    names = list_files(component_dir, definition.get("files"))
    files, commits = file_entries(component_dir, names, hash_large=definition["scope"] != "smoke")
    entry.update(present=True, files=files)
    if definition["kind"] == "hf":
        entry["revision"] = commits.pop() if len(commits) == 1 else None
        if len(commits) > 1:
            entry["flags"].append("files come from several revisions")
        elif entry["revision"] is None:
            entry["flags"].append("no download metadata: revision unknown")
        if definition.get("repo") is None:
            entry["flags"].append("source repo unknown")
        entry["upstream"] = upstream_of(component_dir, definition)
        entry["date"] = conversion_date(component_dir)
    if any(item["sha256"] is None for item in files.values()):
        entry["flags"].append("large files without download metadata were not hashed")
    return entry


def conversion_date(component_dir: Path) -> str | None:
    """When the quantized repo was made (mflux_model.json), shown to the user as the weights' date."""
    try:
        model = json.loads((component_dir / "mflux_model.json").read_text(encoding="utf-8"))
        return model.get("updated_at") or model.get("created_at")
    except (OSError, ValueError, AttributeError):
        return None


def upstream_of(component_dir: Path, definition: dict) -> dict | None:
    try:
        upstream = json.loads((component_dir / "mflux_model.json").read_text(encoding="utf-8"))["upstream"]
        return dict(repo=upstream["repo_id"], revision=upstream.get("revision"))
    except (OSError, ValueError, KeyError, TypeError):
        repo = definition.get("upstream_repo")
        return dict(repo=repo, revision=None) if repo else None


def user_loras(engine_dir: Path) -> dict:
    directory = engine_dir / LORA_DIR
    components = {}
    if not directory.is_dir():
        return components
    for path in sorted(directory.glob("*.safetensors")):
        if path.name.startswith(".") or not S_ISREG(path.lstat().st_mode):
            continue
        names = [path.name] + ([path.with_suffix(".json").name] if path.with_suffix(".json").is_file() else [])
        files, _ = file_entries(directory, names, hash_large=True)
        components[f"lora/{path.stem}"] = dict(scope="moss", kind="user-lora", path=LORA_DIR, repo=None,
                                               present=True, files=files, flags=["source repo unknown"])
    return components


def mflux_commit(direct_url) -> str | None:
    if not direct_url:
        return None
    commit = (direct_url.get("vcs_info") or {}).get("commit_id")
    if commit:
        return commit
    match = ARCHIVE_COMMIT.search(direct_url.get("url", ""))
    return match[1] if match else None


def runtime_components(python: Path, run=subprocess.run) -> dict:
    result = run([str(python), "-I", "-c", RUNTIME_PROBE], check=True, capture_output=True, text=True)
    info = json.loads(result.stdout)
    components = {"python": dict(scope="moss", kind="python", version=info["python"])}
    for name in ("mflux", "mlx", "mlx-metal"):
        found = info.get(name)
        if found is None:
            continue
        entry = dict(scope="moss", kind="python-package", version=found["version"], commit=None, source="pypi")
        if found.get("direct_url"):
            entry["source"] = found["direct_url"].get("url")
            entry["commit"] = mflux_commit(found["direct_url"])
        components[name] = entry
    return components


def build_lock(engine_dir: Path, run=subprocess.run) -> dict:
    components = {name: weight_component(engine_dir, name, definition) for name, definition in COMPONENTS.items()}
    components.update(user_loras(engine_dir))
    components.update(runtime_components(engine_python(engine_dir), run))
    return dict(format=LOCK_FORMAT, components=components)


def freeze(python: Path, run=subprocess.run) -> str:
    result = run([str(python), "-m", "pip", "freeze", "--exclude-editable"], check=True, capture_output=True,
                 text=True)
    lines = [line.strip() for line in result.stdout.splitlines()]
    pins = sorted((line for line in lines if line and not line.startswith(("#", "-e "))), key=str.lower)
    return "# exact pins of the engine venv, written by python -m model_update.inventory\n" + "\n".join(pins) + "\n"


def write(engine_dir: Path, output_dir: Path, run=subprocess.run) -> tuple[Path, Path]:
    lock = build_lock(engine_dir, run)
    requirements = freeze(engine_python(engine_dir), run)
    lock_path, requirements_path = output_dir / LOCK_NAME, output_dir / REQUIREMENTS_NAME
    lock_path.write_text(dump_json(lock), encoding="utf-8")
    requirements_path.write_text(requirements, encoding="utf-8")
    return lock_path, requirements_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine-dir", type=Path, default=ENGINE_DIR, help="engine to describe (read only)")
    parser.add_argument("--output-dir", type=Path, default=ENGINE_DIR, help="where to write the two lock files")
    args = parser.parse_args(argv)
    for path in write(args.engine_dir.resolve(), args.output_dir.resolve()):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
