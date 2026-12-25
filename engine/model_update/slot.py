"""Side-by-side engine slots: a complete engine directory next to the live one, never touching it.

  python -m model_update.slot create NAME [--mflux VERSION|COMMIT] [--from-lock]
  python -m model_update.slot list
  python -m model_update.slot remove NAME

A slot is <repo>/engine-slots/NAME/: the engine code from Git HEAD, its own .venv built from
requirements.lock (mflux replaced when --mflux is given; a commit comes from the GitHub tarball), and
models/ hard-linked to the live files, so it costs no disk. Hugging Face bookkeeping under .cache/ is
copied instead, because hf rewrites those files in place. With --from-lock the linked weights must match
the committed versions.lock.json. Otherwise weight components that `check` reports as changed are
downloaded at the checked revision into a staging directory inside the slot, verified against the
upstream manifest and moved into place; unchanged files stay hard links.
"""

import argparse
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime
from pathlib import Path, PurePosixPath

from . import ENGINE_DIR, REQUIREMENTS_NAME, dump_json, engine_python, read_lock, repo_root
from . import inventory
from .check import WEIGHTS_CHANGED, run_check, tree
from .net import GITHUB_MFLUX, NetworkError, get_json

SLOT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
SLOTS_DIR = "engine-slots"
MARKER = ".engine-slot"
INCOMPLETE = ".slot-incomplete"
SLOT_INFO = "slot.json"
MFLUX_ARCHIVE = "https://github.com/filipstrand/mflux/archive/{}.tar.gz"
COMMIT = re.compile(r"[0-9a-f]{7,40}")
VERSION = re.compile(r"\d+(?:\.\d+)*(?:(?:a|b|rc)\d+)?(?:\.post\d+)?(?:\.dev\d+)?")
MFLUX_PIN = re.compile(r"mflux\s*(?:==|@|$)", re.IGNORECASE)
PRIVATE_DIRS = {".cache"}
BOOKKEEPING = PurePosixPath(".cache/huggingface/download")
# Scratch space a slot build uses instead of the shared caches; removed when the build is done.
SCRATCH = (".staging", ".tmp", ".hf-home", ".pip-cache")
OFFLINE_WHEELS = ".pip-cache/wheels"


class SlotError(Exception):
    pass


def mflux_requirement(value: str, fetch=get_json) -> str:
    if COMMIT.fullmatch(value) and not re.fullmatch(r"[\d.]+", value):
        return f"mflux @ {MFLUX_ARCHIVE.format(full_commit(value, fetch))}"
    if VERSION.fullmatch(value):
        return f"mflux=={value}"
    raise SlotError(f"--mflux expects a PyPI version or a GitHub commit sha, not {value!r}")


def full_commit(sha: str, fetch=get_json) -> str:
    """Expand an abbreviated mflux commit, so the slot's lock records the exact commit."""
    if len(sha) == 40:
        return sha
    try:
        full = fetch(f"{GITHUB_MFLUX}/commits/{sha}")["sha"]
    except (NetworkError, KeyError, TypeError) as exc:
        raise SlotError(f"cannot resolve mflux commit {sha}: {exc}") from exc
    if not isinstance(full, str) or not re.fullmatch(r"[0-9a-f]{40}", full) or not full.startswith(sha):
        raise SlotError(f"GitHub resolved {sha} to {full!r}")
    return full


def check_root(root: Path) -> Path:
    if root.is_symlink():
        raise SlotError(f"{root} is a symlink; slots must live in a real directory")
    if root.exists() and not root.is_dir():
        raise SlotError(f"{root} is not a directory")
    return root.resolve()


def resolve_slot(root: Path, name: str) -> Path:
    """The slot's resolved path; refuses names and paths that would land outside root."""
    root = check_root(root)
    candidate = Path(name)
    if len(candidate.parts) > 1 or candidate.is_absolute():
        if candidate.is_symlink():
            raise SlotError(f"{name} is a symlink")
        resolved = candidate.resolve()
    else:
        resolved = root / name
        if resolved.is_symlink():
            raise SlotError(f"{resolved} is a symlink")
    if not SLOT_NAME.fullmatch(resolved.name) or resolved.parent != root:
        raise SlotError(f"{name!r} is not a slot directory inside {root}")
    return resolved


def inside(base: Path, relative) -> Path:
    """base/relative, refusing absolute paths, '..' and any symlink on the way."""
    relative = PurePosixPath(relative)
    if relative.is_absolute() or not relative.parts or any(part in ("", ".", "..") for part in relative.parts):
        raise SlotError(f"unsafe path {str(relative)!r}")
    current = base
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise SlotError(f"{current} is a symlink")
    return current


def mirror_tree(source: Path, destination: Path):
    """Hard-link every regular file of source into destination (same volume); copy hf bookkeeping files."""
    if source.is_symlink() or not source.is_dir():
        raise SlotError(f"{source} is not a real models directory")
    destination.mkdir(parents=True)
    if os.stat(source).st_dev != os.stat(destination).st_dev:
        raise SlotError(f"{source} and {destination} are on different volumes; hard links are impossible")
    for directory, dirnames, filenames in os.walk(source):
        here = Path(directory)
        relative = here.relative_to(source)
        target = destination / relative
        private = any(part in PRIVATE_DIRS for part in relative.parts)
        for name in dirnames:
            if (here / name).is_symlink():
                raise SlotError(f"{here / name} is a symlink; a slot only links regular files")
            (target / name).mkdir()
        for name in filenames:
            if name == ".DS_Store":
                continue
            path = here / name
            if path.is_symlink() or not path.is_file():
                raise SlotError(f"{path} is not a regular file; a slot only links regular files")
            if private:
                shutil.copy2(path, target / name)
            else:
                os.link(path, target / name)


def export_code(destination: Path, run=subprocess.run) -> str:
    commit = run(["git", "-C", str(ENGINE_DIR), "rev-parse", "HEAD"], check=True, capture_output=True,
                 text=True).stdout.strip()
    # Run from the checkout root: from a subdirectory, git archive only looks below it (engine/engine).
    top = run(["git", "-C", str(ENGINE_DIR), "rev-parse", "--show-toplevel"], check=True, capture_output=True,
              text=True).stdout.strip()
    archive = run(["git", "-C", top, "archive", "--format=tar", f"{commit}:engine"], check=True,
                  capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(destination, filter="data")
    return commit


def base_python(live_engine: Path) -> str:
    config = {}
    for line in (live_engine / ".venv/pyvenv.cfg").read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        config[key.strip()] = value.strip()
    if config.get("executable") and Path(config["executable"]).is_file():
        return config["executable"]
    version = ".".join(config.get("version", "3").split(".")[:2])
    candidate = Path(config.get("home", "")) / f"python{version}"
    if candidate.is_file():
        return str(candidate)
    raise SlotError(f"cannot find the base interpreter of {live_engine / '.venv'}")


def slot_env(slot: Path) -> dict:
    """Keep pip's and hf's caches and temporary files inside the slot."""
    for name in (".tmp", ".pip-cache", ".hf-home"):
        path = inside(slot, name)
        if path.exists() and not path.is_dir():
            raise SlotError(f"{path} is not a directory")
    (slot / ".tmp").mkdir(exist_ok=True)
    return dict(os.environ, TMPDIR=str(slot / ".tmp"), PIP_CACHE_DIR=str(slot / ".pip-cache"),
                HF_HOME=str(slot / ".hf-home"), HF_HUB_DISABLE_TELEMETRY="1")


def slot_requirements(requirements: str, mflux_spec: str | None) -> str:
    pins = [line for line in requirements.splitlines() if line.strip() and not line.startswith("#")]
    if mflux_spec:
        pins = [line for line in pins if not MFLUX_PIN.match(line)] + [mflux_spec]
    return "\n".join(pins) + "\n"


def install_wheels(engine, cache_slot, wheels, pins, run):
    """Install pins using only wheel files under the prepared slot."""
    env = {key: value for key, value in slot_env(cache_slot).items() if not key.startswith("PIP_")}
    env.update(PIP_CONFIG_FILE=os.devnull, PIP_CACHE_DIR=str(cache_slot / ".pip-cache"))
    argv = [str(engine_python(engine)), "-m", "pip", "--isolated", "install", "--no-index", "--find-links",
            wheels.as_uri(), "--disable-pip-version-check", "--only-binary", ":all:", "--no-deps",
            "--force-reinstall", *pins]
    return run(argv, env=env, capture_output=True, text=True)


def build_venv(slot: Path, live_engine: Path, mflux_spec: str | None, run=subprocess.run, env=None, *, pins=None):
    requirements = slot / REQUIREMENTS_NAME
    if not requirements.is_file():
        raise SlotError(f"{REQUIREMENTS_NAME} is not in Git HEAD; run python -m model_update.inventory first")
    run([base_python(live_engine), "-m", "venv", str(slot / ".venv")], check=True, env=env)
    pinned = slot / "requirements.slot.txt"
    pinned.write_text(slot_requirements(pins if pins is not None else requirements.read_text(encoding="utf-8"),
                                        mflux_spec), encoding="utf-8")
    # One resolver run: every other pin stays exact, and an mflux that needs something else fails here.
    process = run([str(engine_python(slot)), "-m", "pip", "install", "--disable-pip-version-check", "-r",
                   str(pinned)], env=env, capture_output=True, text=True)
    log_path = slot / "pip-install.log"
    log_path.write_text((process.stdout or "") + (process.stderr or ""), encoding="utf-8")
    if process.returncode:
        lines = (process.stderr or process.stdout or "").strip().splitlines()
        conflicts = [line for line in lines if "conflict" in line.lower() or "requires" in line.lower()]
        raise SlotError("pip could not install the pinned set" + (f" with {mflux_spec}" if mflux_spec else "")
                        + ":\n" + "\n".join(conflicts or lines[-12:]) + f"\nfull log: {log_path}")


def linked_lock(slot: Path) -> dict:
    """What the slot's models/ actually holds, in the lock's format."""
    components = {name: inventory.weight_component(slot, name, definition)
                  for name, definition in inventory.COMPONENTS.items()}
    components.update(inventory.user_loras(slot))
    return dict(format=inventory.LOCK_FORMAT, components=components)


def lock_mismatches(locked: dict, linked: dict) -> list[str]:
    problems = []
    weights = {name: entry for name, entry in locked["components"].items() if "files" in entry}
    for name, entry in sorted(weights.items()):
        have = linked["components"].get(name)
        if have is None or not have.get("present", True):
            if entry.get("present", True):
                problems.append(f"{name}: missing")
            continue
        for file, want in sorted(entry["files"].items()):
            got = have["files"].get(file)
            if got is None:
                problems.append(f"{name}/{file}: missing")
            elif got["size"] != want["size"] or (got["sha256"] and want["sha256"] and got["sha256"] != want["sha256"]):
                problems.append(f"{name}/{file}: differs from the lock")
        problems.extend(f"{name}/{file}: not in the lock" for file in sorted(set(have["files"]) - set(entry["files"])))
    problems.extend(f"{name}: not in the lock" for name, entry in sorted(linked["components"].items())
                    if name not in weights and entry.get("present", True))
    return problems


def file_matches(path: Path, remote: dict, known_sha256: str | None = None) -> bool:
    if path.is_symlink() or not path.is_file() or path.stat().st_size != remote.get("size"):
        return False
    if remote.get("sha256"):
        return (known_sha256 or inventory.sha256_file(path)) == remote["sha256"]
    return bool(remote.get("blob")) and inventory.git_blob_id(path) == remote["blob"]


def replace_file(source: Path, target: Path, relative):
    destination = inside(target, relative)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Drop the hard link first, so nothing is ever written through to the live file.
    destination.unlink(missing_ok=True)
    os.replace(source, destination)


def component_plan(slot: Path, name: str, entry: dict, item: dict, fetch) -> dict:
    revision, repo_id = item["upstream_revision"], item["repo"]
    path = PurePosixPath(entry["path"])
    target = inside(slot, path)
    if path.parts[0] != "models" or not target.is_dir():
        raise SlotError(f"{name}: unexpected component path {entry['path']!r}")
    manifest = tree(repo_id, revision, fetch)
    local = entry.get("files", {})
    if not entry.get("mirror", True):
        manifest = {file: value for file, value in manifest.items() if file in local}
    needed = sorted(file for file, remote in manifest.items()
                    if not file_matches(inside(target, file), remote, (local.get(file) or {}).get("sha256")))
    removed = sorted(set(local) - set(manifest)) if entry.get("mirror", True) else []
    return dict(target=target, manifest=manifest, needed=needed, removed=removed,
                size=sum(manifest[file]["size"] or 0 for file in needed))


def download_size(staging: Path, needed: list[str]) -> int:
    finished = (inside(staging, name) for name in needed)
    files = list(finished) + list((staging / BOOKKEEPING).rglob("*.incomplete"))
    count = 0
    for path in files:
        try:
            if not path.is_symlink():
                count += path.stat().st_size
        except FileNotFoundError:  # hf just renamed the partial download
            pass
    return count


def install_component(slot: Path, name: str, entry: dict, item: dict, repo: Path, fetch, run, log, env, *,
                      plan=None, progress=None) -> dict:
    revision, repo_id = item["upstream_revision"], item["repo"]
    plan = component_plan(slot, name, entry, item, fetch) if plan is None else plan
    target, manifest, needed, removed, size = (plan[key] for key in ("target", "manifest", "needed", "removed", "size"))
    staging = slot / ".staging" / name.replace("/", "_")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    log_path = slot / f"download-{name.replace('/', '_')}.log"
    log(f"downloading {len(needed)} file(s) of {repo_id}@{revision[:7]} ({size / 1e9:.2f} GB), log {log_path}")
    if needed:
        polling = {"on_poll": lambda: progress(min(size, download_size(staging, needed)))} if progress else {}
        run([str(repo / "tools/hf-download.sh"), repo_id, str(staging), str(log_path), revision, *needed],
            check=True, env=env, **polling)
        words = log_path.read_text(encoding="utf-8", errors="replace").split()
        if not words or words[-1] != "DONE":
            raise SlotError(f"download of {repo_id} failed, see {log_path}")
    bad = [file for file in needed if not file_matches(inside(staging, file), manifest[file])]
    if bad:
        raise SlotError(f"{name}: downloaded files do not match {repo_id}@{revision}: {', '.join(bad)}")
    for file in needed:
        replace_file(inside(staging, file), target, file)
        metadata = staging / BOOKKEEPING / f"{file}.metadata"
        if metadata.is_file() and not metadata.is_symlink():
            replace_file(metadata, target, BOOKKEEPING / f"{file}.metadata")
        else:
            inside(target, BOOKKEEPING / f"{file}.metadata").unlink(missing_ok=True)
    for file in removed:
        inside(target, file).unlink(missing_ok=True)
        inside(target, BOOKKEEPING / f"{file}.metadata").unlink(missing_ok=True)
    shutil.rmtree(staging)
    if progress:
        progress(size)
    return dict(component=name, repo=repo_id, revision=revision, files=needed, removed=removed, bytes=size)


def update_weights(slot: Path, repo: Path, lock: dict, fetch=get_json, run=subprocess.run, log=print,
                   env=None) -> list[dict]:
    """Bring weight components that changed upstream to the checked revision, inside the slot only."""
    report = run_check(lock, fetch)
    downloads = []
    for item in report["components"]:
        name = item["component"]
        if item["status"] == "error":
            log(f"warning: {name}: {item['error']}; keeping the live files")
        if item["status"] != WEIGHTS_CHANGED or name.endswith(".upstream") or not item["repo"]:
            continue
        downloads.append(install_component(slot, name, lock["components"][name], item, repo, fetch, run, log,
                                           env))
    return downloads


def install_targets(slot, repo, lock, targets, fetch, run, log, env, emit):
    if not targets:
        emit("step", step="download", state="skipped", detail="Model files are up to date")
        return []
    emit("step", step="download", state="start", detail="Downloading model files")
    entries = lock["components"]
    plans = []
    for name, revision in targets.items():
        entry = entries[name]
        item = dict(repo=entry["repo"], upstream_revision=revision)
        plans.append((name, item, component_plan(slot, name, entry, item, fetch)))
    total = sum(plan["size"] for _, _, plan in plans)
    done = 0
    last = -1

    def progress(amount):
        nonlocal last
        if done + amount > last:
            last = done + amount
            emit("progress", step="download", done=last, total=total, eta_seconds=None)

    progress(0)
    downloads = []
    for name, item, plan in plans:
        downloads.append(install_component(slot, name, entries[name], item, repo, fetch, run, log, env,
                                           plan=plan, progress=progress))
        done += plan["size"]
    emit("step", step="download", state="done", detail="Model files ready")
    return downloads


def create(name: str, *, mflux: str | None = None, from_lock: bool = False, repo: Path | None = None,
           root: Path | None = None, live_engine: Path | None = None, run=subprocess.run, fetch=get_json,
           log=print, targets=None, emit=None, clean_on_error=False, before_cleanup=None) -> Path:
    repo = repo or repo_root()
    root = root or repo / SLOTS_DIR
    live_engine = live_engine or repo / "engine"
    mflux_spec = mflux_requirement(mflux, fetch) if mflux else None
    check_root(root)
    root.mkdir(exist_ok=True)
    slot = resolve_slot(root, name)
    if slot.exists() or slot.is_symlink():
        raise SlotError(f"{slot} already exists")
    creating = True
    try:
        try:
            slot.mkdir()
        except OSError:
            # A concurrent mkdir or a permissions failure leaves this path unowned.
            creating = False
            raise
        (slot / MARKER).write_text(dump_json(dict(name=slot.name, created=datetime.now().astimezone().isoformat())),
                                   encoding="utf-8")
        (slot / INCOMPLETE).write_text("building\n", encoding="utf-8")
        commit = export_code(slot, run)
        log(f"code from {commit[:8]}; linking models from {live_engine / 'models'}")
        mirror_tree(live_engine / "models", slot / "models")
        env = slot_env(slot)
        linked = linked_lock(slot)
        if targets is not None:
            env["HF_CLI"] = str(engine_python(live_engine).with_name("hf"))
            downloads = install_targets(slot, repo, linked, targets, fetch, run, log, env, emit)
        elif from_lock:
            problems = lock_mismatches(read_lock(slot), linked)
            if problems:
                raise SlotError("the live weights do not match versions.lock.json:\n  " + "\n  ".join(problems))
            downloads = []
        else:
            downloads = update_weights(slot, repo, linked, fetch, run, log, env)
        log("building .venv")
        if emit:
            emit("step", step="install", state="start", detail="Installing the engine")
        if targets is None:
            build_venv(slot, live_engine, mflux_spec, run, env)
        else:
            pins = inventory.freeze(engine_python(live_engine), run)
            build_venv(slot, live_engine, mflux_spec, run, env, pins=pins)
            if mflux_spec and mflux_spec not in pins.splitlines():
                wheels = inside(slot, OFFLINE_WHEELS)
                wheels.mkdir(parents=True)
                run([str(engine_python(slot)), "-m", "pip", "wheel", "--no-deps", "--disable-pip-version-check",
                     "--wheel-dir", str(wheels), mflux_spec], check=True, env=env, capture_output=True, text=True)
                # Verify the same wheel that switch will install.
                result = install_wheels(slot, slot, wheels, [mflux_spec], run)
                if result.returncode:
                    raise SlotError(f"could not install the cached wheel for {mflux_spec}: {result.stderr}")
        inventory.write(slot, slot, run)
        if emit:
            emit("step", step="install", state="done", detail="Engine installed")
        info = dict(name=slot.name, code_commit=commit, live_engine=str(live_engine), mflux=mflux_spec,
                    from_lock=from_lock, downloads=downloads)
        (slot / SLOT_INFO).write_text(dump_json(info), encoding="utf-8")
        for scratch in SCRATCH:
            if targets is not None and scratch == ".pip-cache":
                continue
            if (slot / scratch).is_dir() and not (slot / scratch).is_symlink():
                shutil.rmtree(slot / scratch)
        (slot / INCOMPLETE).unlink()
    except BaseException:
        if clean_on_error and creating and slot.is_dir() and not slot.is_symlink():
            if before_cleanup:
                before_cleanup()
            remove_contents(slot)
        elif creating:
            log(f"slot {slot.name} is incomplete; remove it with: python -m model_update.slot remove {slot.name}")
        raise
    return slot


def is_slot(path: Path) -> bool:
    marker = path / MARKER
    return path.is_dir() and not path.is_symlink() and marker.is_file() and not marker.is_symlink()


def list_slots(root: Path) -> list[dict]:
    slots = []
    if not check_root(root).is_dir():
        return slots
    for child in sorted(root.iterdir()):
        if not is_slot(child):
            continue
        item = dict(name=child.name, path=str(child), complete=not (child / INCOMPLETE).exists(), mflux=None)
        try:
            item["mflux"] = read_lock(child)["components"]["mflux"]["version"]
        except (OSError, ValueError, KeyError):
            pass
        slots.append(item)
    return slots


def remove(root: Path, name: str) -> Path:
    slot = resolve_slot(root, name)
    if not slot.is_dir():
        raise SlotError(f"no slot at {slot}")
    if not is_slot(slot):
        raise SlotError(f"{slot} has no {MARKER} marker; only directories made by slot create are removed")
    remove_contents(slot)
    return slot


def remove_contents(path: Path):
    """Leave the marker in place until the remaining slot can be identified as empty."""
    marker = path / MARKER
    for child in path.iterdir():
        if child == marker:
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()
    marker.unlink(missing_ok=True)
    path.rmdir()


def main(argv=None, root: Path | None = None):
    """root is only a test hook: the command line always uses <repo>/engine-slots."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    create_parser = commands.add_parser("create")
    create_parser.add_argument("name")
    create_parser.add_argument("--mflux", help="PyPI version or GitHub commit sha")
    create_parser.add_argument("--from-lock", action="store_true",
                               help="use the locked weights (the live files must match), download nothing")
    create_parser.add_argument("--live-engine", type=Path, help="engine whose venv and models to start from")
    commands.add_parser("list")
    remove_parser = commands.add_parser("remove")
    remove_parser.add_argument("name")
    args = parser.parse_args(argv)
    repo = repo_root()
    root = root or repo / SLOTS_DIR
    try:
        if args.command == "create":
            print(create(args.name, mflux=args.mflux, from_lock=args.from_lock, repo=repo, root=root,
                         live_engine=args.live_engine))
        elif args.command == "list":
            for item in list_slots(root):
                state = "" if item["complete"] else "  (incomplete)"
                print(f"{item['name']:<24} mflux {item['mflux'] or '?':<12} {item['path']}{state}")
        else:
            print(f"removed {remove(root, args.name)}")
    except (SlotError, subprocess.CalledProcessError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
