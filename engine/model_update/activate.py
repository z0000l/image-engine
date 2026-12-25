"""Apply a verified slot and exchange the current and previous engine versions."""

import re
import shutil
import tempfile
import uuid
from pathlib import Path, PurePosixPath

from . import LOCK_NAME, REQUIREMENTS_NAME, engine_python, inventory, slot
from .activation_journal import JOURNAL, OBSOLETE_MODELS, OBSOLETE_VENV, Journal, Moves, remove_empty_tree
from .app_state import LEGACY_VENV, UpdateError, directory, display, fingerprint, read_json

NOT_PREPARED = "No new version is prepared"
NO_PREVIOUS = "There is no previous version to roll back to"
PIN = re.compile(r"([A-Za-z0-9_.-]+)(?:==|\s+@\s+).+")
WHEEL_PIN = re.compile(r"[A-Za-z0-9_.-]+==[A-Za-z0-9_.!+-]+")
OFFLINE_INSTALL_ERROR = "Offline install packages are missing, prepare again"


def requirements(text):
    """Map normalized distribution names to the exact freeze lines."""
    pins = {}
    for pin in (line.strip() for line in text.splitlines()):
        if not pin or pin.startswith("#"):
            continue
        match = PIN.fullmatch(pin)
        if not match:
            raise UpdateError("Invalid list of installed versions")
        name = re.sub(r"[-_.]+", "-", match[1]).lower()
        if name in pins:
            raise UpdateError("Invalid list of installed versions")
        pins[name] = pin
    return pins


def changed_pins(expected, present):
    return [pin for name, pin in expected.items() if present.get(name) != pin]


def local_wheels(prepared, changed):
    wheels = directory(prepared, slot.OFFLINE_WHEELS)
    if not all(WHEEL_PIN.fullmatch(pin) for pin in changed) or not wheels.is_dir():
        raise UpdateError(OFFLINE_INSTALL_ERROR)
    for path in wheels.iterdir():
        if path.is_symlink() or not path.is_file() or path.suffix != ".whl":
            raise UpdateError(OFFLINE_INSTALL_ERROR)
    return wheels


def install(live, prepared, run):
    python = engine_python(live)
    expected = requirements(slot.inside(prepared, REQUIREMENTS_NAME).read_text(encoding="utf-8"))
    present = requirements(inventory.freeze(python, run))
    changed = changed_pins(expected, present)
    if changed:
        wheels = local_wheels(prepared, changed)
        result = slot.install_wheels(live, prepared, wheels, changed, run)
        if result.returncode:
            raise UpdateError(OFFLINE_INSTALL_ERROR) from ValueError((result.stderr or result.stdout).strip())
        present = requirements(inventory.freeze(python, run))
    if present != expected:
        raise UpdateError("The installed versions differ from the verified ones")


def model_file(base, relative):
    path = slot.inside(base, relative)
    if path.exists() and not path.is_file():
        raise UpdateError("Unsafe model file path")
    return path


def model_changes(live, prepared, info):
    """Track presence on both sides, including deletions, additions and their metadata."""
    changes = {}
    for item in info["downloads"]:
        name = item["component"]
        if name not in ("moss", "moss-dmd8"):
            raise UpdateError("Invalid model update list")
        component = PurePosixPath(inventory.COMPONENTS[name]["path"]).relative_to("models")
        for file in [*item["files"], *item["removed"]]:
            # Check the manifest filename on its own before joining it to the component.
            model_file(prepared / component, file)
            for relative in (component / file, component / slot.BOOKKEEPING / f"{file}.metadata"):
                new = model_file(prepared, relative).exists()
                old = model_file(live, relative).exists()
                if new or old:
                    changes[relative.as_posix()] = dict(path=relative.as_posix(), current=new, previous=old)
    return list(changes.values())


def prepared_slot(repo, prepared):
    if not prepared:
        raise UpdateError(NOT_PREPARED)
    name = prepared["slot"]
    if not isinstance(name, str) or not slot.SLOT_NAME.fullmatch(name):
        raise UpdateError("Unsafe folder for the new version")
    root = repo / slot.SLOTS_DIR
    path = slot.resolve_slot(root, name)
    if not slot.is_slot(path) or slot.inside(path, slot.INCOMPLETE).exists():
        raise UpdateError(NOT_PREPARED)
    return path


def retire(moves, prepared):
    trash = slot.resolve_slot(prepared.parent, f"discard-{uuid.uuid4().hex}")
    moves.move(prepared, trash)
    return trash


def remove_retired(trash, log):
    try:
        slot.remove(trash.parent, trash.name)
    except (OSError, slot.SlotError) as exc:
        log(str(exc))


def remove_obsolete(base, name):
    path = directory(base, name)
    if path.resolve() != base / name:
        raise UpdateError("Unsafe backup folder for the previous version")
    if path.exists():
        shutil.rmtree(path)


def begin(state, repo, command, after, *, name=None, hold=None):
    before = dict(current=state.current(), previous=state.read("previous.json"), prepared=state.read("prepared.json"))
    journal = Journal(state, repo, dict(command=command, phase="moving", before=before, after=dict(before, **after),
                                        moves=[], slot=name, hold=hold))
    journal.save()
    return journal


def recover(state, repo):
    data = state.read(f"{JOURNAL}.json")
    if data is None:
        return
    journal = Journal(state, repo, data)
    command, phase = data["command"], data["phase"]
    if command not in ("adopt", "switch", "rollback") or phase not in ("moving", "committed", "aborted"):
        raise UpdateError("Invalid update recovery record")
    if phase == "moving":
        Moves(journal).undo()
        if command == "switch" and data.get("installing"):
            journal.restore_runtime(state.engine / ".venv", state.engine / ".venv-prev.new")
        journal.save(phase="aborted")
        phase = "aborted"
    if phase == "committed":
        state.save(**data["after"])
    if command == "switch":
        if phase == "aborted":
            staged_venv = directory(state.engine, ".venv-prev.new")
            if staged_venv.exists():
                # The restored live venv is already in place. Only the discarded copy remains.
                Moves().move(staged_venv, directory(state.path, OBSOLETE_VENV))
            remove_empty_tree(directory(state.path, "prev-models.new"))
        remove_obsolete(state.path, OBSOLETE_VENV)
        if phase == "committed":
            remove_obsolete(state.path, OBSOLETE_MODELS)
            root = repo / slot.SLOTS_DIR
            name = data["slot"]
            if not slot.SLOT_NAME.fullmatch(name):
                raise UpdateError("Unsafe folder for the new version")
            candidate = slot.resolve_slot(root, name)
            if slot.is_slot(candidate):
                slot.remove(root, name)
            elif candidate.is_dir():
                candidate.rmdir()  # removal may have completed except for this final empty directory
    hold = journal.hold_path()
    if hold is not None:
        remove_empty_tree(hold)
    state.save(**{JOURNAL: None})


def adopt(state, repo, run):
    if state.read("previous.json") is not None:
        return
    previous = state.legacy(run)
    if previous is None:
        return
    journal = begin(state, repo, "adopt", dict(previous=previous))
    try:
        Moves(journal).move(state.engine / LEGACY_VENV, state.engine / ".venv-prev")
        journal.save(phase="committed")
    finally:
        recover(state, repo)


def switch(state, repo, run, emit):
    prepared = state.read("prepared.json")
    if prepared and not prepared["passed"]:
        raise UpdateError("The new version failed the checks and cannot be switched to")
    path = prepared_slot(repo, prepared)
    info = read_json(slot.inside(path, slot.SLOT_INFO))
    new = read_json(slot.inside(path, LOCK_NAME))
    old = state.current()
    if info["live_engine"] != str(state.engine) or info["baseline"] != fingerprint(old):
        raise UpdateError("The current engine has changed, prepare again")
    current_display, previous_display = display(new), display(old)
    live = directory(state.engine, ".venv")
    previous = directory(state.engine, ".venv-prev")
    next_previous = directory(state.engine, ".venv-prev.new")
    live_models = directory(state.engine, "models")
    new_models = directory(path, "models")
    prev_models = directory(state.path, "prev-models")
    next_models = directory(state.path, "prev-models.new")
    obsolete_venv = directory(state.path, OBSOLETE_VENV)
    obsolete_models = directory(state.path, OBSOLETE_MODELS)
    changes = model_changes(live_models, new_models, info)
    if not live.is_dir():
        raise UpdateError("Cannot find the current engine")
    if any(path.exists() for path in (next_previous, next_models, obsolete_venv, obsolete_models)):
        raise UpdateError("Found an unrecorded engine backup")
    after = dict(current=new, previous=dict(old, model_changes=changes), prepared=None)
    journal = begin(state, repo, "switch", after, name=path.name)
    try:
        emit("step", step="backup", state="start", detail="Backing up the current engine")
        run(["cp", "-Rp", str(live), str(next_previous)], check=True)
        journal.save(installing=True)
        emit("step", step="backup", state="done", detail="Current engine backed up")
        emit("step", step="install", state="start", detail="Switching the engine")
        install(state.engine, path, run)
        emit("step", step="install", state="done", detail="Engine installed")
        if changes:
            emit("step", step="weights", state="start", detail="Replacing model files")
        else:
            emit("step", step="weights", state="skipped", detail="Model files need no replacing")
        next_models.mkdir()
        moves = Moves(journal)
        for item in changes:
            relative = item["path"]
            target = model_file(live_models, relative)
            if item["previous"]:
                moves.move(target, model_file(next_models, relative))
            if item["current"]:
                moves.move(model_file(new_models, relative), target)
        if changes:
            emit("step", step="weights", state="done", detail="Model files replaced")
        # Publish the new backups only after install, freeze and all weight moves succeed.
        # Exchange keeps the superseded backups recoverable until the commit is durable.
        for staged, destination, obsolete in ((next_previous, previous, obsolete_venv),
                                              (next_models, prev_models, obsolete_models)):
            moves.move(staged, destination, swap=destination.exists())
            if staged.exists():
                moves.move(staged, obsolete)
        journal.save(phase="committed")
    finally:
        recover(state, repo)
    return dict(current=current_display, previous=previous_display)


def rollback(state, repo):
    previous = directory(state.engine, ".venv-prev")
    old = state.read("previous.json")
    if old is None or not previous.is_dir():
        raise UpdateError(NO_PREVIOUS)
    new = state.current()
    current_display, previous_display = display(old), display(new)
    live = directory(state.engine, ".venv")
    if not live.is_dir():
        raise UpdateError("Cannot find the current engine")
    live_models = directory(state.engine, "models")
    prev_models = directory(state.path, "prev-models")
    changes = old.get("model_changes", [])
    for item in changes:
        if (model_file(live_models, item["path"]).exists() != item["current"] or
                model_file(prev_models, item["path"]).exists() != item["previous"]):
            raise UpdateError("The backed up model files are incomplete")
    reversed_changes = [dict(item, current=item["previous"], previous=item["current"]) for item in changes]
    active = {key: value for key, value in old.items() if key != "model_changes"}
    after = dict(current=active, previous=dict(new, model_changes=reversed_changes))
    hold = Path(tempfile.mkdtemp(prefix="activate-", dir=state.path))
    journal = begin(state, repo, "rollback", after, hold=hold.name)
    try:
        moves = Moves(journal)
        moves.move(live, previous, swap=True)
        for item in changes:
            relative = item["path"]
            active = model_file(live_models, relative)
            saved = model_file(prev_models, relative)
            temp = model_file(hold, relative)
            if item["current"]:
                moves.move(active, temp)
            if item["previous"]:
                moves.move(saved, active)
            if item["current"]:
                moves.move(temp, saved)
        journal.save(phase="committed")
    finally:
        recover(state, repo)
    return dict(current=current_display, previous=previous_display)


def discard(state, repo, log):
    try:
        path = prepared_slot(repo, state.read("prepared.json"))
    except (KeyError, TypeError, ValueError, UpdateError, slot.SlotError) as exc:
        log(str(exc))
        state.save(prepared=None)
        return
    with Moves() as moves:
        trash = retire(moves, path)
        state.save(prepared=None)
    remove_retired(trash, log)
