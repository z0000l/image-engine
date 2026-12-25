"""State and the single writer lock for the app's updater."""

import fcntl
import json
import os
import tempfile
import time
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from stat import S_ISREG

from . import LOCK_NAME, dump_json, inventory
from .slot import inside

LEGACY_VENV = ".venv-mflux-0.24.0"
BUSY_COMMANDS = {"prepare", "switch", "rollback"}
LOCK_WAIT = 2
LOCK_POLL = 0.05


class UpdateError(Exception):
    pass


def directory(base: Path, name: str) -> Path:
    path = inside(base, name)
    if path.exists() and not path.is_dir():
        raise UpdateError("Unsafe update folder")
    return path


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def write_atomic(path: Path, data: bytes):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        pending = Path(file.name)
        try:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
            file.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


class State:
    def __init__(self, engine: Path):
        self.engine = engine.resolve()
        self.path = directory(self.engine, ".state")

    def read(self, name):
        return read_json(inside(self.path, name))

    def save(self, **values):
        """Publish atomic files and restore already changed files if a later write fails."""
        paths = {inside(self.path, name + ".json"): value for name, value in values.items()}
        before = {path: path.read_bytes() if path.exists() else None for path in paths}
        changed = []
        try:
            for path, value in paths.items():
                changed.append(path)
                if value is None:
                    path.unlink(missing_ok=True)
                else:
                    write_atomic(path, dump_json(value).encode("utf-8"))
        except BaseException:
            for path in reversed(changed):
                if before[path] is None:
                    path.unlink(missing_ok=True)
                else:
                    write_atomic(path, before[path])
            raise

    def current(self):
        current = self.read("current.json") or read_json(inside(self.engine, LOCK_NAME))
        if current is None:
            raise UpdateError("Cannot find the current engine version")
        return current

    def legacy(self, run):
        venv = directory(self.engine, LEGACY_VENV)
        if not venv.exists() or directory(self.engine, ".venv-prev").exists():
            return None
        lock = self.current()
        components = {name: entry for name, entry in lock["components"].items()
                      if entry["kind"] not in ("python", "python-package")}
        components.update(inventory.runtime_components(venv / "bin/python", run))
        return dict(format=lock["format"], components=components)

    @contextmanager
    def lock_file(self, flags):
        path = inside(self.path, "update.lock")
        fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        try:
            info = os.fstat(fd)
            if not S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise UpdateError("Unsafe update lock file")
            yield fd
        finally:
            os.close(fd)

    @contextmanager
    def writer(self, command):
        self.path.mkdir(exist_ok=True)
        with self.lock_file(os.O_RDWR | os.O_CREAT) as fd:
            deadline = time.monotonic() + LOCK_WAIT
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError as exc:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise UpdateError("Another update is in progress") from exc
                    time.sleep(min(LOCK_POLL, remaining))
            os.pwrite(fd, command.ljust(8).encode("ascii"), 0)
            try:
                yield fd
            finally:
                os.pwrite(fd, b"        ", 0)

    def busy(self):
        try:
            with self.lock_file(os.O_RDONLY) as fd:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    command = os.pread(fd, 8, 0).decode("ascii", errors="replace").strip()
                    return command if command in BUSY_COMMANDS else None
        except FileNotFoundError:
            pass
        return None


def display(lock):
    if lock is None:
        return None
    entries = lock["components"]
    mflux = entries["mflux"]
    version, commit = mflux["version"], mflux.get("commit")
    moss = entries.get("moss", {})
    return dict(engine=dict(label=f"main {commit[:8]}" if commit else version, version=version, commit=commit,
                            date=mflux.get("date")),
                moss_weights=dict(label="SFT 8-bit", revision=moss.get("revision") or "", date=moss.get("date")),
                step_loras=[name for name in ("turbo4", "dmd8") if entries.get(f"moss-{name}", {}).get("present")])


def fingerprint(lock):
    return sha256(dump_json(lock).encode("utf-8")).hexdigest()
