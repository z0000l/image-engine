"""Write-ahead recovery for engine activation and rollback."""

import ctypes
import errno
import os
import signal
import sys
from contextlib import contextmanager
from pathlib import Path

from .app_state import LEGACY_VENV, UpdateError, directory
from .slot import SLOT_NAME, SLOTS_DIR, check_root, inside

JOURNAL = "activate-in-progress"
OBSOLETE_VENV = "obsolete-venv"
OBSOLETE_MODELS = "obsolete-models"


@contextmanager
def protect_activation():
    handlers = {}
    try:
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            handlers[sig] = signal.signal(sig, signal.SIG_IGN)
        yield
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def exchange(left, right):
    """Atomically exchange two paths so the app can still launch .venv/bin/python after a crash."""
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        result = libc.renamex_np(os.fsencode(left), os.fsencode(right), 0x00000002)  # RENAME_SWAP
    elif sys.platform == "linux":
        result = libc.renameat2(-100, os.fsencode(left), -100, os.fsencode(right), 2)  # AT_FDCWD, RENAME_EXCHANGE
    else:
        raise OSError(errno.ENOTSUP, "atomic rename exchange is unavailable")
    if result != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(left), None, str(right))


def identity(path):
    try:
        stat = path.lstat()
    except FileNotFoundError:
        return None
    if path.is_symlink():
        raise UpdateError("Unsafe update path")
    return [stat.st_dev, stat.st_ino]


class Moves:
    """Record rename intents before moving and reverse every safe move after a failure."""

    def __init__(self, journal=None):
        self.journal = journal
        self.entries = [] if journal is None else journal.data["moves"]

    def __enter__(self):
        return self

    def checked(self, path):
        return Path(path) if self.journal is None else self.journal.checked_path(path)

    def flush(self):
        if self.journal is not None:
            self.journal.save()

    def move(self, source, dest, *, swap=False):
        source, dest = self.checked(source), self.checked(dest)
        before, after = identity(source), identity(dest)
        if before is None or swap != (after is not None) or before == after:
            raise UpdateError("The update paths differ from the record")
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.entries.append(dict(source=str(source), dest=str(dest), before=before, after=after))
        self.flush()
        if swap:
            exchange(source, dest)
        else:
            source.rename(dest)

    def undo(self):
        errors = []
        for entry in reversed(self.entries):
            if entry.get("undone"):
                continue
            try:
                source, dest = self.checked(entry["source"]), self.checked(entry["dest"])
                before, after = entry["before"], entry["after"]
                actual = identity(source), identity(dest)
                if actual == (after, before):
                    if after is None:
                        dest.rename(source)
                    else:
                        exchange(source, dest)
                elif actual != (before, after):
                    raise UpdateError("The update paths differ from the record")
                entry["undone"] = True
                self.flush()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise UpdateError("Cannot recover the update, try again") from ExceptionGroup("activation recovery", errors)

    def __exit__(self, error, *_):
        if error is not None:
            self.undo()


def remove_empty_tree(path):
    """A holding directory may still contain the only copy of a file after a failed undo."""
    if not path.exists():
        return
    for parent, dirs, _ in os.walk(path, topdown=False):
        for name in dirs:
            (Path(parent) / name).rmdir()
    path.rmdir()


class Journal:
    def __init__(self, state, repo, data):
        self.state, self.repo, self.data = state, repo, data

    def save(self, **changes):
        self.data.update(changes)
        self.state.save(**{JOURNAL: self.data})

    def checked_path(self, raw):
        path = Path(raw)
        engine, state = self.state.engine, self.state.path
        if path in {engine / name for name in (".venv", ".venv-prev", ".venv-prev.new", LEGACY_VENV)}:
            return inside(engine, path.name)
        if path in {state / OBSOLETE_VENV, state / OBSOLETE_MODELS}:
            return inside(state, path.name)
        hold = self.hold_name()
        roots = [(engine, "models"), (state, "prev-models"), (state, "prev-models.new")]
        if hold:
            roots.append((state, hold))
        for base, name in roots:
            root = base / name
            if path.is_relative_to(root):
                return inside(base, path.relative_to(base))
        name = self.data.get("slot")
        if name and SLOT_NAME.fullmatch(name):
            root = check_root(self.repo / SLOTS_DIR)
            if path.is_relative_to(root / name):
                return inside(root, path.relative_to(root))
        raise UpdateError("Unsafe update folder")

    def restore_runtime(self, live, backup):
        live, backup = self.checked_path(live), self.checked_path(backup)
        pair = self.data.get("restore_runtime")
        if pair is None:
            pair = [identity(live), identity(backup)]
            if None in pair:
                raise UpdateError("The backup of the current engine is incomplete")
            self.save(restore_runtime=pair)
        actual = [identity(live), identity(backup)]
        if actual == pair:
            exchange(live, backup)
        elif actual != pair[::-1]:
            raise UpdateError("The backup of the current engine is incomplete")

    def hold_path(self):
        name = self.hold_name()
        return directory(self.state.path, name) if name else None

    def hold_name(self):
        name = self.data.get("hold")
        if name is not None and (not name.startswith("activate-") or not SLOT_NAME.fullmatch(name)):
            raise UpdateError("Unsafe update folder")
        return name
