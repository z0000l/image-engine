"""One model in memory at a time, across processes: an exclusive lock on the machine-wide model lock file (`flock`, on
Windows a locked byte; `system.py`).

`tools/when-quiet.sh` takes the same lock with lockf(1), which is BSD `flock(2)` locking (checked: a lockf holder
blocks a Python `fcntl.flock`, and the other way round), so the worker and the script exclude each other.

Two things about lockf(1) shape this file:

* Without `-k` it removes the lock file when it finishes. After getting the lock the file is therefore compared with
  the path (same inode), and the open is repeated when it was replaced.
* The command it runs inherits the lock's file descriptor, so that command already holds the lock. A second `flock` of
  the same file from inside it would wait for its own parent for ever. `when-quiet.sh` exports
  `AIGC_MODEL_LOCK_HELD=<its pid>` for that; while that process is alive the lock counts as held here, and this module
  neither takes nor releases anything.

A holder that sits idle must not keep a waiter out for ever (the app keeps its worker and model loaded). A waiting
`acquire` therefore keeps a marker file `<lock>.wanted` (its pid; touched about every second; removed when it is done)
and `waiter_present()` tells an idle holder that someone fresh and alive is waiting, so it can unload and `release`.

Standard library only. The lock is not re-entrant per call but idempotent: `acquire` on a held lock returns at once and
one `release` lets go.
"""

from __future__ import annotations

import os
import time
from threading import Lock

from . import paths, system
from .system import alive

ENV_HELD = "AIGC_MODEL_LOCK_HELD"
WANTED_SUFFIX = ".wanted"
# A marker older than this is not a waiter any more (a waiting process touches it about every second).
WANTED_FRESH = 5.0
WANTED_REFRESH = 1.0


def inherited_from(environ=None) -> bool:
    """True when `ENV_HELD` names a process that is still running (the holder `when-quiet.sh` started us under)."""
    value = (os.environ if environ is None else environ).get(ENV_HELD, "")
    try:
        return alive(int(value))
    except ValueError:
        return False


class ModelLock:
    def __init__(self, path=None, *, environ=None, poll=0.2, notify_every=5.0, clock=time.monotonic, sleep=time.sleep,
                 pid=None):
        self.path = paths.model_lock_path(environ) if path is None else path
        self.inherited = inherited_from(environ)
        self.pid = os.getpid() if pid is None else pid  # in the marker; a parameter for tests of two locks in one process
        self.poll = poll
        self.notify_every = notify_every
        self.clock = clock
        self.sleep = sleep
        self._fd = None
        self._mutex = Lock()
        self.wanted_path = f"{self.path}{WANTED_SUFFIX}"

    @property
    def owned(self) -> bool:
        """This process took the lock itself (not inherited): it is the one that can let go."""
        return self._fd is not None

    @property
    def held(self) -> bool:
        return self.inherited or self._fd is not None

    def try_acquire(self) -> bool:
        """Takes the lock if nobody else holds it; True when this process holds it afterwards."""
        with self._mutex:
            if self.held:
                return True
            fd = self._open_locked()
            if fd is None:
                return False
            self._fd = fd
            return True

    def acquire(self, cancelled=None, on_wait=None) -> bool:
        """Waits for the lock. `on_wait(seconds)` is called at once when it is busy and then every `notify_every`
        seconds; `cancelled()` is looked at every `poll` seconds. Returns False when cancelled, else True."""
        started = self.clock()
        next_notice = None
        marked = None
        try:
            while True:
                if self.try_acquire():
                    return True
                if cancelled is not None and cancelled():
                    return False
                now = self.clock()
                if marked is None or now - marked >= WANTED_REFRESH:
                    self._want()
                    marked = now
                if next_notice is None or now >= next_notice:
                    if on_wait is not None:
                        on_wait(now - started)
                    next_notice = now + self.notify_every
                self.sleep(self.poll)
        finally:
            if marked is not None:
                self._unwant()

    def waiter_present(self, fresh=WANTED_FRESH) -> bool:
        """For a holder: is another live process waiting for the lock right now? A marker of a dead process, or one
        nobody has touched for `fresh` seconds, does not count and is removed."""
        try:
            age = time.time() - os.stat(self.wanted_path).st_mtime
            with open(self.wanted_path) as marker:
                pid = int(marker.read().strip() or 0)
        except (OSError, ValueError):
            return False
        if pid == self.pid:
            return False
        if age > fresh or not alive(pid):
            try:
                os.unlink(self.wanted_path)
            except OSError:
                pass
            return False
        return True

    def _want(self):
        try:
            with open(self.wanted_path, "w") as marker:
                marker.write(f"{self.pid}\n")
        except OSError:
            pass

    def _unwant(self):
        try:
            with open(self.wanted_path) as marker:
                mine = marker.read().strip() == str(self.pid)
            if mine:
                os.unlink(self.wanted_path)
        except OSError:
            pass

    def release(self):
        with self._mutex:
            fd, self._fd = self._fd, None
        if fd is not None:
            system.unlock(fd)  # the file stays for the next holder

    def _open_locked(self):
        """The open file with the lock on it, or None when it is busy. Children do not get it."""
        while True:
            try:
                fd = os.open(self.path, os.O_RDONLY | os.O_CREAT, 0o666)
            except OSError:
                return None
            if not system.lock(fd):
                os.close(fd)
                return None
            if system.WINDOWS:
                return fd  # nobody can remove a file there while it is open
            try:
                same = os.fstat(fd).st_ino == os.stat(self.path).st_ino
            except OSError:
                same = False
            if same:
                return fd
            os.close(fd)  # lockf(1) removed the file it had locked: take the new one
