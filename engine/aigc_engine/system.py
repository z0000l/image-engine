"""What a process asks of its system and macOS and Windows answer differently: a lock on a file, whether another process
lives, ending a command with everything it started, the encoding of the standard streams. Standard library only."""

from __future__ import annotations

import os
import signal
import subprocess
import sys

WINDOWS = sys.platform == "win32"

if WINDOWS:
    import msvcrt

    from . import windows
else:
    import fcntl

# How to start a command that `end` can end. On Windows it also keeps a console window from opening for it.
APART = dict(creationflags=0x08000000) if WINDOWS else dict(start_new_session=True)  # CREATE_NO_WINDOW


def lock(fd) -> bool:
    """Takes the lock of an open file unless another open one has it. `unlock` lets go, and so does the process's end."""
    try:
        if WINDOWS:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)  # the first byte, whether the file has one or not
        else:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def unlock(fd):
    """Lets go of the lock and closes the file. Windows may take its time over the lock of a file that is only closed."""
    try:
        if WINDOWS:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    except OSError:
        pass
    finally:
        os.close(fd)


def alive(pid) -> bool:
    if WINDOWS:
        return 0 < pid < 1 << 32 and windows.alive(pid)
    try:
        if pid <= 0:
            return False
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # alive, owned by someone else
    except (ValueError, OverflowError):
        return False
    return True


def end(process, grace=1.0):
    """Ends a command started with `APART` and everything it started: on macOS asked first, then made to."""
    if WINDOWS:  # nothing there can be asked: a process without a window hears no request to close
        tool = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "taskkill.exe")
        try:
            subprocess.run([tool, "/T", "/F", "/PID", str(process.pid)], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, **APART)
        except (OSError, subprocess.TimeoutExpired):
            process.kill()
        return
    for number, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 0)):
        try:
            os.killpg(process.pid, number)
        except (ProcessLookupError, PermissionError):
            return
        if wait:
            try:
                process.wait(timeout=wait)
                return
            except subprocess.TimeoutExpired:
                pass


def take_children_along():
    """From here on, what this process starts ends with it. macOS has no such thing; a command there is ended by whoever
    hears the SIGTERM, which Windows does not have."""
    if WINDOWS:
        windows.take_children_along()


def install_sigterm(environ=None):
    """The app ends a script with SIGTERM: it becomes KeyboardInterrupt, so what the script started is ended too. Started
    by the app (`AIGC_OWN_PROCESS_GROUP=1`), the script also leads its own process group, which the app ends as a whole
    when the script does not stop in time. On Windows a script is ended without being asked."""
    if WINDOWS:
        take_children_along()
        return
    if (os.environ if environ is None else environ).get("AIGC_OWN_PROCESS_GROUP") == "1":
        try:
            os.setpgid(0, 0)
        except OSError:
            pass

    def handler(signum, frame):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, handler)


class Folder:
    """A folder opened once, for new files: nothing that is already there, a link to somewhere else least of all, is ever
    written to."""

    def __init__(self, path):
        self.path = path
        self.fd = None

    def __enter__(self):
        if not WINDOWS:
            self.fd = os.open(self.path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        elif os.path.islink(self.path) or os.path.isjunction(self.path) or not os.path.isdir(self.path):
            raise NotADirectoryError(self.path)
        return self

    def __exit__(self, *_):
        if self.fd is not None:
            os.close(self.fd)

    def new_file(self, name):
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if WINDOWS:
            return os.open(os.path.join(self.path, name), flags | os.O_BINARY, 0o600)
        return os.open(name, flags | os.O_NOFOLLOW, 0o600, dir_fd=self.fd)


def speak_utf8():
    """Standard streams in UTF-8 with plain line ends. A pipe on Windows would get the code page of the system's
    language, which has no letters for the others."""
    if WINDOWS:
        for stream, plain in ((sys.stdin, {}), (sys.stdout, dict(newline="\n")), (sys.stderr, dict(newline="\n"))):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace", **plain)
