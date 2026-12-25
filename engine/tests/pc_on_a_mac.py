"""Makes a process on a Mac what the engine finds on a PC: what Windows does not have is not there, and what runs only on
a Mac cannot be imported. `test_pc.py` uses it."""

import importlib.metadata
import os
import sys
from pathlib import Path
from types import SimpleNamespace

# Loaded while this is still a Mac: they look at the system for themselves.
import cv2  # noqa: F401
import multiprocessing  # noqa: F401
import platform
import subprocess  # noqa: F401
import tempfile  # noqa: F401
import threading  # noqa: F401
import torch  # noqa: F401
import transformers  # noqa: F401

ENGINE = Path(__file__).resolve().parents[1]
NOT_ON_A_PC = ("mlx", "mlx.core", "mlx.nn", "mflux", "fcntl", "resource", "pwd", "grp", "termios")
NOT_IN_OS = ("killpg", "setpgid", "O_DIRECTORY", "O_NOFOLLOW", "O_CLOEXEC", "getpgid", "fork", "uname")
_locked = set()


def _locking(fd, mode, length):
    file = os.fstat(fd).st_ino
    if mode == 0:
        _locked.discard(file)
    elif file in _locked:
        raise PermissionError(13, "Permission denied")
    else:
        _locked.add(file)


def _version(name, found=importlib.metadata.version):
    if name in NOT_ON_A_PC:
        raise importlib.metadata.PackageNotFoundError(name)
    return found(name)


def become_a_pc():
    platform.platform(), platform.uname()  # asked once and kept
    importlib.metadata.version = _version
    if str(ENGINE) not in sys.path:
        sys.path.insert(0, str(ENGINE))
    for name in [name for name in sys.modules if name.split(".")[0] in NOT_ON_A_PC]:
        del sys.modules[name]
    sys.modules.update(dict.fromkeys(NOT_ON_A_PC), msvcrt=SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0, locking=_locking))
    sys.platform = "win32"
    for name in NOT_IN_OS:
        if hasattr(os, name):
            delattr(os, name)
    os.O_BINARY = 0

    from aigc_engine import windows

    windows.process_memory = lambda: (1 << 30, 1 << 30)
    windows.system_memory = lambda: (24 << 30, 12 << 30)
    windows.alive = lambda pid: pid == os.getpid()
    windows.take_children_along = lambda: None
