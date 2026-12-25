"""How much memory there is, letting go of what MLX and PyTorch keep, and a log line with what the process takes."""

from __future__ import annotations

import ctypes
import errno
import functools
import gc
import logging
import os
import sys

MB = 2**20
GB = 2**30
LOW_MEMORY_THRESHOLD_BYTES = 32 * GB
LOW_MEMORY_CACHE_LIMIT_BYTES = 512 * MB
HIGH_MEMORY_CACHE_LIMIT_BYTES = 2 * GB

_MACH_TASK_BASIC_INFO = 20
logger = logging.getLogger(__name__)
_LIBC = None

# What says, in words, that the computer or the graphics card had no memory left: PyTorch's allocators (of the card and
# of the computer), CUDA and HIP, OpenCV, safetensors (whose errors carry Windows' number only in their text, and the
# rest of it in the system's language).
OUT_OF_MEMORY = ("out of memory", "out_of_memory", "outofmemory", "insufficient memory", "failed to allocate",
                 "alloc_failed", "not_enough_memory", "not enough memory", "can't allocate memory", "cannot allocate memory",
                 "could not allocate memory", "paging file is too small", "os error 1455", "winerror 1455",
                 "error code: <1455>")
# Windows: not enough memory, not enough storage, no system resources, the paging file too small.
WINDOWS_OUT_OF_MEMORY = (8, 14, 1450, 1455)


def out_of_memory(error) -> bool:
    """Whether `error`, or what it came of, says that the computer or the card had no memory left."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, MemoryError) or type(error).__name__ == "OutOfMemoryError":
            return True
        if isinstance(error, OSError) and (
                error.errno == errno.ENOMEM or getattr(error, "winerror", None) in WINDOWS_OUT_OF_MEMORY):
            return True
        text = str(error).lower()
        if any(words in text for words in OUT_OF_MEMORY):
            return True
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    return False


def _libc():
    global _LIBC
    if _LIBC is None:
        libc = ctypes.CDLL(None)
        libc.mach_task_self.restype = ctypes.c_uint32
        libc.task_info.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        libc.task_info.restype = ctypes.c_int32
        _LIBC = libc
    return _LIBC


class _TimeValue(ctypes.Structure):
    _fields_ = [("seconds", ctypes.c_int32), ("microseconds", ctypes.c_int32)]


class _MachTaskBasicInfo(ctypes.Structure):
    _fields_ = [
        ("virtual_size", ctypes.c_uint64),
        ("resident_size", ctypes.c_uint64),
        ("resident_size_max", ctypes.c_uint64),
        ("user_time", _TimeValue),
        ("system_time", _TimeValue),
        ("policy", ctypes.c_int32),
        ("suspend_count", ctypes.c_int32),
    ]


@functools.lru_cache(maxsize=1)
def unified_memory_bytes() -> int | None:
    """Return total unified/physical memory in bytes, read once without a subprocess."""
    if sys.platform == "darwin":
        try:
            libc = _libc()
            value = ctypes.c_uint64(0)
            size = ctypes.c_size_t(ctypes.sizeof(value))
            rc = libc.sysctlbyname(b"hw.memsize", ctypes.byref(value), ctypes.byref(size), None, 0)
            if rc == 0 and value.value > 0:
                return int(value.value)
        except (OSError, AttributeError):
            pass
    if sys.platform == "win32":
        from . import windows

        there = windows.system_memory()
        return there and there[0]
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages * page_size)
    except (ValueError, OSError, AttributeError):
        pass
    return None


def mlx_cache_limit_bytes(memory_bytes: int | None = None) -> int:
    """512 MB on machines with <= 32 GB unified memory, 2 GB above that."""
    total = unified_memory_bytes() if memory_bytes is None else memory_bytes
    if total is not None and total <= LOW_MEMORY_THRESHOLD_BYTES:
        return LOW_MEMORY_CACHE_LIMIT_BYTES
    return HIGH_MEMORY_CACHE_LIMIT_BYTES


def configure_mlx_cache(mx=None, *, memory_bytes: int | None = None) -> int:
    """Set MLX's cache limit for this machine's unified memory and return the byte limit."""
    limit = mlx_cache_limit_bytes(memory_bytes)
    if mx is None:
        mx = sys.modules.get("mlx.core")
    if mx is not None:
        set_limit = getattr(mx, "set_cache_limit", None)
        if callable(set_limit):
            set_limit(limit)
    return limit


def clear_mlx_cache(mx=None) -> None:
    """Collect Python objects and clear MLX's buffer cache if MLX is loaded."""
    gc.collect()
    if mx is None:
        mx = sys.modules.get("mlx.core")
    if mx is not None:
        clear = getattr(mx, "clear_cache", None)
        if callable(clear):
            clear()


def read_weights(*parts) -> None:
    """Reads the weights of MLX modules (or trees of arrays) from the disk now. MLX reads a checkpoint only once
    something is computed with it, and what is computed while the numbers are still coming in is now and then wrong
    (MLX 0.32.4 with the computer busy: 3 of 58 pictures of a small Qwen VAE, none of 263 with its weights read
    first). Called right before a part is first used, so that no more of a model is in memory than before."""
    import mlx.core as mx

    mx.eval([part.parameters() if hasattr(part, "parameters") else part for part in parts])


def empty_torch_cache() -> None:
    """Gives back the memory PyTorch keeps on the graphics card (Apple, NVIDIA, AMD), if PyTorch is loaded."""
    gc.collect()
    torch = sys.modules.get("torch")
    for card, there in (("mps", ("backends", "mps")), ("cuda", ("cuda",))):
        try:
            part = torch
            for name in there:
                part = getattr(part, name)
            if part.is_available():
                getattr(torch, card).empty_cache()
        except Exception:
            pass


def current_resident_bytes() -> int | None:
    """What the process takes of the computer's memory now; None where the system does not say (Linux)."""
    if sys.platform == "win32":
        from . import windows

        taken = windows.process_memory()
        return taken and taken[0]
    if sys.platform != "darwin":
        return None
    try:
        libc = _libc()
        info = _MachTaskBasicInfo()
        count = ctypes.c_uint32(ctypes.sizeof(info) // ctypes.sizeof(ctypes.c_uint32))
        kr = libc.task_info(libc.mach_task_self(), _MACH_TASK_BASIC_INFO, ctypes.byref(info), ctypes.byref(count))
        if kr == 0:
            return int(info.resident_size)
    except (OSError, AttributeError):
        pass
    return None


def peak_resident_bytes() -> int:
    """The most the process has taken of the computer's memory."""
    if sys.platform == "win32":
        from . import windows

        taken = windows.process_memory()
        return taken[1] if taken else 0
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def process_memory() -> dict[str, int]:
    """Current and peak process resident memory in bytes."""
    peak = peak_resident_bytes()
    current = current_resident_bytes()
    if current is None:
        current = peak
    return {"rss_bytes": current, "peak_rss_bytes": peak}


def log_phase(phase: str, **details) -> dict[str, int]:
    """Log one line for the worker diagnostics log with current/peak RSS and loaded MLX stats."""
    stats = process_memory()
    parts = [
        f"memory phase={phase}",
        f"rss_mb={stats['rss_bytes'] / MB:.1f}",
        f"peak_rss_mb={stats['peak_rss_bytes'] / MB:.1f}",
    ]
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        for label, attr in (("mlx_active_mb", "get_active_memory"), ("mlx_cache_mb", "get_cache_memory")):
            fn = getattr(mx, attr, None)
            if callable(fn):
                try:
                    parts.append(f"{label}={float(fn()) / MB:.1f}")
                except Exception:
                    pass
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_initialized():
                from .pytorch import device as devices

                card = devices.current().torch
                parts.append(f"card_mb={torch.cuda.memory_allocated(card) / MB:.1f}")
                parts.append(f"card_peak_mb={torch.cuda.max_memory_allocated(card) / MB:.1f}")
        except Exception:
            pass
    for key, value in details.items():
        if value is not None:
            parts.append(f"{key}={value}")
    logger.info(" ".join(parts))
    return stats
