"""Which library the models run on: MLX on a Mac, PyTorch on a PC with an NVIDIA or AMD graphics card (`pytorch`).
`AIGC_ENGINE_BACKEND` (`mlx` or `torch`) says otherwise, to try the PC's half on a Mac."""

import os
import sys

ENV = "AIGC_ENGINE_BACKEND"
NAMES = ("mlx", "torch")


class NoDevice(RuntimeError):
    """There is no graphics card the models could run on."""


def library():
    wanted = os.environ.get(ENV, "").strip().lower()
    if wanted and wanted not in NAMES:
        raise ValueError(f"{ENV} must be one of {', '.join(NAMES)}: {wanted!r}")
    return wanted or ("mlx" if sys.platform == "darwin" else "torch")


def on_torch():
    return library() == "torch"


def hardware():
    """What the worker tells of itself in `ready`: `backend` "mlx", or under PyTorch "cuda", "rocm" (AMD), "mps", "cpu"
    or "none" (no card it can use), there with the card's name and memory."""
    if not on_torch():
        return dict(backend="mlx")
    from .memory import out_of_memory
    from .pytorch import device as devices

    try:
        device = devices.current()
        memory = devices.total_bytes(device)
    except Exception as error:  # noqa: BLE001 - a card full at the start must not end the worker before `ready`
        if not isinstance(error, NoDevice) and not out_of_memory(error):
            raise
        return dict(backend="none", device=None, device_error=str(error) or "The graphics card is out of memory.")
    return dict(backend=device.backend, device=device.name, device_memory=memory)


def need_card():
    """NoDevice on a PC without a card the models can run on."""
    if on_torch():
        from .pytorch import device as devices

        devices.current()


def card_lost():
    """Whether the card this process has used stopped answering; False where none was ever asked for."""
    devices = sys.modules.get(f"{__package__}.pytorch.device")
    return on_torch() and devices is not None and devices.lost()


def image_backend():
    """What draws and edits, nothing loaded yet."""
    if on_torch():
        from .pytorch.backend import TorchBackend

        return TorchBackend()
    from .mflux_backend import MfluxBackend

    return MfluxBackend()


def holding():
    """Whether models are in memory that the worker did not load itself: on a PC the edit model stays between jobs."""
    if not on_torch() or "aigc_engine.pytorch.residency" not in sys.modules:
        return False
    from .pytorch.residency import shared

    return bool(shared().models)


def let_go():
    """Those go."""
    if holding():
        from .pytorch.residency import shared

        shared().release()
