"""The engine's directories, in one place.

`ENGINE_ROOT` is where the code lives (`engine/`). `HOME` is where the engine keeps what it downloads and writes:
the models, the LoRAs, the download staging folder and the Hugging Face cache. By default `HOME` is `ENGINE_ROOT`,
so `engine/models/`, `engine/.state/` stay exactly where they always were. Setting `AIGC_ENGINE_HOME` to an absolute
folder moves all of them under that folder (`<home>/models`, `<home>/.state`); the code, `versions.lock.json` and
the Python environment stay with the code.

The model lock is not under `HOME`: it excludes model loads on the whole machine (memory holds one model at a time),
whichever engine home the process runs on. It is in `/tmp`, on Windows in the user's temporary folder. `AIGC_MODEL_LOCK`
overrides its path (tests; a different machine layout).

This module imports nothing but the standard library, so a client or a script can read the layout without MLX.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ENV_HOME = "AIGC_ENGINE_HOME"
ENV_MODEL_LOCK = "AIGC_MODEL_LOCK"
ENV_PYTHON = "AIGC_ENGINE_PYTHON"
WINDOWS = sys.platform == "win32"
DEFAULT_MODEL_LOCK = os.path.join(tempfile.gettempdir(), "aigc-model.lock") if WINDOWS else "/tmp/aigc-model.lock"
VENV_PYTHON = ".venv/Scripts/python.exe" if WINDOWS else ".venv/bin/python"

ENGINE_ROOT = Path(__file__).resolve().parents[1]

MODELS_NAME = "models"
STAGING_NAME = "models/.download"
STATE_NAME = ".state"
HF_HOME_NAME = ".state/hf-home"
DOWNLOAD_LOCK_NAME = "models/.download.lock"


def engine_home(environ=None) -> Path:
    """`AIGC_ENGINE_HOME` when set (empty counts as unset), else the engine's own folder."""
    value = (os.environ if environ is None else environ).get(ENV_HOME, "")
    if not value:
        return ENGINE_ROOT
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{ENV_HOME} must be an absolute path: {value!r}")
    return path.resolve()


def model_lock_path(environ=None) -> Path:
    return Path((os.environ if environ is None else environ).get(ENV_MODEL_LOCK) or DEFAULT_MODEL_LOCK)


def models_dir(home: Path | None = None) -> Path:
    return (home or HOME) / MODELS_NAME


def loras_dir(home: Path | None = None) -> Path:
    return models_dir(home) / "loras"


def staging_dir(home: Path | None = None) -> Path:
    return (home or HOME) / STAGING_NAME


def state_dir(home: Path | None = None) -> Path:
    return (home or HOME) / STATE_NAME


def hf_home(home: Path | None = None) -> Path:
    return (home or HOME) / HF_HOME_NAME


def download_lock(home: Path | None = None) -> Path:
    return (home or HOME) / DOWNLOAD_LOCK_NAME


HOME = engine_home()
MODELS = models_dir()
LORAS = loras_dir()
STAGING = staging_dir()
STATE = state_dir()
HF_HOME = hf_home()
DOWNLOAD_LOCK = download_lock()
MODEL_LOCK = model_lock_path()


def engine_python(environ=None) -> Path:
    """The interpreter the command line scripts run on: `AIGC_ENGINE_PYTHON`, else that of the code's `.venv`."""
    value = (os.environ if environ is None else environ).get(ENV_PYTHON)
    return Path(value) if value else ENGINE_ROOT / VENV_PYTHON


def use_engine_python(argv=None, environ=None):
    """For `gen.py` and `moss.py`, which start with `#!/usr/bin/env python3` so no absolute path is in the file:
    run the script again on the engine's interpreter unless it already runs on it (or there is none to switch to)."""
    python = engine_python(environ)
    here, there = (os.path.normcase(os.path.abspath(path)) for path in (sys.executable, python))
    if python.is_file() and here != there:
        become([str(python), *(sys.argv if argv is None else argv)])


def become(command):
    """Runs a command instead of this process. Windows cannot: there it is waited for, and its exit code passed on."""
    if WINDOWS:
        sys.exit(subprocess.call(command))
    os.execv(command[0], command)
