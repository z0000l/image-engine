"""Record, check, stage and verify what the MOSS engine is made of (code, Python packages, weights).

Run the modules from `engine/`: `python -m model_update.inventory | check | slot | verify`.
"""

import json
import subprocess
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parents[1]
LOCK_NAME = "versions.lock.json"
REQUIREMENTS_NAME = "requirements.lock"


def repo_root(engine_dir: Path = ENGINE_DIR) -> Path:
    """The main checkout, also from a worktree (slots and the live engine live there)."""
    common = subprocess.run(["git", "-C", str(engine_dir), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                            check=True, capture_output=True, text=True).stdout.strip()
    return Path(common).parent


def engine_python(engine_dir: Path) -> Path:
    return engine_dir / ".venv/bin/python"


def read_lock(engine_dir: Path) -> dict:
    return json.loads((engine_dir / LOCK_NAME).read_text(encoding="utf-8"))


def dump_json(data) -> str:
    return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
