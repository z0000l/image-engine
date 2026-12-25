#!/bin/bash
# install.sh: build the engine's Python environment (engine/.venv) from engine/requirements.lock.
#   tools/install.sh [--python PATH]
# Needs an Apple silicon Mac and Python 3.12. Downloads packages only, no models: those come with
# `engine/.venv/bin/python engine/model_presence.py download PART...` (`status` lists the parts).
# An existing environment is left alone.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
venv="$root/engine/.venv"
python=""
while [ $# -gt 0 ]; do
  case "$1" in
    --python) python="${2:?--python needs a path}"; shift ;;
    *) echo "usage: $0 [--python PATH]" >&2; exit 2 ;;
  esac
  shift
done
[ "$(uname -s)-$(uname -m)" = "Darwin-arm64" ] || { echo "the MLX engine needs an Apple silicon Mac" >&2; exit 1; }
if [ -e "$venv" ] || [ -L "$venv" ]; then echo "$venv already exists; nothing to do"; exit 0; fi
python="${python:-$(command -v python3.12 || true)}"
[ -n "$python" ] || { echo "Python 3.12 not found; pass --python PATH" >&2; exit 1; }
"$python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' || { echo "$python is not Python 3.12" >&2; exit 1; }

trap 'echo "install failed; remove $venv before trying again" >&2' ERR
"$python" -m venv "$venv"
"$venv/bin/python" -m pip install --disable-pip-version-check -r "$root/engine/requirements.lock"
"$venv/bin/python" -c 'import mlx.core, mflux'
echo "engine ready: $venv/bin/python $root/engine/worker.py"
