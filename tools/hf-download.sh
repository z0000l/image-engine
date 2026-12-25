#!/bin/zsh
# dl.sh REPO DIR LOG [REVISION [FILE...]] : resumable download with retries over plain HTTP
# REVISION pins the commit and FILEs limit the download to those paths; the caller may set HF_HOME.
repo=$1 dir=$2 log=$3
shift 3
# Defaults are found from this script's own place (tools/ in the repository), never from an absolute path.
root=${0:A:h:h}
hf_cli=${HF_CLI:-$root/engine/.venv/bin/hf}
[[ -x $hf_cli ]] || hf_cli=hf
pin=()
if (( $# > 0 )); then pin=(--revision "$1"); shift; fi
for i in 1 2 3 4 5 6 7 8 9 10; do
  HF_HUB_DISABLE_XET=1 HF_HOME=${HF_HOME:-$root/.hf-home} HF_HUB_DISABLE_TELEMETRY=1 \
    "$hf_cli" download "$repo" "$@" "${pin[@]}" --local-dir "$dir" --max-workers 2 >> "$log" 2>&1 && { echo "DONE" >> "$log"; exit 0; }
  echo "RETRY $i" >> "$log"; /bin/sleep 15
done
echo "FAILED" >> "$log"
