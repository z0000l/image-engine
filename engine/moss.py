#!/usr/bin/env python3
"""MOSS-Image on Apple silicon (MLX, 8-bit) with a few-step LoRA.

  moss.py "PROMPT"                      one image, 1024x1024, 4 steps
  moss.py "PROMPT" -W 1536 -H 1024 -n 3  three seeds
  moss.py -i                            keep the model loaded, one prompt per line

The text encoder (8 GB) is loaded only while a new prompt is encoded, so the resident
set stays near 6 GB and the Mac does not swap.
"""
import argparse, os, sys, time
from pathlib import Path

from aigc_engine import backends, paths

paths.use_engine_python()
if backends.on_torch():
    sys.exit("moss.py runs on MLX; on a PC: gen.py -m moss")

from aigc_engine.memory import configure_mlx_cache
from aigc_engine.models import MOSS_LORAS, generate_checked, generate_moss, load_moss

os.environ.setdefault("HF_HUB_OFFLINE", "1")

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("prompt", nargs="*")
p.add_argument("-i", "--interactive", action="store_true")
p.add_argument("-W", "--width", type=int, default=1024)
p.add_argument("-H", "--height", type=int, default=1024)
p.add_argument("-s", "--steps", type=int)
p.add_argument("-n", "--count", type=int, default=1, help="number of seeds per prompt")
p.add_argument("--seed", type=int)
p.add_argument("--lora", choices=MOSS_LORAS, default="turbo4")
p.add_argument("-o", "--outdir", default=str(Path.home() / "Pictures/moss"))
p.add_argument("--keep-text-encoder", action="store_true", help="faster prompt changes, 8 GB more memory")
p.add_argument("--no-tiling", action="store_true", help="decode in one pass instead of row strips (7 GB peak at 1024x1024)")
a = p.parse_args()

import mlx.core as mx

steps = a.steps or MOSS_LORAS[a.lora][2]


def gib(x):
    return f"{x / 2**30:.1f}GB"


t0 = time.time()
configure_mlx_cache(mx)
model = load_moss(a.lora, keep_text_encoder=a.keep_text_encoder, no_tiling=a.no_tiling,
                  apply_fix=os.environ.get("MOSS_NO_FIX") != "1")
print(f"loaded in {time.time() - t0:.1f}s, resident {gib(mx.get_active_memory())}", file=sys.stderr, flush=True)

os.makedirs(a.outdir, exist_ok=True)


def run(prompt):
    for k in range(a.count):
        seed = (a.seed if a.seed is not None else int(time.time()) % 10**9) + k
        mx.reset_peak_memory()
        t = time.time()
        image, seed = generate_checked(lambda s: generate_moss(model, s, prompt, a.width, a.height, steps), seed)
        path = f"{a.outdir}/{time.strftime('%Y%m%d-%H%M%S')}-{seed}.png"
        image.save(path=path, export_json_metadata=False)
        print(f"{path}\t{time.time() - t:.1f}s\tpeak {gib(mx.get_peak_memory())}", flush=True)


for prompt in a.prompt:
    run(prompt)
if a.interactive:
    print("Type a prompt and press Enter to draw; an empty line or Ctrl-D quits", file=sys.stderr)
    for line in sys.stdin:
        if not line.strip():
            break
        run(line.strip())
