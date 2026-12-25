#!/usr/bin/env python3
"""Draws pictures on this machine; the three models share one command (8-bit; MLX on a Mac, PyTorch on a PC).

  gen.py -m zit   "PROMPT"                    photorealistic people (Z-Image-Turbo, 9 steps)
  gen.py -m anima "1girl, solo, ... a sentence"  anime (Anima Turbo, 10 steps; tags and English sentences may mix)
  gen.py -m moss  "PROMPT"                    MOSS (4 steps, good at writing text in the picture)
  gen.py -m anima -i                          keep the model loaded, one prompt per line
  Common options: -W width -H height -n count --seed seed -s steps -o output folder
"""
import argparse, os, sys, time
from pathlib import Path

from aigc_engine import backends, paths, system

paths.use_engine_python()
system.speak_utf8()

from aigc_engine.memory import configure_mlx_cache, read_weights
from aigc_engine.models import DEFAULT_NEGATIVE, command_args, generate_checked, model_variant

ROOT = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("prompt", nargs="*")
p.add_argument("-m", "--model", choices=["zit", "anima", "moss"], default="zit")
p.add_argument("-i", "--interactive", action="store_true")
p.add_argument("-W", "--width", type=int, default=832)
p.add_argument("-H", "--height", type=int, default=1216)
p.add_argument("-s", "--steps", type=int)
p.add_argument("-n", "--count", type=int, default=1)
p.add_argument("--seed", type=int)
p.add_argument("-o", "--outdir")
p.add_argument("-q", "--quality", action="store_true", help="high quality: anima uses the full Aesthetic model (30 steps, CFG 4, negative prompt); moss uses the 8-step LoRA; not available for zit")
p.add_argument("--cfg", type=float, help="how closely to follow the prompt (anima with -q only, default 4)")
p.add_argument("--neg", default=DEFAULT_NEGATIVE, help="negative prompt (anima with -q only)")
a, rest = p.parse_known_args()

if a.model == "moss" and not backends.on_torch():  # moss.py already keeps its text encoder out of memory between prompts
    argv = [str(ROOT / "moss.py"), "-W", str(a.width), "-H", str(a.height), "-n", str(a.count),
            "-o", a.outdir or str(Path.home() / "Pictures/moss")]
    argv += (["-s", str(a.steps)] if a.steps else []) + (["--seed", str(a.seed)] if a.seed is not None else [])
    argv += (["-i"] if a.interactive else []) + (["--lora", "dmd8"] if a.quality else []) + rest + a.prompt
    paths.become([sys.executable, *argv])

os.environ.setdefault("HF_HUB_OFFLINE", "1")

if a.quality and a.model == "zit":
    print("zit has no high quality version; drawing in normal mode", file=sys.stderr)

variant = model_variant(a.model, a.quality)
t0 = time.time()
if backends.on_torch():
    from aigc_engine.model_lock import ModelLock

    lock = ModelLock()  # on the Mac tools/when-quiet.sh takes it
    lock.acquire(on_wait=lambda seconds: print(f"Waiting for another program to release the model, {seconds:.0f}s", file=sys.stderr, flush=True))
    backend = backends.image_backend()
    backend.load(variant)
    request = dict(width=a.width, height=a.height, steps=a.steps, cfg=a.cfg, negative=a.neg)

    def draw(seed, prompt):
        return backend.generate(variant, dict(request, prompt=prompt), seed, lambda *_: None, lambda: None)

    def save(result, path):
        result.image.save(path)
else:
    import mlx.core as mx

    Cmd, args = command_args(variant, a.width, a.height, a.steps, a.cfg, a.neg)
    configure_mlx_cache(mx)
    model = Cmd.load(args)
    read_weights(model)

    def draw(seed, prompt):
        args.prompt = prompt
        return Cmd.generate(model, args, seed, prompt)

    def save(result, path):
        result.save(path=str(path), export_json_metadata=False)
print(f"{variant.version} loaded in {time.time() - t0:.1f}s", file=sys.stderr, flush=True)
out = Path(a.outdir or Path.home() / "Pictures" / a.model)
out.mkdir(parents=True, exist_ok=True)


def run(prompt):
    for k in range(a.count):
        seed = (a.seed if a.seed is not None else int(time.time()) % 10**9) + k
        t = time.time()
        img, seed = generate_checked(lambda s: draw(s, prompt), seed)
        f = out / f"{time.strftime('%Y%m%d-%H%M%S')}-{seed}.png"
        save(img, f)
        print(f"{f}\t{time.time() - t:.1f}s", flush=True)


for pr in a.prompt:
    run(pr)
if a.interactive:
    print("Type a prompt and press Enter to draw; an empty line or Ctrl-D quits", file=sys.stderr)
    for line in sys.stdin:
        if not line.strip():
            break
        run(line.strip())
