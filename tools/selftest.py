"""Runs small jobs through the engine as an application would, and writes down how each went. For a new computer or card,
and to see whether two of them draw the same.

  <engine python> tools/selftest.py --out DIR [--compare DIR] [--jobs draw,edit,...]

Each job that has its model parts here is asked of `engine/worker.py` once; one that lacks them is skipped, and says
which. DIR gets the pictures, `report.json` and the engine's own log. With `--compare` the jobs start from the pictures
of that earlier run instead of this one's, so that every job is compared by itself, and the report says how far each
result is from the earlier one. On a Mac start it through tools/when-quiet.sh.
"""

import argparse
import json
import os
import platform
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "engine"
sys.path.insert(0, str(ENGINE))

from aigc_engine import paths, system  # noqa: E402

CAT = "An orange cat sitting on a wooden table by a window, afternoon sunlight, a blue cup on the table"
BLACK_CAT = "Make the cat black. Keep everything else the same."


def picture(path, words=CAT, **more):
    return dict(cmd="generate", prompt=words, width=512, height=512, count=1, seed=7, steps=None, output_dir=str(path),
                **more)


def moss(path, source, words, **more):
    return dict(picture(path, words, model="moss", quality=False),
                reference=dict(path=str(source), edit_lora="moss_edit_hq"), **more)


# What `outpaint` starts from: a picture drawn here, so that the job needs no other model, inside a margin of pure green.
CANVAS, INNER = (640, 512), (64, 64, 576, 512)


def make_margin(path):
    """A sky, a sun, a meadow and a house, on green that is left at the left, the right and the top."""
    from PIL import Image, ImageDraw

    canvas = Image.new("RGB", CANVAS, (0, 255, 0))
    width, height = INNER[2] - INNER[0], INNER[3] - INNER[1]
    scene = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(scene)
    for y in range(height):
        share = y / height
        draw.line([0, y, width, y], fill=(int(110 + 110 * share), int(165 + 65 * share), 235))
    draw.ellipse([360, 40, 440, 120], fill=(255, 214, 90))
    draw.rectangle([0, 300, width, height], fill=(104, 138, 72))
    draw.rectangle([150, 220, 330, 360], fill=(214, 190, 160))
    draw.polygon([(135, 220), (240, 140), (345, 220)], fill=(160, 70, 55))
    draw.rectangle([220, 285, 260, 360], fill=(90, 60, 45))
    canvas.paste(scene, INNER[:2])
    canvas.save(path)


def green_left(path):
    """The share of the margin that is still pure green."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as opened:
        red, green, blue = (band.astype(np.int16) for band in np.moveaxis(np.asarray(opened.convert("RGB")), -1, 0))
    margin = CANVAS[0] * CANVAS[1] - (INNER[2] - INNER[0]) * (INNER[3] - INNER[1])
    return float(((green > 220) & (red < 40) & (blue < 40)).sum()) / margin


def make_inputs(folder):
    """What the jobs besides the first start from, made of the first one's picture."""
    from PIL import Image, ImageDraw

    drawn = Image.open(folder / "draw.png").convert("RGB")
    mask = Image.new("L", drawn.size)
    ImageDraw.Draw(mask).ellipse([drawn.width * .3, drawn.height * .3, drawn.width * .7, drawn.height * .7], fill=255)
    mask.save(folder / "in-mask.png")


def jobs(out, start, options):
    """name: (model parts, request). `start`: the folder with the pictures the jobs start from."""
    source, mask = (start / name for name in ("draw.png", "in-mask.png"))
    klein = {name: value for name, value in (("klein_dir", options.klein_dir), ("lora_path", options.outpaint_lora)) if value}
    return {
        "draw": (("moss/main", "moss/turbo4"), picture(out, model="moss", quality=False)),
        "draw-8-steps": (("moss/main", "moss/dmd8"), picture(out, model="moss", quality=True)),
        "draw-lora": (("moss/main", "moss/turbo4", "moss/boldline"),
                      picture(out, model="moss", quality=False, loras=[dict(name="moss_boldline", scale=1.0)])),
        "edit": (("moss/main", "moss/turbo4", "moss/vision", "moss/edit-hq"), moss(out, source, BLACK_CAT)),
        "redraw": (("moss/main", "moss/turbo4", "moss/edit-hq"), moss(out, source, "a white rabbit", inpaint=str(mask))),
        "segment": (("moss/segment",), dict(cmd="segment", path=str(source), phrases=["cat", "cup"], output_dir=str(out))),
        "select": (("moss/segment",), dict(cmd="select", path=str(source), points=[[256, 256, True]], output_dir=str(out))),
        "qwen": (("qwen/edit", "moss/edit-hq"), moss(out, source, BLACK_CAT, edit_model="qwen")),
        "qwen-region": (("qwen/edit", "qwen/upscale", "moss/segment", "moss/edit-hq"),
                        moss(out, source, BLACK_CAT, edit_model="qwen", local=str(mask))),
        "outpaint": (() if klein else ("outpaint/klein", "outpaint/lora"),
                     dict(cmd="outpaint", image=str(out / "in-outpaint.png"), output=str(out / "outpaint.png"), **klein)),
        "zit": (("zit/main",), picture(out, model="zit", quality=False)),
        "anima": (("anima/main",), picture(out, "1girl, solo, cat ears, sitting by the window", model="anima", quality=False)),
        "anima-quality": (("anima/aesthetic",),
                          picture(out, "1girl, solo, cat ears, sitting by the window", model="anima", quality=True)),
    }


class Worker:
    """`engine/worker.py`, spoken to over JSON Lines."""

    def __init__(self, log):
        self.events = queue.Queue()
        self.process = subprocess.Popen([sys.executable, str(ENGINE / "worker.py")], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=log, cwd=ENGINE)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            for line in self.process.stdout:
                self.events.put(json.loads(line))
        finally:
            self.events.put(None)

    def next(self, timeout):
        event = self.events.get(timeout=timeout)
        if event is None:
            raise RuntimeError(f"the worker ended with exit code {self.process.wait()}")
        return event

    def ask(self, name, request, timeout):
        """Every event of a request until it is over."""
        self.process.stdin.write(json.dumps(dict(request, id=name)).encode() + b"\n")
        self.process.stdin.flush()
        events, start = [], time.monotonic()
        until = start + timeout
        while not events or events[-1]["event"] not in ("done", "error", "cancelled", "segmented", "selected", "unloaded"):
            event = self.next(max(0.1, until - time.monotonic()))
            if event.get("id") == name:
                events.append(dict(event, at=time.monotonic() - start))
        return events

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.process.kill()


def missing_parts(parts):
    import model_presence

    status = model_presence.status(paths.HOME, ENGINE)
    here = {part["id"] for model in status["models"] for part in model["parts"] if part["present"]}
    return [part for part in parts if part not in here]


def told(events, out, name):
    """What the report says about a job, its files under the job's name."""
    last = events[-1]
    result = dict(ok=last["event"] not in ("error", "cancelled"))
    if not result["ok"]:
        return dict(result, error=last.get("type"), message=last.get("message"))
    # When each step was over, in seconds from the request: the first one waits for the weights.
    if steps := [round(event["at"], 1) for event in events if event["event"] == "progress"]:
        result["steps_at"] = steps
    result["over_at"] = round(last["at"], 1)
    for event in events:
        if event["event"] == "loaded":
            result["load_seconds"] = round(event["seconds"], 1)
        elif event["event"] == "progress":
            result.update(steps=event["steps"], peak_memory_mb=event.get("peak_rss_bytes", 0) >> 20)
        elif event["event"] == "image":
            result.update(seconds=round(event["seconds"], 1), size=[event["width"], event["height"]], seed=event["seed"])
            os.replace(event["path"], out / f"{name}.png")
            result["files"] = [f"{name}.png"]
        elif event["event"] in ("segmented", "selected"):
            result["files"] = []
            for index, mask in enumerate(event["masks"]):
                os.replace(mask["path"], out / f"{name}-{index}.png")
                result["files"].append(f"{name}-{index}.png")
    return result


def difference(path, other):
    """How far two pictures are apart: the mean difference of 255, the PSNR in dB, and for masks what they share."""
    import numpy as np
    from PIL import Image

    ours, theirs = Image.open(path), Image.open(other)
    if ours.size != theirs.size:
        return dict(sizes=[ours.size, theirs.size])
    mode = "L" if ours.mode in ("1", "L") else "RGB"
    a, b = (np.asarray(each.convert(mode), np.float32) for each in (ours, theirs))
    square = float(((a - b) ** 2).mean())
    found = dict(mean=round(float(np.abs(a - b).mean()), 2), psnr=round(10 * np.log10(255 ** 2 / square), 1) if square else None)
    if mode == "L":
        both, either = ((a > 127) & (b > 127)).sum(), ((a > 127) | (b > 127)).sum()
        found["shared"] = round(float(both / either), 3) if either else 1.0
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--jobs", help="only these, separated by commas")
    parser.add_argument("--timeout", type=float, default=1800, help="seconds one job may take")
    parser.add_argument("--klein-dir", help="FLUX.2 klein somewhere else than in the models folder")
    parser.add_argument("--outpaint-lora", help="and its LoRA")
    options = parser.parse_args()
    system.speak_utf8()
    out, compare = options.out.resolve(), options.compare and options.compare.resolve()
    out.mkdir(parents=True, exist_ok=True)
    start = compare or out
    asked = jobs(out, start, options)
    names = options.jobs.split(",") if options.jobs else list(asked)
    if unknown := [name for name in names if name not in asked]:
        parser.error(f"no such job: {', '.join(unknown)}; there are {', '.join(asked)}")
    path = out / "report.json"
    report = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else dict(jobs={})
    with open(out / "engine.log", "ab") as log:
        worker = Worker(log)
        try:
            ready = worker.next(300)
            report.update(system=platform.platform(), engine=ready, at=time.strftime("%Y-%m-%d %H:%M:%S"))
            print(f"{ready['backend']}: {ready.get('device') or ready.get('device_error') or platform.machine()}", flush=True)
            for name in names:
                parts, request = asked[name]
                if missing := missing_parts(parts):
                    result = dict(skipped=f"needs {', '.join(missing)}")
                elif name not in ("draw", "outpaint") and not (start / "draw.png").is_file():
                    result = dict(skipped=f"needs {start / 'draw.png'}: run `draw` first")
                else:
                    if name == "outpaint":
                        make_margin(out / "in-outpaint.png")
                    elif name != "draw" and not (start / "in-mask.png").is_file():
                        make_inputs(start)
                    result = told(worker.ask(name, request, options.timeout), out, name)
                    if name == "outpaint" and result["ok"]:
                        left = green_left(out / "outpaint.png")
                        result.update(green_left=round(left, 3), ok=left < 0.05)
                    if compare and result["ok"]:
                        result["compared"] = {file: difference(out / file, compare / file) for file in result["files"]
                                              if (compare / file).is_file()}
                report["jobs"][name] = result
                path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
                print(f"{name}: {json.dumps(result, ensure_ascii=False)}", flush=True)
        finally:
            worker.close()
    failed = [name for name in names if report["jobs"].get(name, {}).get("ok") is False]
    print(f"failed: {', '.join(failed)}" if failed else "all asked jobs ran", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
