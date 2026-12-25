"""Verify a slot against a baseline engine and write <out>/report.html and <out>/report.json.

  python -m model_update.verify SLOT_DIR [--baseline ENGINE_DIR] [--quick] --out DIR

Fast checks (no model load): mflux symbols and monkey-patch targets, the engine unit tests and LoRA key
mapping, all with the slot's own interpreter. Heavy checks (skipped with --quick): a NaN probe with a
>400-token prompt and the golden cases in cases.json, run once with the slot and once with the baseline,
one model per process, through the worker's own code path. Before each heavy run it waits for other
engine processes (worker.py, gen.py, moss.py, ComfyUI) to finish, and gives up after --wait seconds.
Everything is written under --out only.
"""

import argparse
import fcntl
import html
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

from . import dump_json, engine_python, repo_root
from .ssim import ssim_files

PACKAGE = Path(__file__).resolve().parent
PROBE = PACKAGE / "probe.py"
CASES = PACKAGE / "cases.json"
PASS, FAIL, SKIP, INFO = "pass", "fail", "skip", "info"
CASE_TITLES = dict(zip(("moss-single", "moss-layout", "moss-long", "moss-crown-edit", "anima-smoke", "zit-smoke"),
                       ("Single person", "Several people", "Long prompt", "Anime to photo", "Anima", "Z-Image")))
UPDATE_COMMAND = re.compile(r"^-m\s+model_update\.(?:status|check|prepare|switch|rollback|discard)(?:\s|$)")
PYTHON_PATH = re.compile(r"^(.+?/python(?:3(?:\.\d+)?)?)(?=\s|$)")
BUSY = re.compile(r"python.*?(?:[\s/](?:worker|gen|moss)\.py\b|model_update/probe\.py\b|comfyui/main\.py\b)",
                  re.IGNORECASE)
FORBIDDEN_OUTPUTS = (Path.home() / "Pictures", Path.home() / "Library")
# Held for all heavy runs, so two verifiers never load models at the same time.
HEAVY_LOCK = Path(tempfile.gettempdir()) / "aigc-model-update-heavy.lock"


class Busy(Exception):
    pass


def check_out_dir(out: Path) -> Path:
    resolved = out.resolve()
    for forbidden in FORBIDDEN_OUTPUTS:
        if resolved == forbidden or forbidden in resolved.parents:
            raise SystemExit(f"--out must not be under {forbidden}")
    check_no_symlinks(resolved)
    return resolved


def check_no_symlinks(out: Path):
    """Everything is written below --out: a symlink inside it could send files elsewhere."""
    if not out.exists():
        return
    for directory, dirnames, filenames in os.walk(out):
        for name in dirnames + filenames:
            if (Path(directory) / name).is_symlink():
                raise SystemExit(f"{Path(directory) / name} is a symlink; use an output directory without links")


def probe_env(out: Path | None = None):
    # Never write bytecode into the engines under test (the baseline is usually the live engine); LoRA
    # conversions go to a cache under --out instead of the engine's models/loras/.mflux.
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    if out is not None:
        env["AIGC_VERIFY_LORA_CACHE"] = str(out / "lora-cache")
    return env


def run_probe(engine: Path, command: str, result: Path, extra=(), run=subprocess.run, timeout=None) -> dict:
    result.parent.mkdir(parents=True, exist_ok=True)
    result.unlink(missing_ok=True)
    argv = [str(engine_python(engine)), str(PROBE), command, "--engine-dir", str(engine), "--result", str(result),
            *extra]
    try:
        process = run(argv, cwd=engine, env=probe_env(result.parent.parent), capture_output=True, text=True,
                      timeout=timeout)
    except subprocess.TimeoutExpired:
        return dict(probe_error=f"{command} timed out after {timeout}s")
    except OSError as exc:
        return dict(probe_error=f"could not start {argv[0]}: {exc}")
    if process.returncode or not result.is_file():
        tail = (process.stderr or process.stdout or "").strip().splitlines()[-12:]
        return dict(probe_error=f"{command} exited with {process.returncode}: " + "\n".join(tail))
    return json.loads(result.read_text(encoding="utf-8"))


def busy_processes(run=subprocess.run, own_pid=None, *, engines=()) -> list[str]:
    own_pid = os.getpid() if own_pid is None else own_pid
    ps = ["ps", "-ww", "-axo", "pid=,command="] if engines else ["ps", "-axo", "pid=,command="]
    listing = run(ps, capture_output=True, text=True, check=True).stdout
    bins = {engine / ".venv/bin" for engine in engines}
    bins.update(path.resolve() for path in tuple(bins))
    relative_roots = {base for engine in engines for base in (engine, engine.parent)}
    found = []
    for line in listing.splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or not parts[0].isdigit() or int(parts[0]) == own_pid:
            continue
        pid, command = parts
        match = PYTHON_PATH.match(command) if bins else None
        engine_python_used = False
        if match:
            parent = Path(match[1]).parent
            candidates = (parent,) if parent.is_absolute() else (base / parent for base in relative_roots)
            engine_python_used = any(path in bins or path.resolve() in bins for path in candidates)
            if engine_python_used and UPDATE_COMMAND.match(command[match.end():].strip()):
                continue
        if engine_python_used or BUSY.search(command):
            found.append(f"{pid} {command}")
    return found


class HeavyLock:
    """An exclusive lock across verifier invocations, waited for like the busy processes."""

    def __init__(self, path: Path = HEAVY_LOCK, wait: float = 1800, poll: float = 15, sleep=time.sleep,
                 clock=time.monotonic, log=print):
        self.path, self.wait, self.poll, self.sleep, self.clock, self.log = path, wait, poll, sleep, clock, log
        self.file = None

    def __enter__(self):
        self.file = self.path.open("a")
        deadline = self.clock() + self.wait
        announced = False
        try:
            while True:
                try:
                    fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return self
                except BlockingIOError:
                    remaining = deadline - self.clock()
                    if remaining <= 0:
                        raise Busy(f"another verifier holds {self.path}")
                    if not announced:
                        self.log(f"waiting for another verifier ({self.path})")
                        announced = True
                    self.sleep(min(self.poll, remaining))
        except BaseException:
            self.file.close()
            raise

    def __exit__(self, *_):
        fcntl.flock(self.file, fcntl.LOCK_UN)
        self.file.close()


def wait_until_free(wait: float, poll: float = 15, run=subprocess.run, sleep=time.sleep, clock=time.monotonic,
                    log=print, *, engines=()):
    deadline = clock() + wait
    announced = False
    while busy := busy_processes(run, engines=engines):
        remaining = deadline - clock()
        if remaining <= 0:
            raise Busy("another engine process is running (it may hold a model in memory): " + "; ".join(busy))
        if not announced:
            log("waiting for other engine processes to finish: " + "; ".join(busy))
            announced = True
        sleep(min(poll, remaining))


def summarize_adapt(slot: dict, baseline: dict | None) -> tuple[str, str, list[dict]]:
    if "probe_error" in slot:
        return FAIL, slot["probe_error"], []
    failures = [item for item in slot["results"] if not item["ok"]]
    changed = []
    if baseline and "sources" in baseline:
        for target, digest in slot["sources"].items():
            before = baseline["sources"].get(target)
            if before and digest and before != digest:
                changed.append(dict(target=target, baseline=before, slot=digest))
    detail = f"{len(slot['results']) - len(failures)}/{len(slot['results'])} ok"
    if changed:
        detail += f"; upstream source changed for {len(changed)} patched or calling function(s), review the patches"
    return (FAIL if failures else PASS), detail, changed


def run_unittests(slot: Path, out: Path, run=subprocess.run) -> dict:
    # tests/ is not a package: let discover put it on sys.path itself (-t . needs tests/__init__.py).
    argv = [str(engine_python(slot)), "-m", "unittest", "discover", "-s", "tests"]
    try:
        process = run(argv, cwd=slot, env=probe_env(out), capture_output=True, text=True, timeout=1800)
        output, code = process.stdout + process.stderr, process.returncode
    except (subprocess.TimeoutExpired, OSError) as exc:
        output, code = str(exc), -1
    (out / "unittests.log").write_text(output, encoding="utf-8")
    summary = next((line for line in reversed(output.splitlines()) if line.startswith(("OK", "FAILED"))), "")
    return dict(status=PASS if code == 0 else FAIL, returncode=code, summary=summary, log="unittests.log")


def summarize_loras(result: dict) -> tuple[str, str]:
    if "probe_error" in result:
        return FAIL, result["probe_error"]
    bad = [item for item in result["items"] if item["error"] or item["fraction"] < 1.0]
    return (FAIL if bad or not result["items"] else PASS), \
        f"{len(result['items']) - len(bad)}/{len(result['items'])} LoRAs map 100% onto the MOSS transformer"


def load_cases(path: Path = CASES) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    prompts = data.get("prompts", {})
    resolved = []
    for case in data["cases"]:
        case = dict(case, prompt=prompts.get(case["prompt"], case["prompt"]))
        if case.get("reference"):
            case["reference"] = dict(case["reference"], path=str((path.parent / case["reference"]["fixture"]).resolve()))
        resolved.append(case)
    probe = dict(data["nan_probe"])
    probe["prompt"] = prompts.get(probe["prompt"], probe["prompt"])
    return dict(cases=resolved, nan_probe=probe, ssim_min=data.get("ssim_min", 0.9))


def run_mismatches(case: dict, slot: dict, baseline: dict) -> list[str]:
    """Both runs must have used the case's seed, steps and size, or SSIM compares different things."""
    problems = []
    for key in ("seed", "steps", "width", "height"):
        expected = case.get(key)
        for side, data in (("slot", slot), ("baseline", baseline)):
            if expected is not None and data.get(key) != expected:
                problems.append(f"{side} ran with {key} {data.get(key)}, the case asks for {expected}")
        if expected is None and slot.get(key) != baseline.get(key):
            problems.append(f"{key} differs: slot {slot.get(key)}, baseline {baseline.get(key)}")
    return problems


def compare_case(case: dict, slot: dict, baseline: dict, out: Path, ssim_min: float) -> dict:
    """Every case is required: a failed or missing run on either side fails it."""
    item = dict(id=case["id"], model=case["model"], slot=slot, baseline=baseline, ssim=None, status=PASS, notes=[])
    for side, data in (("slot", slot), ("baseline", baseline)):
        if data.get("probe_error") or data.get("error"):
            item["notes"].append(f"{side}: {data.get('probe_error') or data.get('error')}")
        elif not data.get("image"):
            item["notes"].append(f"{side}: no image")
        if data.get("nan_retries"):
            item["notes"].append(f"{side}: {data['nan_retries']} NaN retry(ies)")
    complete = all(data.get("image") and not data.get("probe_error") and not data.get("error")
                   for data in (slot, baseline))
    mismatches = run_mismatches(case, slot, baseline) if complete else []
    item["notes"].extend(mismatches)
    if not complete or mismatches or slot.get("nan_retries"):
        item["status"] = FAIL
    if complete and not mismatches:
        try:
            item["ssim"] = ssim_files(slot["image"], baseline["image"])
        except (OSError, ValueError) as exc:
            item["notes"].append(f"SSIM: {exc}")
        if item["ssim"] is None or item["ssim"] < ssim_min:
            item["status"] = FAIL
    item["title"] = CASE_TITLES.get(case["id"], case["id"])
    item["flag"] = None
    if item["status"] == FAIL:
        item["flag"] = "details differ" if item["ssim"] is not None and not slot.get("nan_retries") else "failed"
    for side in ("slot", "baseline"):
        for key in ("image", "wall_seconds", "peak_memory_bytes"):
            item[side].setdefault(key, None)
        if item[side].get("image"):
            item[side]["image"] = str(Path(item[side]["image"]).resolve())
            item[side]["image_rel"] = os.path.relpath(item[side]["image"], out.resolve())
    return item


def heavy_checks(slot: Path, baseline: Path, out: Path, cases: dict, wait: float, run=subprocess.run, log=print,
                 lock_path: Path = HEAVY_LOCK, sleep=time.sleep, *, emit=None):
    results = dict(nan=None, cases=[], aborted=None)
    probe = cases["nan_probe"]
    prompt_file = out / "nan-prompt.txt"
    prompt_file.write_text(probe["prompt"], encoding="utf-8")

    deadline = time.monotonic() + wait
    done, total = 0, 2 + 2 * len(cases["cases"])

    def progress():
        if emit:
            emit("progress", step="compare", done=done, total=total, eta_seconds=None)

    def ready(initial=False):
        check_no_symlinks(out)
        remaining = max(0, deadline - time.monotonic()) if initial else wait
        wait_until_free(remaining, run=run, sleep=sleep, log=log, engines=(baseline, slot) if emit else ())

    try:
        with HeavyLock(lock_path, wait=wait, sleep=sleep, log=log):
            if emit:
                ready(initial=True)
                emit("step", step="compare", state="start", detail="Comparing test pictures")
                progress()
            nan = {}
            for label, extra in (("with_fix", []), ("without_fix", ["--no-fix"])):
                ready()
                log(f"NaN probe on the slot, {label.replace('_', ' ')}")
                nan[label] = run_probe(slot, "nan", out / f"probe/nan-{label}.json", [
                    "--prompt-file", str(prompt_file), "--out", str(out / "images/nan"),
                    "--width", str(probe["width"]), "--height", str(probe["height"]), "--seed", str(probe["seed"]),
                    "--steps", str(probe["steps"]), *extra], run=run)
                done += 1
                progress()
            results["nan"] = nan
            for case in cases["cases"]:
                sides = {}
                for side, engine in (("slot", slot), ("baseline", baseline)):
                    ready()
                    log(f"case {case['id']} on the {side}")
                    sides[side] = run_probe(engine, "case", out / f"probe/{case['id']}-{side}.json", [
                        "--case", json.dumps(case), "--out", str(out / "images" / side / case["id"])], run=run)
                    done += 1
                    progress()
                results["cases"].append(compare_case(case, sides["slot"], sides["baseline"], out,
                                                     cases["ssim_min"]))
            if emit:
                emit("step", step="compare", state="done", detail="Test pictures compared")
    except Busy as exc:
        if emit:
            raise
        results["aborted"] = str(exc)
        log(f"heavy checks stopped: {exc}")
    return results


def nan_checks(nan: dict | None, min_tokens: int) -> list[dict]:
    if nan is None:
        return []
    checks = []
    fixed = nan.get("with_fix", {})
    if fixed.get("probe_error"):
        checks.append(dict(name="NaN probe (with local fix)", status=FAIL, detail=fixed["probe_error"]))
    else:
        # The length the text encoder actually received; unknown or too short means the probe proved nothing.
        tokens = fixed.get("tokens")
        status = FAIL if fixed.get("nan") or tokens is None or tokens <= min_tokens else PASS
        checks.append(dict(name="NaN probe (with local fix)", status=status,
                           detail=f"encoder input {tokens} tokens (needs > {min_tokens}), "
                                  f"NaN: {'yes' if fixed.get('nan') else 'no'}"))
    raw = nan.get("without_fix", {})
    if raw.get("probe_error"):
        detail = raw["probe_error"]
    elif raw.get("nan"):
        detail = "NaN without mflux_fixes.py: the local fix is still needed"
    else:
        detail = "no NaN without mflux_fixes.py: this mflux may have fixed it upstream"
    checks.append(dict(name="NaN probe (without local fix)", status=INFO, detail=detail))
    return checks


def verify(slot: Path, baseline: Path, out: Path, *, quick=False, wait=1800.0, run=subprocess.run, log=print,
           cases_path: Path = CASES, emit=None, lock_path: Path = HEAVY_LOCK) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    check_no_symlinks(out)
    report = dict(slot=str(slot), baseline=str(baseline), quick=quick,
                  started=datetime.now().astimezone().isoformat(timespec="seconds"), checks=[])
    checks = report["checks"]

    if emit:
        emit("step", step="checks", state="start", detail="Checking compatibility")
    log("adaptation checks")
    adapt_slot = run_probe(slot, "adapt", out / "probe/adapt-slot.json", run=run, timeout=600)
    adapt_base = run_probe(baseline, "adapt", out / "probe/adapt-baseline.json", run=run, timeout=600)
    status, detail, changed = summarize_adapt(adapt_slot, adapt_base)
    report["adapt"] = dict(slot=adapt_slot, baseline=adapt_base, source_changes=changed)
    checks.append(dict(name="mflux symbols and patch targets", status=status, detail=detail))

    log("engine unit tests")
    report["unittests"] = run_unittests(slot, out, run)
    checks.append(dict(name="engine unit tests", status=report["unittests"]["status"],
                       detail=report["unittests"]["summary"]))

    log("LoRA key mapping")
    report["loras"] = run_probe(slot, "loras", out / "probe/loras.json", run=run, timeout=600)
    status, detail = summarize_loras(report["loras"])
    checks.append(dict(name="LoRA conversion", status=status, detail=detail))
    if emit:
        emit("step", step="checks", state="done", detail="Compatibility checked")

    cases = load_cases(cases_path)
    report["ssim_min"] = cases["ssim_min"]
    if quick:
        checks.append(dict(name="heavy checks", status=SKIP, detail="--quick"))
        report["cases"] = []
    else:
        heavy = heavy_checks(slot, baseline, out, cases, wait, run, log, lock_path=lock_path, emit=emit)
        report.update(nan=heavy["nan"], cases=heavy["cases"])
        checks.extend(nan_checks(heavy["nan"], cases["nan_probe"]["min_tokens"]))
        for case in heavy["cases"]:
            ssim = f"SSIM {case['ssim']:.4f}" if case["ssim"] is not None else "no SSIM"
            checks.append(dict(name=f"golden {case['id']}", status=case["status"],
                               detail="; ".join([ssim, *case["notes"]])))
        if heavy["aborted"]:
            checks.append(dict(name="heavy checks", status=FAIL, detail=heavy["aborted"]))
    report["finished"] = datetime.now().astimezone().isoformat(timespec="seconds")
    report["passed"] = all(check["status"] != FAIL for check in checks)
    check_no_symlinks(out)
    (out / "report.json").write_text(dump_json(report), encoding="utf-8")
    (out / "report.html").write_text(render_html(report), encoding="utf-8")
    return report


def fmt(value, unit="", digits=2):
    if value is None:
        return "–"
    if unit == "GB":
        return f"{value / 2**30:.{digits}f} GB"
    return f"{value:.{digits}f}{unit}" if isinstance(value, float) else f"{value}{unit}"


def render_html(report: dict) -> str:
    e = html.escape
    rows = "".join(f"<tr class='{e(c['status'])}'><td>{e(c['name'])}</td><td>{e(c['status'])}</td>"
                   f"<td>{e(str(c['detail']))}</td></tr>" for c in report["checks"])
    parts = [f"<!doctype html><meta charset='utf-8'><title>Engine slot report</title><style>{STYLE}</style>",
             f"<h1>{'PASS' if report['passed'] else 'FAIL'}: {e(report['slot'])}</h1>",
             f"<p>baseline {e(report['baseline'])} · {e(report['started'])} – {e(report['finished'])}</p>",
             f"<table><tr><th>check</th><th>result</th><th>detail</th></tr>{rows}</table>"]
    adapt = report.get("adapt", {}).get("slot", {})
    failed = [item for item in adapt.get("results", []) if not item["ok"]]
    if failed:
        parts.append("<h2>Adaptation failures</h2><table><tr><th>kind</th><th>target</th><th>detail</th>"
                     "<th>where</th></tr>" + "".join(
                         f"<tr class='fail'><td>{e(i['check'])}</td><td>{e(i['target'])}</td><td>{e(i['detail'])}</td>"
                         f"<td>{e(i['where'] or '')}</td></tr>" for i in failed) + "</table>")
    changes = report.get("adapt", {}).get("source_changes", [])
    if changes:
        parts.append("<h2>Upstream source changed</h2><ul>" +
                     "".join(f"<li>{e(c['target'])}</li>" for c in changes) + "</ul>")
    loras = report.get("loras", {}).get("items", [])
    if loras:
        parts.append("<h2>LoRA mapping</h2><table><tr><th>file</th><th>kind</th><th>keys</th><th>mapped</th>"
                     "<th>fraction</th><th>error</th></tr>" + "".join(
                         f"<tr class='{'pass' if i['fraction'] >= 1 and not i['error'] else 'fail'}'>"
                         f"<td>{e(i['file'])}</td><td>{e(i.get('kind', ''))}</td><td>{i['keys']}</td><td>{i['mapped']}</td>"
                         f"<td>{i['fraction']:.1%}</td><td>{e(i['error'] or '')}</td></tr>" for i in loras) + "</table>")
    if report.get("cases"):
        parts.append("<h2>Golden cases</h2><table><tr><th>case</th><th>side</th><th>wall</th><th>load</th>"
                     "<th>s/step</th><th>peak MLX</th><th>peak RSS</th><th>NaN retries</th><th>error</th></tr>")
        for case in report["cases"]:
            for side in ("slot", "baseline"):
                data = case[side]
                parts.append(
                    f"<tr class='{e(case['status'])}'><td>{e(case['id'])}</td><td>{side}</td>"
                    f"<td>{fmt(data.get('wall_seconds'), ' s', 1)}</td><td>{fmt(data.get('load_seconds'), ' s', 1)}</td>"
                    f"<td>{fmt(data.get('sec_per_step'), ' s')}</td><td>{fmt(data.get('peak_memory_bytes'), 'GB')}</td>"
                    f"<td>{fmt(data.get('peak_rss_bytes'), 'GB')}</td><td>{fmt(data.get('nan_retries'))}</td>"
                    f"<td>{e(str(data.get('error') or data.get('probe_error') or ''))}</td></tr>")
        parts.append("</table>")
        for case in report["cases"]:
            ssim = f"SSIM {case['ssim']:.4f}" if case["ssim"] is not None else "no SSIM"
            images = "".join(
                f"<figure><img src='{e(case[side]['image_rel'])}'><figcaption>{side}</figcaption></figure>"
                for side in ("slot", "baseline") if case[side].get("image_rel"))
            parts.append(f"<h3 class='{e(case['status'])}'>{e(case['id'])} · {e(ssim)} "
                         f"(min {report['ssim_min']})</h3><div class='pair'>{images}</div>")
    return "\n".join(parts) + "\n"


STYLE = """
body{font:14px -apple-system,system-ui,sans-serif;margin:24px;color:#222}
table{border-collapse:collapse;margin:8px 0 24px}td,th{border:1px solid #ddd;padding:4px 8px;text-align:left;vertical-align:top}
tr.pass td:nth-child(2),h3.pass{color:#18794e}tr.fail td,h3.fail{color:#c62828}tr.skip td,tr.info td{color:#666}
.pair{display:flex;gap:12px}.pair img{max-width:480px;max-height:480px}figure{margin:0}
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("slot", type=Path)
    parser.add_argument("--baseline", type=Path, help="engine to compare with (default: <repo>/engine)")
    parser.add_argument("--quick", action="store_true", help="skip the NaN probe and the golden cases")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--wait", type=float, default=1800, help="seconds to wait for other engine processes")
    args = parser.parse_args(argv)
    out = check_out_dir(args.out)
    slot = args.slot.resolve()
    baseline = (args.baseline or repo_root() / "engine").resolve()
    for engine in (slot, baseline):
        if not engine_python(engine).is_file():
            parser.error(f"{engine} has no .venv/bin/python")
    report = verify(slot, baseline, out, quick=args.quick, wait=args.wait)
    for check in report["checks"]:
        print(f"{check['status']:<5} {check['name']}: {check['detail']}")
    print(out / "report.html")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
