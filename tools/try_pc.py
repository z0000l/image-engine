"""Tries the engine on the Windows PC it lies on: installs it, downloads the models, runs selftest.py and packs what came
out into `result.zip` beside this folder. Started by `try.cmd`; can be started again, and goes on where it stopped."""

import datetime
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "engine"
PYTHON = ENGINE / ".venv" / "Scripts" / "python.exe"
OUT = ROOT / "result"
MOSS = ["moss/main", "moss/turbo4", "moss/vision", "moss/edit-hq", "moss/boldline", "moss/segment"]
QWEN = ["qwen/edit", "qwen/upscale"]
MOSS_GB, QWEN_GB = 50, 70  # free on the disk, for everything together


def say(text):
    line = f"[{datetime.datetime.now():%H:%M:%S}] {text}"
    print(line, flush=True)
    with open(OUT / "log.txt", "a", encoding="utf-8") as log:
        log.write(line + "\n")


def run(*command):
    """Runs a program with its output here and in the log; whether it went well."""
    say("> " + " ".join(map(str, command)))
    with open(OUT / "log.txt", "ab") as log, subprocess.Popen(
            command, cwd=ENGINE, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
        for line in process.stdout:
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
            log.write(line)
    say(f"exit code {process.returncode}")
    return process.returncode == 0


def powershell(command):
    run("powershell", "-NoProfile", "-Command", command)


def check():
    return PYTHON.is_file() and run(PYTHON, "-m", "aigc_engine.pytorch.check")


def attempt():
    powershell("Get-CimInstance Win32_VideoController | Format-List Name, DriverVersion, PNPDeviceID; "
               "Get-CimInstance Win32_OperatingSystem | Format-List Caption, Version, TotalVisibleMemorySize, FreePhysicalMemory; "
               "Get-CimInstance Win32_PageFileUsage | Format-List Name, AllocatedBaseSize, PeakUsage")
    models = ENGINE / "models"
    used = sum(file.stat().st_size for file in models.rglob("*") if file.is_file()) if models.is_dir() else 0
    room = (shutil.disk_usage(ROOT).free + used) / 1e9
    say(f"{room:.0f} GB for the engine and its models")
    if room < MOSS_GB:
        return f"Not enough disk space: at least {MOSS_GB} GB needed, only {room:.0f} GB free"
    # The installer only checks an environment that fits, and builds one anew that no longer does.
    if not (run(sys.executable, ROOT / "tools" / "install_pc.py") and check()):
        return "The engine did not install, or the graphics card cannot run it"
    qwen = room >= QWEN_GB
    if not run(PYTHON, "model_presence.py", "download", *MOSS, *(QWEN if qwen else [])):
        return "The models did not finish downloading: check the network and double-click again to resume"
    if not qwen:
        say("no room for Qwen: MOSS only")
    if not run(PYTHON, ROOT / "tools" / "selftest.py", "--out", OUT / "pictures"):
        return "Some tests failed"
    return None


def main():
    OUT.mkdir(exist_ok=True)
    os.environ["PYTHONUTF8"] = "1"
    try:
        wrong = attempt()
    except Exception as error:  # noqa: BLE001 - whatever it was belongs into the result
        wrong = f"{type(error).__name__}: {error}"
    say(wrong or "all went well")
    with zipfile.ZipFile(ROOT / "result.zip", "w", zipfile.ZIP_DEFLATED) as packed:
        for file in OUT.rglob("*"):
            if file.is_file():
                packed.write(file, file.relative_to(OUT).as_posix())
    print(f"\n{'Did not finish: ' + wrong if wrong else 'Done.'}\nResults are packed in: {ROOT / 'result.zip'}")


if __name__ == "__main__":
    main()
