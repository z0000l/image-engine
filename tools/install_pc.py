"""Build the engine's Python environment (engine/.venv) on a Windows PC with an NVIDIA or AMD card. `install.cmd` starts it.

  install.cmd [--dry-run] [--build NAME] [--json]

It looks which card there is and installs the PyTorch made for it, about 3 GB:

  cu132     NVIDIA from RTX 20 and GTX 16 on, driver 580 or newer (CUDA 13.2)
  cu126     older NVIDIA cards (GTX 10 and before), and newer ones up to RTX 40 whose driver is older (CUDA 12.6)
  gfx....   AMD, one build per architecture (ROCm 10.2): gfx1201 is RX 9070, gfx1100 RX 7900 and so on
  gfx-all   AMD, all of them in one, much larger; for a card this script does not know
  cpu       no card: far too slow to draw, enough to try the installation

`--build` chooses one by hand, `--dry-run` only says what would be done. `--json` is for a program that runs this (see
design/engine-protocol.md): standard output is then JSON lines alone, everything else goes to standard error. No models are downloaded: those come with
`engine\\.venv\\Scripts\\python.exe engine\\model_presence.py download PART...`. A finished environment is only checked
again; one whose installation broke off, or that was built for another card's build, from another lock file or by
another Python, or whose Python no longer starts, is built anew. Standard library only.
"""

from __future__ import annotations  # an older Python gets as far as saying which one it needs

import argparse
import collections
import contextlib
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / "engine" / ".venv"
UNFINISHED = VENV.with_name(".venv-unfinished")  # there from before the environment is made until everything is in it
REQUIREMENTS = ROOT / "engine" / "requirements-pc.lock"
PYTHON_THERE = VENV / "Scripts" / "python.exe"
STAMP = "engine-stamp.json"  # in the environment: what it was built from
PYTHON = (3, 12)

PYTORCH_INDEX = "https://download.pytorch.org/whl/"
ROCM_INDEX = "https://stable.repo.amd.com/rocm/whl-next/"
# The last PyTorch for each; the CUDA 12.6 builds, the only ones for cards before Turing, ended with 2.14.
NVIDIA = {"cu132": "torch==2.15.0", "cu126": "torch==2.14.1"}
ROCM = "torch[device-{}]==2.15.0+rocm10.2.0"
CPU = "torch==2.15.0"

DRIVER = {"cu132": 580, "cu126": 528}  # the oldest NVIDIA driver each runs on
TURING, BLACKWELL = 7.5, 12.0  # compute capabilities: the first one of CUDA 13, and the first one CUDA 12.6 does not know
AMD_DRIVER = "Adrenalin 26.11.2"

# AMD's cards by name (ROCm 10.2 release notes, "supported hardware"). The first pattern found counts; a card of its own
# goes before graphics inside a processor.
AMD_CARDS = (
    ("gfx1201", r"RX 9070|AI PRO R9[67]00"),
    ("gfx1200", r"RX 90[56]0"),
    ("gfx1100", r"RX 7900|PRO W7[89]00"),
    ("gfx1101", r"RX 7[78]00|PRO W7700|PRO V710"),
    ("gfx1102", r"RX 76[05]0|PRO W7[56]00"),
    ("gfx1030", r"RX 6[89][05]0|PRO W6800|PRO V620"),
    ("gfx1031", r"RX 67[05]0"),
    ("gfx1032", r"RX 66[05]0|PRO W66[05]0"),
    ("gfx1034", r"RX 6[345]00|PRO W6[345]00"),
    ("gfx1151", r"\b80[456]0S\b"),
    ("gfx1150", r"\b8[89]0M\b"),
    ("gfx1152", r"\b8[46]0M\b"),
    ("gfx1153", r"\b820M\b"),
    ("gfx1103", r"\b7[468]0M\b"),
)
INSIDE_PROCESSOR = ("gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153")
NOT_OFFICIAL = ("gfx103",)  # AMD builds for them and does not list them for Windows

# What `--json` also refuses and warns of: the engine's models do not run below the first and run slowly below the
# second, and pip cannot write PyTorch's deepest files below a folder with a long path.
GIB = 1024**3
MIN_VRAM, SLOW_VRAM = int(5.5 * GIB), 11 * GIB
# 259 characters less "\engine\.venv\Lib\site-packages\" (32) and the longest file below it, a licence in
# torch-2.15.0+rocm10.2.0.dist-info (137; 132 in NVIDIA's +cu builds).
PATH_LIMIT = 90
# Where each display driver records its card's memory (Windows' own list of adapters stops counting at 4 GB).
DISPLAY_CLASS = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"


class Refused(Exception):
    """Why nothing can be installed: the words for the person at the keyboard, and for a program a `code` with what is
    needed and what there is."""

    def __init__(self, message, code=None, need=None, have=None):
        super().__init__(message)
        self.code, self.need, self.have = code, need, have


class Picked(NamedTuple):
    build: str
    card: str
    note: str  # what the person should know
    vendor: str = ""  # "nvidia", "amd" or "cpu"
    vram: int | None = None  # the card's memory in bytes, None where it cannot be told
    driver: str | None = None  # NVIDIA's number (580.88), AMD's as Windows has it


def output(command):
    """What a command prints; "" when it is not there or fails."""
    try:
        done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout.decode("utf-8", "replace") if done.returncode == 0 else ""


def display_adapters():
    """(name, PCI vendor, driver version) of every graphics adapter Windows has."""
    query = ("try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch { } ConvertTo-Json -Compress "
             "@(Get-CimInstance Win32_VideoController | Select-Object Name, PNPDeviceID, DriverVersion)")
    shell = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "WindowsPowerShell", "v1.0",
                         "powershell.exe")
    try:
        found = json.loads(output([shell, "-NoProfile", "-NonInteractive", "-Command", query]).lstrip("\ufeff") or "[]")
    except ValueError:
        found = []
    adapters = []
    for adapter in found if isinstance(found, list) else [found]:
        vendor = re.search(r"VEN_([0-9A-F]{4})", adapter.get("PNPDeviceID") or "", re.I)
        adapters.append((adapter.get("Name") or "?", vendor.group(1).upper() if vendor else "",
                         adapter.get("DriverVersion") or ""))
    return adapters


def nvidia_driver(version):
    """58088 of Windows' 32.0.15.8088 is NVIDIA's own 580.88. None when it is no such number."""
    parts = re.fullmatch(r"\d+\.\d+\.\d?(\d)\.(\d{1,4})", version)
    return int(parts[1] + parts[2].zfill(4)) / 100 if parts else None


def is_windows_own(driver):
    """Whether it is the driver Windows itself has for any card, which only shows a picture: 10.0 and its own number."""
    return driver.startswith("10.0.")


def nvidia_cards(adapters):
    """(name, compute capability or None, driver or None, memory in bytes or None) of the NVIDIA cards, by the driver's
    own tool where it answers."""
    told = output(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total", "--format=csv,noheader"])
    cards = []
    for line in told.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 3:
            memory = number(parts[3]) if len(parts) > 3 else None  # "24576 MiB"
            cards.append((parts[0], number(parts[1]), number(parts[2]), int(memory * 1024**2) if memory else None))
    return cards or [(name, None, nvidia_driver(driver), None) for name, vendor, driver in adapters if vendor == "10DE"]


def registry_memory():
    """{adapter's name: its memory in bytes} as the display drivers record it in the registry."""
    try:
        import winreg
    except ImportError:
        return {}
    found = {}
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, DISPLAY_CLASS) as adapters:
            for index in range(winreg.QueryInfoKey(adapters)[0]):
                try:
                    with winreg.OpenKey(adapters, winreg.EnumKey(adapters, index)) as key:
                        name = winreg.QueryValueEx(key, "DriverDesc")[0]
                        memory = winreg.QueryValueEx(key, "HardwareInformation.qwMemorySize")[0]
                except OSError:  # "Properties", which only the system reads, and adapters that record no size
                    continue
                if isinstance(memory, bytes):
                    memory = int.from_bytes(memory, "little")
                if memory > 0:  # a card that was taken out leaves its entry: the largest of a name counts
                    found[name] = max(memory, found.get(name, 0))
    except OSError:
        pass
    return found


def number(text):
    match = re.match(r"\d+(\.\d+)?", text)
    return float(match.group()) if match else None


def is_old(name):
    """Whether an NVIDIA card is from before Turing, by its name."""
    return bool(re.search(r"GTX (10|[4-9]\d\d\b)|\bGT 1?\d\d\d\b|TITAN (X|V|Z|Black)|Quadro [PMKG]V?\d|Tesla [PMKV]\d|MX[123]\d\d",
                          name, re.I))


def build_runs_on(build, card):
    """Whether the NVIDIA `build` has code for this card."""
    name, capability, _, _ = card
    capability = capability or (BLACKWELL if re.search(r"RTX (PRO )?50\d\d\b", name) else 0 if is_old(name) else TURING)
    return capability >= TURING if build == "cu132" else capability < BLACKWELL


def nvidia_build(cards):
    """(the build for the newest of the cards, the card the engine will run on with it: the one with the most memory
    among those the build has code for, as `pytorch.device` picks it)."""
    card = max(cards, key=lambda card: (card[1] or (0 if is_old(card[0]) else TURING), card[3] or 0))
    name, capability, driver, _ = card
    old = capability < TURING if capability else is_old(name)
    if old or driver and driver < DRIVER["cu132"]:
        build = "cu126"
        if (capability or 0) >= BLACKWELL or re.search(r"RTX (PRO )?50\d\d\b", name):
            raise Refused(f"{name} needs NVIDIA driver {DRIVER['cu132']} or newer, this PC has {driver:.2f}. "
                          "Update the driver, then run this again.", "driver_old", str(DRIVER["cu132"]), f"{driver:.2f}")
    else:
        build = "cu132"
    if driver and driver < DRIVER[build]:
        raise Refused(f"NVIDIA driver {driver:.2f} is too old, at least {DRIVER[build]} is needed. Update it, then run "
                      "this again.", "driver_old", str(DRIVER[build]), f"{driver:.2f}")
    return build, max((card for card in cards if build_runs_on(build, card)), key=lambda card: card[3] or 0)


def amd_build(names, memory=None):
    """(the build, the card): of several cards the engine's, which is the largest of its own before graphics inside a
    processor; where the memory cannot be told, the first in AMD_CARDS."""
    found = []
    for name in names:
        order, arch = next(((order, arch) for order, (arch, pattern) in enumerate(AMD_CARDS)
                            if re.search(pattern, name, re.I)), (len(AMD_CARDS), "gfx-all"))
        inside = arch in INSIDE_PROCESSOR or bool(re.search(r"Radeon(\(TM\))? Graphics", name, re.I))
        found.append(((not inside, (memory or {}).get(name, 0), -order), arch, name))
    _, arch, name = max(found, key=lambda each: each[0])
    return arch, name


def pick():
    """The build for this PC and the card it is for."""
    adapters = display_adapters()
    bare = [vendor for _, vendor, driver in adapters if vendor in ("10DE", "1002") and is_windows_own(driver)]
    adapters = [adapter for adapter in adapters if not is_windows_own(adapter[2])]
    memory = registry_memory()
    nvidia = [(name, capability, driver, vram or memory.get(name))
              for name, capability, driver, vram in nvidia_cards(adapters)]
    if nvidia:
        build, (name, _, driver, vram) = nvidia_build(nvidia)
        return Picked(build, name, "", "nvidia", vram, f"{driver:.2f}" if driver else None)
    amd = [name for name, vendor, _ in adapters if vendor == "1002"]
    if amd:
        build, name = amd_build(amd, memory)
        note = f"The AMD driver has to be {AMD_DRIVER} or newer, on Windows 11."
        if build.startswith(NOT_OFFICIAL):
            note = f"AMD does not list this card for PyTorch on Windows: it may not work. {note}"
        elif build == "gfx-all":
            note = f"This script does not know the card, so it takes the build for all of them. {note}"
        driver = next((driver for each, vendor, driver in adapters if each == name and vendor == "1002"), "")
        return Picked(build, name, note, "amd", memory.get(name), driver or None)
    if bare:
        maker = "NVIDIA" if "10DE" in bare else "AMD"
        raise Refused(f"There is an {maker} card without {maker}'s own driver. Install the driver, then run this again.",
                      "driver_missing")
    seen = ", ".join(name for name, _, _ in adapters) or "none"
    raise Refused(f"No NVIDIA or AMD graphics card found (Windows lists: {seen}). `--build` chooses one by hand.",
                  "no_card")


def packages(build):
    """(package index, requirement) of a build."""
    if build in NVIDIA:
        return PYTORCH_INDEX + build, NVIDIA[build]
    if build == "cpu":
        return PYTORCH_INDEX + "cpu", CPU
    if re.fullmatch(r"gfx(-all|1\d\d\d)", build):
        return ROCM_INDEX, ROCM.format(build.removeprefix("gfx-"))
    raise Refused(f"No such build: {build}")


def supported():
    """Whether this is 64-bit x64 Windows."""
    return sys.platform == "win32" and platform.machine().lower() in ("amd64", "x86_64")


def check_python():
    if sys.version_info[:2] != PYTHON or sysconfig.get_platform() != "win-amd64":
        wanted = ".".join(map(str, PYTHON))
        raise Refused(f"Needs Python {wanted}, 64 bit (x64); this is {platform.python_version()} "
                      f"({sysconfig.get_platform()}). Install it with:  winget install Python.Python.{wanted}")


class Report:
    """What `--json` says, a line at a time; `step` is the one under way."""

    def __init__(self):
        self.step = "plan"
        self.out = sys.stdout

    def event(self, event, **fields):
        print(json.dumps(dict(event=event, **fields)), file=self.out, flush=True)

    def begin(self, step):
        self.step = step
        self.event("step", step=step)


def run(*command, report=None):
    """Runs a command, raising CalledProcessError when it fails. With a `report` everything the command says goes to
    standard error, and the error carries its last words."""
    command = [str(part) for part in command]
    if report is None:
        print(">", *command, flush=True)
        subprocess.run(command, check=True, stdin=subprocess.DEVNULL, env=child_environment())
        return
    print(">", *command, file=sys.stderr, flush=True)
    said = collections.deque(maxlen=40)
    with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          env=child_environment()) as process:
        for line in process.stdout:
            line = line.decode("utf-8", "replace").rstrip()
            print(line, file=sys.stderr, flush=True)
            if line:
                said.append(line)
    if process.returncode:
        errors = [line for line in said if line.startswith("ERROR") or "Error:" in line]  # pip's and Python's
        words = "\n".join((errors or list(said))[-3:]) or f"exit code {process.returncode}"
        raise subprocess.CalledProcessError(process.returncode, command, output=words)


def stamp(build, requirement):
    """What an environment for `build` is built from today."""
    return dict(build=build, requirement=requirement, lock=hashlib.sha256(REQUIREMENTS.read_bytes()).hexdigest(),
                python=sys.base_prefix)


def child_environment():
    """The environment of the programs started: none of the user's settings for pip and Python, which could bring in
    other packages; what says how to reach the network (the proxies) stays."""
    environment = {name: value for name, value in os.environ.items()
                   if not name.upper().startswith(("PIP_", "PYTHON"))}
    return dict(environment, PIP_CONFIG_FILE=os.devnull, PYTHONUTF8="1", PYTHONNOUSERSITE="1")


def runs(python):
    """Whether this Python starts: not after the one it was made from is gone."""
    try:
        return subprocess.run([str(python), "-c", ""], stdin=subprocess.DEVNULL, capture_output=True,
                              env=child_environment(), timeout=60).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def finished(wanted):
    """Whether the environment there is complete, built from `wanted`, and starts."""
    if UNFINISHED.exists() or not PYTHON_THERE.exists():
        return False
    try:
        there = json.loads((VENV / STAMP).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return there == wanted and runs(PYTHON_THERE)


@contextlib.contextmanager
def only_one():
    """Holds `.venv-lock` beside the environment; Refused while another installation holds it. The system lets go of it
    for a process that was killed."""
    with open(VENV.with_name(".venv-lock"), "a+b") as file:
        file.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:  # the tests
                import fcntl

                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise Refused("Another installation of the engine is under way.", "busy") from None
        yield


def install(index, requirement, built, report=None, cache=None):
    pip = [PYTHON_THERE, "-m", "pip", "--isolated", "install", "--disable-pip-version-check", "--only-binary=:all:"]
    if report:
        pip += ["--progress-bar", "off"]  # its bar would run into the lines of the report
    if cache:
        pip += ["--cache-dir", cache]
    UNFINISHED.touch()
    for step, command in (("venv", (sys.executable, "-m", "venv", "--clear", VENV)),
                          ("requirements", (*pip, "-r", REQUIREMENTS)),
                          ("pytorch", (*pip, "--index-url", index, requirement))):
        if report:
            report.begin(step)
        run(*command, report=report)
    (VENV / STAMP).write_text(json.dumps(built), encoding="utf-8")
    UNFINISHED.unlink()


def check(report=None):
    """Computes something on the card with the environment."""
    if report:
        report.begin("check")
    try:
        run(PYTHON_THERE, "-m", "aigc_engine.pytorch.check", report=report)
    except subprocess.CalledProcessError as error:
        words = f"\n{error.output}" if error.output else " (its own words are above)"
        raise Refused(f"Installed, but PyTorch cannot use the graphics card yet{words}. Update the "
                      "graphics driver, then run this again. If the words are about a missing DLL:  winget install "
                      "Microsoft.VCRedist.2015+.x64") from None


def plan(build, report):
    """The card and the build for it, or with `--build` what was asked for. For a program also what rules the engine out
    here, in the order the refusals are looked for."""
    if report:
        if not supported():
            raise Refused("The engine installs on 64-bit x64 Windows only.", "unsupported")
        if len(str(ROOT)) > PATH_LIMIT:
            raise Refused(f"The path of the engine's folder is longer than {PATH_LIMIT} characters.", "path_long",
                          PATH_LIMIT, len(str(ROOT)))
    if build:
        vendor = "nvidia" if build in NVIDIA else "cpu" if build == "cpu" else "amd"
        return Picked(build, "", "", vendor)
    picked = pick()
    if report and picked.vram is not None and picked.vram < MIN_VRAM:
        raise Refused(f"{picked.card} has too little memory of its own.", "vram_low", MIN_VRAM, picked.vram)
    return picked


def warnings(picked):
    """The codes of what a program should tell its user before installing."""
    found = []
    if picked.vram is not None and MIN_VRAM <= picked.vram < SLOW_VRAM:
        found.append("vram_slow")
    if picked.vendor == "amd":
        found.append("amd_untested")
    return found


def carry_out(args, report):
    picked = plan(args.build, report)
    index, requirement = packages(picked.build)
    if report:
        report.event("plan", build=picked.build, card=picked.card or None, vendor=picked.vendor,
                     vram_bytes=picked.vram, driver=picked.driver, requirement=requirement, index=index,
                     notes=warnings(picked))
    else:
        print(f"card: {picked.card or 'not looked at'}\nbuild: {picked.build}\ninstalls: {requirement} from {index}")
        if picked.note:
            print(picked.note)
    if args.dry_run:
        return 0
    if report:
        report.step = "python"
    check_python()
    os.chdir(ROOT / "engine")
    with only_one():
        built = stamp(picked.build, requirement)
        if finished(built):
            if not report:
                print(f"{VENV} is there already; only checking it")
        else:
            try:
                install(index, requirement, built, report, args.pip_cache)
            except (subprocess.CalledProcessError, KeyboardInterrupt) as error:
                if report:
                    report.event("failed", step=report.step, message=getattr(error, "output", None) or "Interrupted.")
                else:
                    print("The installation broke off (why is above). Run this again to start it over.", file=sys.stderr)
                return 1
        if picked.build != "cpu":
            check(report)
    if report:
        report.event("ready", python=str(PYTHON_THERE))
    else:
        print(f"engine ready: {PYTHON_THERE} {ROOT / 'engine' / 'worker.py'}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", help="cu132, cu126, gfx1201 ..., gfx-all or cpu; by itself the one for the card")
    parser.add_argument("--dry-run", action="store_true", help="say what would be installed, and stop")
    parser.add_argument("--json", action="store_true", help="say it as JSON lines, for a program")
    parser.add_argument("--pip-cache", type=lambda path: Path(path).resolve(), metavar="DIR",
                        help="where pip keeps its downloads, several GB; without it pip's own folder of this user")
    args = parser.parse_args(argv)
    report = Report() if args.json else None
    try:
        return carry_out(args, report)
    except Refused as refusal:
        if not report:
            print(refusal, file=sys.stderr)
        elif refusal.code:
            numbers = {name: value for name, value in (("need", refusal.need), ("have", refusal.have)) if value is not None}
            report.event("refused", code=refusal.code, message=str(refusal), **numbers)
        else:
            report.event("failed", step=report.step, message=str(refusal))
    except KeyboardInterrupt:
        if not report:
            raise
        report.event("failed", step=report.step, message="Interrupted.")
    except Exception as error:  # noqa: BLE001 - a program is told whatever it was
        if not report:
            raise
        report.event("failed", step=report.step, message=f"{type(error).__name__}: {error}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
