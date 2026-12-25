"""Which PyTorch `tools/install_pc.py` takes for which card."""

import contextlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("install_pc", ROOT / "tools/install_pc.py")
install_pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(install_pc)

NVIDIA, AMD, INTEL = "PCI\\VEN_10DE&DEV_2684&SUBSYS_1", "PCI\\VEN_1002&DEV_7550&SUBSYS_2", "PCI\\VEN_8086&DEV_A780"


class InstallTest(unittest.TestCase):
    def pick(self, *adapters, smi="", memory=None):
        """The build for a PC with these adapters: (name, id, driver version), and what nvidia-smi prints."""
        listed = [dict(Name=name, PNPDeviceID=place, DriverVersion=driver) for name, place, driver in adapters]
        printed = json.dumps(listed[0] if len(listed) == 1 else listed)  # Windows PowerShell leaves a single one bare

        def output(command):
            return smi if command[0] == "nvidia-smi" else "\ufeff" + printed

        with patch.object(install_pc, "output", output), patch.object(install_pc, "registry_memory", lambda: dict(memory or {})):
            return install_pc.pick()

    def test_nvidia_by_what_the_driver_says(self):
        for line, build in (("NVIDIA GeForce RTX 5090, 12.0, 591.44", "cu132"), ("NVIDIA GeForce RTX 3060, 8.6, 580.88", "cu132"),
                            ("NVIDIA GeForce RTX 3060, 8.6, 566.36", "cu126"), ("NVIDIA GeForce GTX 1660, 7.5, 580.88", "cu132"),
                            ("NVIDIA GeForce GTX 1080 Ti, 6.1, 580.88", "cu126"), ("Tesla V100-SXM2-16GB, 7.0, 582.0", "cu126"),
                            ("NVIDIA L4, 8.9, 582.16", "cu132"),
                            ("NVIDIA GeForce GTX 1080, 6.1, 591.44\nNVIDIA GeForce RTX 4070, 8.9, 591.44", "cu132")):
            with self.subTest(line):
                self.assertEqual(self.pick(("Intel(R) UHD Graphics 770", INTEL, "31.0.101.2125"), smi=line)[0], build)
        for line in ("NVIDIA GeForce RTX 5070, 12.0, 572.16", "NVIDIA GeForce RTX 3060, 8.6, 511.23"):
            with self.subTest(line), self.assertRaisesRegex(install_pc.Refused, "driver"):
                self.pick(smi=line)

    def test_nvidia_by_name_when_its_tool_is_silent(self):
        for name, driver, build in (("NVIDIA GeForce RTX 4090", "32.0.15.8088", "cu132"),
                                    ("NVIDIA GeForce RTX 4090", "31.0.15.3699", "cu126"),
                                    ("NVIDIA GeForce GTX 1060 6GB", "32.0.15.8088", "cu126"),
                                    ("NVIDIA GeForce GTX 1650", "32.0.15.8088", "cu132"),
                                    ("NVIDIA GeForce GTX 970", "32.0.15.8088", "cu126"),
                                    ("Quadro P2200", "32.0.15.8088", "cu126"), ("NVIDIA RTX A2000", "32.0.15.8088", "cu132"),
                                    ("NVIDIA RTX PRO 6000", "32.0.15.8088", "cu132"), ("NVIDIA GeForce RTX 3080", "", "cu132")):
            with self.subTest(name):
                self.assertEqual(self.pick((name, NVIDIA, driver))[0], build)
        with self.assertRaisesRegex(install_pc.Refused, "driver"):
            self.pick(("NVIDIA GeForce RTX 5080", NVIDIA, "32.0.15.7270"))

    def test_amd(self):
        for name, build in (("AMD Radeon RX 9070 XT", "gfx1201"), ("AMD Radeon AI PRO R9700", "gfx1201"),
                            ("AMD Radeon RX 9060 XT", "gfx1200"), ("AMD Radeon RX 9050", "gfx1200"),
                            ("AMD Radeon RX 7900 XTX", "gfx1100"), ("AMD Radeon PRO W7900", "gfx1100"),
                            ("AMD Radeon RX 7800 XT", "gfx1101"), ("AMD Radeon RX 7700", "gfx1101"),
                            ("AMD Radeon(TM) Pro V710 MxGPU", "gfx1101"), ("AMD Radeon RX 7600 XT", "gfx1102"),
                            ("AMD Radeon(TM) 8060S Graphics", "gfx1151"), ("AMD Radeon(TM) 890M Graphics", "gfx1150"),
                            ("AMD Radeon 860M Graphics", "gfx1152"), ("AMD Radeon 820M Graphics", "gfx1153"),
                            ("AMD Radeon 780M Graphics", "gfx1103"), ("AMD Radeon(TM) Graphics", "gfx-all")):
            with self.subTest(name):
                self.assertEqual(self.pick((name, AMD, "32.0.21030.2001"))[0], build)
        for name, build in (("AMD Radeon RX 6900 XT", "gfx1030"), ("AMD Radeon RX 6750 XT", "gfx1031"),
                            ("AMD Radeon RX 6600", "gfx1032"), ("AMD Radeon RX 6500 XT", "gfx1034")):
            with self.subTest(name):
                picked = self.pick((name, AMD, "32.0.21030.2001"))
                self.assertEqual(picked[0], build)
                self.assertIn("may not work", picked[2])

    def test_a_card_goes_before_the_graphics_in_the_processor(self):
        inside, card = ("AMD Radeon 780M Graphics", AMD, ""), ("AMD Radeon RX 7600", AMD, "")
        self.assertEqual(self.pick(inside, card)[:2], ("gfx1102", "AMD Radeon RX 7600"))
        self.assertEqual(self.pick(("AMD Radeon(TM) Graphics", AMD, ""), smi="NVIDIA GeForce RTX 4060, 8.9, 591.44")[0], "cu132")

    def test_of_several_cards_the_one_the_engine_will_run_on_is_judged(self):
        """The largest of those the build is made for (`pytorch.device`)."""
        older, newer = "NVIDIA GeForce RTX 3090, 8.6, 582.16, 24576 MiB", "NVIDIA GeForce RTX 4060, 8.9, 582.16, 8188 MiB"
        self.assertEqual(self.pick(smi=f"{newer}\n{older}")[1], "NVIDIA GeForce RTX 3090")
        old = "NVIDIA GeForce GTX 1080 Ti, 6.1, 582.16, 11264 MiB"
        self.assertEqual(self.pick(smi=f"{old}\n{newer}")[:2], ("cu132", "NVIDIA GeForce RTX 4060"))
        cards = [("AMD Radeon RX 9060 XT", AMD, ""), ("AMD Radeon RX 7900 XTX", AMD, ""),
                 ("AMD Radeon(TM) 8060S Graphics", AMD, "")]
        memory = dict(zip((name for name, _, _ in cards), (8 << 30, 24 << 30, 64 << 30)))
        self.assertEqual(self.pick(*cards, memory=memory)[:2], ("gfx1100", "AMD Radeon RX 7900 XTX"))

    def test_no_card(self):
        with self.assertRaisesRegex(install_pc.Refused, "UHD"):
            self.pick(("Intel(R) UHD Graphics 770", INTEL, "1"))
        with patch.object(install_pc, "output", lambda command: ""), self.assertRaises(install_pc.Refused):
            install_pc.pick()

    def test_a_card_that_only_has_windows_own_driver(self):
        """Its name then says nothing, in the language of Windows, and its driver version is Windows' number."""
        # "Microsoft Basic Display Adapter", as Windows in Chinese names it.
        name, driver, inside = "Microsoft \u57fa\u672c\u663e\u793a\u9002\u914d\u5668", "10.0.26100.1", ("Intel(R) UHD Graphics 770", INTEL, "31.0.101.2125")
        for place, maker in ((NVIDIA, "NVIDIA"), (AMD, "AMD")):
            with self.subTest(maker), self.assertRaisesRegex(install_pc.Refused, f"{maker}'s own driver"):
                self.pick(inside, (name, place, driver))
        self.assertEqual(self.pick((name, AMD, driver), ("NVIDIA GeForce RTX 4090", NVIDIA, "32.0.15.8088"))[0], "cu132")

    def test_the_driver_number_nvidia_uses(self):
        for version, number in (("32.0.15.8088", 580.88), ("31.0.15.3699", 536.99), ("27.21.14.5671", 456.71),
                                ("32.0.16.312", 603.12), ("10.0.20348.1", None), ("", None), ("32.0.21030.2001", None)):
            with self.subTest(version):
                self.assertEqual(install_pc.nvidia_driver(version), number)

    def test_what_is_installed(self):
        self.assertEqual(install_pc.packages("gfx1201"), (install_pc.ROCM_INDEX, "torch[device-gfx1201]==2.15.0+rocm10.2.0"))
        self.assertEqual(install_pc.packages("gfx-all")[1], "torch[device-all]==2.15.0+rocm10.2.0")
        self.assertEqual(install_pc.packages("cu126"), ("https://download.pytorch.org/whl/cu126", "torch==2.14.1"))
        for build in ("cu128", "gfx", "gfx1201; rm", ""):
            with self.assertRaises(install_pc.Refused):
                install_pc.packages(build)

    def test_a_dry_run_changes_nothing(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), patch.object(subprocess, "run") as run:
            self.assertEqual(install_pc.main(["--dry-run", "--build", "cu132"]), 0)
        run.assert_not_called()
        self.assertIn("torch==2.15.0", out.getvalue())

    def installed(self, folder, fails_at=None, build="cu132"):
        """The commands an installation runs; the one with `fails_at` in it fails."""
        commands = []

        def run(command, **_):
            commands.append(" ".join(command))
            if fails_at and fails_at in commands[-1]:
                raise subprocess.CalledProcessError(1, command)
            if "venv" in command:
                (folder / ".venv/Scripts").mkdir(parents=True, exist_ok=True)
                (folder / ".venv/Scripts/python.exe").touch()

        with (patch.multiple(install_pc, VENV=folder / ".venv", UNFINISHED=folder / ".venv-unfinished",
                             PYTHON_THERE=folder / ".venv/Scripts/python.exe", check_python=lambda: None,
                             runs=lambda python: True),
              patch.object(subprocess, "run", run), patch.object(os, "chdir"),
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err):
            return install_pc.main(["--build", build]), commands, err.getvalue()

    def test_an_installation_that_broke_off_is_started_over(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            code, commands, said = self.installed(folder, fails_at="torch==")
            self.assertEqual((code, len(commands)), (1, 3))
            self.assertIn("Run this again", said)
            code, commands, _ = self.installed(folder)
            self.assertEqual((code, len(commands)), (0, 4))
            self.assertIn("-m venv --clear", commands[0])
            self.assertIn("torch==2.15.0", commands[2])
            self.assertIn("aigc_engine.pytorch.check", commands[3])
            code, commands, _ = self.installed(folder)  # finished: nothing is installed any more
            self.assertEqual((code, len(commands)), (0, 1))
            self.assertIn("aigc_engine.pytorch.check", commands[0])
            code, _, said = self.installed(folder, fails_at="check")
            self.assertEqual(code, 1)
            self.assertIn("graphics driver", said)
            code, commands, _ = self.installed(folder, build="cpu")  # another build than what is there
            self.assertEqual((code, len(commands)), (0, 3))

    @unittest.skipIf(sys.platform == "win32", "a PC")
    def test_not_on_this_computer(self):
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err), patch.object(subprocess, "run") as run:
            self.assertEqual(install_pc.main(["--build", "cu132"]), 1)
        run.assert_not_called()
        self.assertIn("64 bit", err.getvalue())

    def test_the_packages_are_the_mac_s(self):
        """The same versions as on the Mac, where the two were compared; what only Windows needs is listed here."""
        def pins(name):
            lines = (ROOT / "engine" / name).read_text(encoding="utf-8").splitlines()
            return {re.sub(r"[-_.]+", "-", match[1]).lower(): match[2]
                    for match in (re.match(r"([\w.-]+)==(\S+)", line) for line in lines) if match}

        mac, pc = pins("requirements.lock"), pins("requirements-pc.lock")
        self.assertEqual({name for name in pc if name not in mac}, {"colorama"})
        self.assertEqual({name: version for name, version in pc.items() if name in mac}, {name: mac[name] for name in pc if name in mac})
        self.assertFalse({"mlx", "mflux", "torch"} & set(pc))
        self.assertEqual(install_pc.NVIDIA["cu132"], f"torch=={mac['torch']}")


class FakeKey(dict):
    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class JsonTest(unittest.TestCase):
    """`--json`, as a program sees it: the standard output is JSON lines alone."""

    def said(self, *argv, smi="", adapters=(), memory=None, windows=True, folder=None, **patches):
        """(exit code, the events, what went to standard error)."""
        listed = json.dumps([dict(Name=name, PNPDeviceID=place, DriverVersion=driver)
                             for name, place, driver in adapters])

        def output(command):
            return smi if command[0] == "nvidia-smi" else listed

        if folder:
            patches.update(VENV=folder / ".venv", UNFINISHED=folder / ".venv-unfinished",
                           PYTHON_THERE=folder / ".venv/Scripts/python.exe", check_python=lambda: None)
        patches.setdefault("supported", lambda: windows)
        patches.setdefault("ROOT", Path("/engine"))  # wherever this copy lies, its own path may be too long
        with patch.multiple(install_pc, output=output, registry_memory=lambda: dict(memory or {}), **patches), \
                patch.object(os, "chdir"), contextlib.redirect_stdout(io.StringIO()) as out, \
                contextlib.redirect_stderr(io.StringIO()) as err:
            code = install_pc.main(["--json", *argv])
        return code, [json.loads(line) for line in out.getvalue().splitlines()], err.getvalue()

    def refused(self, **how):
        code, events, _ = self.said("--dry-run", **how)
        self.assertEqual((code, [event["event"] for event in events]), (1, ["refused"]), events)
        self.assertTrue(events[0]["message"])
        return events[0]["code"], events[0].get("need"), events[0].get("have")

    def test_the_plan_for_an_nvidia_card(self):
        code, events, err = self.said("--dry-run", smi="NVIDIA GeForce RTX 4060, 8.9, 591.44, 8188 MiB")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(events, [dict(
            event="plan", build="cu132", card="NVIDIA GeForce RTX 4060", vendor="nvidia", vram_bytes=8188 * 2**20,
            driver="591.44", requirement="torch==2.15.0", index="https://download.pytorch.org/whl/cu132",
            notes=["vram_slow"])])
        for memory, notes in ((24576, []), (11264, []), (10240, ["vram_slow"]), (6144, ["vram_slow"])):
            with self.subTest(memory):
                _, events, _ = self.said("--dry-run", smi=f"NVIDIA L4, 8.9, 582.16, {memory} MiB")
                self.assertEqual(events[0]["notes"], notes)

    def test_the_memory_of_a_card_nvidia_s_tool_does_not_tell_of(self):
        card = ("NVIDIA GeForce RTX 3080", NVIDIA, "32.0.15.8088")
        for smi in ("", "NVIDIA GeForce RTX 3080, 8.6, 580.88, [N/A]"):
            with self.subTest(smi):
                _, events, _ = self.said("--dry-run", smi=smi, adapters=[card], memory={card[0]: 10 * 2**30})
                self.assertEqual((events[0]["vram_bytes"], events[0]["driver"]), (10 * 2**30, "580.88"))

    def test_memory_that_cannot_be_told_rules_nothing_out(self):
        code, events, _ = self.said("--dry-run", adapters=[("NVIDIA GeForce RTX 3050", NVIDIA, "32.0.15.8088")])
        self.assertEqual((code, events[0]["vram_bytes"], events[0]["notes"]), (0, None, []))

    def test_an_amd_card(self):
        name = "AMD Radeon RX 7900 XTX"
        _, events, _ = self.said("--dry-run", adapters=[(name, AMD, "32.0.21030.2001")], memory={name: 24 * 2**30})
        plan = events[0]
        self.assertEqual((plan["vendor"], plan["build"], plan["vram_bytes"], plan["driver"], plan["notes"]),
                         ("amd", "gfx1100", 24 * 2**30, "32.0.21030.2001", ["amd_untested"]))

    def test_what_rules_it_out(self):
        self.assertEqual(self.refused(windows=False), ("unsupported", None, None))
        self.assertEqual(self.refused(adapters=[("Intel(R) UHD Graphics 770", INTEL, "1")]), ("no_card", None, None))
        self.assertEqual(self.refused(adapters=[("?", NVIDIA, "10.0.26100.1")]), ("driver_missing", None, None))
        self.assertEqual(self.refused(smi="NVIDIA GeForce RTX 5070, 12.0, 572.16, 12227 MiB"),
                         ("driver_old", "580", "572.16"))
        self.assertEqual(self.refused(smi="NVIDIA GeForce RTX 3060, 8.6, 511.23, 12288 MiB"),
                         ("driver_old", "528", "511.23"))
        self.assertEqual(self.refused(smi="NVIDIA GeForce GTX 1650, 7.5, 591.44, 4096 MiB"),
                         ("vram_low", int(5.5 * 2**30), 4 * 2**30))
        deep = Path("C:/" + "a" * 120)
        self.assertEqual(self.refused(smi="NVIDIA L4, 8.9, 582.16, 23034 MiB", ROOT=deep),
                         ("path_long", 90, len(str(deep))))
        self.assertEqual(self.said("--dry-run", smi="NVIDIA L4, 8.9, 582.16, 23034 MiB", ROOT=Path("C:/" + "a" * 87))[0], 0)

    def test_the_registry_s_record_of_the_cards(self):
        entries = {
            "0000": dict(DriverDesc="Intel(R) UHD Graphics 770"),
            "0001": {"DriverDesc": "NVIDIA GeForce RTX 3080",
                     "HardwareInformation.qwMemorySize": (10 * 2**30).to_bytes(8, "little")},
            "0002": {"DriverDesc": "AMD Radeon RX 7600", "HardwareInformation.qwMemorySize": 8 * 2**30},
            "Properties": None,
        }

        def open_key(parent, name):
            if parent == "machine":
                return FakeKey(entries)
            if parent[name] is None:
                raise PermissionError(13, "Access is denied")
            return FakeKey(parent[name])

        def value(key, name):
            if name not in key:
                raise FileNotFoundError(name)
            return key[name], 0

        winreg = SimpleNamespace(HKEY_LOCAL_MACHINE="machine", OpenKey=open_key, QueryValueEx=value,
                                 QueryInfoKey=lambda key: (len(key), 0, 0), EnumKey=lambda key, index: list(key)[index])
        with patch.dict(sys.modules, winreg=winreg):
            self.assertEqual(install_pc.registry_memory(),
                             {"NVIDIA GeForce RTX 3080": 10 * 2**30, "AMD Radeon RX 7600": 8 * 2**30})

    def installing(self, folder, fails_at=None, smi="NVIDIA L4, 8.9, 582.16, 23034 MiB", arguments=(), **patches):
        """An installation with a card: (code, events, standard error, commands)."""
        commands = []

        class Command:
            def __init__(self, command, **_):
                commands.append(" ".join(command))
                failed = fails_at is not None and fails_at in commands[-1]
                self.returncode = int(failed)
                self.stdout = [b"Collecting something\n", b"ERROR: No space left on device\n" if failed else b"fine\n"]
                if "venv" in command:
                    (folder / ".venv/Scripts").mkdir(parents=True, exist_ok=True)
                    (folder / ".venv/Scripts/python.exe").touch()

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

        with patch.object(subprocess, "Popen", Command):
            patches.setdefault("runs", lambda python: True)
            code, events, err = self.said(*arguments, smi=smi, folder=folder, **patches)
        return code, events, err, commands

    def test_the_steps_of_an_installation(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            code, events, err, commands = self.installing(folder, fails_at="torch==")
            self.assertEqual(code, 1)
            self.assertEqual([event.get("step", event["event"]) for event in events],
                             ["plan", "venv", "requirements", "pytorch", "pytorch"])
            self.assertEqual(events[-1], dict(event="failed", step="pytorch",
                                              message="ERROR: No space left on device"))
            self.assertIn("Collecting something", err)
            code, events, _, commands = self.installing(folder)
            self.assertEqual(code, 0)
            self.assertEqual([event.get("step", event["event"]) for event in events],
                             ["plan", "venv", "requirements", "pytorch", "check", "ready"])
            self.assertIn("-m venv --clear", commands[0])
            self.assertIn("--progress-bar off", commands[1])
            self.assertEqual(events[-1]["python"], str(folder / ".venv/Scripts/python.exe"))
            code, events, _, commands = self.installing(folder)  # finished: only checked
            self.assertEqual([event.get("step", event["event"]) for event in events], ["plan", "check", "ready"])
            code, events, _, _ = self.installing(folder, fails_at="check")
            self.assertEqual((code, events[-1]["event"], events[-1]["step"]), (1, "failed", "check"))
            self.assertIn("No space left", events[-1]["message"])

    def test_pip_keeps_its_downloads_where_the_program_says(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder).resolve()
            _, _, _, commands = self.installing(folder)
            self.assertFalse(any("--cache-dir" in command for command in commands))
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder).resolve()
            _, _, _, commands = self.installing(folder, arguments=("--pip-cache", str(folder / "cache")))
            pips = [command for command in commands if " pip " in command]
            self.assertEqual(len(pips), 2)
            for command in pips:
                self.assertIn(f"--cache-dir {folder / 'cache'}", command)

    def test_what_is_started_does_not_see_the_user_s_python_and_pip_settings(self):
        seen = []

        def run(command, **how):
            seen.append((command, how.get("env")))

        theirs = dict(PIP_INDEX_URL="https://example.invalid", pip_target="x", PYTHONPATH="x", PythonHome="x",
                      HTTPS_PROXY="http://proxy:1", all_proxy="socks5://proxy:2", NO_PROXY="local")
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, theirs), patch.object(subprocess, "run", run), \
                patch.multiple(install_pc, VENV=Path(folder), UNFINISHED=Path(folder, "u")), \
                contextlib.redirect_stdout(io.StringIO()):
            install_pc.install("index", "torch", {})
            install_pc.check()
        self.assertEqual(len(seen), 4)
        for command, env in seen:
            self.assertIsNotNone(env, command)
            self.assertEqual({name for name in env if name.upper().startswith(("PIP_", "PYTHON"))},
                             {"PIP_CONFIG_FILE", "PYTHONUTF8", "PYTHONNOUSERSITE"})
            self.assertEqual((env["PIP_CONFIG_FILE"], env["PYTHONUTF8"], env["PYTHONNOUSERSITE"]), (os.devnull, "1", "1"))
            for name in ("HTTPS_PROXY", "all_proxy", "NO_PROXY"):
                self.assertEqual(env[name], theirs[name])
        for command, _ in seen[1:3]:
            self.assertIn("--isolated", command)

    def test_a_finished_environment_that_no_longer_fits_is_built_anew(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            lock = folder / "requirements-pc.lock"
            lock.write_text("a==1\n")
            built = lambda **how: len(self.installing(folder, REQUIREMENTS=lock, **how)[3])  # 4: built, 1: only checked
            self.assertEqual((built(), built()), (4, 1))
            lock.write_text("a==2\n")
            self.assertEqual((built(), built()), (4, 1), "another lock file")
            old = "NVIDIA GeForce GTX 1080 Ti, 6.1, 582.16, 11264 MiB"
            self.assertEqual((built(smi=old), built(smi=old)), (4, 1), "another build")
            with patch.object(sys, "base_prefix", "elsewhere"):
                self.assertEqual((built(smi=old), built(smi=old)), (4, 1), "another Python")
            self.assertEqual(built(smi=old, runs=lambda python: False), 4, "its Python does not run")
            (folder / ".venv" / "engine-stamp.json").unlink()
            self.assertEqual(built(), 4, "from before there were stamps")

    def test_one_killed_at_any_point_starts_over(self):
        """What is left then: the mark, and as much of the environment as there was."""
        for there in ((), (".venv/Scripts",), (".venv/Scripts", ".venv/Scripts/python.exe")):
            with self.subTest(there), tempfile.TemporaryDirectory() as folder:
                folder = Path(folder)
                (folder / ".venv-unfinished").touch()
                for name in there:
                    path = folder / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch() if name.endswith(".exe") else path.mkdir(exist_ok=True)
                code, _, _, commands = self.installing(folder)
                self.assertEqual((code, len(commands)), (0, 4))
                self.assertIn("-m venv --clear", commands[0])
                self.assertFalse((folder / ".venv-unfinished").exists())

    def test_anything_else_that_goes_wrong_is_said_too(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(install_pc, "install", side_effect=OSError(28, "No space left on device")):
            code, events, _ = self.said(smi="NVIDIA L4, 8.9, 582.16, 23034 MiB", folder=Path(folder))
        self.assertEqual((code, events[-1]["event"]), (1, "failed"))
        self.assertIn("No space left", events[-1]["message"])

    def test_interrupted_at_any_step_still_ends_with_a_line(self):
        def interrupted(*_):
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as folder:
            code, events, _ = self.said(smi="NVIDIA L4, 8.9, 582.16, 23034 MiB", folder=Path(folder), pick=interrupted)
            self.assertEqual((code, events), (1, [dict(event="failed", step="plan", message="Interrupted.")]))
            code, events, _, _ = self.installing(Path(folder), check=interrupted)
            self.assertEqual((code, events[-1]["event"], events[-1]["message"]), (1, "failed", "Interrupted."))

    def test_a_second_installation_at_the_same_time_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            with patch.object(install_pc, "VENV", folder / ".venv"), install_pc.only_one():
                code, events, _, commands = self.installing(folder)
            self.assertEqual((code, events[-1]["event"], events[-1]["code"], commands), (1, "refused", "busy", []))
            self.assertEqual(self.installing(folder)[0], 0)  # let go of

    @unittest.skipUnless(Path("/usr/bin/python3").exists() and sys.platform == "darwin", "no old Python here")
    def test_an_older_python_is_told_which_one_is_needed(self):
        done = subprocess.run(["/usr/bin/python3", "-I", "-B", str(ROOT / "tools/install_pc.py"), "--build", "cpu"],
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertIn("Needs Python 3.12", done.stderr)
        self.assertNotIn("Traceback", done.stderr)

    def test_what_a_command_says_goes_to_standard_error_and_its_last_words_into_the_failure(self):
        script = "import sys; print('Collecting x'); print('ERROR: it broke', file=sys.stderr); sys.exit(3)"
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err, \
                self.assertRaises(subprocess.CalledProcessError) as caught:
            install_pc.run(sys.executable, "-c", script, report=install_pc.Report())
        self.assertEqual((out.getvalue(), caught.exception.returncode, caught.exception.output),
                         ("", 3, "ERROR: it broke"))
        self.assertIn("Collecting x", err.getvalue())

    @unittest.skipIf(sys.platform == "win32", "a PC")
    def test_started_as_a_program_elsewhere(self):
        done = subprocess.run([sys.executable, str(ROOT / "tools/install_pc.py"), "--dry-run", "--json"],
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertEqual([json.loads(line)["code"] for line in done.stdout.splitlines()], ["unsupported"])


if __name__ == "__main__":
    unittest.main()
