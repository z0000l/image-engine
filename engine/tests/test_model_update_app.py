"""Offline app-command tests with disposable engines, fake upstreams, and fake child programs."""

import io
import json
import os
import shutil
import signal
import subprocess
import tarfile
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock, patch

from model_update import LOCK_NAME, REQUIREMENTS_NAME
from model_update import activate, app, check, discard, inventory, prepare, rollback, slot, status, switch, verify
from model_update import activation_journal as journal
from model_update.app_state import LEGACY_VENV, State
from model_update.net import GITHUB_MFLUX, HF_API, PYPI_MFLUX, NetworkError

OLD, NEW, COMMIT = "a" * 40, "b" * 40, "c" * 40
CUTOFF, RELEASE = "2026-11-25T00:00:00Z", "2026-11-29T00:00:00Z"
MOSS, DMD8 = inventory.COMPONENTS["moss"]["repo"], inventory.COMPONENTS["moss-dmd8"]["repo"]
LIVE_PIN = f"mflux @ {slot.MFLUX_ARCHIVE.format(COMMIT)}"
FILES = {
    "q8/model.safetensors": b"first model",
    "q8/model.safetensors.index.json": b"first index",
    "q8/removed.safetensors": b"remove this",
    "q8/unchanged.safetensors": b"unchanged",
    "dmd8/lora_latest.safetensors": b"first LoRA",
    "turbo4/lora.safetensors": b"turbo",
}
UPDATES = {
    "q8/model.safetensors": b"second model",
    "q8/model.safetensors.index.json": b"second index",
    "q8/added.safetensors": b"new here",
    "dmd8/lora_latest.safetensors": b"second LoRA",
}


class PackagedTest(unittest.TestCase):
    def test_an_engine_from_a_package_says_why_it_cannot_be_updated_here(self):
        with tempfile.TemporaryDirectory() as folder:
            engine = Path(folder, "engine")
            engine.mkdir()
            Path(folder, "package.json").write_text("{}")
            for command in ("status", "check", "prepare", "switch", "rollback", "discard"):
                run = Mock(side_effect=AssertionError("a program was started"))
                with self.subTest(command), redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
                    code = app.main(command, ["--jsonl"], engine_dir=engine, run=run,
                                    fetch=Mock(side_effect=AssertionError("asked")))
                    self.assertEqual(code, 1)
                    self.assertEqual(json.loads(out.getvalue()), dict(event="error", message=app.PACKAGED))
            self.assertEqual(sorted(path.name for path in Path(folder).rglob("*")), ["engine", "package.json"])


class AppTest(unittest.TestCase):
    def setUp(self):
        self.repo = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="Update tests "))).resolve()
        self.engine = self.repo / "engine"
        self.engine.mkdir()
        self.models = self.engine / "models"
        self.venv = self.engine / ".venv"
        self.previous = self.engine / ".venv-prev"
        self.next_previous = self.engine / ".venv-prev.new"
        self.slots = self.repo / slot.SLOTS_DIR
        self.state = State(self.engine)
        self.writer = self.state.path
        self.create_venv(self.venv, LIVE_PIN)
        self.write(self.venv / "extra", b"active environment")
        for relative, content in FILES.items():
            self.write(self.models / relative, content)
            self.write(self.models / self.meta(relative), self.metadata(OLD, content))
        self.lock = inventory.build_lock(self.engine, self.run_child)
        self.write_json(self.engine / LOCK_NAME, self.lock)
        self.original_lock = (self.engine / LOCK_NAME).read_bytes()
        self.calls = []
        self.urls = []
        self.ps = ""
        self.freeze_mismatch = False
        self.cancel_at_download = False
        self.offline = False
        self.moss_update = self.dmd_update = True
        self.release_date = RELEASE
        original = verify.HeavyLock
        self.enterContext(patch.object(verify, "HeavyLock", side_effect=lambda *_, **kw: original(self.repo / "heavy.lock", **kw)))
        self.similarity = self.enterContext(patch.object(verify, "ssim_files", return_value=0.98))

    @staticmethod
    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def write_json(self, path, data):
        self.write(path, json.dumps(data).encode())

    @staticmethod
    def meta(relative):
        component, file = relative.split("/", 1)
        return Path(component) / slot.BOOKKEEPING / f"{file}.metadata"

    @staticmethod
    def metadata(revision, content):
        return f"{revision}\n{sha256(content).hexdigest()}\n".encode()

    def create_venv(self, venv, mflux):
        self.write(venv / "bin/python", b"interpreter")
        self.write(venv / "pyvenv.cfg", b"executable = /usr/bin/env\n")
        self.write(venv / "pins", f"{mflux}\nmlx==0.32.4\n".encode())

    def run_child(self, argv, **kwargs):
        if hasattr(self, "calls"):
            self.calls.append((argv, kwargs))
        stdout = ""
        if argv[0] == "ps":
            stdout = self.ps
        elif argv[0] == "cp":
            self.assertEqual(argv, ["cp", "-Rp", str(self.venv), str(self.next_previous)])
            self.assertEqual(len(kwargs["pass_fds"]), 1)
            shutil.copytree(argv[2], argv[3], symlinks=True)
        elif argv[0] == "git":
            if argv[-1] == "HEAD":
                stdout = COMMIT
            elif argv[-1] == "--show-toplevel":
                stdout = str(self.repo)
            else:
                file = io.BytesIO()
                with tarfile.open(fileobj=file, mode="w") as tar:
                    content = (LIVE_PIN + "\nmlx==0.32.4\n").encode()
                    info = tarfile.TarInfo(REQUIREMENTS_NAME)
                    info.size = len(content)
                    tar.addfile(info, io.BytesIO(content))
                stdout = file.getvalue()
        elif argv[1:3] == ["-I", "-c"]:
            pins = (Path(argv[0]).parents[1] / "pins").read_text()
            line = next(item for item in pins.splitlines() if item.startswith("mflux"))
            direct = {"url": line.split(" @ ")[1]} if " @ " in line else None
            version = line.split("==")[1] if direct is None else "0.24.0"
            stdout = json.dumps(dict(python="3.12.13", mflux=dict(version=version, direct_url=direct)))
        elif argv[1:3] == ["-m", "venv"]:
            self.create_venv(Path(argv[3]), LIVE_PIN)
        elif argv[1:4] == ["-m", "pip", "freeze"]:
            stdout = (Path(argv[0]).parents[1] / "pins").read_text()
        elif argv[1:4] == ["-m", "pip", "wheel"]:
            wheel_dir = Path(argv[argv.index("--wheel-dir") + 1])
            self.write(wheel_dir / "mflux-0.25.0-py3-none-any.whl", b"fake wheel")
        elif argv[1:4] == ["-m", "pip", "install"] or argv[1:5] == ["-m", "pip", "--isolated", "install"]:
            venv = Path(argv[0]).parents[1]
            if "--no-index" in argv:
                self.assertIn("--no-index", argv)
                self.assertIn("--disable-pip-version-check", argv)
                self.assertEqual(argv[-3:], ["--no-deps", "--force-reinstall", "mflux==0.25.0"])
                if venv == self.venv:
                    self.assertEqual(len(kwargs["pass_fds"]), 1)
                self.assertEqual(kwargs["env"]["PIP_CONFIG_FILE"], os.devnull)
                self.assertTrue(kwargs["env"]["PIP_CACHE_DIR"].endswith("/.pip-cache"))
                wheel_dir = Path(kwargs["env"]["PIP_CACHE_DIR"]) / "wheels"
                self.assertEqual(argv[argv.index("--find-links") + 1], wheel_dir.as_uri())
                if not list(wheel_dir.glob("*.whl")):
                    return subprocess.CompletedProcess(argv, 1, "", "no matching distribution")
                pins = "mflux==0.25.0\nmlx==0.32.4\n"
                if self.freeze_mismatch and venv == self.venv:
                    pins += "unexpected==1\n"
            else:
                pins = Path(argv[-1]).read_text()
            self.write(venv / "pins", pins.encode())
        elif argv[1:4] == ["-m", "unittest", "discover"]:
            stdout = "OK\n"
        elif argv[0].endswith("/tools/hf-download.sh"):
            self.assertEqual(argv[4], NEW)
            component = "q8" if argv[1] == MOSS else "dmd8"
            for file in argv[5:]:
                relative = f"{component}/{file}"
                content = UPDATES[relative]
                self.write(Path(argv[2]) / file, content)
                self.write(Path(argv[2]) / slot.BOOKKEEPING / f"{file}.metadata", self.metadata(NEW, content))
                if self.cancel_at_download:
                    os.kill(os.getpid(), signal.SIGTERM)
                kwargs["on_poll"]()
            self.write(Path(argv[3]), b"DONE\n")
        elif len(argv) > 1 and argv[1].endswith("/probe.py"):
            result = Path(argv[argv.index("--result") + 1])
            if argv[2] == "adapt":
                value = dict(results=[dict(ok=True)], sources={})
            elif argv[2] == "loras":
                value = dict(items=[dict(file="x", keys=2, mapped=2, fraction=1, error=None)])
            elif argv[2] == "nan":
                value = dict(tokens=450, nan=False)
            else:
                case = json.loads(argv[argv.index("--case") + 1])
                image = Path(argv[argv.index("--out") + 1]) / "image.png"
                self.write(image, b"fake image")
                newer = Path(kwargs["cwd"]) != self.engine
                value = {key: case[key] for key in ("seed", "steps", "width", "height") if key in case}
                value.update(image=str(image), peak_memory_bytes=300 if newer else 200, wall_seconds=4 if newer else 5)
            self.write_json(result, value)
        else:
            self.fail(f"unexpected subprocess: {argv}")
        return subprocess.CompletedProcess(argv, 0, stdout, "")

    def fetch(self, url, **_):
        self.urls.append(url)
        if self.offline:
            raise NetworkError("offline")
        if url == PYPI_MFLUX:
            return dict(info=dict(version="0.25.0"), releases={
                "0.24.0": [dict(upload_time_iso_8601="2026-11-20T00:00:00Z")],
                "0.25.0": [dict(upload_time_iso_8601=self.release_date)]})
        if url == f"{GITHUB_MFLUX}/commits/{COMMIT}":
            return {"commit": {"committer": {"date": CUTOFF}}}
        if url.startswith(f"{GITHUB_MFLUX}/commits?"):
            def commit(title, date):
                return dict(commit=dict(message=title + "\nBody", committer=dict(date=date)))
            return [commit("credit and mossy colors", "2026-11-27T00:00:00Z"),
                    commit("Fix MOSS LoRA", "2026-11-28T00:00:00Z"),
                    commit("Edit only after release", "2026-11-30T00:00:00Z"),
                    commit("Edit before current", "2026-11-24T00:00:00Z")] + [
                        commit(f"Qwen3.5 patch {index}", "2026-11-26T00:00:00Z") for index in range(7)]
        if url == f"{GITHUB_MFLUX}/releases?per_page=100":
            return [dict(name="MOSS release", published_at=RELEASE)]
        for repo, component, update in ((MOSS, "q8", self.moss_update), (DMD8, "dmd8", self.dmd_update)):
            head = NEW if update else OLD
            if url == f"{HF_API}/{repo}":
                return dict(sha=head, lastModified=RELEASE)
            for revision in (OLD, NEW):
                if url != f"{HF_API}/{repo}/revision/{revision}?blobs=true":
                    continue
                selected = FILES if revision == OLD else dict(FILES, **UPDATES)
                siblings = []
                for relative, content in selected.items():
                    if not relative.startswith(component + "/") or (revision == NEW and "removed" in relative):
                        continue
                    digest = sha256(content).hexdigest()
                    siblings.append(dict(rfilename=relative.split("/", 1)[1], blobId=digest,
                                         lfs=dict(sha256=digest, size=len(content))))
                return dict(siblings=siblings)
        self.fail(f"unexpected request: {url}")

    def invoke(self, command, *args, code=0):
        self.stderr = io.StringIO()
        with redirect_stdout(io.StringIO()) as output, redirect_stderr(self.stderr):
            if command == "check":
                with patch.object(app, "get_json", self.fetch), patch.object(app, "repo_root", return_value=self.repo), \
                        patch.object(app.subprocess, "run", self.run_child):
                    result = check.main(["--jsonl", "--engine-dir", str(self.engine), *args])
            else:
                result = command.main(["--jsonl", *args], engine_dir=self.engine, repo=self.repo,
                                      run=self.run_child, fetch=self.fetch)
        events = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(result, code, (events, self.stderr.getvalue()))
        self.assertTrue(events)
        self.assertTrue(all(next(iter(event)) == "event" for event in events))
        self.assertEqual(code != 0, events[-1]["event"] == "error")
        return events

    def checked_and_prepared(self):
        self.invoke("check")
        return self.invoke(prepare, "--wait", "0")[-1]

    def test_status_read_only_and_adoption_after_check_created_state(self):
        legacy = self.engine / LEGACY_VENV
        self.create_venv(legacy, "mflux==0.24.0")
        [event] = self.invoke(status)
        self.assertEqual(event["current"]["engine"]["label"], f"main {COMMIT[:8]}")
        self.assertEqual(event["previous"]["engine"]["version"], "0.24.0")
        self.assertEqual(event["current"]["step_loras"], ["turbo4", "dmd8"])
        self.assertIsNone(event["last_check"])
        self.assertIsNone(event["prepared"])
        self.assertIsNone(event["busy"])
        self.assertFalse(self.writer.exists())
        self.assertTrue(legacy.exists())
        [checked] = self.invoke("check")
        [event] = self.invoke(status, "--adopt")
        self.assertFalse(legacy.exists())
        self.assertTrue(self.previous.exists())
        self.assertEqual(self.state.read("previous.json")["components"]["mflux"]["version"], "0.24.0")
        self.assertEqual(event["last_check"], {key: value for key, value in checked.items() if key != "event"})
        self.assertEqual(self.invoke(status, "--adopt"), [event])

    def test_rollback_adopts_and_can_reverse_adoption(self):
        self.create_venv(self.engine / LEGACY_VENV, "mflux==0.24.0")
        self.invoke("check")
        [event] = self.invoke(rollback)
        self.assertEqual(event["event"], "rolled_back")
        self.assertIsNone(event["current"]["engine"]["commit"])
        self.assertEqual(event["previous"]["engine"]["commit"], COMMIT)
        self.assertEqual(self.invoke(rollback)[0]["current"]["engine"]["commit"], COMMIT)

    def test_check_jsonl_pins_three_targets_and_bounds_highlights(self):
        [event] = self.invoke("check")
        self.assertEqual(event["event"], "check")
        self.assertTrue(event["update"])
        self.assertEqual(event["target"]["engine"]["spec"], "mflux==0.25.0")
        self.assertEqual(event["target"]["engine"]["date"], "2026-11-29T00:00:00+00:00")
        self.assertEqual(event["target"]["moss_weights"]["revision"], NEW)
        self.assertEqual(event["target"]["dmd8"]["revision"], NEW)
        self.assertEqual(event["download_bytes"], sum(map(len, UPDATES.values())))
        self.assertEqual(event["errors"], [])
        self.assertEqual(event["highlights"][:2], ["MOSS release", "Fix MOSS LoRA"])
        self.assertEqual(len(event["highlights"]), 6)
        self.assertTrue(all(title.startswith("Qwen3.5 patch") for title in event["highlights"][2:]))
        self.assertIn("until=", next(url for url in self.urls if "/commits?" in url))
        self.assertEqual(self.state.read("last_check.json"), event)
        self.assertEqual((self.engine / LOCK_NAME).read_bytes(), self.original_lock)

    def test_check_older_release_dmd_only_and_network_failure(self):
        self.release_date = "2026-11-23T00:00:00Z"
        self.moss_update = False
        [event] = self.invoke("check")
        self.assertIsNone(event["target"]["engine"])
        self.assertIsNone(event["target"]["moss_weights"])
        self.assertIsNotNone(event["target"]["dmd8"])
        self.assertTrue(event["update"])
        self.offline = True
        [event] = self.invoke("check")
        self.assertFalse(event["update"])
        self.assertEqual(event["errors"], ["Cannot connect to PyPI", "Cannot connect to Hugging Face"])

    def test_prepare_uses_checked_revisions_reports_progress_and_discard_clears_it(self):
        self.invoke("check")
        self.urls.clear()
        self.moss_update = self.dmd_update = False
        events = self.invoke(prepare, "--wait", "0")
        phases = [(event["step"], event["state"]) for event in events if event["event"] == "step"]
        self.assertEqual(phases, [(phase, state) for phase in ("download", "install", "checks", "compare")
                                  for state in ("start", "done")])
        for phase, total in (("download", sum(map(len, UPDATES.values()))), ("compare", 14)):
            progress = [item for item in events if item["event"] == "progress" and item["step"] == phase]
            self.assertEqual((progress[0]["done"], progress[-1]["done"]), (0, total))
            self.assertTrue(all(item["total"] == total for item in progress))
        self.assertEqual(self.urls, [f"{HF_API}/{repo}/revision/{NEW}?blobs=true" for repo in (MOSS, DMD8)])
        prepared = events[-1]
        self.assertTrue(prepared["passed"])
        self.assertEqual(prepared["summary"], dict(memory_bytes=[200, 300], seconds_per_image=[5, 4],
                                                  same=6, different=0, failed=0))
        self.assertEqual(self.invoke(status)[0]["prepared"],
                         {key: value for key, value in prepared.items() if key != "event"})
        report = Path(prepared["report"])
        self.assertEqual(report, self.slots / prepared["slot"] / "verify/report.json")
        cases = json.loads(report.read_text())["cases"]
        self.assertEqual([case["title"] for case in cases], ["Single person", "Several people", "Long prompt", "Anime to photo", "Anima", "Z-Image"])
        for case in cases:
            self.assertEqual((case["status"], case["flag"]), ("pass", None))
            self.assertTrue(all(Path(case[side]["image"]).is_absolute() for side in ("baseline", "slot")))
        self.assertEqual(self.invoke(discard), [dict(event="discarded")])
        self.assertIsNone(self.state.read("prepared.json"))
        self.assertEqual(list(self.slots.iterdir()), [])
        self.assertEqual(self.invoke(discard), [dict(event="discarded")])

    def test_failed_verification_is_prepared_and_refused_by_switch(self):
        self.similarity.return_value = 0.5
        prepared = self.checked_and_prepared()
        self.assertFalse(prepared["passed"])
        self.assertEqual(prepared["summary"]["different"], 6)
        self.assertEqual(self.state.read("prepared.json"), prepared)
        self.assertEqual(self.invoke(switch, code=1), [dict(event="error", message="The new version failed the checks and cannot be switched to")])
        self.assertFalse(self.previous.exists())

    def test_switch_and_two_rollbacks_swap_packages_all_model_files_and_hardlinks(self):
        self.write(self.venv / "bin/pip", f"#!{self.venv}/bin/python\n".encode())
        self.create_venv(self.engine / LEGACY_VENV, "mflux==0.24.0")
        prepared = self.checked_and_prepared()
        inode = (self.models / "q8/model.safetensors").stat().st_ino
        new_inode = (self.slots / prepared["slot"] / "models/q8/model.safetensors").stat().st_ino
        external_link = self.repo / "linked"
        os.link(self.models / "q8/model.safetensors", external_link)
        events = self.invoke(switch)
        self.assertEqual([(item["step"], item["state"]) for item in events[:-1]],
                         [(step, state) for step in ("backup", "install", "weights") for state in ("start", "done")])
        self.assertEqual(events[-1]["event"], "switched")
        self.assertEqual(events[-1]["current"]["engine"]["version"], "0.25.0")
        self.assertEqual(events[-1]["previous"]["engine"]["commit"], COMMIT)
        self.assertEqual(events[-1]["current"]["moss_weights"]["revision"], NEW)
        self.assertEqual((self.previous / "bin/pip").read_bytes(), (self.venv / "bin/pip").read_bytes())
        self.assertFalse((self.engine / LEGACY_VENV).exists())
        self.assertFalse(Path(prepared["report"]).exists())

        def assert_side(new):
            file = "q8/model.safetensors"
            active, saved = self.models, self.writer / "prev-models"
            self.assertEqual((active / file).stat().st_ino, new_inode if new else inode)
            self.assertEqual((saved / file).stat().st_ino, inode if new else new_inode)
            self.assertEqual(external_link.read_bytes(), FILES[file])
            self.assertEqual((self.venv / "pins").read_text().splitlines()[0], "mflux==0.25.0" if new else LIVE_PIN)
            self.assertEqual((self.previous / "pins").read_text().splitlines()[0], LIVE_PIN if new else "mflux==0.25.0")
            for relative in ("q8/added.safetensors", "q8/removed.safetensors"):
                self.assertEqual((active / relative).exists(), (relative in UPDATES) == new)
                self.assertEqual((saved / relative).exists(), (relative in UPDATES) != new)
                self.assertEqual((active / self.meta(relative)).exists(), (relative in UPDATES) == new)
                self.assertEqual((saved / self.meta(relative)).exists(), (relative in UPDATES) != new)
            for relative in (file, "q8/model.safetensors.index.json", "dmd8/lora_latest.safetensors"):
                self.assertEqual((active / relative).read_bytes(), (UPDATES if new else FILES)[relative])
                self.assertEqual((active / self.meta(relative)).read_bytes(), self.metadata(
                    NEW if new else OLD, (UPDATES if new else FILES)[relative]))
            self.assertFalse((saved / "q8/unchanged.safetensors").exists())

        assert_side(True)
        [event] = self.invoke(rollback)
        self.assertEqual(event["event"], "rolled_back")
        self.assertEqual(event["current"], events[-1]["previous"])
        assert_side(False)
        self.assertEqual(self.invoke(rollback)[0]["current"], events[-1]["current"])
        assert_side(True)
        self.assertEqual((self.engine / LOCK_NAME).read_bytes(), self.original_lock)

    def test_switch_freeze_mismatch_restores_live_and_leaves_prepared_for_retry(self):
        prepared = self.checked_and_prepared()
        self.freeze_mismatch = True
        events = self.invoke(switch, code=1)
        self.assertEqual(events[-1], dict(event="error", message="The installed versions differ from the verified ones"))
        self.assertEqual((self.venv / "pins").read_text().splitlines()[0], LIVE_PIN)
        self.assertFalse(self.previous.exists())
        self.assertEqual(self.state.read("prepared.json"), prepared)
        self.assertEqual((self.models / "q8/model.safetensors").read_bytes(), FILES["q8/model.safetensors"])
        self.freeze_mismatch = False
        self.assertEqual(self.invoke(switch)[-1]["event"], "switched")

    def test_model_only_update_keeps_the_installed_mflux_pin(self):
        self.release_date = "2026-11-23T00:00:00Z"
        self.moss_update = False
        self.checked_and_prepared()
        self.calls.clear()
        self.assertEqual(self.invoke(switch)[-1]["event"], "switched")
        self.assertFalse(any(argv[1:5] == ["-m", "pip", "--isolated", "install"] for argv, _ in self.calls))
        self.assertEqual((self.venv / "pins").read_text().splitlines()[0], LIVE_PIN)
        self.assertEqual((self.models / "dmd8/lora_latest.safetensors").read_bytes(),
                         UPDATES["dmd8/lora_latest.safetensors"])
        self.assertEqual((self.models / "q8/model.safetensors").read_bytes(), FILES["q8/model.safetensors"])

    def test_switch_refuses_a_slot_built_before_rollback(self):
        self.create_venv(self.engine / LEGACY_VENV, "mflux==0.24.0")
        prepared = self.checked_and_prepared()
        self.invoke(rollback)
        self.assertEqual(self.invoke(switch, code=1),
                         [dict(event="error", message="The current engine has changed, prepare again")])
        self.assertEqual(self.state.read("prepared.json"), prepared)
        self.assertTrue(Path(prepared["report"]).is_file())

    def test_invalid_jsonl_arguments_end_in_error_events(self):
        self.invoke(prepare, "--wait", "NaN", code=1)
        self.invoke("check", "--unknown", code=1)

    def test_busy_locked_and_no_previous(self):
        self.assertEqual(self.invoke(rollback, code=1), [dict(event="error", message="There is no previous version to roll back to")])
        for holder in ("prepare", "switch", "rollback", "check", "discard", "adopt"):
            with self.state.writer(holder), patch("model_update.app_state.LOCK_WAIT", 0):
                self.assertEqual(self.invoke(status)[0]["busy"], holder if holder in ("prepare", "switch", "rollback") else None)
                for command in ("check", prepare, switch, rollback, discard, status):
                    args = ["--adopt"] if command is status else []
                    self.assertEqual(self.invoke(command, *args, code=1), [dict(event="error", message="Another update is in progress")])
        self.ps = f"9876 {self.venv}/bin/python {self.repo}/scripts/example.py\n"
        for command in (switch, rollback):
            self.assertEqual(self.invoke(command, code=1), [dict(event="error", message="A program is drawing with the engine")])
        self.invoke("check")
        events = self.invoke(prepare, "--wait", "0", code=1)
        self.assertFalse(any(item.get("step") == "compare" for item in events))
        self.assertEqual(events[-1]["message"], "A program is drawing with the engine")
        self.assertEqual(list(self.slots.iterdir()), [])
        self.assertIsNone(self.state.read("prepared.json"))

    def test_refuses_symlinked_venv_state_slot_and_model_paths(self):
        outside = self.repo / "outside"
        outside.mkdir()
        self.previous.symlink_to(outside, target_is_directory=True)
        self.invoke(rollback, code=1)
        self.assertTrue(self.previous.is_symlink())
        self.previous.unlink()
        shutil.rmtree(self.writer)
        self.writer.symlink_to(outside, target_is_directory=True)
        self.invoke(status, code=1)
        self.invoke("check", code=1)
        self.assertEqual(list(outside.iterdir()), [])
        self.writer.unlink()
        prepared = self.checked_and_prepared()
        path = self.slots / prepared["slot"]
        stored = self.repo / "real-slot"
        path.rename(stored)
        path.symlink_to(stored, target_is_directory=True)
        self.invoke(switch, code=1)
        self.assertEqual(self.invoke(discard), [dict(event="discarded")])
        self.assertIsNone(self.state.read("prepared.json"))
        self.assertTrue(stored.is_dir())
        path.unlink()
        stored.rename(path)
        self.state.save(prepared=prepared)
        target = self.models / "q8/model.safetensors"
        target.unlink()
        other = outside / "model"
        self.write(other, b"untouched")
        target.symlink_to(other)
        self.invoke(switch, code=1)
        self.assertFalse(self.previous.exists())
        self.assertEqual(other.read_bytes(), b"untouched")

    def test_sigterm_removes_partial_slot_and_releases_lock(self):
        self.invoke("check")
        self.cancel_at_download = True
        events = self.invoke(prepare, code=1)
        self.assertEqual(events[-1], dict(event="error", message="Stopped"))
        self.assertEqual(list(self.slots.iterdir()), [])
        self.assertIsNone(self.state.read("prepared.json"))
        self.assertIsNone(self.invoke(status)[0]["busy"])

    def test_runner_kills_the_child_process_group_on_sigterm(self):
        runner = app.PrepareRunner()
        child = Mock(pid=54321)
        child.communicate.side_effect = lambda **_: os.kill(os.getpid(), signal.SIGTERM)
        with patch.object(app.subprocess, "Popen", return_value=child) as popen, patch.object(app.os, "killpg") as kill:
            with app.cancel_on_term(runner), self.assertRaises(app.Cancelled):
                runner(["sh", "helper"], capture_output=True)
        self.assertTrue(popen.call_args.kwargs["start_new_session"])
        kill.assert_called_once_with(54321, signal.SIGKILL)
        child.wait.assert_called_once()

    def test_failed_switch_keeps_adopted_and_existing_previous_backups(self):
        legacy = self.engine / LEGACY_VENV
        self.create_venv(legacy, "mflux==0.24.0")
        prepared = self.checked_and_prepared()
        self.freeze_mismatch = True
        self.invoke(switch, code=1)
        self.assertFalse(legacy.exists())
        self.assertEqual((self.previous / "pins").read_text().splitlines()[0], "mflux==0.24.0")
        self.assertEqual(self.state.read("previous.json")["components"]["mflux"]["version"], "0.24.0")
        self.assertFalse(self.next_previous.exists())
        self.assertEqual(self.state.read("prepared.json"), prepared)
        self.freeze_mismatch = False
        self.invoke(switch)
        self.invoke(rollback)
        self.checked_and_prepared()
        old_backup = (self.previous / "pins").read_bytes()
        old_state = self.state.read("previous.json")
        old_weights = self.writer / "prev-models/q8/model.safetensors"
        old_inode = old_weights.stat().st_ino
        self.freeze_mismatch = True
        self.invoke(switch, code=1)
        self.assertEqual((self.previous / "pins").read_bytes(), old_backup)
        self.assertEqual(old_weights.stat().st_ino, old_inode)
        self.assertEqual(self.state.read("previous.json"), old_state)
        self.assertEqual((self.models / "q8/model.safetensors").read_bytes(), FILES["q8/model.safetensors"])

    def test_activation_protects_three_signals_and_restores_handlers(self):
        self.checked_and_prepared()
        signals = signal.SIGTERM, signal.SIGINT, signal.SIGHUP
        handlers = tuple(signal.getsignal(sig) for sig in signals)
        original = journal.exchange
        seen = []

        def during_exchange(left, right):
            if left == self.venv:
                seen.append((left, right))
                for sig in signals:
                    self.assertEqual(signal.getsignal(sig), signal.SIG_IGN)
                    os.kill(os.getpid(), sig)
            original(left, right)

        original_run = self.run_child

        def during_switch(argv, **kwargs):
            if argv[0] == "cp":
                for sig in signals:
                    self.assertEqual(signal.getsignal(sig), signal.SIG_IGN)
                    os.kill(os.getpid(), sig)
            return original_run(argv, **kwargs)

        with patch.object(self, "run_child", side_effect=during_switch), patch.object(journal, "exchange", during_exchange):
            self.invoke(switch)
            self.invoke(rollback)
        self.assertEqual(seen, [(self.venv, self.previous)])
        self.assertEqual(tuple(signal.getsignal(sig) for sig in signals), handlers)

    def test_crash_during_switch_weight_move_is_read_only_in_status_and_undone_by_check(self):
        prepared = self.checked_and_prepared()
        source = self.slots / prepared["slot"] / "models/q8/added.safetensors"
        original = Path.rename

        def interrupt(path, dest):
            moved = original(path, dest)
            if path == source:
                raise Crash()
            return moved

        with patch.object(activate, "recover"), patch.object(Path, "rename", interrupt), self.assertRaises(Crash):
            self.invoke(switch)
        self.assertTrue((self.venv / "bin/python").is_file())
        self.assertTrue(self.next_previous.is_dir())
        self.assertFalse(source.exists())
        self.assertTrue((self.models / "q8/added.safetensors").is_file())
        journal_file = self.writer / f"{journal.JOURNAL}.json"
        before = journal_file.read_bytes()
        event = self.invoke(status)[0]
        self.assertEqual(event["busy"], "switch")
        self.assertEqual(event["current"]["engine"]["commit"], COMMIT)
        self.assertEqual(journal_file.read_bytes(), before)
        self.assertFalse(source.exists())
        self.invoke("check")
        self.assertFalse(journal_file.exists())
        self.assertFalse(self.next_previous.exists())
        self.assertFalse((self.models / "q8/added.safetensors").exists())
        self.assertTrue(source.is_file())
        self.assertEqual((self.venv / "pins").read_text().splitlines()[0], LIVE_PIN)
        self.assertEqual(self.state.read("prepared.json"), prepared)
        self.assertEqual(self.invoke(switch)[-1]["event"], "switched")

    def test_crash_after_switch_commit_is_finished_by_discard(self):
        prepared = self.checked_and_prepared()
        self.create_venv(self.engine / LEGACY_VENV, "mflux==0.24.0")
        self.invoke(status, "--adopt")
        with patch.object(activate, "recover", side_effect=Crash), self.assertRaises(Crash):
            self.invoke(switch)
        pending = self.state.read(f"{journal.JOURNAL}.json")
        self.assertEqual(pending["phase"], "committed")
        obsolete = self.writer / journal.OBSOLETE_VENV
        self.assertTrue(obsolete.is_dir())
        self.assertTrue(Path(prepared["report"]).is_file())
        event = self.invoke(status)[0]
        self.assertEqual(event["busy"], "switch")
        self.assertEqual(event["current"]["engine"]["version"], "0.25.0")
        self.assertIsNone(event["prepared"])
        self.assertEqual(self.state.read(f"{journal.JOURNAL}.json"), pending)
        self.assertEqual(self.invoke(discard), [dict(event="discarded")])
        self.assertIsNone(self.state.read(f"{journal.JOURNAL}.json"))
        self.assertFalse(self.next_previous.exists())
        self.assertFalse(obsolete.exists())
        self.assertFalse(Path(prepared["report"]).exists())
        self.assertEqual(self.invoke(rollback)[0]["current"]["engine"]["commit"], COMMIT)

    def test_crash_during_backup_promotion_restores_adopted_previous(self):
        self.checked_and_prepared()
        self.create_venv(self.engine / LEGACY_VENV, "mflux==0.24.0")
        self.invoke(status, "--adopt")
        old_inode = self.previous.stat().st_ino
        original = journal.exchange

        def interrupt(left, right):
            original(left, right)
            if (left, right) == (self.next_previous, self.previous):
                raise Crash()

        with patch.object(activate, "recover"), patch.object(journal, "exchange", interrupt), self.assertRaises(Crash):
            self.invoke(switch)
        self.assertEqual(self.next_previous.stat().st_ino, old_inode)
        self.invoke("check")
        self.assertEqual(self.previous.stat().st_ino, old_inode)
        self.assertEqual((self.previous / "pins").read_text().splitlines()[0], "mflux==0.24.0")
        self.assertEqual((self.venv / "pins").read_text().splitlines()[0], LIVE_PIN)
        self.assertEqual((self.models / "q8/model.safetensors").read_bytes(), FILES["q8/model.safetensors"])
        self.assertFalse(self.next_previous.exists())

    def test_interrupted_rollback_preserves_holding_files_and_retries_failed_undo(self):
        self.checked_and_prepared()
        self.invoke(switch)
        active = self.models / "q8/added.safetensors"
        original = Path.rename

        def interrupt(path, dest):
            if path == active and any(part.startswith("activate-") for part in dest.parts):
                original(path, dest)
                raise Crash()
            return original(path, dest)

        with patch.object(activate, "recover"), patch.object(Path, "rename", interrupt), self.assertRaises(Crash):
            self.invoke(rollback)
        self.assertTrue((self.venv / "bin/python").is_file())
        pending = self.state.read(f"{journal.JOURNAL}.json")
        hold = self.writer / pending["hold"]
        saved = hold / "q8/added.safetensors"
        self.assertTrue(saved.is_file())
        self.assertFalse(active.exists())
        self.assertEqual(self.invoke(status)[0]["busy"], "rollback")

        def fail_undo(path, dest):
            if path == saved:
                raise OSError("fixture reverse rename failure")
            return original(path, dest)

        with patch.object(Path, "rename", fail_undo):
            self.assertEqual(self.invoke(status, "--adopt", code=1)[-1]["message"], "Cannot recover the update, try again")
        self.assertTrue(saved.is_file())
        self.assertEqual((self.venv / "pins").read_text().splitlines()[0], "mflux==0.25.0")
        self.assertIsNotNone(self.state.read(f"{journal.JOURNAL}.json"))
        self.invoke(status, "--adopt")
        self.assertTrue(active.is_file())
        self.assertFalse(hold.exists())
        self.assertIsNone(self.state.read(f"{journal.JOURNAL}.json"))
        self.assertEqual(self.invoke(rollback)[0]["current"]["engine"]["commit"], COMMIT)

    def test_crash_during_runtime_restore_does_not_exchange_the_environment_twice(self):
        self.checked_and_prepared()
        self.freeze_mismatch = True
        original = journal.exchange

        def interrupt(left, right):
            original(left, right)
            if (left, right) == (self.venv, self.next_previous):
                raise Crash()

        with patch.object(journal, "exchange", interrupt), self.assertRaises(Crash):
            self.invoke(switch)
        self.assertEqual((self.venv / "pins").read_text().splitlines()[0], LIVE_PIN)
        self.assertIsNotNone(self.state.read(f"{journal.JOURNAL}.json")["restore_runtime"])
        self.invoke("check")
        self.assertEqual((self.venv / "pins").read_text().splitlines()[0], LIVE_PIN)
        self.assertIsNone(self.state.read(f"{journal.JOURNAL}.json"))

    def test_moves_exit_attempts_other_undos_and_reports_each_failure(self):
        sources = [self.repo / f"source-{index}" for index in range(3)]
        targets = [self.repo / f"dest-{index}" for index in range(3)]
        for source in sources:
            self.write(source, source.name.encode())
        original = Path.rename

        def fail_two(path, dest):
            if path in targets[1:]:
                raise OSError(path.name)
            return original(path, dest)

        with patch.object(Path, "rename", fail_two), self.assertRaises(journal.UpdateError) as error:
            with journal.Moves() as moves:
                for source, target in zip(sources, targets):
                    moves.move(source, target)
                raise ValueError("original failure")
        failures = error.exception.__cause__.exceptions
        self.assertEqual([str(failure) for failure in failures], [targets[2].name, targets[1].name])
        self.assertTrue(sources[0].is_file())
        self.assertTrue(all(target.is_file() for target in targets[1:]))

    def test_non_mirror_component_keeps_a_file_removed_upstream(self):
        directory = self.repo / "model-fixture"
        target = directory / "models/dmd8/lora_latest.safetensors"
        self.write(target, b"preserve the local LoRA")
        entry = dict(path="models/dmd8", mirror=False, files={target.name: dict(size=23)})
        output = slot.install_component(directory, "moss-dmd8", entry, dict(upstream_revision=NEW, repo=DMD8),
                                        self.repo, lambda _: {"siblings": []}, self.run_child, lambda _: None, {})
        self.assertEqual(output["removed"], [])
        self.assertEqual(target.read_bytes(), b"preserve the local LoRA")

    def test_discard_clears_missing_and_malformed_slot_records(self):
        for prepared in ({"slot": "app-missing"}, {"slot": "../outside"}, {"slot": None}, {"passed": True}):
            with self.subTest(prepared=prepared):
                with self.state.writer("prepare"):
                    self.state.save(prepared=prepared)
                self.assertEqual(self.invoke(discard), [dict(event="discarded")])
                self.assertIsNone(self.state.read("prepared.json"))

    def test_busy_detects_python_aliases_relative_paths_and_legacy_scripts(self):
        other = self.repo / "engine alias"
        other.symlink_to(self.engine, target_is_directory=True)
        python_bin = self.venv / "bin"
        listing = "\n".join([f"10 {python_bin}/python scripts/measure.py",
                             f"11 {python_bin}/python3 /somewhere/other_job.py",
                             "12 ./.venv/bin/python3.12 /somewhere/other_job.py",
                             "13 engine/.venv/bin/python3 /somewhere/other_job.py",
                             f"14 {other}/.venv/bin/python3.13 /somewhere/other_job.py",
                             "15 /usr/bin/python3 /other/ComfyUI/main.py",
                             "16 python /other/model_update/probe.py",
                             "17 /other/.venv/bin/python3 /other/other_job.py",
                             f"18 {python_bin}/python3 -m model_update.status --jsonl",
                             f"19 {python_bin}/python3 /other/other_job.py"])
        run = lambda argv, **_: subprocess.CompletedProcess(argv, 0, listing, "")
        found = verify.busy_processes(run, own_pid=19, engines=(self.engine,))
        self.assertEqual([line.split()[0] for line in found], list(map(str, range(10, 17))))

    def test_prepare_ignores_signal_during_cleanup_and_removes_marker_last(self):
        self.invoke("check")
        original_remove, original_unlink = slot.remove_contents, Path.unlink
        markers = []

        def during_cleanup(path):
            os.kill(os.getpid(), signal.SIGTERM)
            original_remove(path)

        def check_marker(path, *args, **kwargs):
            if path.name == slot.MARKER:
                self.assertEqual(list(path.parent.iterdir()), [path])
                markers.append(path)
            return original_unlink(path, *args, **kwargs)

        self.offline = True
        with patch.object(slot, "remove_contents", during_cleanup), patch.object(Path, "unlink", check_marker):
            self.assertEqual(self.invoke(prepare, code=1)[-1]["message"], "Cannot connect to Hugging Face")
        self.assertEqual(len(markers), 1)
        self.assertFalse(markers[0].parent.exists())

    def test_prepare_ignores_signal_after_saving_the_final_result(self):
        self.invoke("check")
        original = State.save

        def after_save(state, **values):
            original(state, **values)
            if values.get("prepared"):
                os.kill(os.getpid(), signal.SIGTERM)

        with patch.object(State, "save", after_save):
            prepared = self.invoke(prepare, "--wait", "0")[-1]
        self.assertEqual(prepared["event"], "prepared")
        self.assertEqual(self.state.read("prepared.json"), prepared)
        self.assertTrue(Path(prepared["report"]).is_file())

    def test_writer_retries_until_available_or_deadline(self):
        with patch("model_update.app_state.fcntl.flock", side_effect=[BlockingIOError(), BlockingIOError(), None]), \
                patch("model_update.app_state.time.monotonic", side_effect=[0, 0.01, 1.96]), \
                patch("model_update.app_state.time.sleep") as sleep:
            with self.state.writer("check") as fd:
                self.assertEqual(os.pread(fd, 8, 0).strip(), b"check")
            self.assertAlmostEqual(sleep.call_args_list[0].args[0], 0.05)
            self.assertAlmostEqual(sleep.call_args_list[1].args[0], 0.04)
        with patch("model_update.app_state.fcntl.flock", side_effect=BlockingIOError), \
                patch("model_update.app_state.time.monotonic", side_effect=[0, 1.98, 2]), \
                patch("model_update.app_state.time.sleep") as sleep:
            self.assertEqual(self.invoke(discard, code=1)[-1]["message"], "Another update is in progress")
            self.assertAlmostEqual(sleep.call_args.args[0], 0.02)

    def test_network_errors_name_their_source_and_keyboard_interrupt_is_jsonl(self):
        self.invoke("check")
        for url, source in ((HF_API, "Hugging Face"), (PYPI_MFLUX, "PyPI"), (GITHUB_MFLUX, "GitHub")):
            with patch.object(slot, "create", side_effect=NetworkError("fixture error", url=url)):
                self.assertEqual(self.invoke(prepare, code=1)[-1]["message"], f"Cannot connect to {source}")
        with patch.object(slot, "create", side_effect=KeyboardInterrupt):
            self.assertEqual(self.invoke(prepare, code=1)[-1]["message"], "Stopped")

    def test_switch_uses_prepared_wheels_and_missing_wheel_fails_offline(self):
        prepared = self.checked_and_prepared()
        wheels = self.slots / prepared["slot"] / slot.OFFLINE_WHEELS
        wheel, = wheels.iterdir()
        wheel.unlink()
        self.offline = True
        self.urls.clear()
        self.assertEqual(self.invoke(switch, code=1)[-1]["message"], "Offline install packages are missing, prepare again")
        self.assertEqual((self.venv / "pins").read_text().splitlines()[0], LIVE_PIN)
        self.assertEqual(self.state.read("prepared.json"), prepared)
        self.assertEqual(self.urls, [])
        self.write(wheel, b"fake wheel")
        self.assertEqual(self.invoke(switch)[-1]["event"], "switched")
        self.assertEqual(self.urls, [])


class Crash(BaseException):
    """Simulate abrupt process loss at a write-ahead boundary."""
