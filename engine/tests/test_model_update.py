import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import types
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_update import check, inventory, probe, slot, verify
from model_update.net import GITHUB_MFLUX, HF_API, PYPI_MFLUX, NetworkError
from model_update.ssim import ssim

OLD, NEW = "a" * 40, "b" * 40
SHA_X, SHA_Y = "1" * 64, "2" * 64


def git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def completed(stdout=""):
    return SimpleNamespace(stdout=stdout, stderr="", returncode=0)


def write_metadata(component_dir, relative, commit, etag, timestamp=None):
    path = component_dir / ".cache/huggingface/download" / f"{relative}.metadata"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{commit}\n{etag}\n{timestamp if timestamp is not None else time.time() + 10}\n")


class InventoryTest(unittest.TestCase):
    def setUp(self):
        self.engine = Path(self.enterContext(tempfile.TemporaryDirectory()))
        q8 = self.engine / "models/q8"
        (q8 / "transformer").mkdir(parents=True)
        (q8 / "transformer/0.safetensors").write_bytes(b"weights")
        write_metadata(q8, "transformer/0.safetensors", OLD, SHA_X)
        (q8 / "README.md").write_text("readme")
        write_metadata(q8, "README.md", OLD, "not-a-sha")
        (q8 / "mflux_model.json").write_text(json.dumps({"upstream": {"repo_id": "org/orig", "revision": NEW}}))
        (q8 / ".DS_Store").write_text("x")
        turbo = self.engine / "models/turbo4"
        turbo.mkdir()
        (turbo / "lora.safetensors").write_bytes(b"lora")
        write_metadata(turbo, "lora.safetensors", NEW, SHA_Y)
        loras = self.engine / "models/loras"
        loras.mkdir()
        (loras / "style.safetensors").write_bytes(b"user lora")
        (loras / "style.json").write_text("{}")

    def runtime(self, argv, **_):
        if "pip" in argv:
            return completed("zeta==1\n-e /src/engine\nAlpha==2\n# comment\nmflux==0.24.0\n")
        return completed(json.dumps({
            "python": "3.12.13", "mlx": {"version": "0.32.4", "direct_url": None}, "mlx-metal": None,
            "mflux": {"version": "0.25.0.dev0",
                      "direct_url": {"url": f"https://github.com/filipstrand/mflux/archive/{NEW}.tar.gz"}},
        }))

    def test_lock_uses_download_metadata_and_hashes_the_rest(self):
        lock = inventory.build_lock(self.engine, self.runtime)
        moss = lock["components"]["moss"]
        self.assertEqual(moss["revision"], OLD)
        self.assertEqual(moss["upstream"], {"repo": "org/orig", "revision": NEW})
        self.assertEqual(moss["files"]["transformer/0.safetensors"],
                         {"size": 7, "sha256": SHA_X, "sha256_source": "hf-metadata"})
        self.assertEqual(moss["files"]["README.md"]["sha256"], sha256(b"readme").hexdigest())
        self.assertNotIn(".DS_Store", moss["files"])
        self.assertFalse(any(name.startswith(".cache") for name in moss["files"]))
        turbo = lock["components"]["moss-turbo4"]
        self.assertEqual(turbo["repo"], "akhaliq/MOSS-Image-SFT-4-steps")
        self.assertEqual(turbo["revision"], NEW)
        self.assertNotIn("source repo unknown", turbo["flags"])
        self.assertFalse(lock["components"]["moss-vision"]["present"])
        self.assertEqual(lock["components"]["anima-turbo"]["scope"], "smoke")
        user = lock["components"]["lora/style"]
        self.assertEqual(sorted(user["files"]), ["style.json", "style.safetensors"])
        self.assertEqual(lock["components"]["mflux"]["commit"], NEW)
        self.assertEqual(lock["components"]["mlx"]["source"], "pypi")
        self.assertNotIn("mlx-metal", lock["components"])
        self.assertEqual(lock["components"]["python"]["version"], "3.12.13")

    def test_stale_metadata_is_ignored(self):
        q8 = self.engine / "models/q8"
        write_metadata(q8, "transformer/0.safetensors", OLD, SHA_X, timestamp=1)
        lock = inventory.build_lock(self.engine, self.runtime)
        entry = lock["components"]["moss"]["files"]["transformer/0.safetensors"]
        self.assertEqual(entry["sha256"], sha256(b"weights").hexdigest())
        self.assertEqual(entry["sha256_source"], "hashed")

    def test_two_line_metadata_is_accepted(self):
        q8 = self.engine / "models/q8"
        path = q8 / ".cache/huggingface/download/transformer/0.safetensors.metadata"
        path.write_text(f"{OLD}\n{SHA_X}\n")
        with patch.object(inventory, "sha256_file", side_effect=AssertionError("hashed")):
            files, commits = inventory.file_entries(q8, ["transformer/0.safetensors"], hash_large=True)
        self.assertEqual(files["transformer/0.safetensors"]["sha256_source"], "hf-metadata")
        self.assertEqual(commits, {OLD})

    def test_large_smoke_files_are_not_hashed(self):
        zit = self.engine / "models/zit-q8"
        zit.mkdir()
        (zit / "big.safetensors").write_bytes(b"0123456789")
        with patch.object(inventory, "SMALL_FILE", 4):
            lock = inventory.build_lock(self.engine, self.runtime)
        entry = lock["components"]["zit"]
        self.assertEqual(entry["files"]["big.safetensors"]["sha256_source"], "not-hashed")
        self.assertIn("large files without download metadata were not hashed", entry["flags"])
        self.assertIn("no download metadata: revision unknown", entry["flags"])

    def test_write_is_deterministic_and_freeze_drops_editable(self):
        out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        lock_path, requirements_path = inventory.write(self.engine, out, self.runtime)
        first = lock_path.read_text()
        inventory.write(self.engine, out, self.runtime)
        self.assertEqual(lock_path.read_text(), first)
        self.assertEqual(json.loads(first), json.loads(json.dumps(json.loads(first), sort_keys=True)))
        pins = [line for line in requirements_path.read_text().splitlines() if not line.startswith("#")]
        self.assertEqual(pins, ["Alpha==2", "mflux==0.24.0", "zeta==1"])

    def test_mflux_commit_from_vcs_info(self):
        self.assertEqual(inventory.mflux_commit({"url": "x", "vcs_info": {"commit_id": OLD}}), OLD)
        self.assertIsNone(inventory.mflux_commit({"url": "file:///tmp/mflux"}))
        self.assertIsNone(inventory.mflux_commit(None))


def siblings(**files):
    return {"siblings": [dict(rfilename=name, blobId=blob, lfs=dict(sha256=sha, size=size) if sha else None,
                              size=size) for name, (sha, blob, size) in files.items()]}


class FakeHub:
    def __init__(self, routes):
        self.routes = routes
        self.urls = []

    def __call__(self, url):
        self.urls.append(url)
        for prefix, value in self.routes.items():
            if url.startswith(prefix) and (url == prefix or url[len(prefix)] in "?&"):
                if isinstance(value, Exception):
                    raise value
                return value
        raise NetworkError(f"HTTP 404 from {url}")


def moss_lock(revision=OLD, files=None):
    return {"components": {
        "moss": dict(scope="moss", kind="hf", repo="org/q8", revision=revision, mirror=True, present=True,
                     flags=[], files=files or {"model.safetensors": dict(sha256=SHA_X, size=10),
                                               "README.md": dict(sha256="r", size=1)}),
        "moss-turbo4": dict(scope="moss", kind="hf", repo=None, revision=NEW, mirror=False, present=True,
                            flags=["source repo unknown"], files={"lora.safetensors": dict(sha256=SHA_Y, size=3)}),
        "anima-turbo": dict(scope="smoke", kind="hf", repo="org/anima", revision=OLD, present=True, flags=[],
                            files={}),
        "moss-vision": dict(scope="moss", kind="local", present=True, source="tools_vision_extract.py", files={}),
    }}


class CheckTest(unittest.TestCase):
    def test_unchanged_and_unknown_source(self):
        hub = FakeHub({f"{HF_API}/org/q8": {"sha": OLD, "lastModified": "2026-11-01"}})
        report = check.run_check(moss_lock(), hub)
        statuses = {item["component"]: item["status"] for item in report["components"]}
        self.assertEqual(statuses, {"moss": "unchanged", "moss-turbo4": "unknown-source", "moss-vision": "local"})
        self.assertIsNone(report["mflux"])
        self.assertFalse(any("anima" in url for url in hub.urls))

    def test_docs_only_revision_is_not_an_update(self):
        hub = FakeHub({
            f"{HF_API}/org/q8": {"sha": NEW},
            f"{HF_API}/org/q8/revision/{NEW}": siblings(**{"model.safetensors": (SHA_X, "w", 10),
                                                         "README.md": (None, "r2", 2)}),
            f"{HF_API}/org/q8/revision/{OLD}": siblings(**{"model.safetensors": (SHA_X, "w", 10),
                                                         "README.md": (None, "r1", 1)}),
        })
        item = check.run_check(moss_lock(), hub)["components"][0]
        self.assertEqual(item["status"], "docs-only")
        self.assertEqual(item["docs"], ["README.md"])
        self.assertEqual(item["weights"], [])
        self.assertIn("no update", check.format_report(dict(components=[item], mflux=None)))

    def test_weight_change_lists_files_and_download_size(self):
        hub = FakeHub({
            f"{HF_API}/org/q8": {"sha": NEW},
            f"{HF_API}/org/q8/revision/{NEW}": siblings(**{"model.safetensors": (SHA_Y, "w2", 2_000_000_000),
                                                         "extra.safetensors": (SHA_X, "e", 500_000_000)}),
            f"{HF_API}/org/q8/revision/{OLD}": siblings(**{"model.safetensors": (SHA_X, "w", 10)}),
        })
        item = check.run_check(moss_lock(), hub)["components"][0]
        self.assertEqual(item["status"], "weights-changed")
        self.assertEqual([(w["file"], w["change"]) for w in item["weights"]],
                         [("extra.safetensors", "added"), ("model.safetensors", "modified")])
        self.assertEqual(item["download_bytes"], 2_500_000_000)
        self.assertIn("2.50 GB", check.format_report(dict(components=[item], mflux=None)))

    def test_upstream_repo_is_checked_from_its_locked_revision(self):
        lock = moss_lock()
        lock["components"]["moss"]["upstream"] = dict(repo="org/orig", revision=OLD)
        hub = FakeHub({
            f"{HF_API}/org/q8": {"sha": OLD},
            f"{HF_API}/org/orig": {"sha": NEW},
            f"{HF_API}/org/orig/revision/{NEW}": siblings(**{"LICENSE": (None, "l2", 1),
                                                           "a.safetensors": (SHA_X, "a", 5)}),
            f"{HF_API}/org/orig/revision/{OLD}": siblings(**{"LICENSE": (None, "l1", 1),
                                                           "a.safetensors": (SHA_X, "a", 5)}),
        })
        items = {item["component"]: item for item in check.run_check(lock, hub)["components"]}
        self.assertEqual(items["moss.upstream"]["status"], "docs-only")
        self.assertEqual(items["moss.upstream"]["docs"], ["LICENSE"])

    def test_network_failure_is_reported_per_component(self):
        lock = moss_lock()
        lock["components"]["mflux"] = dict(scope="moss", kind="python-package", version="0.24.0", commit=None)
        hub = FakeHub({f"{HF_API}/org/q8": NetworkError("could not reach huggingface.co: timed out"),
                       PYPI_MFLUX: NetworkError("could not reach pypi.org: timed out")})
        report = check.run_check(lock, hub)
        moss = report["components"][0]
        self.assertEqual(moss["status"], "error")
        self.assertIn("timed out", moss["error"])
        self.assertEqual(report["mflux"]["status"], "error")
        text = check.format_report(report)
        self.assertIn("error: could not reach huggingface.co", text)
        self.assertIn("error: could not reach pypi.org", text)

    def test_mflux_commits_since_the_locked_release(self):
        entry = dict(version="0.24.0", commit=None)
        commit = lambda sha, title: dict(sha=sha, commit=dict(message=f"{title}\n\nbody",
                                                               committer=dict(date="2026-11-20T00:00:00Z")))
        hub = FakeHub({
            PYPI_MFLUX: {"info": {"version": "0.25.0"},
                         "releases": {"0.24.0": [{"upload_time_iso_8601": "2026-11-10T00:00:00Z"}]}},
            f"{GITHUB_MFLUX}/commits": [commit(NEW, "Fix NaN in Qwen3.5 gated delta rule"),
                                        commit(OLD, "Bump version")],
        })
        report = check.check_mflux(entry, hub)
        self.assertEqual(report["status"], "newer-release")
        self.assertEqual(report["since"], "2026-11-10T00:00:00Z")
        self.assertEqual([(c["title"], c["highlight"]) for c in report["commits"]],
                         [("Fix NaN in Qwen3.5 gated delta rule", True), ("Bump version", False)])
        self.assertIn("since=2026-11-10T00:00:00Z", hub.urls[-1])
        self.assertIn("* ", check.format_report(dict(components=[], mflux=report)))

    def test_truncated_response_is_a_network_error(self):
        import http.client
        from model_update import net

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def read(self):
                raise http.client.IncompleteRead(b"{", 100)

        with patch("urllib.request.urlopen", return_value=Response()), self.assertRaises(NetworkError) as raised:
            net.get_json("https://example.invalid/x")
        self.assertIn("IncompleteRead", str(raised.exception))

    def test_same_size_non_lfs_weight_change_is_found_by_blob(self):
        lock = moss_lock(files={"small.safetensors": dict(sha256=sha256(b"abc").hexdigest(), size=3)})
        hub = FakeHub({
            f"{HF_API}/org/q8": {"sha": NEW},
            f"{HF_API}/org/q8/revision/{NEW}": siblings(**{"small.safetensors": (None, "blob-new", 3)}),
            f"{HF_API}/org/q8/revision/{OLD}": siblings(**{"small.safetensors": (None, "blob-old", 3)}),
        })
        item = check.run_check(lock, hub)["components"][0]
        self.assertEqual((item["status"], item["weights"][0]["change"]), ("weights-changed", "modified"))

    def test_size_only_evidence_is_unknown(self):
        lock = moss_lock(revision=None, files={"small.safetensors": dict(sha256=None, size=3)})
        hub = FakeHub({f"{HF_API}/org/q8": {"sha": NEW},
                       f"{HF_API}/org/q8/revision/{NEW}": siblings(**{"small.safetensors": (None, "b", 3)})})
        item = check.run_check(lock, hub)["components"][0]
        self.assertEqual(item["status"], "unknown-source")
        self.assertEqual(item["unverified"], ["small.safetensors"])

    def test_mflux_commits_follow_pages_and_report_partial(self):
        def commit(n):
            return dict(sha=f"{n:040x}", commit=dict(message=f"change {n}", committer=dict(date="2026-11-20")))

        pages = {1: [commit(n) for n in range(100)], 2: [commit(100), commit(101)]}
        urls = []

        def fetch(url):
            urls.append(url)
            if url == PYPI_MFLUX:
                return {"info": {"version": "0.24.0"},
                        "releases": {"0.24.0": [{"upload_time_iso_8601": "2026-11-10T00:00:00Z"}]}}
            page = int(url.rsplit("page=", 1)[1])
            if page in pages:
                return pages[page]
            raise NetworkError("HTTP 502")

        report = check.check_mflux(dict(version="0.24.0", commit=None), fetch)
        self.assertEqual((len(report["commits"]), report["partial"]), (102, None))
        pages[2] = [commit(n) for n in range(100, 200)]
        report = check.check_mflux(dict(version="0.24.0", commit=None), fetch)
        self.assertEqual(len(report["commits"]), 200)
        self.assertIn("page 3", report["partial"])
        self.assertEqual(report["status"], "new-commits")
        self.assertIn("incomplete", check.format_report(dict(components=[], mflux=report)))

    def test_main_prints_json(self):
        engine = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (engine / "versions.lock.json").write_text(json.dumps({"components": {}}))
        with patch("sys.stdout") as stdout:
            self.assertEqual(check.main(["--engine-dir", str(engine), "--json"]), 0)
        printed = "".join(call.args[0] for call in stdout.write.call_args_list)
        self.assertEqual(json.loads(printed), {"components": [], "mflux": None})


class SlotTest(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = self.base / "engine-slots"
        self.root.mkdir()

    def make_slot(self, name):
        path = self.root / name
        path.mkdir()
        (path / slot.MARKER).write_text("{}")
        return path

    def test_resolve_accepts_plain_names_and_paths_inside_root(self):
        self.assertEqual(slot.resolve_slot(self.root, "mflux-0.25"), self.root / "mflux-0.25")
        self.assertEqual(slot.resolve_slot(self.root, str(self.root / "a")), self.root / "a")

    def test_resolve_refuses_anything_outside_root(self):
        outside = self.base / "outside"
        outside.mkdir()
        (self.root / "link").symlink_to(outside)
        for name in ("..", ".", "", "../outside", str(outside), "/", "a/b", str(self.root / "a/b"), ".hidden",
                     "link", str(self.root / "link"), str(self.root)):
            with self.subTest(name=name), self.assertRaises(slot.SlotError):
                slot.resolve_slot(self.root, name)

    def test_symlinked_root_is_refused(self):
        # engine-slots pointing at the repository would make "remove engine" delete the live engine.
        repo = self.base / "repo"
        (repo / "engine").mkdir(parents=True)
        (repo / "engine" / slot.MARKER).write_text("{}")
        linked = self.base / "linked-slots"
        linked.symlink_to(repo)
        for call in (lambda: slot.resolve_slot(linked, "engine"), lambda: slot.remove(linked, "engine"),
                     lambda: slot.list_slots(linked)):
            with self.assertRaises(slot.SlotError):
                call()
        self.assertTrue((repo / "engine").is_dir())
        with self.assertRaises(slot.SlotError):
            slot.create("x", repo=self.base, root=linked, run=None)

    def test_command_line_has_no_root_option(self):
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            slot.main(["--root", str(self.base), "list"])

    def test_remove_deletes_only_marked_slots(self):
        target = self.make_slot("old")
        (target / "models").mkdir()
        neighbour = self.make_slot("keep")
        unmarked = self.root / "unmarked"
        unmarked.mkdir()
        self.assertEqual(slot.remove(self.root, "old"), target)
        self.assertFalse(target.exists())
        self.assertTrue(neighbour.exists())
        for name in ("old", "unmarked", str(self.base)):
            with self.subTest(name=name), self.assertRaises(slot.SlotError):
                slot.remove(self.root, name)
        self.assertTrue(unmarked.exists())
        (unmarked / slot.MARKER).symlink_to(neighbour / slot.MARKER)
        with self.assertRaises(slot.SlotError):
            slot.remove(self.root, "unmarked")

    def test_mflux_requirement(self):
        full = "052f37f2" + "0" * 32
        hub = FakeHub({f"{GITHUB_MFLUX}/commits/052f37f2": {"sha": full}})
        self.assertEqual(slot.mflux_requirement("0.25.0", hub), "mflux==0.25.0")
        self.assertEqual(slot.mflux_requirement("052f37f2", hub),
                         f"mflux @ https://github.com/filipstrand/mflux/archive/{full}.tar.gz")
        self.assertEqual(inventory.mflux_commit({"url": slot.MFLUX_ARCHIVE.format(full)}), full)
        self.assertEqual(slot.mflux_requirement(full, hub), f"mflux @ {slot.MFLUX_ARCHIVE.format(full)}")
        for value in ("main", "0.25; rm -rf /", "https://example.com/x.tar.gz", "deadbee"):
            with self.subTest(value=value), self.assertRaises(slot.SlotError):
                slot.mflux_requirement(value, hub)
        wrong = FakeHub({f"{GITHUB_MFLUX}/commits/052f37f2": {"sha": "1" * 40}})
        with self.assertRaises(slot.SlotError):
            slot.mflux_requirement("052f37f2", wrong)

    def test_slot_requirements_replace_only_mflux(self):
        text = "# header\nmflux==0.24.0\nmlx==0.32.4\nmflux-extra==1\n"
        self.assertEqual(slot.slot_requirements(text, None), "mflux==0.24.0\nmlx==0.32.4\nmflux-extra==1\n")
        self.assertEqual(slot.slot_requirements(text, "mflux==0.25.0"),
                         "mlx==0.32.4\nmflux-extra==1\nmflux==0.25.0\n")

    def test_venv_installs_in_one_transaction_and_reports_conflicts(self):
        live = self.base / "live"
        (live / ".venv").mkdir(parents=True)
        (live / ".venv/pyvenv.cfg").write_text(f"executable = {sys.executable}\n")
        target = self.make_slot("s")
        (target / "requirements.lock").write_text("mflux==0.24.0\nmlx==0.32.4\n")
        calls = []

        def run(argv, **kwargs):
            calls.append((argv, kwargs.get("env")))
            if "pip" in argv:
                return SimpleNamespace(returncode=1, stdout="", stderr=(
                    "ERROR: Cannot install mflux==0.25.0 and mlx==0.32.4 because these package versions have "
                    "conflicting dependencies.\n    mflux 0.25.0 depends on mlx>=0.33\n"))
            return completed()

        env = {"TMPDIR": str(target / ".tmp")}
        with self.assertRaises(slot.SlotError) as raised:
            slot.build_venv(target, live, "mflux==0.25.0", run, env)
        self.assertIn("conflicting dependencies", str(raised.exception))
        pip_calls = [argv for argv, _ in calls if "pip" in argv]
        self.assertEqual(len(pip_calls), 1)
        self.assertEqual((target / "requirements.slot.txt").read_text(), "mlx==0.32.4\nmflux==0.25.0\n")
        self.assertTrue(all(call_env is env for _, call_env in calls))

    def test_slot_env_keeps_caches_inside(self):
        target = self.make_slot("s")
        env = slot.slot_env(target)
        for key in ("TMPDIR", "PIP_CACHE_DIR", "HF_HOME"):
            self.assertTrue(Path(env[key]).is_relative_to(target), key)

    def test_mirror_hard_links_weights_and_copies_hf_bookkeeping(self):
        source = self.base / "models"
        (source / "q8/.cache/huggingface/download").mkdir(parents=True)
        (source / "q8/model.safetensors").write_bytes(b"w")
        (source / "q8/.cache/huggingface/download/model.safetensors.metadata").write_text("meta")
        destination = self.base / "slot/models"
        destination.parent.mkdir()
        slot.mirror_tree(source, destination)
        weight = destination / "q8/model.safetensors"
        self.assertTrue(os.path.samestat(weight.stat(), (source / "q8/model.safetensors").stat()))
        meta = destination / "q8/.cache/huggingface/download/model.safetensors.metadata"
        self.assertEqual(meta.read_text(), "meta")
        self.assertFalse(os.path.samestat(meta.stat(), (source / "q8/.cache/huggingface/download/"
                                                         "model.safetensors.metadata").stat()))

    def test_mirror_refuses_symlinks(self):
        for kind in ("file", "directory"):
            with self.subTest(kind=kind):
                source = self.base / f"models-{kind}"
                (source / "q8").mkdir(parents=True)
                (source / "real").mkdir()
                (source / "real/model.safetensors").write_bytes(b"w")
                if kind == "file":
                    (source / "q8/alias").symlink_to(source / "real/model.safetensors")
                else:
                    (source / "q8/transformer").symlink_to(source / "real")
                with self.assertRaises(slot.SlotError):
                    slot.mirror_tree(source, self.base / f"out-{kind}/models")

    def test_list_marks_incomplete_slots(self):
        done = self.make_slot("done")
        (done / "versions.lock.json").write_text(json.dumps({"components": {"mflux": {"version": "0.25.0"}}}))
        half = self.make_slot("half")
        (half / slot.INCOMPLETE).write_text("")
        (self.root / "stray").mkdir()
        self.assertEqual([(s["name"], s["complete"], s["mflux"]) for s in slot.list_slots(self.root)],
                         [("done", True, "0.25.0"), ("half", False, None)])

    def test_from_lock_detects_replaced_weights(self):
        locked = {"components": {
            "moss-turbo4": dict(present=True, files={"lora.safetensors": dict(size=4, sha256=SHA_X)}),
            "mflux": dict(version="0.24.0"),
        }}
        same = {"components": {"moss-turbo4": dict(present=True, files={"lora.safetensors": dict(size=4,
                                                                                               sha256=SHA_X)})}}
        self.assertEqual(slot.lock_mismatches(locked, same), [])
        replaced = {"components": {
            "moss-turbo4": dict(present=True, files={"lora.safetensors": dict(size=4, sha256=SHA_Y)}),
            "lora/new": dict(present=True, files={"new.safetensors": dict(size=1, sha256=None)}),
        }}
        self.assertEqual(slot.lock_mismatches(locked, replaced),
                         ["moss-turbo4/lora.safetensors: differs from the lock", "lora/new: not in the lock"])

    def update_fixture(self, remote_files, download):
        """A slot whose q8 holds two hard links to live files; upstream moves to NEW with remote_files."""
        live = self.base / "live"
        (live / "tokenizer").mkdir(parents=True)
        (live / "model.safetensors").write_bytes(b"live")
        (live / "tokenizer/tokenizer.json").write_text("tok")
        target_slot = self.make_slot("s")
        target = target_slot / "models/q8"
        (target / "tokenizer").mkdir(parents=True)
        os.link(live / "model.safetensors", target / "model.safetensors")
        os.link(live / "tokenizer/tokenizer.json", target / "tokenizer/tokenizer.json")
        lock = {"components": {"moss": dict(
            scope="moss", kind="hf", path="models/q8", repo="org/q8", revision=OLD, mirror=True, present=True,
            flags=[], files={"model.safetensors": dict(sha256=sha256(b"live").hexdigest(), size=4),
                             "tokenizer/tokenizer.json": dict(sha256=sha256(b"tok").hexdigest(), size=3)})}}
        hub = FakeHub({
            f"{HF_API}/org/q8": {"sha": NEW},
            f"{HF_API}/org/q8/revision/{NEW}": {"siblings": remote_files},
            f"{HF_API}/org/q8/revision/{OLD}": {"siblings": []},
        })
        calls = []

        def run(argv, **kwargs):
            calls.append(argv)
            staging = Path(argv[2])
            for name, data in download.items():
                (staging / name).parent.mkdir(parents=True, exist_ok=True)
                (staging / name).write_bytes(data)
            Path(argv[3]).write_text("progress\nDONE\n")
            return completed()

        return live, target_slot, target, lock, hub, run, calls

    def test_weight_update_stages_verifies_and_keeps_unchanged_links(self):
        new_weights = b"new weights"
        remote = [dict(rfilename="model.safetensors", blobId="x",
                       lfs=dict(sha256=sha256(new_weights).hexdigest(), size=len(new_weights))),
                  dict(rfilename="tokenizer/tokenizer.json", blobId=git_blob(b"tok"), size=3)]
        live, target_slot, target, lock, hub, run, calls = self.update_fixture(
            remote, {"model.safetensors": new_weights})
        downloads = slot.update_weights(target_slot, self.base, lock, hub, run, log=lambda _: None, env={"E": "1"})
        staging = target_slot / ".staging/moss"
        self.assertEqual(calls, [[str(self.base / "tools/hf-download.sh"), "org/q8", str(staging),
                                  str(target_slot / "download-moss.log"), NEW, "model.safetensors"]])
        self.assertEqual(downloads, [dict(component="moss", repo="org/q8", revision=NEW, files=["model.safetensors"],
                                          removed=[], bytes=len(new_weights))])
        self.assertEqual((target / "model.safetensors").read_bytes(), new_weights)
        self.assertEqual((live / "model.safetensors").read_bytes(), b"live")
        self.assertTrue(os.path.samestat((target / "tokenizer/tokenizer.json").stat(),
                                         (live / "tokenizer/tokenizer.json").stat()))
        self.assertFalse(staging.exists())

    def test_changed_non_weight_file_is_replaced_not_written_through(self):
        remote = [dict(rfilename="model.safetensors", blobId="x", lfs=dict(sha256=sha256(b"v2").hexdigest(), size=2)),
                  dict(rfilename="tokenizer/tokenizer.json", blobId=git_blob(b"tok2"), size=4)]
        live, target_slot, target, lock, hub, run, calls = self.update_fixture(
            remote, {"model.safetensors": b"v2", "tokenizer/tokenizer.json": b"tok2"})
        slot.update_weights(target_slot, self.base, lock, hub, run, log=lambda _: None)
        self.assertEqual(calls[0][4:], [NEW, "model.safetensors", "tokenizer/tokenizer.json"])
        self.assertEqual((target / "tokenizer/tokenizer.json").read_text(), "tok2")
        self.assertEqual((live / "tokenizer/tokenizer.json").read_text(), "tok")
        self.assertEqual((live / "model.safetensors").read_bytes(), b"live")

    def test_corrupt_download_is_not_installed(self):
        remote = [dict(rfilename="model.safetensors", blobId="x", lfs=dict(sha256=SHA_Y, size=7)),
                  dict(rfilename="tokenizer/tokenizer.json", blobId=git_blob(b"tok"), size=3)]
        live, target_slot, target, lock, hub, run, _ = self.update_fixture(remote, {"model.safetensors": b"corrupt"})
        with self.assertRaises(slot.SlotError) as raised:
            slot.update_weights(target_slot, self.base, lock, hub, run, log=lambda _: None)
        self.assertIn("model.safetensors", str(raised.exception))
        self.assertTrue(os.path.samestat((target / "model.safetensors").stat(), (live / "model.safetensors").stat()))

    def test_missing_download_is_not_installed(self):
        remote = [dict(rfilename="model.safetensors", blobId="x", lfs=dict(sha256=SHA_Y, size=7)),
                  dict(rfilename="tokenizer/tokenizer.json", blobId=git_blob(b"tok"), size=3)]
        live, target_slot, target, lock, hub, run, _ = self.update_fixture(remote, {})
        with self.assertRaises(slot.SlotError):
            slot.update_weights(target_slot, self.base, lock, hub, run, log=lambda _: None)
        self.assertTrue(os.path.samestat((target / "model.safetensors").stat(), (live / "model.safetensors").stat()))

    def test_unsafe_manifest_paths_are_refused(self):
        remote = [dict(rfilename="../../escape.safetensors", blobId="x", lfs=dict(sha256=SHA_Y, size=7))]
        _, target_slot, target, lock, hub, run, calls = self.update_fixture(remote, {})
        with self.assertRaises(slot.SlotError):
            slot.update_weights(target_slot, self.base, lock, hub, run, log=lambda _: None)
        self.assertEqual(calls, [])
        with self.assertRaises(slot.SlotError):
            slot.inside(target, "/etc/passwd")
        (target / "sub").symlink_to(self.base)
        with self.assertRaises(slot.SlotError):
            slot.inside(target, "sub/x")


class SsimTest(unittest.TestCase):
    def test_identical_images_score_one(self):
        image = np.random.default_rng(0).integers(0, 256, (32, 40, 3)).astype(np.uint8)
        self.assertAlmostEqual(ssim(image, image), 1.0, places=9)

    def test_noise_lowers_the_score(self):
        rng = np.random.default_rng(1)
        image = np.tile(np.linspace(0, 255, 64), (64, 1))
        slightly = np.clip(image + rng.normal(0, 3, image.shape), 0, 255)
        heavily = rng.integers(0, 256, image.shape)
        self.assertGreater(ssim(image, slightly), 0.9)
        self.assertLess(ssim(image, heavily), 0.2)
        self.assertGreater(ssim(image, slightly), ssim(image, heavily))

    def test_rejects_mismatched_or_tiny_images(self):
        with self.assertRaises(ValueError):
            ssim(np.zeros((32, 32)), np.zeros((32, 33)))
        with self.assertRaises(ValueError):
            ssim(np.zeros((8, 8)), np.zeros((8, 8)))


class FakeMflux:
    @staticmethod
    def _apply_weights(model, weights, quantize):
        return None

    @staticmethod
    def renamed(model, weights):
        return None

    def bound(self, model, weights, quantize):
        return None

    @staticmethod
    def caller():
        return FakeMflux._apply_weights(None, None, None)

    @staticmethod
    def keyword_caller(model, weights):
        return FakeMflux._apply_weights(model, weights, quantize=8)


class AdaptationTest(unittest.TestCase):
    def setUp(self):
        module = types.ModuleType("fake_mflux_module")
        module.FakeMflux = FakeMflux
        self.enterContext(patch.dict(sys.modules, {"fake_mflux_module": module}))

    def patch_check(self, name, params):
        return probe.check_patch(dict(target=f"fake_mflux_module:FakeMflux.{name}", params=params, patched_by="x"))

    def test_patch_targets(self):
        self.assertTrue(self.patch_check("_apply_weights", ["model", "weights", "quantize"])["ok"])
        changed = self.patch_check("renamed", ["model", "weights", "quantize"])
        self.assertFalse(changed["ok"])
        self.assertIn("parameters ['model', 'weights']", changed["detail"])
        self.assertIn("staticmethod", self.patch_check("bound", ["self", "model", "weights", "quantize"])["detail"])
        missing = self.patch_check("gone", [])
        self.assertFalse(missing["ok"])
        self.assertIn("AttributeError", missing["detail"])

    def test_calls_call_sites_and_imports(self):
        self.assertTrue(probe.check_call("fake_mflux_module:FakeMflux._apply_weights", 1, ["weights", "quantize"])["ok"])
        self.assertFalse(probe.check_call("fake_mflux_module:FakeMflux.renamed", 0, ["quantize"])["ok"])
        site = dict(target="fake_mflux_module:FakeMflux.caller", contains=["FakeMflux._apply_weights("])
        self.assertTrue(probe.check_call_site(site)["ok"])
        self.assertFalse(probe.check_call_site(dict(site, contains=["FakeMflux._init_models("]))["ok"])
        self.assertTrue(probe.check_import("fake_mflux_module", "FakeMflux", "a.py:1")["ok"])
        failed = probe.check_import("fake_mflux_module", "Missing", "a.py:2")
        self.assertFalse(failed["ok"])
        self.assertEqual(failed["where"], "a.py:2")

    def test_replacements_must_fit_every_upstream_call(self):
        def fits(model, weights, quantize):
            return None

        def renamed(model, weights, bits):
            return None

        spec = dict(target="fake_mflux_module:FakeMflux._apply_weights", caller="fake_mflux_module:FakeMflux.caller",
                    patched_by="x")
        self.assertTrue(probe.check_replacement(spec, fits)["ok"])
        keyword = dict(spec, caller="fake_mflux_module:FakeMflux.keyword_caller")
        self.assertTrue(probe.check_replacement(keyword, fits)["ok"])
        failed = probe.check_replacement(keyword, renamed)
        self.assertFalse(failed["ok"])
        self.assertIn("does not fit", failed["detail"])
        gone = probe.check_replacement(dict(spec, caller="fake_mflux_module:FakeMflux.bound"), fits)
        self.assertIn("no longer calls", gone["detail"])
        self.assertFalse(probe.check_replacement(spec, ImportError("mflux_fixes"))["ok"])
        self.assertEqual(probe.call_forms(FakeMflux.keyword_caller, "_apply_weights"), [(2, ["quantize"], False)])

    def test_engine_replacements_are_listed_for_every_patch(self):
        self.assertEqual({spec["target"] for spec in probe.REPLACEMENTS},
                         {spec["target"] for spec in probe.PATCH_TARGETS})
        self.assertTrue(any(target.endswith("MOSSImageTransformer._modulation") for target, _, _ in probe.CALLS))

    def test_engine_imports_are_found(self):
        engine = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (engine / "aigc_engine").mkdir()
        (engine / "worker.py").write_text("import json\nfrom mflux.models import thing\n")
        (engine / "aigc_engine/models.py").write_text(
            "def f():\n    from mflux.utils.image_util import ImageUtil, Other\n    import mflux.callbacks\n"
            "from .loras import x\n")
        self.assertEqual(probe.mflux_imports(engine), [
            ("mflux.utils.image_util", "ImageUtil", "aigc_engine/models.py:2"),
            ("mflux.utils.image_util", "Other", "aigc_engine/models.py:2"),
            ("mflux.callbacks", None, "aigc_engine/models.py:3"),
            ("mflux.models", "thing", "worker.py:2"),
        ])

    def test_summary_reports_failures_and_upstream_changes(self):
        slot_result = dict(results=[probe.entry("import", "a", True), probe.entry("patch", "b", False, "gone")],
                           sources={"t1": "aaa", "t2": "bbb"})
        baseline = dict(results=[], sources={"t1": "aaa", "t2": "ccc"})
        status, detail, changed = verify.summarize_adapt(slot_result, baseline)
        self.assertEqual(status, "fail")
        self.assertIn("1/2 ok", detail)
        self.assertEqual(changed, [dict(target="t2", baseline="ccc", slot="bbb")])
        self.assertEqual(verify.summarize_adapt(dict(probe_error="boom"), None)[0], "fail")
        html = verify.render_html(dict(slot="<s>", baseline="b", started="t0", finished="t1", passed=False,
                                       checks=[dict(name="mflux", status="fail", detail="<x>")],
                                       adapt=dict(slot=slot_result, source_changes=changed)))
        self.assertIn("&lt;s&gt;", html)
        self.assertIn("gone", html)
        self.assertNotIn("<x>", html)


class LoraMappingTest(unittest.TestCase):
    def setUp(self):
        from safetensors.numpy import save_file

        self.save_file = save_file
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        model = self.directory / "q8"
        (model / "transformer").mkdir(parents=True)
        weights = {f"layers.0.proj.{name}.weight": np.zeros((8, 4), dtype=np.float32) for name in "qkv"}
        weights["layers.0.proj.o.weight"] = np.zeros((8, 2), dtype=np.uint32)  # 8-bit packed: 8 inputs
        weights["layers.0.proj.o.scales"] = np.zeros((8, 1), dtype=np.float32)
        weights["text_embedder.proj.weight"] = np.zeros((2, 2), dtype=np.float32)
        save_file(weights, model / "transformer/0.safetensors")
        (model / "transformer/model.safetensors.index.json").write_text(
            json.dumps({"weight_map": dict.fromkeys(weights, "0.safetensors")}))
        (model / "mflux_model.json").write_text(json.dumps({"quantize": 8}))
        self.shapes = probe.transformer_shapes(model)

    def mapping(self, tensors):
        from aigc_engine.loras import _conversion_plan

        path = self.directory / "lora.safetensors"
        self.save_file(tensors, path)
        return probe.lora_mapping(path, self.shapes, _conversion_plan)

    def test_shapes_unpack_quantized_weights(self):
        self.assertEqual(self.shapes, {"layers.0.proj.q": (8, 4), "layers.0.proj.k": (8, 4),
                                       "layers.0.proj.v": (8, 4), "layers.0.proj.o": (8, 8)})

    def test_fused_qkv_maps_fully_only_when_every_projection_fits(self):
        down = np.zeros((2, 4), dtype=np.float32)
        item = self.mapping({"layers.0.proj.qkv.lora_down.weight": down,
                             "layers.0.proj.qkv.lora_up.weight": np.zeros((24, 2), dtype=np.float32)})
        self.assertEqual((item["mapped"], item["keys"], item["fraction"]), (2, 2, 1.0), item)
        del self.shapes["layers.0.proj.k"]
        item = self.mapping({"layers.0.proj.qkv.lora_down.weight": down,
                             "layers.0.proj.qkv.lora_up.weight": np.zeros((24, 2), dtype=np.float32)})
        self.assertEqual(item["fraction"], 0.0)
        self.assertIn("layers.0.proj.k: no such projection in the MOSS transformer", item["problems"])

    def test_wrong_shapes_and_missing_halves_are_not_mapped(self):
        item = self.mapping({"layers.0.proj.o.lora_down.weight": np.zeros((2, 4), dtype=np.float32),
                             "layers.0.proj.o.lora_up.weight": np.zeros((8, 2), dtype=np.float32),
                             "layers.0.proj.q.lora_down.weight": np.zeros((2, 4), dtype=np.float32)})
        self.assertEqual(item["mapped"], 0)
        self.assertEqual(len(item["problems"]), 2)
        self.assertTrue(any("incomplete" in problem for problem in item["problems"]))


class VerifyTest(unittest.TestCase):
    def test_busy_processes(self):
        listing = ("  10 /usr/bin/python3 /x/engine/worker.py\n  11 /bin/zsh\n"
                   "  12 /x/.venv/bin/python /x/engine/moss.py --prompt a\n"
                   "  13 python /x/comfyui/main.py --port 8188\n  14 vim worker.py\n"
                   "  15 /s/.venv/bin/python /w/engine/model_update/probe.py case --engine-dir /s\n"
                   "  16 /usr/bin/python3 /tmp/probe.py\n"
                   "  99 /x/.venv/bin/python /x/engine/gen.py\n")
        found = verify.busy_processes(lambda *a, **k: completed(listing), own_pid=99)
        self.assertEqual([line.split()[0] for line in found], ["10", "12", "13", "15"])

    def test_heavy_lock_serialises_verifiers(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "heavy.lock"
        clock = iter([0, 0, 50, 5000]).__next__
        messages = []
        with verify.HeavyLock(path, wait=0, log=messages.append):
            with self.assertRaises(verify.Busy):
                with verify.HeavyLock(path, wait=100, sleep=lambda _: None, clock=clock, log=messages.append):
                    pass
        self.assertEqual(len(messages), 1)
        with verify.HeavyLock(path, wait=0):
            pass

    def test_heavy_checks_abort_while_another_verifier_runs(self):
        out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        lock = out / "heavy.lock"
        ran = []
        with verify.HeavyLock(lock, wait=0):
            results = verify.heavy_checks(Path("/s"), Path("/b"), out, verify.load_cases(), 0,
                                          run=lambda *a, **k: ran.append(a) or completed(""), log=lambda _: None,
                                          lock_path=lock, sleep=lambda _: None)
        self.assertIn("another verifier", results["aborted"])
        self.assertEqual(ran, [])

    def test_wait_until_free_gives_up(self):
        clock = iter([0, 0, 100, 2000]).__next__
        messages = []
        with self.assertRaises(verify.Busy) as raised:
            verify.wait_until_free(1800, run=lambda *a, **k: completed("5 python worker.py\n"),
                                   sleep=lambda _: None, clock=clock, log=messages.append)
        self.assertIn("5 python worker.py", str(raised.exception))
        self.assertEqual(len(messages), 1)
        verify.wait_until_free(0, run=lambda *a, **k: completed(""), sleep=None, clock=lambda: 0)

    def test_unit_tests_run_with_the_real_command(self):
        engine = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (engine / ".venv/bin").mkdir(parents=True)
        (engine / ".venv/bin/python").symlink_to(sys.executable)
        (engine / "tests").mkdir()
        (engine / "tests/test_sample.py").write_text(
            "import unittest\n\nclass T(unittest.TestCase):\n    def test_ok(self):\n        pass\n")
        out = engine / "out"
        out.mkdir()
        result = verify.run_unittests(engine, out)
        self.assertEqual((result["status"], result["summary"]), ("pass", "OK"), (out / "unittests.log").read_text())
        (engine / "tests/test_broken.py").write_text(
            "import unittest\n\nclass T(unittest.TestCase):\n    def test_no(self):\n        self.fail()\n")
        self.assertEqual(verify.run_unittests(engine, out)["status"], "fail")

    def test_out_dir_with_symlinks_is_refused(self):
        out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (out / "images").mkdir()
        (out / "images/slot").symlink_to(Path.home())
        with self.assertRaises(SystemExit):
            verify.check_out_dir(out)

    def test_lora_conversions_go_under_out(self):
        from aigc_engine import loras, mflux_backend

        cache = Path(self.enterContext(tempfile.TemporaryDirectory())) / "lora-cache"
        seen = []
        self.enterContext(patch.object(loras, "prepare_lora", side_effect=lambda path: seen.append(loras.LORA_DIR)))
        self.enterContext(patch.object(mflux_backend, "prepare_lora", mflux_backend.prepare_lora))
        original = loras.LORA_DIR
        probe.redirect_lora_cache(str(cache))
        mflux_backend.prepare_lora(Path("x.safetensors"))
        self.assertEqual(seen, [cache])
        self.assertEqual(loras.LORA_DIR, original)
        self.assertTrue(cache.is_dir())
        self.assertEqual(verify.probe_env(cache.parent)["AIGC_VERIFY_LORA_CACHE"], str(cache))

    def test_out_dir_refuses_pictures_and_library(self):
        for path in (Path.home() / "Pictures/AIGC/report", Path.home() / "Library/Application Support/x"):
            with self.subTest(path=path), self.assertRaises(SystemExit):
                verify.check_out_dir(path)
        self.assertEqual(verify.check_out_dir(Path("/tmp/report")), Path("/tmp/report").resolve())

    def test_cases_cover_the_required_scenarios(self):
        cases = verify.load_cases()
        by_id = {case["id"]: case for case in cases["cases"]}
        self.assertEqual(sorted(by_id), ["anima-smoke", "moss-crown-edit", "moss-layout", "moss-long",
                                         "moss-single", "zit-smoke"])
        self.assertEqual((by_id["moss-single"]["width"], by_id["moss-single"]["quality"]), (1024, False))
        self.assertTrue(all(isinstance(case.get("steps"), int) and isinstance(case.get("seed"), int)
                            for case in cases["cases"]))
        json.loads(by_id["moss-layout"]["prompt"])
        self.assertTrue(Path(by_id["moss-crown-edit"]["reference"]["path"]).is_file())
        self.assertEqual(cases["nan_probe"]["prompt"], by_id["moss-long"]["prompt"])
        self.assertGreater(len(cases["nan_probe"]["prompt"].split()), cases["nan_probe"]["min_tokens"])
        for case in cases["cases"]:
            request = probe.build_request(case, Path("/tmp/out"))
            with self.subTest(case=case["id"]):
                from worker import parse_request
                parse_request(request)

    def test_compare_case(self):
        out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        from PIL import Image
        pixels = np.random.default_rng(2).integers(0, 256, (24, 24, 3)).astype(np.uint8)
        for name in ("a.png", "b.png"):
            Image.fromarray(pixels).save(out / name)
        case = dict(id="c", model="moss", seed=5, steps=4, width=24, height=24)
        run = dict(seed=5, steps=4, width=24, height=24)
        same = verify.compare_case(case, dict(run, image=str(out / "a.png")), dict(run, image=str(out / "b.png")),
                                   out, 0.9)
        self.assertEqual((same["status"], round(same["ssim"], 6)), ("pass", 1.0))
        self.assertEqual(same["slot"]["image_rel"], "a.png")
        broken = verify.compare_case(case, dict(error="oom: ran out", nan_retries=1),
                                     dict(run, image=str(out / "b.png")), out, 0.9)
        self.assertEqual(broken["status"], "fail")
        self.assertIn("slot: oom: ran out", broken["notes"])

    def test_missing_or_failed_baseline_fails_the_case(self):
        out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        from PIL import Image
        Image.fromarray(np.zeros((24, 24, 3), dtype=np.uint8)).save(out / "a.png")
        case = dict(id="edit", model="moss", seed=5, steps=12)
        slot_run = dict(image=str(out / "a.png"), seed=5, steps=12, width=24, height=24)
        for baseline in (dict(error="bad_request: Invalid model settings"), dict(probe_error="exited with 1"), {}):
            with self.subTest(baseline=baseline):
                item = verify.compare_case(case, slot_run, baseline, out, 0.9)
                self.assertEqual(item["status"], "fail")
                self.assertIsNone(item["ssim"])

    def test_runs_with_other_settings_are_not_compared(self):
        out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        from PIL import Image
        Image.fromarray(np.zeros((24, 24, 3), dtype=np.uint8)).save(out / "a.png")
        image = str(out / "a.png")
        case = dict(id="c", model="moss", seed=5, steps=4)
        good = dict(image=image, seed=5, steps=4, width=24, height=24)
        for baseline, expected in ((dict(good, seed=1005, nan_retries=1), "baseline ran with seed 1005"),
                                   (dict(good, steps=8), "baseline ran with steps 8"),
                                   (dict(good, width=32), "width differs")):
            with self.subTest(expected=expected):
                item = verify.compare_case(case, good, baseline, out, 0.9)
                self.assertEqual(item["status"], "fail")
                self.assertTrue(any(expected in note for note in item["notes"]), item["notes"])
                self.assertIsNone(item["ssim"])

    def test_nan_checks(self):
        checks = verify.nan_checks(dict(with_fix=dict(nan=False, tokens=450), without_fix=dict(nan=True)), 400)
        self.assertEqual([c["status"] for c in checks], ["pass", "info"])
        self.assertIn("still needed", checks[1]["detail"])
        short = verify.nan_checks(dict(with_fix=dict(nan=False, tokens=300), without_fix=dict(nan=False)), 400)
        self.assertEqual(short[0]["status"], "fail")
        self.assertIn("fixed it upstream", short[1]["detail"])
        unknown = verify.nan_checks(dict(with_fix=dict(nan=False, tokens=None), without_fix=dict(nan=False)), 400)
        self.assertEqual(unknown[0]["status"], "fail")

    def test_quick_verify_writes_reports_only_to_out(self):
        out = Path(self.enterContext(tempfile.TemporaryDirectory())) / "report"
        engine = Path("/nonexistent/slot")

        def run(argv, **kwargs):
            if "unittest" in argv:
                return SimpleNamespace(stdout="", stderr="Ran 3 tests\n\nOK\n", returncode=0)
            command, result = argv[2], Path(argv[argv.index("--result") + 1])
            data = dict(adapt=dict(results=[probe.entry("import", "mflux.x", True)], sources={}),
                        loras=dict(items=[dict(file="a.safetensors", keys=4, mapped=4, fraction=1.0, error=None)]))
            result.write_text(json.dumps(data[command]))
            return completed()

        report = verify.verify(engine, engine, out, quick=True, run=run, log=lambda _: None)
        self.assertTrue(report["passed"])
        self.assertEqual([c["status"] for c in report["checks"]], ["pass", "pass", "pass", "skip"])
        self.assertEqual(json.loads((out / "report.json").read_text())["passed"], True)
        self.assertIn("a.safetensors", (out / "report.html").read_text())


if __name__ == "__main__":
    unittest.main()


class ExportCodeRealGitTest(unittest.TestCase):
    def test_exports_the_engine_tree_of_this_checkout(self):
        from model_update import slot as slot_module
        with tempfile.TemporaryDirectory() as tmp:
            slot_module.export_code(Path(tmp))
            self.assertTrue((Path(tmp) / "worker.py").is_file())
            self.assertTrue((Path(tmp) / "model_update" / "slot.py").is_file())


class ConversionDateTest(unittest.TestCase):
    def test_reads_updated_at_and_tolerates_missing_file(self):
        from model_update.inventory import conversion_date
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(conversion_date(Path(tmp)))
            (Path(tmp) / "mflux_model.json").write_text('{"created_at": "2026-10-21T00:00:00Z", "updated_at": "2026-10-22T00:14:34Z"}')
            self.assertEqual(conversion_date(Path(tmp)), "2026-10-22T00:14:34Z")
