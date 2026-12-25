import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_presence as presence

SCRIPT = Path(presence.__file__)
CROWN_FILE = "CROWN_MOSS_Image_Edit_Anime2Real_1to1_V1_r64.safetensors"
DEPTH_FILE = "moss_image_sft_depth_control_lora.safetensors"
REALISM_SOURCE = "2026-10-27/MOSS-Image/3023438_Moss--Realism-Enhancer/3433342/Moss-RealismEnhancer-V1.safetensors"

FAKE_HF = """#!{python}
import json, os, sys, time
from pathlib import Path

args = sys.argv[1:]
repo, rest = args[1], args[2:]
files, options, i = [], {{}}, 0
while i < len(rest):
    if rest[i].startswith("--"):
        options[rest[i]] = rest[i + 1]
        i += 2
    else:
        files.append(rest[i])
        i += 1
state = Path(os.environ["FAKE_HF_STATE"])
calls = state / "calls.log"
count = len(calls.read_text().splitlines()) if calls.exists() else 0
with calls.open("a") as log:
    log.write(json.dumps(dict(args=args, xet=os.environ.get("HF_HUB_DISABLE_XET"),
                              telemetry=os.environ.get("HF_HUB_DISABLE_TELEMETRY"))) + "\\n")
mode = os.environ.get("FAKE_HF_MODE", "ok")
if mode == "fail" or (mode == "flaky" and count == 0):
    print("boom: network is down", file=sys.stderr)
    sys.exit(1)
spec = json.loads(os.environ["FAKE_HF_SPEC"])[repo]
destination = Path(options["--local-dir"])
for path in files or sorted(spec):
    target = destination / path
    target.parent.mkdir(parents=True, exist_ok=True)
    value = spec[path]
    target.write_bytes(Path(value).read_bytes() if isinstance(value, str) else b"x" * value)
(state / "pid").write_text(str(os.getpid()))
if mode == "hang":
    time.sleep(60)
if mode == "slow":
    time.sleep(0.6)
"""


def tiny_vision_checkpoint(path: Path):
    """A ComfyUI-style file holding one bfloat16 vision tensor and one text tensor."""
    header = {"model.visual.proj.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]},
              "model.language.w": {"dtype": "BF16", "shape": [1], "data_offsets": [8, 10]}}
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + bytes(range(10)))


class Case(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.engine = self.root / "engine"
        (self.engine / "models").mkdir(parents=True)
        self.scripts = self.root / "scripts"
        self.scripts.mkdir()
        self.state = self.root / "state"
        self.state.mkdir()
        self.hf = self.scripts / "hf"
        self.hf.write_text(FAKE_HF.format(python=sys.executable))
        self.hf.chmod(0o755)
        self.lock = {
            "moss": {"files": {"README.md": {"size": 5}, "transformer/0.safetensors": {"size": 30}}},
            "moss-turbo4": {"files": {"lora.safetensors": {"size": 12}}},
            "moss-dmd8": {"files": {"lora_latest.safetensors": {"size": 14}}},
            "moss-vision": {"files": {"model.safetensors": {"size": 100}}},
            "lora/crown_anime2real_v1_r64": {"files": {"crown_anime2real_v1_r64.safetensors": {"size": 20},
                                                       "crown_anime2real_v1_r64.json": {"size": 144}}},
            "lora/moss_depth_camera": {"files": {"moss_depth_camera.safetensors": {"size": 16},
                                                 "moss_depth_camera.json": {"size": 128}}},
            "lora/Moss-RealismEnhancer-V1": {"files": {"Moss-RealismEnhancer-V1.safetensors": {"size": 7}}},
            "lora/MOSS_skin-tone_slider": {"files": {"MOSS_skin-tone_slider.safetensors": {"size": 3}}},
            "zit": {"files": {"mflux_model.json": {"size": 4}, "transformer/0.safetensors": {"size": 40}}},
            "anima-turbo": {"files": {"mflux_model.json": {"size": 4}}},
            "anima-aesthetic": {"files": {"mflux_model.json": {"size": 6}}},
        }
        (self.engine / "versions.lock.json").write_text(json.dumps({"format": 1, "components": self.lock}))
        self.spec = {
            "mflux-community/moss-image-sft-mflux-q8": {"README.md": 5, "transformer/0.safetensors": 30},
            "akhaliq/MOSS-Image-SFT-4-steps": {"lora.safetensors": 12},
            "lodestones/MOSS-Image-SFT-8-steps-dmd": {"lora_latest.safetensors": 14},
            "S3ckn11g0r/CROWN-MOSS-Image-Edit-Anime2Real-1to1": {CROWN_FILE: 20, "README.md": 9},
            "thedeoxen/MOSS-Image-depth-control-lora": {DEPTH_FILE: 16, "README.md": 9},
            "mossloras/moss-image-lora-archive": {REALISM_SOURCE: 7,
                                                  "2026-11-17/MOSS-Image/3056430_MOSS-skin-tone_slider/3476947/"
                                                  "MOSS_skin-tone_slider.safetensors": 3},
            "mflux-community/z-image-turbo-mflux-q8": {"mflux_model.json": 4, "transformer/0.safetensors": 40},
        }

    def write_lock(self):
        (self.engine / "versions.lock.json").write_text(json.dumps({"format": 1, "components": self.lock}))

    def extracted_size(self, source):
        sys.path.insert(0, str(presence.ENGINE_DIR))
        from tools_vision_extract import extract_vision

        made = self.root / "probe" / "model.safetensors"
        extract_vision(source, made)
        return made.stat().st_size

    def parts(self):
        return {part["id"]: part for model in presence.status(self.engine)["models"] for part in model["parts"]}

    def put(self, relative, size):
        path = self.engine / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * size)

    def start(self, *ids, mode="ok", extra=None, stdin=None, **env):
        environment = dict(os.environ, MODEL_PRESENCE_HF=str(self.hf), FAKE_HF_STATE=str(self.state),
                           FAKE_HF_MODE=mode, FAKE_HF_SPEC=json.dumps({**self.spec, **(extra or {})}),
                           MODEL_PRESENCE_POLL="0.1", MODEL_PRESENCE_RETRY_DELAY="0.05",
                           MODEL_PRESENCE_ATTEMPTS="3", **env)
        process = subprocess.Popen([sys.executable, "-I", str(SCRIPT), "--engine-dir", str(self.engine), "download", *ids],
                                   stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                   env=environment)
        self.addCleanup(self.finish, process)
        return process

    @staticmethod
    def finish(process):
        if process.poll() is None:
            process.kill()
        if process.stdin and process.stdin.closed:
            process.stdin = None
        process.communicate()

    def download(self, *ids, **options):
        process = self.start(*ids, **options)
        out, err = process.communicate(timeout=60)
        return process.returncode, [json.loads(line) for line in out.splitlines()], err

    def in_process(self, *ids, spec=None, mode="ok", extractor=None):
        """presence.download in this process, with the fake hf; returns the exit code and the events."""
        environment = {"MODEL_PRESENCE_HF": str(self.hf), "FAKE_HF_STATE": str(self.state), "FAKE_HF_MODE": mode,
                       "FAKE_HF_SPEC": json.dumps({**self.spec, **(spec or {})}), "MODEL_PRESENCE_POLL": "0.05",
                       "MODEL_PRESENCE_RETRY_DELAY": "0.01"}
        events = []
        with patch.dict(os.environ, environment), \
                patch.object(presence, "emit", lambda **event: events.append(event)), \
                patch.object(presence, "ATTEMPTS", 2):
            if extractor:
                with patch.object(presence, "extract_vision", extractor):
                    return presence.download(self.engine, list(ids)), events
            return presence.download(self.engine, list(ids)), events

    def calls(self):
        return [json.loads(line) for line in (self.state / "calls.log").read_text().splitlines()]


class StatusTest(Case):
    def test_everything_missing(self):
        parts = self.parts()
        self.assertEqual(list(parts), ["moss/main", "moss/turbo4", "moss/dmd8", "moss/vision", "moss/crown",
                                       "moss/depth", "moss/edit-hq", "moss/realism", "moss/skin", "moss/body-weight", "moss/body-breast",
                                       "moss/body-waist", "moss/body-hips", "moss/boldline", "moss/segment", "moss/pose", "moss/fill", "qwen/edit", "qwen/upscale", "zit/main", "anima/main", "anima/aesthetic",
                                       "outpaint/klein", "outpaint/lora", "matte/anime-seg"])
        self.assertFalse(any(part["present"] for part in parts.values()))
        self.assertTrue(all(part["bytes"] == 0 for part in parts.values()))
        self.assertEqual(parts["moss/main"]["download_bytes"], 35)
        self.assertEqual(parts["moss/main"]["label"], "Main model")
        self.assertEqual(parts["moss/vision"]["download_bytes"], 9_748_121_532)
        self.assertEqual(parts["moss/crown"]["download_bytes"], 20)
        self.assertEqual(parts["moss/depth"]["download_bytes"], 16)
        self.assertEqual(parts["moss/depth"]["label"], "Camera angle control")
        self.assertEqual(parts["anima/aesthetic"]["label"], "High quality")

    def test_models_come_in_order(self):
        self.assertEqual([m["model"] for m in presence.status(self.engine)["models"]], ["moss", "zit", "anima", "outpaint", "matte"])

    def test_a_part_is_present_when_every_file_has_its_size(self):
        self.put("models/q8/README.md", 5)
        self.put("models/q8/transformer/0.safetensors", 30)
        self.put("models/turbo4/lora.safetensors", 12)
        self.put("models/dmd8/lora_latest.safetensors", 13)  # wrong size
        parts = self.parts()
        self.assertTrue(parts["moss/main"]["present"])
        self.assertEqual(parts["moss/main"]["bytes"], 35)
        self.assertTrue(parts["moss/turbo4"]["present"])
        self.assertFalse(parts["moss/dmd8"]["present"])
        self.assertFalse(parts["zit/main"]["present"])

    def test_a_missing_file_makes_the_part_missing(self):
        self.put("models/q8/README.md", 5)
        part = self.parts()["moss/main"]
        self.assertFalse(part["present"])
        self.assertEqual(part["bytes"], 5)

    def test_crown_needs_its_sidecar(self):
        self.put("models/loras/crown_anime2real_v1_r64.safetensors", 20)
        self.assertFalse(self.parts()["moss/crown"]["present"])
        self.put("models/loras/crown_anime2real_v1_r64.json", 144)
        self.assertTrue(self.parts()["moss/crown"]["present"])

    def test_depth_needs_its_sidecar(self):
        self.put("models/loras/moss_depth_camera.safetensors", 16)
        self.assertFalse(self.parts()["moss/depth"]["present"])
        self.put("models/loras/moss_depth_camera.json", 128)
        self.assertTrue(self.parts()["moss/depth"]["present"])

    def test_without_a_lock_the_table_sizes_apply(self):
        (self.engine / "versions.lock.json").unlink()
        self.put("models/loras/MOSS_skin-tone_slider.safetensors", 12_442_032)
        parts = self.parts()
        self.assertTrue(parts["moss/skin"]["present"])
        self.assertEqual(parts["moss/crown"]["download_bytes"], 297_361_136)
        self.assertEqual(parts["moss/depth"]["download_bytes"], 290_254_336)
        self.assertEqual(parts["moss/realism"]["download_bytes"], 72_608_464)
        self.assertFalse(parts["moss/main"]["present"])

    def test_status_cli_prints_one_json_object_quickly(self):
        started = time.monotonic()
        out = subprocess.run([sys.executable, "-I", str(SCRIPT), "--engine-dir", str(self.engine), "status"],
                             capture_output=True, text=True, check=True).stdout
        self.assertLess(time.monotonic() - started, 1.5)
        self.assertEqual(len(json.loads(out)["models"]), 5)

    def test_the_repository_lock_describes_every_part(self):
        parts = {part["id"]: part for model in presence.status(presence.ENGINE_DIR / "no-such-engine")["models"]
                 for part in model["parts"]}
        self.assertEqual(len(parts), 25)
        sizes = {part.id: presence.download_bytes(part, presence.read_lock(presence.ENGINE_DIR))
                 for part in presence.PARTS}
        self.assertTrue(all(size > 0 for size in sizes.values()), sizes)


class DownloadTest(Case):
    def test_one_file_part_is_staged_then_renamed_into_place(self):
        code, events, _ = self.download("moss/turbo4", mode="slow")
        self.assertEqual(code, 0)
        self.assertEqual(events[0], {"part": "moss/turbo4", "done": 0, "total": 12})
        self.assertEqual(events[-1], {"part": "moss/turbo4", "ok": True})
        progress = [e for e in events if "done" in e]
        self.assertGreaterEqual(len(progress), 3)
        self.assertTrue(any(0 < e["done"] <= 12 for e in progress))
        self.assertTrue(all(e["total"] == 12 for e in progress))
        self.assertEqual((self.engine / "models/turbo4/lora.safetensors").stat().st_size, 12)
        self.assertFalse((self.engine / "models/.download").exists())
        call = self.calls()[0]
        self.assertEqual(call["args"][:3], ["download", "akhaliq/MOSS-Image-SFT-4-steps", "lora.safetensors"])
        self.assertIn("2ded95c37a029360245926fe72e475e30039bbfb", call["args"])
        self.assertEqual((call["xet"], call["telemetry"]), ("1", "1"))
        self.assertIn(".download/moss/turbo4", call["args"][call["args"].index("--local-dir") + 1])

    def test_whole_repository_replaces_an_incomplete_folder(self):
        self.put("models/zit-q8/stale.bin", 3)
        code, events, _ = self.download("zit/main")
        self.assertEqual(code, 0)
        self.assertEqual(events[-1], {"part": "zit/main", "ok": True})
        self.assertEqual((self.engine / "models/zit-q8/transformer/0.safetensors").stat().st_size, 40)
        self.assertFalse((self.engine / "models/zit-q8/stale.bin").exists())
        self.assertTrue(self.parts()["zit/main"]["present"])
        self.assertFalse((self.engine / "models/.download").exists())
        self.assertNotIn("--include", self.calls()[0]["args"])

    def test_whole_repository_with_a_missing_file_fails_and_keeps_models_untouched(self):
        self.put("models/zit-q8/keep.bin", 3)
        short = {"mflux-community/z-image-turbo-mflux-q8": {"mflux_model.json": 4, "transformer/0.safetensors": 39}}
        code, events, _ = self.download("zit/main", extra=short)
        self.assertEqual(code, 1)
        self.assertFalse(events[-1]["ok"])
        self.assertIn("39", events[-1]["error"])
        self.assertTrue((self.engine / "models/zit-q8/keep.bin").exists())
        self.assertFalse((self.engine / "models/.download").exists())

    def test_crown_is_renamed_and_gets_its_sidecar(self):
        code, events, _ = self.download("moss/crown")
        self.assertEqual(code, 0, events)
        loras = self.engine / "models/loras"
        self.assertEqual((loras / "crown_anime2real_v1_r64.safetensors").stat().st_size, 20)
        self.assertEqual((loras / "crown_anime2real_v1_r64.json").read_bytes(), presence.CROWN_SIDECAR.encode())
        self.assertEqual(len(presence.CROWN_SIDECAR.encode()), 144)
        self.assertEqual(self.calls()[0]["args"][2], CROWN_FILE)
        self.assertTrue(self.parts()["moss/crown"]["present"])
        self.assertEqual(sorted(p.name for p in loras.iterdir()),
                         ["crown_anime2real_v1_r64.json", "crown_anime2real_v1_r64.safetensors"])

    def test_depth_is_renamed_and_gets_its_sidecar(self):
        code, events, _ = self.download("moss/depth")
        self.assertEqual(code, 0, events)
        loras = self.engine / "models/loras"
        self.assertEqual((loras / "moss_depth_camera.safetensors").stat().st_size, 16)
        sidecar = (loras / "moss_depth_camera.json").read_bytes()
        self.assertEqual(sidecar, presence.DEPTH_SIDECAR.encode())
        self.assertEqual(json.loads(sidecar), {"kind": "edit", "edit_format": "ai-toolkit", "trigger": None,
                                               "default_scale": 0.6, "step_lora": True, "steps": 4, "cfg": 1.0})
        self.assertTrue(sidecar.endswith(b"\n"))
        self.assertEqual(len(sidecar), 128)
        self.assertEqual(self.calls()[0]["args"][2], DEPTH_FILE)
        self.assertTrue(self.parts()["moss/depth"]["present"])
        self.assertEqual(sorted(p.name for p in loras.iterdir()), ["moss_depth_camera.json", "moss_depth_camera.safetensors"])

    def test_two_loras_from_the_archive_in_one_run(self):
        code, events, _ = self.download("moss/realism", "moss/skin")
        self.assertEqual(code, 0)
        self.assertEqual([e for e in events if "ok" in e],
                         [{"part": "moss/realism", "ok": True}, {"part": "moss/skin", "ok": True}])
        self.assertEqual((self.engine / "models/loras/Moss-RealismEnhancer-V1.safetensors").stat().st_size, 7)
        self.assertEqual((self.engine / "models/loras/MOSS_skin-tone_slider.safetensors").stat().st_size, 3)
        self.assertEqual([c["args"][2] for c in self.calls()], [REALISM_SOURCE, self.calls()[1]["args"][2]])
        self.assertIn("a26592b8cc2f84760089dbfb70f9677d21efae48", self.calls()[0]["args"])

    def test_a_present_part_is_not_downloaded_again(self):
        self.put("models/turbo4/lora.safetensors", 12)
        code, events, _ = self.download("moss/turbo4")
        self.assertEqual((code, events), (0, [{"part": "moss/turbo4", "ok": True}]))
        self.assertFalse((self.state / "calls.log").exists())

    def test_failure_is_reported_after_the_retries_and_leaves_nothing(self):
        code, events, _ = self.download("moss/turbo4", "moss/dmd8", mode="fail")
        self.assertEqual(code, 1)
        last = events[-1]
        self.assertEqual((last["part"], last["ok"]), ("moss/turbo4", False))
        self.assertIn("boom: network is down", last["error"])
        self.assertEqual(len(self.calls()), 3)  # the run stops at the first failed part
        self.assertFalse((self.engine / "models/turbo4/lora.safetensors").exists())
        self.assertFalse((self.engine / "models/.download").exists())

    def test_a_flaky_network_is_retried(self):
        code, events, _ = self.download("moss/turbo4", mode="flaky")
        self.assertEqual(code, 0)
        self.assertEqual(len(self.calls()), 2)
        self.assertEqual(events[-1], {"part": "moss/turbo4", "ok": True})

    def test_leftover_staging_is_deleted_at_the_start(self):
        leftover = self.engine / "models/.download/moss/dmd8"
        leftover.mkdir(parents=True)
        (leftover / "half.bin").write_bytes(b"x" * 9)
        code, _, _ = self.download("moss/turbo4")
        self.assertEqual(code, 0)
        self.assertFalse((self.engine / "models/.download").exists())

    def test_unknown_part(self):
        code, events, _ = self.download("moss/nope")
        self.assertEqual(code, 2)
        self.assertEqual(events, [{"part": "moss/nope", "ok": False, "error": "unknown part"}])

    def test_sigterm_stops_the_download_and_removes_the_staging_folder(self):
        self.assertStops([], lambda process: process.send_signal(signal.SIGTERM))

    def test_the_end_of_standard_input_stops_a_download_that_asked_for_it(self):
        self.assertStops(["--stop-with-stdin"], lambda process: process.stdin.close(), stdin=subprocess.PIPE)

    def test_a_standard_input_that_breaks_has_ended_too(self):
        self.addCleanup(setattr, presence.Run, "cancelled", presence.Run.cancelled)
        presence.Run.cancelled = False
        with patch.object(os, "read", side_effect=OSError(22, "Invalid argument")):
            presence.stop_with_stdin()
        self.assertTrue(presence.Run.cancelled)

    def test_the_lock_is_let_go_of_whatever_happens(self):
        with patch.object(presence, "read_lock", side_effect=PermissionError(13, "Access is denied")):
            code, events = self.in_process("moss/turbo4")
        self.assertEqual((code, events[-1]["ok"]), (1, False))
        self.assertEqual(self.in_process("moss/turbo4")[0], 0)

    def assertStops(self, options, stop, **popen):
        process = self.start(*options, "moss/turbo4", mode="hang", **popen)
        first = process.stdout.readline()
        self.assertEqual(json.loads(first)["done"], 0)
        deadline = time.monotonic() + 20
        while not (self.state / "pid").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        child = int((self.state / "pid").read_text())
        self.assertIsNone(process.poll())
        stop(process)
        process.wait(timeout=20)
        self.assertEqual(process.returncode, 128 + signal.SIGTERM)
        with self.assertRaises(ProcessLookupError):
            for _ in range(100):
                os.kill(child, 0)
                time.sleep(0.05)
        self.assertFalse((self.engine / "models/.download/moss/turbo4").exists())
        self.assertFalse((self.engine / "models/turbo4/lora.safetensors").exists())

    def test_vision_is_extracted_and_the_big_source_deleted(self):
        source = self.root / "checkpoint.safetensors"
        tiny_vision_checkpoint(source)
        extra = {"Comfy-Org/MOSS-Image": {presence.VISION_SOURCE: str(source)}}
        self.lock["moss-vision"]["files"]["model.safetensors"]["size"] = self.extracted_size(source)
        self.write_lock()
        code, events, err = self.download("moss/vision", extra=extra)
        self.assertEqual(code, 0, (events, err))
        self.assertTrue(self.parts()["moss/vision"]["present"])
        self.assertEqual(events[0]["total"], 9_748_121_532)
        self.assertEqual(events[-1], {"part": "moss/vision", "ok": True})
        result = self.engine / "models/q8-vision/model.safetensors"
        self.assertTrue(result.is_file())
        from safetensors import safe_open

        with safe_open(result, framework="np") as file:
            self.assertEqual(list(file.keys()), ["proj.weight"])
        self.assertEqual(sorted(p.name for p in (self.engine / "models").iterdir() if not p.name.startswith(".")),
                         ["q8-vision"])
        self.assertFalse((self.engine / "models/.download").exists())

    def test_vision_with_a_mocked_extractor(self):
        calls = []

        def fake_extract(source, destination):
            calls.append((source.name, destination.name, source.exists()))
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"v" * 100)

        code, events = self.in_process("moss/vision", spec={"Comfy-Org/MOSS-Image": {presence.VISION_SOURCE: 50}},
                                       extractor=fake_extract)
        self.assertEqual(code, 0, events)
        self.assertEqual(calls, [("qwen3.5_9b_int8_convrot.safetensors", "model.safetensors", True)])
        self.assertTrue(self.parts()["moss/vision"]["present"])
        self.assertFalse((self.engine / "models/.download").exists())

    def test_every_part_is_present_in_status_after_its_download(self):
        for part_id, spec in (("moss/main", None), ("moss/turbo4", None), ("moss/dmd8", None), ("moss/crown", None),
                              ("moss/depth", None), ("moss/realism", None), ("moss/skin", None), ("zit/main", None)):
            code, events = self.in_process(part_id)
            self.assertEqual((code, events[-1]), (0, {"part": part_id, "ok": True}), part_id)
            self.assertTrue(self.parts()[part_id]["present"], part_id)

    def test_a_download_of_the_wrong_size_is_not_installed_nor_reported_ok(self):
        wrong = {"akhaliq/MOSS-Image-SFT-4-steps": {"lora.safetensors": 11}}
        code, events = self.in_process("moss/turbo4", spec=wrong)
        self.assertEqual(code, 1)
        self.assertEqual(events[-1]["ok"], False)
        self.assertIn("11 bytes, expected 12", events[-1]["error"])
        self.assertFalse((self.engine / "models/turbo4/lora.safetensors").exists())
        self.assertFalse(self.parts()["moss/turbo4"]["present"])

    def test_an_extraction_of_the_wrong_size_is_not_installed(self):
        def fake_extract(source, destination):
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"v" * 99)

        code, events = self.in_process("moss/vision", spec={"Comfy-Org/MOSS-Image": {presence.VISION_SOURCE: 5}},
                                       extractor=fake_extract)
        self.assertEqual(code, 1)
        self.assertFalse(events[-1]["ok"])
        self.assertFalse((self.engine / "models/q8-vision").exists())

    def test_a_staging_folder_that_is_a_link_is_refused_and_not_followed(self):
        outside = self.root / "outside"
        (outside / "moss/turbo4").mkdir(parents=True)
        (outside / "moss/turbo4/precious.bin").write_bytes(b"keep")
        (self.engine / "models/.download").symlink_to(outside)
        code, events, _ = self.download("moss/turbo4")
        self.assertEqual(code, 1)
        self.assertFalse(events[-1]["ok"])
        self.assertEqual((outside / "moss/turbo4/precious.bin").read_bytes(), b"keep")
        self.assertTrue((self.engine / "models/.download").is_symlink())
        self.assertFalse((self.engine / "models/turbo4/lora.safetensors").exists())

    def test_a_folder_part_is_swapped_in_without_ever_leaving_the_place_empty(self):
        self.put("models/zit-q8/stale.bin", 3)
        target = self.engine / "models/zit-q8"
        seen = []
        real = presence.swap_directories

        def spy(first, second):
            seen.append(target.exists())
            done = real(first, second)
            seen.append((done, target.exists(), (target / "transformer/0.safetensors").exists()))
            return done

        with patch.object(presence, "swap_directories", spy):
            code, events = self.in_process("zit/main")
        self.assertEqual(code, 0, events)
        self.assertEqual(seen, [True, (True, True, True)])
        self.assertFalse((target / "stale.bin").exists())

    def test_the_fallback_puts_the_old_folder_back_when_the_new_one_cannot_be_moved(self):
        self.put("models/zit-q8/stale.bin", 3)
        target = self.engine / "models/zit-q8"
        real = os.replace

        def failing(source, destination):
            if Path(destination) == target and "download" in str(source):
                raise OSError("disk says no")
            return real(source, destination)

        with patch.object(presence, "swap_directories", lambda *_: False), patch.object(os, "replace", failing):
            code, events = self.in_process("zit/main")
        self.assertEqual(code, 1)
        self.assertEqual((target / "stale.bin").read_bytes(), b"xxx")
        self.assertFalse((self.engine / "models/zit-q8.replaced").exists())

    def test_a_folder_in_use_that_the_system_does_not_move_is_left_alone(self):
        self.put("models/zit-q8/stale.bin", 3)
        target = self.engine / "models/zit-q8"
        real = os.replace

        def failing(source, destination):
            if Path(source) == target:
                raise PermissionError(13, "Access is denied")
            return real(source, destination)

        with patch.object(presence, "swap_directories", lambda *_: False), patch.object(os, "replace", failing):
            code, events = self.in_process("zit/main")
        self.assertEqual(code, 1)
        self.assertIn("is in use", events[-1]["error"])
        self.assertEqual((target / "stale.bin").read_bytes(), b"xxx")

    def test_crown_replaces_an_old_pair_together_and_leaves_other_loras_alone(self):
        loras = self.engine / "models/loras"
        self.put("models/loras/crown_anime2real_v1_r64.safetensors", 5)
        self.put("models/loras/other.safetensors", 4)
        code, events = self.in_process("moss/crown")
        self.assertEqual(code, 0, events)
        self.assertEqual((loras / "crown_anime2real_v1_r64.safetensors").stat().st_size, 20)
        self.assertEqual((loras / "other.safetensors").read_bytes(), b"xxxx")

    def test_a_failure_while_installing_crown_rolls_both_files_back(self):
        loras = self.engine / "models/loras"
        self.put("models/loras/crown_anime2real_v1_r64.safetensors", 5)
        self.put("models/loras/crown_anime2real_v1_r64.json", 7)
        self.put("models/loras/other.safetensors", 4)
        real = os.replace

        def failing(source, destination):
            if Path(destination).name == "crown_anime2real_v1_r64.safetensors" and "generated" not in str(source) \
                    and ".backup" not in str(source):
                raise OSError("disk says no")
            return real(source, destination)

        with patch.object(os, "replace", failing):
            code, events = self.in_process("moss/crown")
        self.assertEqual(code, 1)
        self.assertEqual((loras / "crown_anime2real_v1_r64.safetensors").read_bytes(), b"x" * 5)
        self.assertEqual((loras / "crown_anime2real_v1_r64.json").read_bytes(), b"x" * 7)
        self.assertEqual(sorted(p.name for p in loras.iterdir()),
                         ["crown_anime2real_v1_r64.json", "crown_anime2real_v1_r64.safetensors", "other.safetensors"])

    def test_a_whole_repository_part_without_a_file_list_is_not_present_and_not_downloaded(self):
        self.lock["zit"] = {}
        self.write_lock()
        self.put("models/zit-q8/mflux_model.json", 4)
        self.assertFalse(self.parts()["zit/main"]["present"])
        code, events = self.in_process("zit/main")
        self.assertEqual(code, 1)
        self.assertIn("lists no files", events[-1]["error"])
        self.assertTrue((self.engine / "models/zit-q8/mflux_model.json").exists())

    def test_a_linked_weight_file_does_not_count(self):
        elsewhere = self.root / "elsewhere.safetensors"
        elsewhere.write_bytes(b"x" * 12)
        (self.engine / "models/turbo4").mkdir()
        (self.engine / "models/turbo4/lora.safetensors").symlink_to(elsewhere)
        self.assertFalse(self.parts()["moss/turbo4"]["present"])

    def test_sigterm_right_after_the_start_leaves_nothing_running_or_staged(self):
        process = self.start("moss/turbo4", mode="hang")
        process.stdout.readline()
        process.send_signal(signal.SIGTERM)
        process.wait(timeout=20)
        self.assertEqual(process.returncode, 128 + signal.SIGTERM)
        if (self.state / "pid").exists():
            with self.assertRaises(ProcessLookupError):
                for _ in range(100):
                    os.kill(int((self.state / "pid").read_text()), 0)
                    time.sleep(0.05)
        self.assertFalse((self.engine / "models/.download").exists())


class ArchiveTest(Case):
    """A part fetched as a GitHub release zip (qwen/upscale): the fetcher is a fake, nothing leaves this machine."""

    MEMBER = "pretrained_models/swin_unet_v3/art/scale2x.pth"

    def setUp(self):
        super().setUp()
        self.lock["waifu2x-swin-unet-v3"] = {"files": {"scale2x.pth": {"size": 9}}}
        self.write_lock()
        self.fetched = []

    def fake_fetch(self, members=None, fail=0):
        members = {self.MEMBER: b"w" * 9, "pretrained_models/swin_unet_v3/art/noise0.pth": b"n" * 4} \
            if members is None else members
        failures = [fail]

        def fetch(url, destination, sha256, size):
            self.fetched.append((url, destination.name, sha256, size))
            if failures[0]:
                failures[0] -= 1
                raise OSError("network is down")
            with zipfile.ZipFile(destination, "w") as zipped:
                for name, data in members.items():
                    zipped.writestr(name, data)

        return fetch

    def run_download(self, fetch):
        events = []
        with patch.object(presence, "emit", lambda **event: events.append(event)), \
                patch.object(presence, "fetch", fetch), patch.object(presence, "ATTEMPTS", 2), \
                patch.dict(os.environ, {"MODEL_PRESENCE_RETRY_DELAY": "0.01"}):
            return presence.download(self.engine, ["qwen/upscale"]), events

    def test_the_part_is_pinned_to_one_asset_by_url_size_and_sha256(self):
        part = presence.BY_ID["qwen/upscale"]
        self.assertTrue(part.archive_url.startswith("https://github.com/nagadomi/nunif/releases/download/0.0.0/"))
        self.assertRegex(part.archive_sha256, r"^[0-9a-f]{64}$")
        self.assertEqual(self.parts()["qwen/upscale"]["download_bytes"], part.archive_bytes)

    def test_only_scale2x_is_unpacked_from_the_zip(self):
        code, events = self.run_download(self.fake_fetch())
        self.assertEqual((code, events[-1]), (0, {"part": "qwen/upscale", "ok": True}), events)
        part = presence.BY_ID["qwen/upscale"]
        self.assertEqual(self.fetched, [(part.archive_url, "archive.zip", part.archive_sha256, part.archive_bytes)])
        self.assertEqual((self.engine / "models/waifu2x-swin-unet-v3/art/scale2x.pth").read_bytes(), b"w" * 9)
        self.assertEqual([p.name for p in (self.engine / "models/waifu2x-swin-unet-v3").rglob("*") if p.is_file()],
                         ["scale2x.pth"])
        self.assertTrue(self.parts()["qwen/upscale"]["present"])
        self.assertFalse((self.engine / "models/.download").exists())

    def test_a_present_part_is_not_fetched_again(self):
        self.put("models/waifu2x-swin-unet-v3/art/scale2x.pth", 9)
        code, events = self.run_download(self.fake_fetch())
        self.assertEqual((code, self.fetched, events), (0, [], [{"part": "qwen/upscale", "ok": True}]))

    def test_a_failed_fetch_is_tried_again_then_reported(self):
        code, events = self.run_download(self.fake_fetch(fail=1))
        self.assertEqual(code, 0, events)
        self.assertEqual(len(self.fetched), 2)
        self.fetched.clear()
        (self.engine / "models/waifu2x-swin-unet-v3/art/scale2x.pth").unlink()
        code, events = self.run_download(self.fake_fetch(fail=2))
        self.assertEqual(code, 1)
        self.assertIn("network is down", events[-1]["error"])
        self.assertFalse(events[-1]["ok"])

    def test_a_member_of_the_wrong_size_or_a_missing_one_installs_nothing(self):
        for members in ({self.MEMBER: b"w" * 8}, {"pretrained_models/swin_unet_v3/art/noise0.pth": b"n" * 9}):
            code, events = self.run_download(self.fake_fetch(members))
            self.assertEqual((code, events[-1]["ok"]), (1, False), members)
            self.assertFalse((self.engine / "models/waifu2x-swin-unet-v3").exists())
            self.assertFalse((self.engine / "models/.download").exists())

    def test_a_symbolic_link_member_is_refused(self):
        archive = self.root / "link.zip"
        with zipfile.ZipFile(archive, "w") as zipped:
            info = zipfile.ZipInfo(self.MEMBER)
            info.external_attr = (0o120777) << 16
            zipped.writestr(info, "/etc/passwd")
        with self.assertRaisesRegex(RuntimeError, "not a plain file"):
            presence.unpack_member(archive, self.MEMBER, 11, self.root / "out")
        self.assertFalse((self.root / "out").exists())

    def test_the_real_fetch_refuses_a_wrong_hash_a_wrong_size_and_an_oversize_body(self):
        import io

        body = b"zip-bytes"

        class Opener:
            def open(self, request, timeout=None):
                return io.BytesIO(body)

        digest = presence.hashlib.sha256(body).hexdigest()
        target = self.root / "a.zip"
        with patch("aigc_engine.safe_http.build_opener", return_value=Opener()):
            presence.fetch("https://example.test/a.zip", target, digest, len(body))
            self.assertEqual(target.read_bytes(), body)
            for sha, size, message in (("0" * 64, len(body), "SHA-256"), (digest, len(body) + 1, "bytes"),
                                       (digest, len(body) - 1, "larger")):
                with self.assertRaisesRegex(RuntimeError, message):
                    presence.fetch("https://example.test/a.zip", target, sha, size)


class OwnPartsTest(Case):
    """`--parts FILE`: a client's own LoRA parts."""

    REPO = "someone/loras"
    FIRST, SECOND = b"w" * 9, b"v" * 4

    def setUp(self):
        super().setUp()
        self.spec[self.REPO] = {}
        for name, data in (("2026/a/first.safetensors", self.FIRST), ("second.safetensors", self.SECOND)):
            source = self.root / Path(name).name
            source.write_bytes(data)
            self.spec[self.REPO][name] = str(source)

    def file(self, path="models/loras/mine.safetensors", name="2026/a/first.safetensors", data=FIRST, **changes):
        return {"path": path, "size": len(data), "name": name, "sha256": presence.hashlib.sha256(data).hexdigest(),
                **changes}

    def part(self, **changes):
        return {"id": "moss/mine", "label": "My style", "repo": self.REPO, "revision": "a" * 40,
                "files": [self.file()], **changes}

    def write(self, *parts, document=None, raw=None):
        path = self.root / "parts.json"
        path.write_bytes(raw if raw is not None else
                         json.dumps(document if document is not None else {"version": 1, "parts": list(parts)}).encode())
        return path

    def two_files(self):
        return self.part(files=[self.file(), self.file("models/loras/other.safetensors", "second.safetensors",
                                                       self.SECOND)])

    def status(self, path):
        done = subprocess.run([sys.executable, "-I", str(SCRIPT), "--engine-dir", str(self.engine), "status",
                               "--parts", str(path)], capture_output=True, text=True, timeout=60)
        return done.returncode, json.loads(done.stdout)

    def test_it_is_listed_in_group_moss_and_present_by_its_sizes(self):
        path = self.write(self.two_files())
        before = path.read_bytes()
        code, said = self.status(path)
        self.assertEqual(code, 0)
        moss = said["models"][0]["parts"]
        self.assertEqual(moss[-1], {"id": "moss/mine", "label": "My style", "present": False, "bytes": 0,
                                    "download_bytes": 13})
        self.put("models/loras/mine.safetensors", 9)
        self.put("models/loras/other.safetensors", 4)
        self.assertTrue(self.status(path)[1]["models"][0]["parts"][-1]["present"])
        self.assertEqual(path.read_bytes(), before)

    def test_it_downloads_as_a_built_in_part_does(self):
        path = self.write(self.two_files())
        code, events, err = self.download("--parts", str(path), "moss/mine", "moss/turbo4", mode="flaky")
        self.assertEqual(code, 0, (events, err))
        self.assertEqual(events[0], {"part": "moss/mine", "done": 0, "total": 13})
        self.assertEqual([e for e in events if "ok" in e],
                         [{"part": "moss/mine", "ok": True}, {"part": "moss/turbo4", "ok": True}])
        self.assertEqual((self.engine / "models/loras/mine.safetensors").read_bytes(), self.FIRST)
        self.assertEqual((self.engine / "models/loras/other.safetensors").read_bytes(), self.SECOND)
        self.assertFalse((self.engine / "models/.download").exists())
        args = self.calls()[0]["args"]
        self.assertEqual(args[:4], ["download", self.REPO, "2026/a/first.safetensors", "second.safetensors"])
        self.assertIn("a" * 40, args)

    def test_a_wrong_hash_or_size_installs_nothing(self):
        for changes, message in (({"sha256": "0" * 64}, "SHA-256"), ({"size": 8}, "9 bytes, expected 8")):
            path = self.write(self.part(files=[self.file(**changes)]))
            code, events, _ = self.download("--parts", str(path), "moss/mine")
            self.assertEqual((code, events[-1]["ok"]), (1, False), changes)
            self.assertIn(message, events[-1]["error"])
            self.assertFalse((self.engine / "models/loras/mine.safetensors").exists())
            self.assertFalse((self.engine / "models/.download").exists())

    def test_it_can_be_cancelled(self):
        path = self.write(self.part())
        process = self.start("--parts", str(path), "moss/mine", mode="hang")
        self.assertEqual(json.loads(process.stdout.readline())["done"], 0)
        process.send_signal(signal.SIGTERM)
        process.wait(timeout=20)
        self.assertEqual(process.returncode, 128 + signal.SIGTERM)
        self.assertFalse((self.engine / "models/.download/moss/mine").exists())
        self.assertFalse((self.engine / "models/loras/mine.safetensors").exists())

    def test_without_the_file_the_id_is_unknown(self):
        code, events, _ = self.download("moss/mine")
        self.assertEqual((code, events), (2, [{"part": "moss/mine", "ok": False, "error": "unknown part"}]))

    def test_a_bad_file_is_one_error_line(self):
        path = self.write(raw=b"{")
        code, events, _ = self.download("--parts", str(path), "moss/turbo4")
        self.assertEqual((code, events),
                         (2, [{"part": "moss/turbo4", "ok": False, "error": "parts file: not UTF-8 JSON"}]))
        self.assertFalse((self.state / "calls.log").exists())
        self.assertEqual(self.status(path), (2, {"ok": False, "error": "parts file: not UTF-8 JSON"}))
        for unreadable, message in ((self.root / "absent.json", "cannot be read"), (self.root, "not a file")):
            self.assertEqual(self.status(unreadable)[1]["error"], f"parts file: {message}")

    def refuses(self, message, *parts, **kw):
        with self.assertRaisesRegex(presence.BadParts, message, msg=(parts, kw)):
            presence.read_parts(self.write(*parts, **kw))

    def test_the_document_is_checked(self):
        self.refuses("larger than", raw=b" " * (64 * 1024 + 1))
        self.refuses("not UTF-8", raw='{"version": 1, "parts": []}'.encode("utf-16"))
        self.refuses("not UTF-8", raw=b"[" * 60000)
        self.refuses("repeated", raw=b'{"version": 1, "version": 1, "parts": []}')
        for document in ([], {"parts": []}, {"version": 1, "parts": [], "more": 1}):
            self.refuses("the file must be", document=document)
        for version in (2, True, "1"):
            self.refuses("version", document={"version": version, "parts": []})
        for parts in ({}, [self.part()] * 21):
            self.refuses("at most 20", document={"version": 1, "parts": parts})
        self.assertEqual(presence.read_parts(self.write()), ())

    def test_a_part_is_checked(self):
        self.refuses(r"parts\[0\] must be", {**self.part(), "archive_url": "https://x.example/a.zip"})
        self.refuses(r"parts\[0\] must be", {key: value for key, value in self.part().items() if key != "repo"})
        for part_id in ("mine", "qwen/mine", "moss/Mine", "moss/a_b", "moss/a/b", "moss/" + "a" * 41, "moss/mine\n", 5):
            self.refuses(r"\.id is not valid", self.part(id=part_id))
        self.refuses("built in", self.part(id="moss/skin"))
        self.refuses("given twice", self.part(), self.part(files=[self.file("models/loras/b.safetensors")]))
        for label in ("", "  ", "a\nb", "\ud800", "x" * 101, None):
            self.refuses("label", self.part(label=label))
        for repo in ("loras", "a/b/c", "https://x.example/a", "-a/b", "a/..b", "a/b..c", "../b", None):
            self.refuses("repo", self.part(repo=repo))
        for revision in ("main", "A" * 40, "a" * 39, None):
            self.refuses("revision", self.part(revision=revision))
        for files in ([], {}, [self.file()] * 5):
            self.refuses("1 to 4", self.part(files=files))

    def test_a_file_is_checked(self):
        def refuses(message, **changes):
            self.refuses(message, self.part(files=[{**self.file(), **changes}]))

        self.refuses(r"files\[0\] must be", self.part(files=[{**self.file(), "content": "x"}]))
        for path in ("models/loras/a.bin", "models/a.safetensors", "models/loras/sub/a.safetensors",
                     "/models/loras/a.safetensors", "models/loras/../a.safetensors", "models/loras/a..b.safetensors",
                     "models/loras/.a.safetensors", "models/loras/a\\b.safetensors", "models/loras/a:b.safetensors",
                     "models/loras/a*.safetensors", "models/loras/a\0.safetensors", "models/loras/CON.safetensors",
                     "models/loras/lpt1.v2.safetensors", "models/loras/nul .safetensors", 7):
            refuses(r"\.path", path=path)
        for size in (0, -1, 1.5, True, "9"):
            refuses(r"\.size", size=size)
        for name in ("", "/a", "a/", "a//b", "../a", "a/../b", "./a", "a\\b", "C:/a", "-x", "--local-dir", "a/*",
                     "a[1]", ".cache/a", "a" * 513, None):
            refuses(r"\.name", name=name)
        for digest in ("", "0" * 63, "G" * 64, None):
            refuses("sha256", sha256=digest)
        for taken in ("models/loras/moss_edit_hq.safetensors", "models/loras/MOSS_Edit_HQ.safetensors"):
            refuses("another part", path=taken)
        self.refuses("given twice", self.part(files=[self.file(), self.file(name="second.safetensors")]))
        self.refuses("given twice", self.part(), self.part(id="moss/two"))
        self.refuses("name is given twice", self.part(files=[self.file(), self.file("models/loras/b.safetensors")]))


if __name__ == "__main__":
    unittest.main()
