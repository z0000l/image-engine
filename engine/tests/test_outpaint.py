"""The `outpaint` command (fakes only: no model is loaded, the pipeline is a stand-in)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from queue import Queue
from threading import Event, Thread
from unittest.mock import patch

from PIL import Image
from PIL.PngImagePlugin import iTXt  # noqa: F401  (the metadata chunk is read through Image.text)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import model_presence as presence  # noqa: E402
from aigc_engine import outpaint  # noqa: E402
from test_model_lock import LockCase  # noqa: E402
from test_worker import CREATED, FakeBackend  # noqa: E402
from worker import COMMANDS, LOCKED_COMMANDS, BadRequest, Worker, parse_request  # noqa: E402


class FakeOutpainter:
    """Stands in for the klein pipeline: records what it was built and called with, draws a flat picture."""

    built = []
    closed = []
    gates = {}
    error = None

    def __init__(self, klein_dir, lora_path, lora_scale):
        type(self).built.append((str(klein_dir), str(lora_path), float(lora_scale)))
        self.key = (str(klein_dir), str(lora_path), float(lora_scale))
        self.calls = []

    def render(self, image_path, width, height, prompt, steps, seed, on_step, check_cancelled):
        self.calls.append(dict(image_path=image_path, width=width, height=height, prompt=prompt, steps=steps, seed=seed))
        if type(self).error:
            raise type(self).error
        for step in range(1, steps + 1):
            if (gate := type(self).gates.get((prompt, step))) is not None and not gate.wait(5):
                raise AssertionError("The test did not release this step")
            on_step(step, steps, 0.5)
            check_cancelled()
        return Image.new("RGB", (width, height), (10, 200, 30))

    def close(self):
        type(self).closed.append(self.key)


def fake_klein(folder: Path):
    """A folder that passes `outpaint.is_valid_klein_dir`."""
    for name, content in (("model_index.json", "{}"), ("scheduler/scheduler_config.json", "{}"),
                          ("tokenizer/tokenizer_config.json", "{}"), ("text_encoder/config.json", "{}"),
                          ("text_encoder/model.safetensors", "x"), ("transformer/config.json", "{}"),
                          ("transformer/model.safetensors", "x"), ("vae/config.json", "{}"),
                          ("vae/model.safetensors", "x")):
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    return folder


def input_picture(path: Path, size=(100, 70)):
    Image.new("RGB", size, (0, 255, 0)).save(path)
    return path


class OutpaintCase(unittest.TestCase):
    def setUp(self):
        FakeOutpainter.built, FakeOutpainter.closed, FakeOutpainter.gates, FakeOutpainter.error = [], [], {}, None
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.klein = fake_klein(self.directory / "weights" / "klein")
        self.lora = self.directory / "weights" / "lora" / outpaint.LORA_FILENAME
        self.lora.parent.mkdir(parents=True)
        self.lora.write_bytes(b"lora")
        self.picture = input_picture(self.directory / "input.png")
        self.out = self.directory / "out"
        self.enterContext(patch.object(outpaint, "KLEIN_DIR", self.klein))
        self.enterContext(patch.object(outpaint, "LORA_FILE", self.lora))

    def request(self, **overrides):
        return {**dict(image=str(self.picture), output_dir=str(self.out)), **overrides}


class ParseTest(OutpaintCase):
    def test_the_command_is_a_capability_and_takes_the_model_lock(self):
        self.assertIn("outpaint", COMMANDS)
        self.assertIn("outpaint", LOCKED_COMMANDS)

    def test_a_minimal_request_and_every_field(self):
        parsed = parse_request(dict(cmd="outpaint", id="a", **self.request()))
        self.assertEqual((parsed.id, parsed.cmd), ("a", "outpaint"))
        full = self.request(prompt="words", steps=6, seed=None, lora_scale=0.9, width=512, height=320,
                            klein_dir=str(self.klein), lora_path=str(self.lora))
        parse_request(dict(cmd="outpaint", id="a", **full))
        only_output = dict(image=str(self.picture), output=str(self.directory / "x.png"))
        parse_request(dict(cmd="outpaint", id="a", **only_output))

    def test_invalid_requests_are_refused(self):
        invalid = [dict(image="relative.png"), dict(image=3), dict(output_dir="out"),
                   dict(output=str(self.directory / "x.png")),  # both folders given
                   dict(width=100), dict(height=0), dict(width=True), dict(width=8192), dict(steps=0), dict(steps=51),
                   dict(steps=2.5), dict(seed="7"), dict(seed=True), dict(lora_scale=3), dict(lora_scale=float("nan")),
                   dict(prompt=5), dict(klein_dir="klein"), dict(lora_path=7), dict(reference=dict(path="/x", edit_lora="a"))]
        for overrides in invalid:
            with self.assertRaises(BadRequest, msg=overrides):
                parse_request(dict(cmd="outpaint", id="a", **self.request(**overrides)))
        for neither in (dict(image=str(self.picture)),
                        dict(image=str(self.picture), output=str(self.directory / "x.jpg"))):
            with self.assertRaises(BadRequest, msg=neither):
                parse_request(dict(cmd="outpaint", id="a", **neither))
        with self.assertRaises(BadRequest):
            parse_request(dict(cmd="outpaint", id="a"))


class WeightsTest(OutpaintCase):
    def test_a_complete_folder_and_file_are_found_where_they_are_named_or_by_default(self):
        self.assertEqual(outpaint.weights(), (self.klein, self.lora))
        elsewhere = fake_klein(self.directory / "elsewhere")
        other = self.directory / "other.safetensors"
        other.write_bytes(b"x")
        self.assertEqual(outpaint.weights(elsewhere, other), (elsewhere, other))

    def test_an_incomplete_klein_folder_or_an_empty_lora_does_not_count(self):
        (self.klein / "transformer" / "model.safetensors").unlink()
        self.assertEqual(outpaint.weights()[0], None)
        fake_klein(self.klein)
        (self.klein / "vae" / "x.safetensors.incomplete").write_text("x")
        self.assertIsNone(outpaint.weights()[0])
        (self.klein / "vae" / "x.safetensors.incomplete").unlink()
        self.lora.write_bytes(b"")
        self.assertIsNone(outpaint.weights()[1])
        self.assertIsNone(outpaint.weights(self.directory / "none", self.directory / "none.safetensors")[0])

    def test_the_size_is_the_pictures_on_the_16_px_grid(self):
        self.assertEqual(outpaint.grid_size((100, 70)), (96, 64))
        self.assertEqual(outpaint.grid_size((1, 1)), (16, 16))


class WorkerCase(OutpaintCase):
    def setUp(self):
        super().setUp()
        self.backend = FakeBackend()
        self.events = Queue()
        self.worker = self.make_worker()
        self.thread = Thread(target=self.worker.run, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop_worker)

    def make_worker(self):
        return Worker(self.backend, self.events.put, now=lambda: CREATED, outpainter=FakeOutpainter)

    def stop_worker(self):
        self.send("shutdown", "stop")
        for gate in FakeOutpainter.gates.values():
            gate.set()
        self.thread.join(5)
        self.assertFalse(self.thread.is_alive())

    def send(self, cmd, req_id, **fields):
        return self.worker.receive(json.dumps(dict(cmd=cmd, id=req_id, **fields)))

    def outpaint(self, req_id, **overrides):
        return self.send("outpaint", req_id, **self.request(**overrides))

    def event(self, name, req_id):
        event = self.events.get(timeout=5)
        self.assertEqual((event["event"], event["id"]), (name, req_id), event)
        return event

    def finish(self, req_id):
        """Reads up to `done` of the job; returns the events in between."""
        seen = []
        while True:
            event = self.events.get(timeout=5)
            seen.append(event)
            if event["event"] in ("done", "error", "cancelled"):
                return seen


class OutpaintJobTest(WorkerCase):
    def test_a_job_loads_draws_and_writes_the_picture_with_the_runners_defaults(self):
        self.outpaint("a")
        self.assertEqual(self.event("loading", "a")["model"], "outpaint")
        self.event("loaded", "a")
        self.assertEqual(self.event("started", "a")["count"], 1)
        steps = [self.event("progress", "a") for _ in range(4)]
        self.assertEqual([(e["step"], e["steps"], e["index"], e["count"]) for e in steps],
                         [(n, 4, 1, 1) for n in (1, 2, 3, 4)])
        self.assertEqual(steps[0]["eta"], 1.5)
        image = self.event("image", "a")
        self.event("done", "a")
        self.assertEqual((image["index"], image["seed"], image["steps"], image["model"], image["version"]),
                         (1, 7, 4, "outpaint", outpaint.VERSION))
        self.assertEqual((image["width"], image["height"], image["lora_scale"]), (96, 64, 1.1))
        path = Path(image["path"])
        self.assertEqual(path.name, f"20261125-212223_{outpaint.VERSION}.png")
        self.assertEqual(path.parent, self.out)
        with Image.open(path) as saved:
            self.assertEqual(saved.size, (96, 64))
            meta = json.loads(saved.text["aigc"])
        self.assertEqual((meta["prompt"], meta["seed"], meta["steps"]), (outpaint.DEFAULT_PROMPT, 7, 4))
        self.assertEqual(meta["reference"]["file"], "input.png")
        # What the pipeline was built and called with: the runner's call.
        (built,) = FakeOutpainter.built
        self.assertEqual(built, (str(self.klein), str(self.lora), 1.1))
        call = self.worker.outpainter.calls[0]
        self.assertEqual((call["width"], call["height"], call["steps"], call["seed"], call["prompt"]),
                         (96, 64, 4, 7, outpaint.DEFAULT_PROMPT))
        self.assertEqual(call["image_path"], str(self.picture))

    def test_without_keep_prompt_the_words_are_not_written(self):
        self.outpaint("a", prompt="private words", keep_prompt=False)
        (image,) = [event for event in self.finish("a") if event["event"] == "image"]
        with Image.open(image["path"]) as saved:
            meta = json.loads(saved.text["aigc"])
        self.assertEqual((meta["prompt"], meta["seed"]), (None, 7))
        self.assertEqual(self.worker.outpainter.calls[0]["prompt"], "private words")

    def test_every_request_field_overrides_a_default(self):
        target = self.directory / "sub" / "result.png"
        elsewhere = fake_klein(self.directory / "elsewhere")
        other = self.directory / "other.safetensors"
        other.write_bytes(b"x")
        self.send("outpaint", "a", image=str(self.picture), output=str(target), prompt="words", steps=2, seed=99,
                  lora_scale=0.5, width=160, height=112, klein_dir=str(elsewhere), lora_path=str(other))
        events = self.finish("a")
        self.assertEqual(events[-1]["event"], "done", events)
        image = next(e for e in events if e["event"] == "image")
        self.assertEqual((image["path"], image["seed"], image["steps"], image["width"], image["height"]),
                         (str(target), 99, 2, 160, 112))
        with Image.open(target) as saved:
            self.assertEqual(saved.size, (160, 112))
        self.assertEqual(FakeOutpainter.built, [(str(elsewhere), str(other), 0.5)])
        call = self.worker.outpainter.calls[0]
        self.assertEqual((call["prompt"], call["steps"], call["seed"]), ("words", 2, 99))
        self.assertEqual([p.name for p in target.parent.iterdir()], ["result.png"])

    def test_a_null_seed_is_random(self):
        self.outpaint("a", seed=None)
        events = self.finish("a")
        self.assertIsInstance(next(e for e in events if e["event"] == "image")["seed"], int)

    def test_the_pipeline_is_kept_for_the_same_settings_and_rebuilt_for_others(self):
        self.outpaint("a")
        self.finish("a")
        self.outpaint("b")
        self.finish("b")
        self.assertEqual(len(FakeOutpainter.built), 1)
        self.outpaint("c", lora_scale=0.7)
        self.finish("c")
        self.assertEqual([built[2] for built in FakeOutpainter.built], [1.1, 0.7])
        self.assertEqual([key[2] for key in FakeOutpainter.closed], [1.1])

    def test_a_missing_weights_part_is_model_missing_and_nothing_is_built(self):
        (self.klein / "model_index.json").unlink()
        self.outpaint("a")
        event = self.event("error", "a")
        self.assertEqual(event["type"], "model_missing")
        self.assertEqual(FakeOutpainter.built, [])
        self.lora.unlink()
        fake_klein(self.klein)
        self.outpaint("b")
        self.assertEqual(self.event("error", "b")["type"], "model_missing")
        # Named paths that do not exist.
        self.outpaint("c", klein_dir=str(self.directory / "no"))
        self.assertEqual(self.event("error", "c")["type"], "model_missing")
        self.assertEqual(FakeOutpainter.built, [])

    def test_a_picture_that_cannot_be_read_is_a_bad_request(self):
        (self.directory / "not-a-picture.png").write_text("text")
        self.outpaint("a", image=str(self.directory / "not-a-picture.png"))
        self.assertEqual(self.event("error", "a")["type"], "bad_request")
        self.outpaint("b", image=str(self.directory / "missing.png"))
        self.assertEqual(self.event("error", "b")["type"], "bad_request")
        self.assertEqual(FakeOutpainter.built, [])

    def test_errors_are_mapped_and_leave_no_pipeline_behind(self):
        FakeOutpainter.error = MemoryError()
        self.outpaint("a")
        events = self.finish("a")
        self.assertEqual(events[-1]["type"], "oom")
        self.assertIsNone(self.worker.outpainter)
        self.assertEqual(len(FakeOutpainter.closed), 1)
        FakeOutpainter.error = RuntimeError("secret prompt text")
        self.outpaint("b")
        last = self.finish("b")[-1]
        self.assertEqual(last["type"], "internal")
        self.assertNotIn("secret", last["message"])

    def test_a_pipeline_that_cannot_be_built_reports_the_error_and_holds_nothing(self):
        class Broken(FakeOutpainter):
            def __init__(self, *args):
                raise FileNotFoundError("weights gone")

        self.worker.outpainter_class = Broken
        self.outpaint("a")
        events = self.finish("a")
        self.assertEqual(events[-1]["type"], "model_missing")
        self.assertIsNone(self.worker.outpainter)


class QueueAndCancelTest(WorkerCase):
    def test_outpaint_is_queued_in_arrival_order_with_generate(self):
        gate = FakeOutpainter.gates[(outpaint.DEFAULT_PROMPT, 1)] = Event()
        self.outpaint("first")
        self.event("loading", "first")
        self.event("loaded", "first")
        self.event("started", "first")
        self.send("generate", "second", model="anima", quality=False, prompt="p", width=16, height=16, count=1, seed=1,
                  steps=1, output_dir=str(self.out))
        self.assertEqual(self.event("queued", "second")["position"], 1)
        self.outpaint("third")
        self.assertEqual(self.event("queued", "third")["position"], 2)
        self.outpaint("first")  # a job already has this id
        self.assertEqual(self.event("error", "first")["type"], "bad_request")
        gate.set()
        order = []
        while len(order) < 3:
            event = self.events.get(timeout=5)
            if event["event"] == "done":
                order.append(event["id"])
        self.assertEqual(order, ["first", "second", "third"])

    def test_cancel_stops_a_running_outpaint_after_its_step_and_writes_nothing(self):
        gate = FakeOutpainter.gates[(outpaint.DEFAULT_PROMPT, 2)] = Event()
        self.outpaint("a")
        for name in ("loading", "loaded", "started"):
            self.event(name, "a")
        self.assertEqual(self.event("progress", "a")["step"], 1)
        self.send("cancel", "c", target="a")
        gate.set()
        self.assertEqual(self.event("progress", "a")["step"], 2)
        self.event("cancelled", "a")
        self.assertFalse(self.out.exists())
        # The worker is free, and the loaded pipeline stays for the next job.
        self.outpaint("b")
        self.assertEqual(self.finish("b")[-1]["event"], "done")
        self.assertEqual(len(FakeOutpainter.built), 1)

    def test_cancel_removes_a_queued_outpaint(self):
        gate = FakeOutpainter.gates[(outpaint.DEFAULT_PROMPT, 1)] = Event()
        self.outpaint("running")
        for name in ("loading", "loaded", "started"):
            self.event(name, "running")
        self.outpaint("waits")
        self.event("queued", "waits")
        self.send("cancel", "c", target="waits")
        self.event("cancelled", "waits")
        gate.set()
        self.assertEqual(self.finish("running")[-1]["event"], "done")
        self.assertEqual(len(FakeOutpainter.built), 1)


class MemoryHoldsOneModelTest(WorkerCase):
    def generate(self, req_id):
        return self.send("generate", req_id, model="anima", quality=False, prompt="p", width=16, height=16, count=1,
                         seed=1, steps=1, output_dir=str(self.out))

    def test_outpaint_unloads_the_loaded_model_first_and_a_generate_unloads_the_pipeline(self):
        self.generate("g1")
        self.assertEqual(self.finish("g1")[-1]["event"], "done")
        self.assertEqual(self.backend.resident, "anima-turbo-q8")
        self.outpaint("o1")
        self.assertEqual(self.finish("o1")[-1]["event"], "done")
        self.assertIsNone(self.backend.resident)  # the backend's model was freed before the pipeline was built
        self.assertEqual(self.backend.calls[-1][0], "unload")
        self.assertIsNone(self.worker.loaded)
        self.assertIsNotNone(self.worker.outpainter)
        self.generate("g2")
        self.assertEqual(self.finish("g2")[-1]["event"], "done")
        self.assertIsNone(self.worker.outpainter)
        self.assertEqual(len(FakeOutpainter.closed), 1)
        self.assertEqual(self.backend.resident, "anima-turbo-q8")

    def test_unload_frees_the_pipeline(self):
        self.outpaint("o1")
        self.finish("o1")
        self.send("unload", "u")
        self.event("unloaded", "u")
        self.assertIsNone(self.worker.outpainter)
        self.assertEqual(len(FakeOutpainter.closed), 1)


class OutpaintLockTest(LockCase):
    def setUp(self):
        super().setUp()
        FakeOutpainter.built, FakeOutpainter.closed, FakeOutpainter.gates, FakeOutpainter.error = [], [], {}, None
        self.klein = fake_klein(self.directory / "klein")
        self.lora = self.directory / "lora.safetensors"
        self.lora.write_bytes(b"x")
        self.picture = input_picture(self.directory / "in.png")
        self.events = Queue()

    def start(self, lock):
        self.worker = Worker(FakeBackend(), self.events.put, now=lambda: CREATED, model_lock=lock,
                             outpainter=FakeOutpainter)
        self.thread = Thread(target=self.worker.run, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop)

    def stop(self):
        self.send("shutdown", "stop")
        self.thread.join(5)
        self.assertFalse(self.thread.is_alive())

    def send(self, cmd, req_id, **fields):
        return self.worker.receive(json.dumps(dict(cmd=cmd, id=req_id, **fields)))

    def outpaint(self, req_id):
        return self.send("outpaint", req_id, image=str(self.picture), output_dir=str(self.directory / "out"),
                         klein_dir=str(self.klein), lora_path=str(self.lora))

    def next(self, name, req_id):
        event = self.events.get(timeout=5)
        self.assertEqual((event["event"], event["id"]), (name, req_id), event)
        return event

    def test_a_job_waits_for_the_lock_and_builds_nothing_until_it_has_it(self):
        other = self.lock()
        other.try_acquire()
        self.start(self.lock(poll=0.02, notify_every=0.1))
        self.outpaint("a")
        self.assertEqual(self.next("waiting", "a")["seconds"], 0.0)
        self.assertEqual(FakeOutpainter.built, [])
        other.release()
        while True:
            event = self.events.get(timeout=5)
            if event["event"] != "waiting":
                break
        self.assertEqual((event["event"], event["id"]), ("resumed", "a"))
        self.next("loading", "a")
        while self.events.get(timeout=5)["event"] != "done":
            pass
        self.assertEqual(len(FakeOutpainter.built), 1)

    def test_cancel_ends_the_wait_with_nothing_built(self):
        other = self.lock()
        other.try_acquire()
        self.start(self.lock(poll=0.02, notify_every=30))
        self.outpaint("a")
        self.next("waiting", "a")
        self.send("cancel", "c", target="a")
        self.next("cancelled", "a")
        self.assertEqual(FakeOutpainter.built, [])

    def test_the_lock_is_held_while_the_pipeline_is_loaded_and_let_go_on_unload(self):
        other = self.lock()
        self.start(self.lock(poll=0.02))
        self.outpaint("a")
        while self.events.get(timeout=5)["event"] != "done":
            pass
        self.assertFalse(other.try_acquire())
        self.send("unload", "u")
        self.next("unloaded", "u")
        self.assertTrue(other.try_acquire())

    def test_a_missing_weights_part_does_not_wait_for_the_lock(self):
        other = self.lock()
        other.try_acquire()
        self.klein = self.directory / "no-klein"
        self.start(self.lock(poll=0.02))
        self.outpaint("a")
        self.assertEqual(self.next("error", "a")["type"], "model_missing")


class PresenceTest(unittest.TestCase):
    """The parts `status` and `download` cover: outpaint/klein, outpaint/lora and matte/anime-seg."""

    def setUp(self):
        self.engine = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.engine / "models").mkdir()

    def parts(self, lock_dir=None):
        found = presence.status(self.engine, lock_dir or presence.ENGINE_DIR)["models"]
        return {part["id"]: part for model in found for part in model["parts"]}

    def put(self, relative, size):
        path = self.engine / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * size)

    def test_without_the_files_each_part_is_missing_with_its_download_size(self):
        parts = self.parts()
        self.assertFalse(any(parts[p]["present"] for p in ("outpaint/klein", "outpaint/lora", "matte/anime-seg")))
        self.assertEqual(parts["outpaint/lora"]["download_bytes"], 76_039_072)
        self.assertEqual(parts["matte/anime-seg"]["download_bytes"], 176_069_933)
        self.assertGreater(parts["outpaint/klein"]["download_bytes"], 15_900_000_000)

    def test_the_lock_lists_the_files_with_their_sha256(self):
        lock = presence.read_lock(presence.ENGINE_DIR)
        matte = lock["matte-anime-seg"]["files"]["isnetis.onnx"]
        self.assertEqual((matte["size"], matte["sha256"]),
                         (176_069_933, "f15622d853e8260172812b657053460e20806f04b9e05147d49af7bed31a6e99"))
        klein = lock["outpaint-klein"]["files"]
        sizes = {file.dest.removeprefix("models/outpaint/klein/"): file.size
                 for file in presence.BY_ID["outpaint/klein"].files}
        self.assertEqual({name: entry["size"] for name, entry in klein.items()}, sizes)
        self.assertTrue(all(len(entry["sha256"]) == 64 for entry in klein.values()))
        self.assertEqual(lock["outpaint-lora"]["files"]["flux-outpaint-lora.safetensors"]["size"], 76_039_072)

    def test_a_part_is_present_when_all_its_files_have_their_sizes(self):
        self.put("models/matte/isnetis.onnx", 176_069_932)
        self.assertFalse(self.parts()["matte/anime-seg"]["present"])
        self.put("models/matte/isnetis.onnx", 176_069_933)
        found = self.parts()["matte/anime-seg"]
        self.assertTrue(found["present"])
        self.assertEqual(found["bytes"], 176_069_933)
        self.put("models/outpaint/lora/flux-outpaint-lora.safetensors", 76_039_072)
        self.assertTrue(self.parts()["outpaint/lora"]["present"])

    def test_klein_needs_every_file_and_a_linked_file_does_not_count(self):
        for file in presence.BY_ID["outpaint/klein"].files:
            if file.size < 1_000_000:  # the big ones would fill the disk: a stand-in size through the lock
                self.put(file.dest, file.size)
        self.assertFalse(self.parts()["outpaint/klein"]["present"])
        link_target = self.engine / "elsewhere.bin"
        link_target.write_bytes(b"x" * 76_039_072)
        (self.engine / "models/outpaint/lora").mkdir(parents=True)
        (self.engine / "models/outpaint/lora/flux-outpaint-lora.safetensors").symlink_to(link_target)
        self.assertFalse(self.parts()["outpaint/lora"]["present"])

    def test_a_small_lock_decides_the_expected_sizes_and_a_present_klein_is_what_the_worker_accepts(self):
        # A lock with tiny sizes stands in for the real one: the part is present, and the files are a klein folder.
        files = {file.dest.removeprefix("models/outpaint/klein/"): dict(size=2)
                 for file in presence.BY_ID["outpaint/klein"].files}
        lock_dir = self.engine / "lockdir"
        lock_dir.mkdir()
        (lock_dir / "versions.lock.json").write_text(json.dumps(dict(format=1, components={
            "outpaint-klein": dict(path="models/outpaint/klein", files=files)})))
        for name in files:
            self.put(f"models/outpaint/klein/{name}", 2)
        self.assertTrue(self.parts(lock_dir)["outpaint/klein"]["present"])
        # The files of the part make a folder the worker accepts when they are the real ones; stand-ins are not JSON.
        self.assertFalse(outpaint.is_valid_klein_dir(self.engine / "models/outpaint/klein"))
        self.assertTrue(outpaint.is_valid_klein_dir(fake_klein(self.engine / "real")))


if __name__ == "__main__":
    unittest.main()
