import io
import json
import sys
import tempfile
import unittest
import warnings
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from queue import Queue
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw
from PIL.PngImagePlugin import iTXt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aigc_engine.loras import BadLora, resolve_edit_lora
from aigc_engine.mflux_backend import MfluxBackend, ModelMissing
from aigc_engine.models import DEFAULT_NEGATIVE, model_variant
from worker import COMMANDS, BadRequest, Worker, parse_request, serve

CREATED = datetime.fromisoformat("2026-11-25T21:22:23+01:00")


class FakeBackend:
    def __init__(self):
        self.calls = []
        self.resident = None
        self.gates = {}
        self.nan_seeds = set()
        self.generate_error = None
        self.load_error = None
        self.last_args = None
        self.last_variant = None
        self.paint = None
        self.finer = None  # a Qwen drawing finer than the request: (colour, scale), as `qwen_edit.edit` hands it on

    def load(self, variant):
        if self.resident is not None:
            raise AssertionError("The old model is still loaded")
        if self.load_error:
            raise self.load_error
        self.resident = variant.version
        self.calls.append(("load", variant.version))

    def unload(self):
        self.calls.append(("unload", self.resident))
        self.resident = None

    def generate(self, variant, args, seed, progress, check_cancelled):
        self.last_args, self.last_variant = args, variant
        self.calls.append(("generate", args["prompt"], seed))
        if self.generate_error:
            raise self.generate_error
        steps = args["steps"] or 2
        for step in range(1, steps + 1):
            if (gate := self.gates.get((args["prompt"], step))) is not None and not gate.wait(5):
                raise AssertionError("The test did not release this step")
            progress(step, steps, 0.25)
            check_cancelled()
        image = Image.new("RGB", (args["width"], args["height"]))
        image.info["exif"] = b"upstream metadata"
        if self.paint:
            self.paint(image)
        if seed in self.nan_seeds:
            warnings.warn("invalid value encountered in cast", RuntimeWarning)
        let = None
        if (hold := args.get("_hold")) is not None:  # Local edit: as a model of four even steps lets its cells go
            from aigc_engine.local_edit import latent_weights, let_go

            let = let_go(latent_weights(hold.weights, hold.size[1] // 16, hold.size[0] // 16), (1.0, 0.75, 0.5, 0.25))
        drawn = None
        if self.finer:
            colour, scale = self.finer
            drawn = Image.new("RGB", (round(image.width * scale), round(image.height * scale)), colour)
        return SimpleNamespace(image=image, steps=steps, let_go=let, drawn=drawn,
                               guidance=(args.get("cfg") or 4.0) if variant.uses_cfg else 1.0,
                               negative_prompt=args.get("negative", DEFAULT_NEGATIVE))


class WorkerTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("aigc_engine.upscale.present", return_value=False))  # no real model in these tests
        self.enterContext(patch("worker.qwen_edit.present", return_value=False))
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.backend = FakeBackend()
        self.events = Queue()
        self.worker = Worker(self.backend, self.events.put, now=lambda: CREATED)
        self.thread = Thread(target=self.worker.run, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop_worker)

    def stop_worker(self):
        self.send("shutdown", "stop")
        for gate in self.backend.gates.values():
            gate.set()
        self.thread.join(5)
        self.assertFalse(self.thread.is_alive())

    def send(self, cmd, req_id, **kwargs):
        return self.worker.receive(json.dumps(dict(cmd=cmd, id=req_id, **kwargs)))

    def request(self, **overrides):
        args = dict(model="anima", quality=False, prompt="private prompt \u6a2a", width=16, height=16,
                    count=1, seed=42, steps=None, output_dir=str(self.directory))
        return {**args, **overrides}

    def generate(self, req_id, **overrides):
        return self.send("generate", req_id, **self.request(**overrides))

    def event(self, name, req_id):
        event = self.events.get(timeout=5)
        self.assertEqual((event["event"], event["id"]), (name, req_id), event)
        return event

    def begin(self, req_id):
        self.event("loading", req_id)
        self.event("loaded", req_id)
        return self.event("started", req_id)

    def test_request_parsing_and_rejected_requests(self):
        parsed = parse_request(dict(cmd="generate", id="a", **self.request(seed=None, steps=2, cfg=2.5)))
        self.assertEqual(parsed.id, "a")
        self.assertIsNone(parsed.args["seed"])
        with self.assertRaises(BadRequest):
            parse_request(dict(cmd="generate", id="a", **self.request(seed=True)))
        for line, event_id in [("{", None), ("[]", None), ('{"cmd":"unload","id":3}', None),
                               ('{"cmd":"secret command","id":"bad"}', "bad")]:
            self.assertTrue(self.worker.receive(line))
            event = self.event("error", event_id)
            self.assertEqual(event["type"], "bad_request")
            self.assertNotIn("secret command", event["message"])
        for invalid in (dict(quality=1), dict(cfg=float("nan")), dict(count=0), dict(width=True),
                        dict(steps=-1), dict(negative=1), dict(output_dir=""), dict(model=[])):
            self.generate("invalid", **invalid)
            self.assertEqual(self.event("error", "invalid")["type"], "bad_request")
        self.send("cancel", "cancel", target="unknown")
        self.assertEqual(self.event("error", "cancel")["type"], "bad_request")
        self.send("unload", "still-alive")
        self.event("unloaded", "still-alive")

    def reference_files(self, *, edit_format="ai-toolkit", **settings):
        directory = self.directory / "loras"
        directory.mkdir(exist_ok=True)
        self.enterContext(patch("aigc_engine.loras.LORA_DIR", directory))
        weights = directory / "edit.safetensors"
        weights.touch()
        weights.with_suffix(".json").write_text(json.dumps(dict(
            kind="edit", edit_format=edit_format, trigger="crown_anime2real, A2R", default_scale=0.95, **settings,
        )))
        image = self.directory / "example.png"
        Image.new("RGB", (48, 32), (15, 18, 29)).save(image)
        vision = self.directory / "vision.safetensors"
        self.enterContext(patch("worker.VISION_WEIGHTS", vision))
        return dict(path=str(image), edit_lora="edit"), vision

    def segment_model(self):
        model = self.directory / "sam3"
        model.mkdir(exist_ok=True)
        (model / "config.json").touch()
        return model

    def test_reference_validation_and_errors(self):
        reference, vision = self.reference_files()
        for overrides in (
            dict(reference=reference, model="anima"), dict(reference=None),
            dict(reference=dict(reference, path="relative.png")),
            dict(reference=dict(reference, path="/bad\0path")),
            dict(reference=dict(reference, edit_lora=5)),
            dict(reference=dict(reference, edit_lora="../edit")),
            dict(reference=dict(reference, extra=True)),
            dict(reference=dict(reference, edit_scale=-0.1)),
            dict(reference=dict(reference, edit_scale=2.5)),
            dict(reference=dict(reference, edit_scale="0.45")),
            dict(reference=dict(reference, edit_scale=True)),
            dict(reference=dict(reference, edit_scale=None)),
            dict(reference=dict(reference, edit_scale=float("inf"))),
            dict(reference=dict(reference, weights=[])),
            dict(reference=dict(reference, weights=[0])),
            dict(reference=dict(reference, weights=[1.2])),
            dict(reference=dict(reference, weights="0.3")),
            # A whole-outfit change is drawn by one model in one pass: the fields that named a part to hide or a base layer are gone.
            dict(reference=dict(reference, replace="clothes")),
            dict(reference=dict(reference, replace="clothes", keep=["wings"])),
            dict(reference=dict(reference, replace="clothes", base=True)),
            dict(start_image=reference["path"]),
            dict(reference=reference, start_image="relative.png"),
            dict(reference=reference, start_image=5),
            dict(paste_back=True),
            dict(reference=reference, paste_back="yes"),
            dict(reference=reference, start_image=reference["path"], paste_back=True),
            dict(redraw_from=2),
            dict(reference=reference, redraw_from=0),
            dict(reference=reference, redraw_from=1.5),
            dict(reference=reference, redraw_from=2, start_image=reference["path"]),
            dict(reference=reference, paste_back=reference["path"]),
            dict(reference=reference, paste_people=reference["path"]),
            dict(reference=reference, paste_back=True, paste_people="relative.png"),
            dict(reference=reference, paste_follow=True),
            dict(reference=reference, paste_back=True, paste_follow="yes"),
            dict(reference=reference, paste_back=True, paste_follow=True, paste_people=reference["path"]),
            dict(reference=reference, paste_back=True, paste_follow=True, edit_model="qwen"),
            dict(full_size=True),
            dict(let_go=True, edit_model="qwen"),
            dict(reference=reference, let_go=True),
            dict(reference=reference, let_go=True, edit_model="qwen", width=320, height=320),
            dict(reference=reference, let_go=True, edit_model="qwen", width=4096, height=1024),
            dict(reference=reference, let_go=True, edit_model="qwen", width=1024, height=None),
            dict(reference=reference, let_go=False, edit_model="qwen", width=704, height=704),
            dict(reference=reference, let_go="relative.png", edit_model="qwen", width=704, height=704),
            dict(reference=reference, let_go=True, edit_model="qwen", width=704, height=704, paste_back=True),
            dict(reference=reference, let_go=True, edit_model="qwen", width=704, height=704, full_size=True),
            dict(reference=reference, full_size="yes"),
            dict(reference=reference, full_size=True, paste_back=True),
            dict(reference=reference, image_strength=-1),
            dict(reference=reference, shift=0),
        ):
            self.generate("invalid", **dict(dict(model="moss"), **overrides))
            self.assertEqual(self.event("error", "invalid")["type"], "bad_request")
        self.send("load", "invalid", model="moss", quality=False, reference=reference)
        self.assertEqual(self.event("error", "invalid")["type"], "bad_request")

        path = self.directory / "unreadable.png"
        for content in (None, b"corrupt PNG"):
            if content:
                path.write_bytes(content)
            self.generate("unreadable", model="moss", reference=dict(reference, path=str(path)))
            self.assertEqual(self.event("error", "unreadable")["type"], "bad_request")
        (self.directory / "loras/style.safetensors").touch()
        for wrong_lora in ("style", "unknown"):
            self.generate("bad_lora", model="moss", reference=dict(reference, edit_lora=wrong_lora))
            self.assertEqual(self.event("error", "bad_lora")["type"], "bad_lora")
        self.generate("vision", model="moss", reference=reference)
        self.assertEqual(self.event("error", "vision")["type"], "model_missing")
        self.assertFalse(vision.exists())
        self.assertEqual(self.backend.calls, [])

    def test_reference_defaults_trigger_and_metadata(self):
        reference, vision = self.reference_files(steps=3, cfg=3.2, shift=5.0)
        vision.touch()
        self.generate("edit", model="moss", reference=reference, prompt="Make it a photo", negative="ignored",
                      width=None, height=None, loras=[dict(name="tone", scale=0.8)])
        self.begin("edit")
        for _ in range(3):
            self.event("progress", "edit")
        event = self.event("image", "edit")
        self.event("done", "edit")
        self.assertEqual(self.backend.last_args["_edit"].shift, 5.0)
        self.assertEqual(self.backend.last_args["_edit"].image_strength, 1.0)
        self.assertIsNone(self.backend.last_variant.lora)
        self.assertEqual(self.backend.last_variant.edit_lora.default_scale, 0.95)
        self.assertEqual(self.backend.last_variant.loras, (("tone", 0.8),))
        self.assertEqual((event["width"], event["height"]), (1248, 832))
        reference_info = dict(file="example.png", sha256=sha256(Path(reference["path"]).read_bytes()).hexdigest())
        self.assertEqual(event["reference"], reference_info)
        self.assertEqual(event["edit_lora"], "edit")
        with Image.open(event["path"]) as image:
            metadata = json.loads(image.info["aigc"])
        self.assertEqual(metadata["reference"], reference_info)
        self.assertEqual(metadata["edit_lora"], "edit")
        self.assertEqual(metadata["prompt"], "crown_anime2real, A2R. Make it a photo")
        self.assertEqual(metadata["negative"], "")
        self.assertEqual(metadata["cfg"], 3.2)
        self.assertEqual(metadata["loras"], [dict(name="tone", scale=0.8)])

    def test_an_inpaint_is_drawn_by_plain_moss_without_the_edit_lora_or_paste_back(self):
        # Redraw selection: the region is drawn anew by the words; neither the edit LoRA, its trigger nor the vision weights.
        reference, _ = self.reference_files(steps=3, cfg=3.2, shift=5.0)
        mask = self.directory / "region.png"
        region = Image.new("L", (48, 32), 0)
        region.paste(255, (10, 10, 20, 20))
        region.save(mask)
        self.generate("inpaint", model="moss", reference=reference, inpaint=str(mask), prompt="a long red slip dress",
                      width=None, height=None, loras=[dict(name="tone", scale=0.8)])
        self.begin("inpaint")
        self.assertEqual(self.event("progress", "inpaint")["steps"], 2)
        self.event("progress", "inpaint")
        event = self.event("image", "inpaint")
        self.event("done", "inpaint")
        self.assertIsNone(self.backend.last_variant.edit_lora)
        self.assertEqual(self.backend.last_variant.lora, "turbo4")
        self.assertEqual(self.backend.last_variant.loras, (("tone", 0.8),))
        self.assertEqual(self.backend.last_args["prompt"], "a long red slip dress")
        self.assertIsNone(self.backend.last_args["steps"])
        (drawn, words), = self.backend.last_args["_inpaint"]
        self.assertEqual(drawn.getbbox(), (10, 10, 20, 20))
        self.assertIsNone(words)
        self.assertTrue(event["inpaint"])
        self.assertNotIn("edit_lora", event)
        self.assertNotIn("paste_back", event)
        self.assertEqual(event["reference"]["file"], "example.png")

        Image.new("L", (48, 32), 0).save(mask)
        self.generate("empty", model="moss", reference=reference, inpaint=str(mask))
        self.assertEqual(self.event("error", "empty")["type"], "bad_request")
        for overrides in (dict(inpaint="relative.png"), dict(inpaint=str(mask), paste_back=True),
                          dict(inpaint=str(mask), redraw_from=2), dict(inpaint=str(mask), start_image=str(mask))):
            self.generate("invalid", model="moss", reference=reference, **overrides)
            self.assertEqual(self.event("error", "invalid")["type"], "bad_request")
        self.generate("invalid", model="moss", inpaint=str(mask))
        self.assertEqual(self.event("error", "invalid")["type"], "bad_request")

    def test_several_regions_are_each_drawn_anew_by_their_own_words(self):
        # Marker edits with redraw: each pin's region and what is to be there, one after another.
        reference, _ = self.reference_files(steps=3, cfg=3.2, shift=5.0)
        masks = []
        for k, box in enumerate(((2, 2, 12, 12), (30, 16, 44, 28))):
            region = Image.new("L", (48, 32), 0)
            region.paste(255, box)
            region.save(self.directory / f"region{k}.png")
            masks.append(str(self.directory / f"region{k}.png"))
        self.generate("pins", model="moss", reference=reference, width=None, height=None, prompt="smooth skin; a gold necklace",
                      inpaint=[dict(mask=masks[0], prompt="smooth skin"), dict(mask=masks[1], prompt="a gold necklace")])
        self.begin("pins")
        self.event("progress", "pins")
        self.event("progress", "pins")
        event = self.event("image", "pins")
        self.event("done", "pins")
        self.assertEqual([(m.getbbox(), w) for m, w in self.backend.last_args["_inpaint"]],
                         [((2, 2, 12, 12), "smooth skin"), ((30, 16, 44, 28), "a gold necklace")])
        self.assertEqual(event["regions"], 2)
        for bad in ([], [dict(mask=masks[0])], [dict(mask="region.png", prompt="x")], [dict(mask=masks[0], prompt=" ")]):
            self.generate("bad", model="moss", reference=reference, width=None, height=None, prompt="x", inpaint=bad)
            self.assertEqual(self.event("error", "bad")["type"], "bad_request")

    def test_a_local_edit_is_drawn_in_the_box_around_its_region_by_the_edit_model(self):
        # Local edit: the edit model (MOSS's LoRA or Qwen) is given the box around the region and draws that; the engine
        # puts it back through the band around the region and nothing is pasted back by a change mask.
        reference, vision = self.reference_files(steps=3, cfg=3.2, shift=5.0)
        vision.touch()
        mask = self.directory / "region.png"
        region = Image.new("L", (48, 32), 0)
        region.paste(255, (20, 12, 28, 20))
        region.save(mask)
        self.backend.paint = lambda image: image.paste((250, 30, 30), (0, 0, image.width, image.height))

        class Faces:  # one face, right of the region
            face = None

            def mask(self, image, phrase):
                return Image.new("L", image.size, 0)

            def instances(self, image, phrase):
                found = Image.new("L", image.size, 0)
                if phrase == "face" and self.face:
                    found.paste(255, self.face)
                return [found] if self.face else []

        faces = Faces()
        self.enterContext(patch("worker.SEGMENT_MODEL", self.segment_model()))
        self.enterContext(patch("aigc_engine.segment.Segmenter", lambda _: faces))
        from aigc_engine import local_edit

        planned = self.enterContext(patch("aigc_engine.local_edit.plan", wraps=local_edit.plan))
        for name, extra, multiple in (("local", {}, 16), ("qwen", dict(edit_model="qwen"), 32)):
            self.generate(name, model="moss", reference=reference, local=str(mask), prompt="add a necklace", width=64,
                          height=64, **extra)
            self.begin(name)
            while (event := self.events.get(timeout=5))["event"] == "progress":
                pass
            self.assertEqual((event["event"], event["id"]), ("image", name), event)
            self.event("done", name)
            args = self.backend.last_args
            hold = args["_hold"]
            self.assertEqual(hold.box, (0, 0, 48, 32))  # so small a picture is its own surroundings
            self.assertEqual((args["width"], args["height"]), hold.size)  # the box's size, not the request's
            self.assertEqual((hold.size[0] % multiple, hold.size[1] % multiple), (0, 0))
            # A selection's box is drawn whole by any of them; Qwen alone is eased back towards its cut edges.
            self.assertEqual((planned.call_args.kwargs["carry"], planned.call_args.kwargs["ease"]),
                             (True, name == "qwen"))
            self.assertEqual(args["_edit"].reference.image.size, (48, 32) if extra else hold.size)
            if extra:
                self.assertEqual(event["edit_model"], name)
                self.assertEqual(event["version"], "qwen-image-2.1-turbo-q8")
            self.assertTrue(event["local"])
            self.assertNotIn("paste_back", event)
            self.assertEqual(event["reference"]["file"], "example.png")
            self.assertEqual((event["width"], event["height"]), (48, 32))
            with Image.open(event["path"]) as image:
                # So small a picture is all one box with no cut edge: drawn up to its corners.
                self.assertEqual(image.getpixel((24, 16)), (250, 30, 30))
                self.assertEqual(image.getpixel((2, 2)), (250, 30, 30))
                self.assertEqual(image.getpixel((45, 29)), (250, 30, 30))
            self.assertFalse(list(self.directory.glob("*.whole.png")))
        self.assertEqual(self.backend.last_variant.base, "qwen-image-2.1-turbo")
        self.assertEqual(args["prompt"], "add a necklace")
        self.assertEqual(event["edit_model"], "qwen")
        # A face the region does not point at is never drawn: it keeps the picture's own pixels.
        faces.face = (30, 10, 40, 22)
        self.generate("face", model="moss", reference=reference, local=str(mask), width=64, height=64)
        self.begin("face")
        while (event := self.events.get(timeout=5))["event"] == "progress":
            pass
        self.assertEqual((event["event"], event["id"]), ("image", "face"), event)
        self.event("done", "face")
        with Image.open(event["path"]) as image:
            self.assertEqual(image.getpixel((24, 16)), (250, 30, 30))
            self.assertEqual(image.getpixel((32, 16)), (15, 18, 29))
        with patch("worker.SEGMENT_MODEL", self.directory / "none"):
            self.generate("missing", model="moss", reference=reference, local=str(mask))
            self.assertEqual(self.event("error", "missing")["type"], "model_missing")
        Image.new("L", (48, 32), 0).save(mask)
        self.generate("empty", model="moss", reference=reference, local=str(mask))
        error = self.event("error", "empty")
        self.assertEqual((error["type"], error["message"]), ("bad_request", "The local region is empty."))
        for overrides in (dict(local="relative.png"), dict(local=str(mask), paste_back=True),
                          dict(local=str(mask), inpaint=str(mask)), dict(local=str(mask), redraw_from=2),
                          dict(local=str(mask), refine=[])):
            self.generate("invalid", model="moss", reference=reference, **overrides)
            self.assertEqual(self.event("error", "invalid")["type"], "bad_request")
        self.generate("invalid", model="moss", local=str(mask))
        self.assertEqual(self.event("error", "invalid")["type"], "bad_request")
        Image.new("L", (48, 32), 255).save(mask)
        self.worker.segmenter = Faces()
        with patch("aigc_engine.local_edit.plan", side_effect=ValueError("The region is too small to draw.")):
            self.generate("too-small", model="moss", reference=reference, local=str(mask))
            self.assertEqual(self.event("error", "too-small")["type"], "bad_request")

    def test_several_regions_each_with_its_own_words_are_drawn_one_after_another_into_one_picture(self):
        # Markers: each pin's region is drawn by its own sentence, the next one on the picture the one before left.
        reference, vision = self.reference_files(steps=3, cfg=3.2, shift=5.0)
        vision.touch()
        masks = []
        for name, box in (("a", (4, 4, 12, 12)), ("b", (34, 18, 42, 26))):
            region = Image.new("L", (48, 32), 0)
            region.paste(255, box)
            region.save(self.directory / f"{name}.png")
            masks.append(str(self.directory / f"{name}.png"))
        given = []

        def paint(image):
            given.append(self.backend.last_args["_edit"].reference.image.copy())
            image.paste((250, 30, 30) if len(given) == 1 else (30, 30, 250), (0, 0, image.width, image.height))

        class Nothing:
            def mask(self, image, phrase):
                return Image.new("L", image.size, 0)

            def instances(self, image, phrase):
                return []

        self.backend.paint = paint
        self.enterContext(patch("worker.SEGMENT_MODEL", self.segment_model()))
        self.worker.segmenter = Nothing()
        self.generate("pins", model="moss", reference=reference, prompt="two places", width=64, height=64,
                      local=[dict(mask=masks[0], prompt="add a necklace"), dict(mask=masks[1], prompt="add a red heart")])
        self.begin("pins")
        steps = []
        while (event := self.events.get(timeout=5))["event"] == "progress":
            steps.append((event["step"], event["steps"], event["part"], event["parts"]))
        self.assertEqual(steps, [(1, 6, 1, 2), (2, 6, 1, 2), (3, 6, 1, 2), (4, 6, 2, 2), (5, 6, 2, 2), (6, 6, 2, 2)])
        self.assertEqual((event["event"], event["id"]), ("image", "pins"), event)
        self.event("done", "pins")
        self.assertEqual([call[1] for call in self.backend.calls if call[0] == "generate"],
                         ["crown_anime2real, A2R. add a necklace", "crown_anime2real, A2R. add a red heart"])
        self.assertEqual((event["local"], event["regions"]), (True, 2))
        with Image.open(event["path"]) as image:
            # So small a picture is each region's whole box: the second drawing is over all of the first.
            self.assertEqual(image.getpixel((8, 8)), (30, 30, 250))
            self.assertEqual(image.getpixel((38, 22)), (30, 30, 250))
        # The second was drawn on the picture with the first already in it.
        first, second = given
        at = (round(8 * second.width / 48), round(8 * second.height / 32))
        self.assertEqual(first.getpixel(at), (15, 18, 29))
        self.assertEqual(second.getpixel(at), (250, 30, 30))
        one = dict(mask=masks[0], prompt="add a necklace")
        for wrong in ([], [dict(one, prompt=" ")], [dict(one, mask="relative.png")], [dict(one, extra=1)], [one] * 9,
                      [masks[0]]):
            self.generate("invalid", model="moss", reference=reference, local=wrong)
            self.assertEqual(self.event("error", "invalid")["type"], "bad_request")

    def test_an_edit_of_people_draws_only_them_and_keeps_their_faces_when_asked(self):
        # Clothes change, the body sliders, one person only: the people are found before the edit is drawn, only they are drawn (with
        # their faces, glasses and hair kept when asked), and nothing is pasted back by a change mask.
        reference, vision = self.reference_files(steps=3, cfg=3.2, shift=5.0)
        vision.touch()

        class Parts:
            phrases = []

            def mask(self, image, phrase):
                self.phrases.append(phrase)
                found = Image.new("L", image.size, 0)
                box = dict(person=(12, 2, 36, 32), face=(20, 4, 28, 12), clothes=(12, 16, 36, 32)).get(phrase)
                if box:
                    found.paste(255, box)
                return found

            def instances(self, image, phrase):
                return [self.mask(image, phrase)]

        self.enterContext(patch("worker.SEGMENT_MODEL", self.segment_model()))
        self.enterContext(patch("aigc_engine.segment.Segmenter", lambda _: Parts()))
        self.backend.paint = lambda image: image.paste((250, 30, 30), (0, 0, image.width, image.height))
        picked = self.directory / "picked.png"
        Image.new("L", (48, 32), 0).save(picked)
        for name, extra in (("people", dict(people=True, keep_faces=True, loras=[dict(name="tone", scale=0.8)])),
                            ("qwen", dict(people=True, keep_faces=True, edit_model="qwen")),
                            ("whole", dict(people=True, redraw_from=2))):
            Parts.phrases.clear()
            self.generate(name, model="moss", reference=reference, prompt="change her clothes into a red dress", width=64, height=64,
                          **extra)
            self.begin(name)
            while (event := self.events.get(timeout=5))["event"] == "progress":
                pass
            self.assertEqual((event["event"], event["id"]), ("image", name), event)
            self.event("done", name)
            hold = self.backend.last_args["_hold"]
            kept = name != "whole"
            self.assertEqual(Parts.phrases, ["face", "glasses", "hair", "clothes", "hair ornament", "headwear", "person"] if kept
                             else ["person"])
            self.assertEqual(hold.keep is not None, kept)
            # What the edit is of is the people themselves; the room drawn around them is not.
            core = np.asarray(hold.core.resize((48, 32))) > 127
            self.assertTrue(core[24, 24] and not core[24, 8 if kept else 2])
            self.assertEqual((event["people"], event["keep_faces"]), (True, kept))
            self.assertNotIn("local", event)
            self.assertNotIn("paste_back", event)
            with Image.open(event["path"]) as image:
                self.assertEqual(image.getpixel((24, 24)), (250, 30, 30))  # the clothes
                self.assertEqual(image.getpixel((24, 8)), (15, 18, 29) if kept else (250, 30, 30))  # the face
            self.assertFalse(list(self.directory.glob("*.whole.png")))
        self.assertEqual(self.backend.last_args["_edit"].redraw_from, 2)
        # Height: the band a person made shorter left bare is drawn with them.
        bare = self.directory / "bare.png"
        band = Image.new("L", (48, 32), 0)
        band.paste(255, (0, 0, 6, 32))
        band.save(bare)
        self.worker.segmenter = Parts()
        self.generate("also", model="moss", reference=reference, people=True, also=str(bare))
        while (event := self.events.get(timeout=5))["event"] in ("started", "progress"):
            pass
        self.assertEqual((event["event"], event["id"]), ("image", "also"), event)
        self.event("done", "also")
        with Image.open(event["path"]) as image:
            self.assertEqual(image.getpixel((2, 16)), (250, 30, 30))
        self.worker.segmenter = Parts()
        self.generate("nobody", model="moss", reference=reference, people=str(picked))
        error = self.event("error", "nobody")
        self.assertEqual((error["type"], error["message"]), ("bad_request", "No person was found."))
        for overrides in (dict(people="relative.png"), dict(people=False), dict(people=True, paste_back=True),
                          dict(people=True, local=str(picked)), dict(people=True, inpaint=str(picked)),
                          dict(people=True, keep_faces=1), dict(keep_faces=True),
                          dict(people=True, also="relative.png"), dict(also=str(picked)),
                          dict(people=True, edit_model="qwen", redraw_from=2)):
            self.generate("invalid", model="moss", reference=reference, **overrides)
            self.assertEqual(self.event("error", "invalid")["type"], "bad_request")
        self.generate("invalid", model="moss", people=True)
        self.assertEqual(self.event("error", "invalid")["type"], "bad_request")
        with patch("worker.SEGMENT_MODEL", self.directory / "none"):
            self.generate("missing", model="moss", reference=reference, people=True)
            self.assertEqual(self.event("error", "missing")["type"], "model_missing")

    def test_an_edit_by_words_keeps_what_of_the_head_the_words_do_not_ask_to_change(self):
        # "Change into a red dress, keep the hair ornament": the instruction is read before anything is drawn (the edit model's Qwen3-VL), and the
        # face and the hair with what is worn in it each stay the original's unless it asks to change them.
        reference, vision = self.reference_files(steps=3, cfg=3.2, shift=5.0)
        vision.touch()
        still = Image.new("RGB", (256, 256), (15, 18, 29))
        still.paste((90, 60, 40), (224, 0, 256, 256))  # not a flat ground: a photo, not a character portrait
        still.save(reference["path"])

        class Parts:
            phrases = []
            boxes = {"person": (84, 10, 172, 256), "face": (100, 40, 156, 100), "hair": (96, 20, 160, 40),
                     "clothes": (84, 130, 172, 256), "hair ornament": (160, 12, 176, 36)}
            moved = {}  # the parts as the edit shows them, when not where they were

            def mask(self, image, phrase):
                self.phrases.append(phrase)
                found = Image.new("L", image.size, 0)
                drawn = image.convert("RGB").getpixel((round(168 * image.width / 256), round(24 * image.width / 256)))[0] > 200
                box = (self.moved if drawn and self.moved else self.boxes).get(phrase)
                if box:
                    found.paste(255, tuple(round(v * image.width / 256) for v in box))
                return found

            def instances(self, image, phrase):
                return [self.mask(image, phrase)]

        self.enterContext(patch("worker.SEGMENT_MODEL", self.segment_model()))
        self.enterContext(patch("aigc_engine.segment.Segmenter", lambda _: Parts()))
        self.enterContext(patch("worker.qwen_edit.present", return_value=True))
        asked, reply = [], ['{"face": false, "hair": false, "whole": false}']

        def ask(path, question, max_tokens):
            asked.append((path, question, max_tokens))
            return reply[0]

        self.enterContext(patch("worker.qwen_edit.ask", ask))
        self.backend.paint = lambda image: image.paste((250, 30, 30), (0, 0, image.width, image.height))

        def edit(name, **extra):
            Parts.phrases.clear()
            self.generate(name, model="moss", reference=reference, prompt="change into a red dress, keep the hair ornament", width=256, height=256,
                          **extra)
            while (event := self.events.get(timeout=5))["event"] in ("loading", "loaded", "started", "progress"):
                pass
            self.assertEqual((event["event"], event["id"]), ("image", name), event)
            self.event("done", name)
            with Image.open(event["path"]) as image:
                return event, image.copy()

        clothes, face, hair, pin = (128, 200), (128, 70), (128, 30), (168, 24)
        original, red = (15, 18, 29), (250, 30, 30)
        # An edit of people.
        event, image = edit("people", people=True, keep_faces=False)
        self.assertEqual(asked[0][0], reference["path"])
        self.assertIn('"change into a red dress, keep the hair ornament"', asked[0][1])
        self.assertEqual(event["head_kept"], ["face", "hair"])
        self.assertEqual(Parts.phrases, ["face", "glasses", "hair", "clothes", "hair ornament", "headwear", "person"])
        self.assertEqual([image.getpixel(at) for at in (clothes, face, hair, pin)], [red, original, original, original])
        reply[0] = '{"face": true, "hair": false, "whole": false}'  # "make her smile"
        event, image = edit("smile", people=True, keep_faces=False)
        self.assertEqual(event["head_kept"], ["hair"])
        self.assertEqual([image.getpixel(at) for at in (clothes, face, hair, pin)], [red, red, original, original])
        reply[0] = "not sure"  # a reply that cannot be read keeps nothing
        event, image = edit("unread", people=True, keep_faces=False)
        self.assertNotIn("head_kept", event)
        self.assertEqual(Parts.phrases, ["person"])
        self.assertEqual([image.getpixel(at) for at in (clothes, face, pin)], [red, red, red])
        # An edit of the whole picture: the head is never taken from the edit, changed there or not.
        reply[0] = '{"face": false, "hair": false, "whole": false}'

        def paint(image):  # the person drawn again, the pin with them
            for box in ((84, 10, 172, 256), (160, 12, 176, 36)):
                image.paste((250, 30, 30), tuple(round(v * image.width / 256) for v in box))
        self.backend.paint = lambda image: (image.paste(still.resize(image.size)), paint(image))
        event, image = edit("whole", paste_back=True, edit_model="qwen")
        self.assertEqual(event["head_kept"], ["face", "hair"])
        self.assertEqual([image.getpixel(at) for at in (clothes, face, hair, pin)], [red, original, original, original])
        event, image = edit("moss", paste_back=True)
        self.assertEqual([image.getpixel(at) for at in (face, hair, pin)], [original, original, original])
        # A head the edit drew somewhere else is not held to where it was.
        Parts.moved = {"person": (84, 10, 172, 256), "face": (20, 150, 76, 210)}
        event, image = edit("posed", paste_back=True)
        self.assertEqual(image.getpixel(pin), red)
        self.assertNotIn("head_kept", event)
        Parts.moved = {}
        # A larger original, as a photo is: the head keeps the original's own resolution.
        still.resize((512, 512), Image.NEAREST).save(reference["path"])
        event, image = edit("large", paste_back=True, edit_model="qwen")
        self.assertEqual(image.size, (512, 512))
        self.assertEqual([image.getpixel((2 * x, 2 * y)) for x, y in (clothes, face, hair, pin)],
                         [red, original, original, original])
        with Image.open(event["paste_back"]["whole_path"]) as whole:
            self.assertNotIn("head_kept", json.loads(whole.info["aigc"]))
        still.save(reference["path"])
        # A close portrait: the head is all there is of the person, so nothing of it can be kept.
        Parts.boxes = dict(Parts.boxes, person=(100, 20, 156, 100), clothes=None)
        event, image = edit("portrait", people=True, keep_faces=False)
        self.assertNotIn("head_kept", event)
        self.assertEqual(image.getpixel(face), red)
        Parts.boxes = dict(Parts.boxes, person=(84, 10, 172, 256), clothes=(84, 130, 172, 256))
        # Without the edit model's reader nothing is asked, and nothing is kept, as before.
        count = len(asked)
        with patch("worker.qwen_edit.present", return_value=False):
            event, image = edit("unasked", people=True, keep_faces=False)
        self.assertEqual((len(asked), Parts.phrases), (count, ["person"]))
        self.assertNotIn("head_kept", event)
        # Sliders alone (`keep_faces` true) ask nothing either.
        edit("sliders", people=True, keep_faces=True)
        self.assertEqual(len(asked), count)

    def test_a_qwen_edit_takes_neither_the_edit_lora_nor_the_vision_weights_and_is_pasted_back(self):
        reference, _ = self.reference_files(steps=3, cfg=3.2, shift=5.0)
        self.enterContext(patch("worker.SEGMENT_MODEL", self.directory / "none"))
        self.generate("qwen", model="moss", reference=reference, edit_model="qwen", prompt="change her clothes into a red dress",
                      width=None, height=None, paste_back=True)
        self.begin("qwen")
        self.assertEqual(self.event("progress", "qwen")["steps"], 2)
        self.event("progress", "qwen")
        event = self.event("image", "qwen")
        self.event("done", "qwen")
        self.assertEqual(self.backend.last_variant.base, "qwen-image-2.1-turbo")
        self.assertEqual(self.backend.last_variant.model, "moss")
        self.assertIsNone(self.backend.last_variant.edit_lora)
        self.assertEqual(self.backend.last_args["prompt"], "change her clothes into a red dress")
        self.assertIsNone(self.backend.last_args["steps"])
        self.assertEqual(event["edit_model"], "qwen")
        self.assertNotIn("edit_lora", event)
        self.assertIn("paste_back", event)
        self.assertEqual(event["reference"]["file"], "example.png")
        # Qwen redraws everything: only the people, as found in the original and in the edit, are taken from it.
        class Halves:
            phrases = []
            face = False

            def mask(self, image, phrase):
                self.phrases.append(phrase)
                mask = Image.new("L", image.size, 0)
                if phrase == "person" or (phrase == "face" and self.face):
                    mask.paste(255, (0, 0, image.width // 4, image.height))
                return mask

        self.enterContext(patch("worker.SEGMENT_MODEL", self.segment_model()))
        self.worker.segmenter = Halves()
        self.backend.paint = lambda image: image.paste((250, 30, 30), (0, 0, image.width, image.height))
        self.generate("people", model="moss", reference=reference, edit_model="qwen", width=None, height=None,
                      paste_back=True)
        self.event("started", "people")
        self.event("progress", "people")
        self.event("progress", "people")
        event = self.event("image", "people")
        self.event("done", "people")
        self.assertEqual(self.worker.segmenter.phrases[:1], ["person"])
        self.assertIn("face", self.worker.segmenter.phrases)
        self.assertFalse(event["paste_back"]["whole"])
        with Image.open(event["path"]) as image:
            w, h = image.size
            self.assertGreater(image.getpixel((2, h // 2))[0], 200)
            self.assertEqual(image.getpixel((w - 3, h // 2)), (15, 18, 29))
        # A Qwen drawing finer than the request (`result.drawn`) is what is pasted back, scaled once onto the original; the
        # whole picture saved for the app stays at the request's size.
        self.backend.paint = lambda image: image.paste((250, 30, 30), (0, 0, image.width, image.height))
        self.backend.finer = ((30, 30, 250), 1.25)
        self.generate("finer", model="moss", reference=reference, edit_model="qwen", width=None, height=None,
                      paste_back=True)
        for name in ("started", "progress", "progress"):
            self.event(name, "finer")
        event = self.event("image", "finer")
        self.event("done", "finer")
        self.backend.finer = None
        with Image.open(event["path"]) as image:
            w, h = image.size
            self.assertGreater(image.getpixel((2, h // 2))[2], 200, "the finer drawing is what is pasted")
            self.assertEqual(image.getpixel((w - 3, h // 2)), (15, 18, 29))
        with Image.open(event["paste_back"]["whole_path"]) as whole:
            self.assertEqual(whole.size, (self.backend.last_args["width"], self.backend.last_args["height"]))
            self.assertGreater(whole.getpixel((2, 2))[0], 200, "the drawing at the request's size")
        self.backend.paint = lambda image: image.paste((250, 30, 30), (0, 0, image.width, image.height))
        # A person drawn only a little differently (a plain dress over a dark flowered shirt) is still taken whole.
        self.backend.paint = lambda image: image.paste((22, 24, 36), (0, 0, image.width // 4, image.height))
        self.generate("close", model="moss", reference=reference, edit_model="qwen", width=None, height=None,
                      paste_back=True)
        for name in ("started", "progress", "progress"):
            self.event(name, "close")
        event = self.event("image", "close")
        self.event("done", "close")
        with Image.open(event["path"]) as image:
            self.assertEqual(image.getpixel((2, image.height // 2)), (22, 24, 36))
        # A face (here all of the person) drawn only a little differently keeps the original's pixels.
        self.worker.segmenter.face = True
        self.generate("face", model="moss", reference=reference, edit_model="qwen", width=None, height=None,
                      paste_back=True)
        for name in ("started", "progress", "progress"):
            self.event(name, "face")
        event = self.event("image", "face")
        self.event("done", "face")
        with Image.open(event["path"]) as image:
            self.assertEqual(image.getpixel((2, image.height // 2)), (15, 18, 29))
        self.worker.segmenter.face = False
        # The people the user corrected stand for those found: here on the right, where none was found.
        people = self.directory / "people.png"
        with Image.open(reference["path"]) as image:
            corrected = Image.new("L", image.size, 0)
            corrected.paste(255, (image.width * 3 // 4, 0, image.width, image.height))
        corrected.save(people)
        self.backend.paint = lambda image: image.paste((250, 30, 30), (0, 0, image.width, image.height))
        self.generate("corrected", model="moss", reference=reference, edit_model="qwen", width=None, height=None,
                      paste_back=True, paste_people=str(people))
        for name in ("started", "progress", "progress"):
            self.event(name, "corrected")
        event = self.event("image", "corrected")
        self.event("done", "corrected")
        with Image.open(event["path"]) as image:
            w, h = image.size
            self.assertGreater(image.getpixel((w - 3, h // 2))[0], 200)
            self.assertEqual(image.getpixel((2, h // 2)), (15, 18, 29))
        # Those people alone are drawn, in a box around them, at the model's megapixel; pasted back at full size.
        self.assertNotEqual(self.backend.last_args["reference"]["path"], reference["path"])
        self.assertEqual((event["width"], event["height"]), (w, h))
        with Image.open(event["path"]) as image:
            self.assertEqual(image.getpixel((29, h // 2)), (15, 18, 29))  # in the box, beside those people
        self.generate("invalid", model="moss", reference=reference, paste_people=str(people))
        self.assertEqual(self.event("error", "invalid")["type"], "bad_request")
        for overrides in (dict(edit_model="flux"), dict(edit_model="qwen", loras=[dict(name="tone", scale=1)]),
                          dict(edit_model="qwen", redraw_from=2), dict(edit_model="qwen", inpaint=reference["path"]),
                          dict(edit_model="qwen", steps=1), dict(edit_model="qwen", steps=0)):
            self.generate("invalid", model="moss", reference=reference, **overrides)
            error = self.event("error", "invalid")
            self.assertEqual(error["type"], "bad_request")
            if "steps" in overrides:
                self.assertEqual(error["message"], "Expected at least 2 steps for edit_model qwen.")
        self.generate("invalid", model="moss", edit_model="qwen")
        self.assertEqual(self.event("error", "invalid")["type"], "bad_request")

    def test_reference_zones_and_outfit_are_for_a_whole_moss_edit_only(self):
        reference, _ = self.reference_files(steps=3, cfg=3.2, shift=5.0)
        mask = self.directory / "mask.png"
        Image.new("L", (16, 16), 255).save(mask)
        zones = dict(hidden=str(mask))
        bad = (
            dict(reference=dict(reference, zones=zones), edit_model="qwen"),
            dict(reference=dict(reference, zones=zones), local=str(mask)),
            dict(reference=dict(reference, zones=zones), redraw_from=2),
            dict(reference=dict(reference, zones=zones, weights=[1, 1, 1])),
            dict(reference=dict(reference, zones={})),
            dict(reference=dict(reference, zones=dict(other=str(mask)))),
            dict(reference=dict(reference, zones=dict(hidden="mask.png"))),
            dict(reference=dict(reference, zones=zones, outfit={})),
            dict(reference=dict(reference, outfit=dict(behind=str(mask)))),
            dict(reference=dict(reference, outfit=dict(layers=["layer.png"]))),
            dict(reference=dict(reference, outfit=dict(layers=[]))),
            dict(reference=dict(reference, outfit=dict(layers=str(mask)))),
            dict(reference=dict(reference, outfit=dict(layers=[str(mask)] * 13))),
            dict(reference=dict(reference, outfit={}), redraw_from=2),
            dict(reference=dict(reference, outfit={}), people=True),
            dict(reference=dict(reference, outfit={}, weights=[1, 1, 1])),
            dict(reference=dict(reference, outfit=dict(strap=True))),
            dict(reference=dict(reference, outfit=dict(base=str(mask), strap=1))),
            dict(reference=dict(reference, outfit=dict(base=str(mask), grown=["tail"]))),
            dict(reference=dict(reference, outfit=dict(make="base", grown=["horns"])), edit_model="qwen"),
        )
        for overrides in bad:
            self.generate("invalid", model="moss", **overrides)
            self.assertEqual(self.event("error", "invalid")["type"], "bad_request", overrides)
        # finding the outfit's zones needs the segmentation part
        self.enterContext(patch("worker.SEGMENT_MODEL", self.directory / "none"))
        self.generate("outfit", model="moss", reference=dict(reference, outfit=dict(layers=[str(mask)])), prompt="x",
                      width=None, height=None)
        self.assertEqual(self.event("error", "outfit")["type"], "model_missing")

    def test_a_new_outfit_drawn_from_a_base_is_told_of_the_strap_the_base_shows(self):
        from aigc_engine import texts

        ARMS_BEFORE, STRAP_OVER = texts.get("armsBefore"), texts.get("strapOver")

        reference, vision = self.reference_files(steps=3, cfg=3.2, shift=5.0)
        vision.touch()
        base = self.directory / "base.png"
        Image.new("RGB", (16, 16), (120, 120, 120)).save(base)
        for name, more, told in (("plain", {}, False), ("bare", dict(strap=False), False), ("strapped", dict(strap=True), True)):
            self.generate(name, model="moss", reference=dict(reference, outfit=dict(base=str(base), **more)), prompt="a coat",
                          width=None, height=None)
            while (event := self.events.get(timeout=5))["event"] != "done":
                self.assertNotEqual(event["event"], "error", event)
            self.assertIn(ARMS_BEFORE, self.backend.last_args["prompt"])
            self.assertIs(STRAP_OVER in self.backend.last_args["prompt"], told, more)

    def test_a_requests_texts_hold_for_it_alone_and_bad_ones_are_refused(self):
        from aigc_engine import texts

        reference, vision = self.reference_files(steps=3, cfg=3.2, shift=5.0)
        vision.touch()
        base = self.directory / "base.png"
        Image.new("RGB", (16, 16), (120, 120, 120)).save(base)
        request = dict(model="moss", reference=dict(reference, outfit=dict(base=str(base))), prompt="a coat",
                       width=None, height=None)
        for bad in (dict(texts=[]), dict(texts=None), dict(texts=dict(sameBody=1)),
                    dict(texts=dict(sameBody="x" * 2001)), dict(keep_prompt=0), dict(keep_prompt=None)):
            self.generate("invalid", **request, **bad)
            self.assertEqual(self.event("error", "invalid")["type"], "bad_request", bad)
        said = []
        for name, more in (("own", dict(texts=dict(sameBody="SAME", armsBefore="", noSuchText="y"))), ("after", {})):
            self.generate(name, **request, **more)
            while (event := self.events.get(timeout=5))["event"] != "done":
                self.assertNotEqual(event["event"], "error", event)
            said.append(self.backend.last_args["prompt"])
        self.assertEqual(said[0], "crown_anime2real, A2R. a coat SAME")
        self.assertEqual(said[1], f"crown_anime2real, A2R. a coat {texts.get('armsBefore')} {texts.get('sameBody')}")

    def test_without_keep_prompt_no_file_holds_the_words(self):
        self.enterContext(patch("worker.SEGMENT_MODEL", self.directory / "none"))
        reference, vision = self.reference_files(steps=3, cfg=3.2, shift=5.0)
        vision.touch()
        for name, more in (("plain", {}), ("pasted", dict(model="moss", reference=reference, paste_back=True,
                                                          width=None, height=None))):
            self.generate(name, keep_prompt=False, negative="private negative", prompt="private words", **more)
            while (event := self.events.get(timeout=5))["event"] != "done":
                self.assertNotEqual(event["event"], "error", event)
                if event["event"] == "image":
                    written = [event["path"], *([event["paste_back"]["whole_path"]] if more else [])]
            for path in written:
                with Image.open(path) as saved:
                    meta = json.loads(saved.text["aigc"])
                self.assertEqual((meta["prompt"], meta["negative"], meta["seed"]), (None, None, 42))
                self.assertNotIn(b"private", Path(path).read_bytes())

    def test_a_base_comes_with_the_strap_a_held_thing_hangs_from(self):
        size, ground = (320, 480), (0, 177, 64)
        strap, rest = ((200, 100), (160, 190)), ((150, 214), (112, 300))  # before the hand, and beyond it

        def picture(clothes, *straps):
            image = Image.new("RGB", size, ground)
            draw = ImageDraw.Draw(image)
            draw.rectangle((100, 90, 220, 460), fill=clothes)
            draw.ellipse((130, 20, 190, 90), fill=(250, 225, 215))
            draw.rectangle((222, 60, 300, 130), fill=(90, 90, 100))  # what hangs from the strap, behind her
            for line in straps:
                draw.line(line, fill=(30, 30, 40), width=10)
            draw.ellipse((142, 186, 172, 216), fill=(250, 225, 215))
            return image

        still, base = picture((200, 60, 60), strap), picture((128, 128, 132), strap, rest)

        class Parts:
            def mask(self, image, phrase):
                found = Image.new("L", image.size)
                draw = ImageDraw.Draw(found)
                straps = (strap,) if image.getpixel((210, 440)) == (200, 60, 60) else (strap, rest)
                if phrase == "person":
                    draw.rectangle((100, 20, 220, 460), fill=255)
                elif phrase in ("head", "hand", "held object"):
                    draw.rectangle({"head": (130, 20, 190, 90), "hand": (142, 186, 172, 216),
                                    "held object": (204, 60, 300, 130)}[phrase], fill=255)
                elif phrase in ("strap", "gun strap"):
                    for line in straps:
                        draw.line(line, fill=255, width=10)
                    draw.rectangle((142, 186, 172, 216), fill=0)
                return found

        reference, _ = self.reference_files(steps=3, cfg=3.2, shift=5.0)
        still.save(self.directory / "still.png")
        self.enterContext(patch("worker.SEGMENT_MODEL", self.segment_model()))
        self.enterContext(patch("worker.POSE_MODEL", self.directory / "none"))
        self.enterContext(patch("aigc_engine.segment.Segmenter", lambda _: Parts()))
        self.enterContext(patch("worker.qwen_edit.present", return_value=True))
        self.backend.paint = lambda image: image.paste(base.resize(image.size, Image.NEAREST))
        self.generate("base", model="moss", edit_model="qwen", prompt="", width=320, height=480,
                      reference=dict(reference, path=str(self.directory / "still.png"), outfit=dict(make="base", build="auto")))
        while (event := self.events.get(timeout=20))["event"] != "image":
            self.assertNotEqual(event["event"], "error", event)
        self.event("done", "base")
        masks = {name: np.asarray(Image.open(event["outfit_base"][name])) > 0 for name in ("own", "carried", "strap")}
        self.assertTrue(masks["carried"][145, 180] and not masks["carried"][257, 131])
        self.assertTrue(masks["strap"][257, 131] and not masks["strap"][145, 180])

    def test_a_qwen_edit_may_carry_a_second_picture_and_nothing_else_may(self):
        reference, _ = self.reference_files(steps=3, cfg=3.2, shift=5.0)
        second = self.directory / "second.png"
        Image.new("RGB", (16, 16), (200, 10, 10)).save(second)
        self.enterContext(patch("worker.SEGMENT_MODEL", self.directory / "none"))
        self.generate("two", model="moss", reference=dict(reference, extra=[str(second)]), edit_model="qwen",
                      prompt="x", width=None, height=None, paste_back=True)
        self.begin("two")
        self.event("progress", "two")
        self.event("progress", "two")
        self.event("image", "two")
        self.event("done", "two")
        self.assertEqual(self.backend.last_args["reference"]["extra"], [str(second)])
        # without extra the request is the single-picture one it was
        self.generate("one", model="moss", reference=reference, edit_model="qwen", prompt="x", width=None,
                      height=None, paste_back=True)
        self.event("started", "one")  # the model is loaded already
        self.event("progress", "one")
        self.event("progress", "one")
        self.event("image", "one")
        self.event("done", "one")
        self.assertNotIn("extra", self.backend.last_args["reference"])
        bad = (
            dict(reference=dict(reference, extra=[str(second)])),  # MOSS edit, not Qwen
            dict(reference=dict(reference, extra=[str(second)]), edit_model="qwen", local=str(second)),
            dict(reference=dict(reference, extra=[str(second)]), edit_model="qwen", people=True),
            dict(reference=dict(reference, extra=[])),
            dict(reference=dict(reference, extra=[str(second)] * 4), edit_model="qwen"),
            dict(reference=dict(reference, extra=["second.png"]), edit_model="qwen"),
            dict(reference=dict(reference, extra=str(second)), edit_model="qwen"),
            dict(reference=dict(reference, extra=[str(self.directory / "gone.png")]), edit_model="qwen",
                 paste_back=True),
        )
        for overrides in bad:
            self.generate("invalid", model="moss", **overrides)
            self.assertEqual(self.event("error", "invalid")["type"], "bad_request")

    def test_a_qwen_edit_of_the_whole_picture_without_paste_back_is_the_drawing_itself(self):
        # A minimal request: the reference and its edit LoRA name, its own size and seed, nothing else.
        reference, _ = self.reference_files(steps=3, cfg=3.2, shift=5.0)
        self.enterContext(patch("worker.SEGMENT_MODEL", self.directory / "none"))
        self.backend.paint = lambda image: image.paste((250, 30, 30), (0, 0, image.width, image.height))
        self.generate("plain", model="moss", quality=False, reference=reference, edit_model="qwen", steps=None,
                      seed=7, width=64, height=48, prompt="change her clothes into a red dress")
        self.begin("plain")
        self.event("progress", "plain")
        self.event("progress", "plain")
        event = self.event("image", "plain")
        self.event("done", "plain")
        self.assertEqual(self.backend.calls[-1], ("generate", "change her clothes into a red dress", 7))
        args = self.backend.last_args
        self.assertEqual(args["reference"], reference)
        self.assertEqual((args["width"], args["height"], args["steps"]), (64, 48, None))
        self.assertEqual(self.backend.last_variant.base, "qwen-image-2.1-turbo")
        self.assertEqual({key: event[key] for key in ("seed", "width", "height", "model", "edit_model")},
                         dict(seed=7, width=64, height=48, model="moss", edit_model="qwen"))
        self.assertEqual(event["reference"]["file"], "example.png")
        for key in ("paste_back", "edit_lora", "local", "people", "replaced", "base"):
            self.assertNotIn(key, event)
        with Image.open(event["path"]) as image:
            self.assertEqual((image.size, image.getpixel((0, 0))), ((64, 48), (250, 30, 30)))
        self.assertEqual(sorted(path.name for path in self.directory.glob("*.png")),
                         sorted([Path(event["path"]).name, "example.png"]))

    def test_full_size_gives_the_whole_drawing_at_the_size_of_the_reference_it_shows(self):
        reference, _ = self.reference_files(steps=3, cfg=3.2, shift=5.0)
        with Image.open(reference["path"]) as original:
            full = original.size
        self.enterContext(patch("worker.SEGMENT_MODEL", self.directory / "none"))
        self.backend.paint = lambda image: image.paste((250, 30, 30), (0, 0, image.width, image.height))
        width, height = (full[0] // 32) * 16, (full[1] // 32) * 16
        self.generate("full", model="moss", quality=False, reference=reference, edit_model="qwen", steps=None,
                      seed=7, width=width, height=height, prompt="red dress", full_size=True)
        self.begin("full")
        self.event("progress", "full")
        self.event("progress", "full")
        event = self.event("image", "full")
        import worker as module
        box = module.seen_box(full, (width, height))
        with Image.open(event["path"]) as image:
            self.assertEqual(image.size, (box[2] - box[0], box[3] - box[1]))
            self.assertEqual(image.getpixel((0, 0)), (250, 30, 30))
        self.assertNotIn("paste_back", event)

    def test_let_go_hands_the_drawing_back_as_the_model_made_it(self):
        reference, _ = self.reference_files(steps=3, cfg=3.2, shift=5.0)
        with Image.open(reference["path"]) as original:
            size = original.size
        self.enterContext(patch("worker.SEGMENT_MODEL", self.directory / "none"))
        self.backend.paint = lambda image: image.paste((250, 30, 30), (0, 0, image.width, image.height))
        other, picture = self.directory / "other.png", self.directory / "let-go.png"
        Image.new("RGB", (40, 30)).save(other)
        free = Image.new("L", size)
        free.paste(255, (0, 0, size[0] // 2, size[1]))
        free.save(picture)
        ask = dict(model="moss", quality=False, edit_model="qwen", steps=None, seed=7, width=704, height=704,
                   prompt="an arm raised")
        self.generate("part", reference=dict(reference, extra=[str(other)]), let_go=str(picture), **ask)
        self.begin("part")
        self.assertEqual([self.event("progress", "part")["step"] for _ in range(2)], [1, 2])
        event = self.event("image", "part")
        with Image.open(event["path"]) as image:
            self.assertEqual(image.size, (704, 704))
            self.assertEqual({image.getpixel((0, 0)), image.getpixel((703, 703))}, {(250, 30, 30)})
        self.assertIs(event["let_go"], True)
        self.assertNotIn("paste_back", event)
        self.assertEqual(self.backend.last_args["_let_go"].size, size)
        self.event("done", "part")
        self.generate("draft", reference=reference, let_go=True, **ask)
        self.event("started", "draft")
        self.assertEqual([self.event("progress", "draft")["step"] for _ in range(2)], [1, 2])
        self.event("image", "draft")
        self.event("done", "draft")
        self.assertNotIn("_let_go", self.backend.last_args)
        Image.new("L", size).save(picture)
        self.generate("nothing", reference=reference, let_go=str(picture), **ask)
        self.assertEqual(self.event("error", "nothing")["type"], "bad_request")
        Image.new("L", (size[0] + 1, size[1]), 255).save(picture)
        self.generate("other size", reference=reference, let_go=str(picture), **ask)
        self.assertEqual(self.event("error", "other size")["type"], "bad_request")

    def test_reference_overrides_and_optional_step_lora(self):
        reference, _ = self.reference_files(steps=3, cfg=3.2, shift=5.0, step_lora=True)
        self.generate("edit", model="moss", quality=True, reference=reference, steps=1, cfg=2.5, shift=2.0,
                      image_strength=0)
        self.begin("edit")
        self.assertEqual(self.event("progress", "edit")["steps"], 1)
        self.event("image", "edit")
        self.event("done", "edit")
        self.assertEqual(self.backend.last_variant.lora, "dmd8")
        self.assertEqual(self.backend.last_args["cfg"], 2.5)
        self.assertEqual(self.backend.last_args["_edit"].shift, 2.0)

    def test_a_step_lora_edit_takes_steps_and_cfg_from_its_sidecar(self):
        # Generation from a camera view: the depth LoRA on the 4-step LoRA, a layout prompt, no steps or CFG in the request.
        reference, vision = self.reference_files(step_lora=True, steps=4, cfg=1.0)
        vision.touch()
        self.generate("depth", model="moss", quality=False, reference=reference, steps=None, prompt='{"summary": {}}')
        self.begin("depth")
        self.assertEqual([self.event("progress", "depth")["steps"] for _ in range(4)], [4] * 4)
        self.event("image", "depth")
        self.event("done", "depth")
        self.assertEqual(self.backend.last_variant.lora, "turbo4")
        self.assertEqual(self.backend.last_args["steps"], 4)
        self.assertEqual(self.backend.last_args["cfg"], 1.0)

    def test_an_edit_scale_overrides_the_sidecar_for_its_job(self):
        # Generation from a camera view runs the depth LoRA weaker than its sidecar says; without edit_scale the sidecar's scale holds.
        reference, vision = self.reference_files(step_lora=True, steps=1, cfg=1.0)
        vision.touch()
        scales = []
        for job, ref in (("weak", dict(reference, edit_scale=0.45)), ("plain", reference), ("again", reference)):
            self.generate(job, model="moss", quality=False, reference=ref, steps=None, prompt=job)
            if job == "again":
                self.event("started", job)
            else:
                self.begin(job)
            self.event("progress", job)
            self.event("image", job)
            self.event("done", job)
            scales.append(self.backend.last_variant.edit_lora.default_scale)
        self.assertEqual(scales, [0.45, 0.95, 0.95])
        loads = [call for call in self.backend.calls if call[0] == "load"]
        self.assertEqual(len(loads), 2, "another scale reloads, the same one does not")

    def test_a_draft_weights_its_reference_and_a_picture_starts_from_the_draft(self):
        # Generation from a camera view: the draft follows the depth picture by its weights; the final render starts from the draft.
        reference, vision = self.reference_files(step_lora=True, steps=1, cfg=1.0)
        vision.touch()
        draft = self.directory / "draft.png"
        Image.new("RGB", (24, 16), (90, 80, 70)).save(draft)
        for job, extra in (("draft", dict(reference=dict(reference, weights=[1, 0.3]))),
                           ("picture", dict(reference=reference, start_image=str(draft)))):
            self.generate(job, model="moss", quality=False, steps=None, prompt=job, **extra)
            if job == "draft":
                self.begin(job)
            else:
                self.event("started", job)
            self.event("progress", job)
            self.event("image", job)
            self.event("done", job)
            edit = self.backend.last_args["_edit"]
            if job == "draft":
                self.assertEqual((edit.ref_weights, edit.start_image), ((1, 0.3), None))
            else:
                self.assertIsNone(edit.ref_weights)
                self.assertEqual(edit.start_image.image.size, (24, 16))
        self.generate("unreadable", model="moss", reference=reference, start_image=str(self.directory / "none.png"))
        self.assertEqual(self.event("error", "unreadable")["type"], "bad_request")

    def test_an_edit_may_redraw_only_its_later_steps(self):
        # The chest levels of editing a picture: the edit starts from the reference at a later step.
        reference, vision = self.reference_files(step_lora=True, steps=1, cfg=1.0)
        vision.touch()
        self.generate("light", model="moss", quality=False, steps=None, prompt="light", reference=reference, redraw_from=3)
        self.begin("light")
        self.event("progress", "light")
        self.event("image", "light")
        self.event("done", "light")
        self.assertEqual(self.backend.last_args["_edit"].redraw_from, 3)

    def test_an_edit_is_pasted_back_where_it_changed_and_kept_whole_beside(self):
        # Only what changed, in editing a picture: outside the change the original's own pixels; the whole edit is kept for "replace the whole picture".
        reference, vision = self.reference_files(step_lora=True, steps=1, cfg=1.0)
        vision.touch()
        Image.new("RGB", (256, 256), (15, 18, 29)).save(reference["path"])

        def paint(image):
            image.paste((20, 22, 33), (0, 0) + image.size)  # a slightly different redraw everywhere
            image.paste((240, 240, 240), (0, 0, 64, 64))  # what the instruction changed
        self.backend.paint = paint
        self.generate("edit", model="moss", quality=False, reference=reference, steps=None, width=256, height=256,
                      paste_back=True)
        self.begin("edit")
        self.event("progress", "edit")
        event = self.event("image", "edit")
        self.event("done", "edit")
        pasted = event["paste_back"]
        self.assertFalse(pasted["whole"])
        self.assertLess(pasted["changed"], 0.25)
        with Image.open(event["path"]) as image:
            self.assertEqual(image.getpixel((20, 20)), (240, 240, 240))
            self.assertEqual(image.getpixel((200, 200)), (15, 18, 29))
            self.assertEqual(json.loads(image.info["aigc"])["paste_back"], dict(changed=pasted["changed"], whole=False))
        whole = Path(pasted["whole_path"])
        self.assertEqual(whole.parent, Path(event["path"]).parent)
        with Image.open(whole) as image:
            self.assertEqual(image.getpixel((200, 200)), (20, 22, 33))
            self.assertIsNone(json.loads(image.info["aigc"])["paste_back"])

        self.generate("plain", model="moss", quality=False, reference=reference, steps=None, width=256, height=256)
        self.event("started", "plain")
        self.event("progress", "plain")
        event = self.event("image", "plain")
        self.event("done", "plain")
        self.assertNotIn("paste_back", event)
        with Image.open(event["path"]) as image:
            self.assertEqual(image.getpixel((200, 200)), (20, 22, 33))

    def test_a_whole_picture_writes_its_own_size_when_the_reference_is_larger(self):
        reference, vision = self.reference_files(step_lora=True, steps=1, cfg=1.0)
        vision.touch()
        Image.new("RGB", (512, 512), (15, 18, 29)).save(reference["path"])

        def paint(image):
            image.paste((20, 22, 33), (0, 0) + image.size)
            image.paste((240, 240, 240), (0, 0, 64, 64))

        self.backend.paint = paint
        self.generate("whole-size", model="moss", quality=False, reference=reference, steps=None,
                      width=256, height=256, paste_back=True)
        self.begin("whole-size")
        self.event("progress", "whole-size")
        event = self.event("image", "whole-size")
        self.event("done", "whole-size")
        self.assertFalse(event["paste_back"]["whole"])
        self.assertEqual((event["width"], event["height"]), (512, 512))
        with Image.open(event["paste_back"]["whole_path"]) as whole:
            self.assertEqual(whole.size, (256, 256))
            metadata = json.loads(whole.info["aigc"])
        self.assertEqual((metadata["width"], metadata["height"]), (256, 256))

    def test_qwen_and_inpaint_run_when_the_named_edit_lora_is_missing(self):
        reference, _ = self.reference_files()
        missing = dict(reference, edit_lora="nonexistent")
        mask = self.directory / "region.png"
        region = Image.new("L", (48, 32), 0)
        region.paste(255, (10, 10, 20, 20))
        region.save(mask)
        for job, extra in (("qwen", dict(edit_model="qwen")), ("inpaint", dict(inpaint=str(mask)))):
            with self.subTest(job=job):
                self.generate(job, model="moss", reference=missing, width=None, height=None, **extra)
                self.begin(job)
                self.event("progress", job)
                self.event("progress", job)
                self.event("image", job)
                self.event("done", job)
        self.generate("moss", model="moss", reference=missing)
        self.assertEqual(self.event("error", "moss")["type"], "bad_lora")

    def test_inpaint_loads_the_step_lora_variant_regardless_of_accel(self):
        reference, _ = self.reference_files()
        mask = self.directory / "region.png"
        region = Image.new("L", (48, 32), 0)
        region.paste(255, (10, 10, 20, 20))
        region.save(mask)
        self.generate("no-accel", model="moss", reference=reference, inpaint=str(mask), accel=False,
                      width=None, height=None)
        self.begin("no-accel")
        self.event("progress", "no-accel")
        self.event("progress", "no-accel")
        self.event("image", "no-accel")
        self.event("done", "no-accel")
        without_accel = self.backend.last_variant

        self.generate("with-accel", model="moss", reference=reference, inpaint=str(mask), accel=True,
                      width=None, height=None)
        self.event("started", "with-accel")
        self.event("progress", "with-accel")
        self.event("progress", "with-accel")
        self.event("image", "with-accel")
        self.event("done", "with-accel")
        self.assertEqual(without_accel, self.backend.last_variant)
        self.assertEqual(without_accel.lora, "turbo4")
        self.assertEqual([call[0] for call in self.backend.calls].count("load"), 1)

    def test_shorter_fills_with_lama_when_its_part_is_there(self):
        source, mask = self.directory / "person.png", self.directory / "mask.png"
        image = Image.new("RGB", (200, 320), (30, 90, 30))
        image.paste((40, 40, 200), (70, 40, 130, 280))
        image.save(source)
        person = Image.new("L", image.size, 0)
        person.paste(255, (70, 40, 130, 280))
        person.save(mask)
        weights = self.directory / "big-lama.safetensors"
        weights.touch()
        made = []

        class FakeFiller:
            def __init__(self, path):
                made.append(path)

            def fill(self, pixels, hole, beside_a_job=False):
                out = pixels.copy()
                out[hole > 0] = (250, 250, 0)
                return out

        joints = {"neck_1_joint": [100, 80, 0.9], "root": [100, 160], "left_foot_joint": [90, 280]}
        args = dict(path=str(source), mask=str(mask), joints=joints, output_dir=str(self.directory / "out"))
        with patch("worker.FILL_MODEL", weights), patch("aigc_engine.lama.Filler", FakeFiller):
            self.send("reshape", "shorter", scale=-0.1, **args)
            shorter = self.event("reshaped", "shorter")
            self.send("reshape", "again", scale=-0.05, **args)
            self.event("reshaped", "again")
        self.assertEqual(made, [weights])  # loaded once
        with Image.open(shorter["path"]) as picture:
            self.assertEqual(picture.getpixel((100, 45)), (250, 250, 0))
            self.assertEqual(json.loads(picture.info["aigc"])["filled"], "lama")

    def test_reshape_writes_the_picture_and_its_bare_band_at_once(self):
        source, mask = self.directory / "person.png", self.directory / "mask.png"
        image = Image.new("RGB", (200, 320), (30, 90, 30))
        image.paste((40, 40, 200), (70, 40, 130, 280))
        image.save(source)
        person = Image.new("L", image.size, 0)
        person.paste(255, (70, 40, 130, 280))
        person.save(mask)
        joints = {"neck_1_joint": [100, 80, 0.9], "root": [100, 160], "left_foot_joint": [90, 280]}
        args = dict(path=str(source), mask=str(mask), joints=joints, output_dir=str(self.directory / "out"))
        gate = self.backend.gates["busy", 1] = Event()
        self.generate("busy", prompt="busy", steps=1)
        self.begin("busy")
        no_fill = patch("worker.FILL_MODEL", self.directory / "none")
        no_fill.start()
        self.addCleanup(no_fill.stop)
        self.send("reshape", "taller", scale=0.1, **args)
        taller = self.event("reshaped", "taller")
        self.send("reshape", "shorter", scale=-0.1, **args)
        shorter = self.event("reshaped", "shorter")
        gate.set()
        self.event("progress", "busy")
        self.event("image", "busy")
        self.event("done", "busy")
        self.assertIsNone(taller["bare_path"])
        self.assertEqual((taller["width"], taller["height"]), (200, 320))
        with Image.open(taller["path"]) as picture:
            metadata = json.loads(picture.info["aigc"])
        self.assertEqual((metadata["version"], metadata["reshape"]), ("reshape", 0.1))
        self.assertEqual(metadata["reference"]["file"], "person.png")
        with Image.open(shorter["bare_path"]) as bare:
            self.assertEqual(bare.getpixel((100, 50)), 255)
        for job, wrong in (("scale", dict(args, scale=0.5)), ("joints", dict(args, scale=0.1, joints=[])),
                           ("path", dict(args, scale=0.1, path="person.png")),
                           ("upright", dict(args, scale=0.1, joints=dict(joints, root=[100, 20]))),
                           ("missing", dict(args, scale=0.1, mask=str(self.directory / "none.png")))):
            self.send("reshape", job, **wrong)
            self.assertEqual(self.event("error", job)["type"], "bad_request")

    def test_joints_are_told_at_once_and_looked_for_where_the_mask_has_the_person(self):
        source, mask = self.directory / "person.png", self.directory / "mask.png"
        Image.new("RGB", (200, 320), (30, 90, 30)).save(source)
        person = Image.new("L", (200, 320), 0)
        person.paste(255, (70, 40, 130, 280))
        person.save(mask)
        model, boxes = self.directory / "pose.onnx", []
        model.touch()

        class FakePose:
            def __init__(self, path):
                assert path == model

            def closer(self, image, box):
                boxes.append(box)
                return np.full((17, 2), 12.34), np.full(17, 0.5678)

        for what in (patch("worker.POSE_MODEL", model), patch("aigc_engine.pose.Pose", FakePose)):
            what.start()
            self.addCleanup(what.stop)
        gate = self.backend.gates["busy", 1] = Event()
        self.generate("busy", prompt="busy", steps=1)
        self.begin("busy")
        self.send("joints", "masked", path=str(source), mask=str(mask))
        told = self.event("joints", "masked")
        self.send("joints", "whole", path=str(source))
        self.event("joints", "whole")
        gate.set()
        self.event("progress", "busy")
        self.event("image", "busy")
        self.event("done", "busy")
        self.assertEqual((told["width"], told["height"]), (200, 320))
        self.assertEqual(told["joints"], [[12.3, 12.3, 0.568]] * 17)
        self.assertEqual(boxes, [(70, 40, 130, 280), (0, 0, 200, 320)])
        small = self.directory / "small.png"
        Image.new("L", (20, 32), 255).save(small)
        for job, wrong in (("path", dict(path="person.png")), ("size", dict(path=str(source), mask=str(small))),
                           ("missing", dict(path=str(source), mask=str(self.directory / "none.png")))):
            self.send("joints", job, **wrong)
            self.assertEqual(self.event("error", job)["type"], "bad_request")

    def test_segment_runs_next_and_writes_a_mask_per_phrase(self):
        source = self.directory / "person.png"
        Image.new("RGB", (64, 48), (30, 90, 30)).save(source)
        model = self.segment_model()

        class FakeSegmenter:
            def __init__(self, directory):
                assert directory == model

            def mask(self, image, phrase):
                mask = Image.new("L", image.size, 0)
                mask.paste(255, (0, 0, 32, 48) if phrase == "person" else (0, 0, 0, 0))
                return mask

        args = dict(path=str(source), output_dir=str(self.directory / "out"), phrases=["person", "hat"])
        gate = self.backend.gates["busy", 1] = Event()
        with patch("worker.SEGMENT_MODEL", model), patch("aigc_engine.segment.Segmenter", FakeSegmenter):
            self.generate("busy", prompt="busy", steps=1)
            self.begin("busy")
            self.generate("later", prompt="later", steps=1)
            self.event("queued", "later")
            self.send("segment", "masks", **args)
            gate.set()
            for event in ("progress", "image", "done"):
                self.event(event, "busy")
            masks = self.event("segmented", "masks")["masks"]
            for event in ("started", "progress", "image", "done"):
                self.event(event, "later")
        self.assertEqual([(m["phrase"], m["share"]) for m in masks], [("person", 0.5), ("hat", 0.0)])
        with Image.open(masks[0]["path"]) as mask:
            self.assertEqual((mask.getpixel((10, 10)), mask.getpixel((50, 10))), (255, 0))
        for job, wrong in (("phrases", dict(args, phrases=[])), ("chinese", dict(args, phrases=["\u8863\u670d"])),
                           ("path", dict(args, path="person.png"))):
            self.send("segment", job, **wrong)
            self.assertEqual(self.event("error", job)["type"], "bad_request")
        with patch("worker.SEGMENT_MODEL", self.directory / "none"):
            self.send("segment", "missing", **args)
            self.assertEqual(self.event("error", "missing")["type"], "model_missing")

    def test_on_a_pc_models_stay_beside_each_other_until_told_to_go(self):
        held = ["edit model"]  # what the card holds that the worker did not load itself
        lock = SimpleNamespace(owned=True, acquire=lambda **_: True, waiter_present=lambda: False, release=Mock())
        self.worker.model_lock = lock
        for name, stand_in in (("on_torch", lambda: True), ("holding", lambda: bool(held)), ("let_go", held.clear),
                               ("need_card", lambda: None)):
            self.enterContext(patch(f"worker.backends.{name}", stand_in))
        picture = self.directory / "picture.png"
        Image.new("RGB", (64, 64)).save(picture)

        def draw(job, **overrides):
            self.generate(job, **overrides)
            while (event := self.events.get(timeout=5))["event"] != "done":
                self.assertNotEqual(event["event"], "error", event)

        draw("first")
        with patch("worker.qwen_edit.present", return_value=True), patch("worker.qwen_edit.ask", return_value="ok"):
            self.send("ask", "question", path=str(picture), question="What is it?")
            self.event("answered", "question")
        draw("again")
        self.assertEqual([call[0] for call in self.backend.calls], ["load", "generate", "generate"])
        draw("another", quality=True)
        self.assertEqual([call[0] for call in self.backend.calls[3:]], ["unload", "load", "generate"])
        self.assertTrue(held)
        lock.release.assert_not_called()
        self.send("unload", "go")
        self.event("unloaded", "go")
        self.assertFalse(held)
        lock.release.assert_called()

    def test_ask_answers_a_question_about_a_picture(self):
        source = self.directory / "person.png"
        Image.new("RGB", (64, 48), (30, 90, 30)).save(source)
        asked = []

        def ask(path, question, max_tokens):
            asked.append((path, question, max_tokens))
            return '{"side": "left"}'

        args = dict(path=str(source), question="Which arm moves?")
        with patch("worker.qwen_edit.present", return_value=True), patch("worker.qwen_edit.ask", ask):
            self.send("ask", "q", **args)
            self.assertEqual(self.event("answered", "q")["reply"], '{"side": "left"}')
            for job, wrong in (("empty", dict(args, question="")), ("tokens", dict(args, max_tokens=0)),
                               ("path", dict(args, path="person.png"))):
                self.send("ask", job, **wrong)
                self.assertEqual(self.event("error", job)["type"], "bad_request")
        self.assertEqual(asked, [(str(source), "Which arm moves?", 300)])

    def test_smaller_runs_next_and_writes_the_picture_with_a_smaller_chest(self):
        source = self.directory / "person.png"
        picture = Image.new("RGB", (200, 250), (128, 128, 128))
        picture.paste((40, 60, 160), (70, 75, 130, 230))  # the body, under a face 61 wide
        picture.paste((230, 230, 240), (100, 100, 166, 160))  # the bust, out to the right of the body's line
        picture.save(source)
        model = self.segment_model()
        asked = []

        def box(left, top, right, bottom):
            mask = np.zeros((250, 200), bool)
            mask[top:bottom, left:right] = True
            return mask

        found = {"face": (0.9, box(70, 10, 131, 60)), "neck": (0.6, box(95, 60, 106, 75)), "chest": (0.3, box(100, 100, 166, 160)),
                 "person": (0.9, box(70, 10, 131, 60) | box(70, 60, 130, 230) | box(100, 100, 166, 160))}

        class FakeSegmenter:
            def __init__(self, directory):
                assert directory == model

            def scored(self, image, phrase, threshold):
                asked.append(phrase)
                return [found[phrase]] if phrase in found and found[phrase][0] >= threshold else []

        args = dict(path=str(source), output_dir=str(self.directory / "out"), part="chest", level=2)
        gate = self.backend.gates["busy", 1] = Event()
        with patch("worker.SEGMENT_MODEL", model), patch("aigc_engine.segment.Segmenter", FakeSegmenter):
            self.generate("busy", prompt="busy", steps=1)
            self.begin("busy")
            self.generate("later", prompt="later", steps=1)
            self.event("queued", "later")
            self.send("smaller", "chest", **args)
            gate.set()
            for event in ("progress", "image", "done"):
                self.event(event, "busy")
            done = self.event("reshaped", "chest")
            for event in ("started", "progress", "image", "done"):
                self.event(event, "later")
            self.assertEqual({key: done[key] for key in ("part", "level", "found", "width", "height")},
                             dict(part="chest", level=2, found=True, width=200, height=250))
            self.assertGreater(done["moved"], 3)
            left, top, right, bottom = done["box"]
            self.assertTrue(100 <= left < right <= 200 and 100 <= top < bottom <= 250, done["box"])
            with Image.open(done["path"]) as result:
                metadata = json.loads(result.text["aigc"])
                self.assertEqual((metadata["version"], metadata["part"], metadata["level"], metadata["moved"]),
                                 ("smaller", "chest", 2, done["moved"]))
                self.assertEqual(result.getpixel((163, 130)), (128, 128, 128), "the bust's edge moved in")
                self.assertEqual(result.getpixel((80, 130)), (40, 60, 160))
            self.assertEqual(sorted(set(asked)), sorted(["face", "chest", "breasts", "person", "neck", "weapon", "hand",
                                                         "sleeve", "arm", "shoulder"]))
            # Another level of the same picture takes no second look; another picture does.
            looks = len(asked)
            self.send("smaller", "more", **dict(args, level=3))
            self.assertGreater(self.event("reshaped", "more")["moved"], done["moved"])
            self.assertEqual(len(asked), looks)
            # No bust in the picture: nothing is written, and it is no error.
            del found["chest"]
            picture.paste((120, 120, 120), (0, 0, 4, 4))
            picture.save(source)
            self.send("smaller", "none", **args)
            none = self.event("reshaped", "none")
            self.assertEqual((none["found"], none["path"], none["moved"], none["box"]), (False, None, 0.0, None))
            for job, wrong in (("part", dict(args, part="waist")), ("level", dict(args, level=4)),
                               ("zero", dict(args, level=0)), ("bool", dict(args, level=True)),
                               ("path", dict(args, path="person.png")), ("out", dict(args, output_dir="out"))):
                self.send("smaller", job, **wrong)
                self.assertEqual(self.event("error", job)["type"], "bad_request")
        with patch("worker.SEGMENT_MODEL", self.directory / "none"):
            self.send("smaller", "missing", **args)
            self.assertEqual(self.event("error", "missing")["type"], "model_missing")

    def test_select_writes_three_masks_and_keeps_the_pictures_features(self):
        source = self.directory / "person.png"
        Image.new("RGB", (64, 48), (30, 90, 30)).save(source)
        model = self.segment_model()
        seen = []

        class FakeSegmenter:
            def __init__(self, directory):
                pass

            def instances(self, image, phrase):
                person = Image.new("L", image.size, 0)
                person.paste(255, (0, 0, 32, 48))
                return [person]

        class FakeSelection:
            def __init__(self, segmenter):
                self.segmenter = segmenter

            def masks(self, image, key, points):
                seen.append((key, points))
                out = []
                for right in (8, 16, 32):
                    mask = Image.new("L", image.size, 0)
                    mask.paste(255, (0, 0, right, 48))
                    out.append((mask, right / 32))
                return out

        args = dict(path=str(source), output_dir=str(self.directory / "out"), points=[[10, 10, True], [40, 10, False]])
        with patch("worker.SEGMENT_MODEL", model), patch("aigc_engine.segment.Segmenter", FakeSegmenter), \
                patch("aigc_engine.segment.Selection", FakeSelection):
            self.send("select", "a", **args)
            masks = self.event("selected", "a")["masks"]
            self.send("select", "b", **dict(args, points=[[12, 10, True]]))
            self.event("selected", "b")
            # Markers: what one point means as the whole item and as the whole person; a point on nothing gives neither.
            self.send("select", "pin", **dict(args, points=[[12, 10, True]], pin=True))
            pinned = self.event("selected", "pin")["masks"]
            self.send("select", "bare", **dict(args, points=[[40, 10, True]], pin=True))
            self.assertEqual(self.event("selected", "bare")["masks"], [])
        self.assertEqual([(m["scope"], m["share"]) for m in pinned], [("thing", 0.25), ("person", 0.5)])
        self.assertTrue(all("score" not in m for m in pinned))
        for job, wrong in (("two", dict(args, pin=True)), ("word", dict(args, points=[[12, 10, True]], pin="yes"))):
            with patch("worker.SEGMENT_MODEL", model), patch("aigc_engine.segment.Segmenter", FakeSegmenter), \
                    patch("aigc_engine.segment.Selection", FakeSelection):
                self.send("select", job, **wrong)
                self.assertEqual(self.event("error", job)["type"], "bad_request")
        self.assertEqual([m["share"] for m in masks], [0.125, 0.25, 0.5])
        self.assertEqual([m["score"] for m in masks], [0.25, 0.5, 1.0])
        self.assertEqual(seen[0][1], [[10, 10, True], [40, 10, False]])
        self.assertEqual(seen[0][0], seen[1][0], "the same picture: the same key")
        for job, wrong in (("none", dict(args, points=[])), ("out", dict(args, points=[[10, 10, False]])),
                           ("shape", dict(args, points=[[10, 10]])), ("outside", dict(args, points=[[99, 10, True]]))):
            with patch("worker.SEGMENT_MODEL", model), patch("aigc_engine.segment.Segmenter", FakeSegmenter), \
                    patch("aigc_engine.segment.Selection", FakeSelection):
                self.send("select", job, **wrong)
                self.assertEqual(self.event("error", job)["type"], "bad_request")
        with patch("worker.SEGMENT_MODEL", self.directory / "none"):
            self.send("select", "missing", **args)
            self.assertEqual(self.event("error", "missing")["type"], "model_missing")

    def test_regrow_draws_a_qwen_local_edit_once_more_in_a_larger_box_when_it_ran_into_its_box(self):
        # Redraw in a larger box: what the sentence asks for is larger than the box around the selection, and the drawing is eased out
        # where it ran into the box's cut edges. Asked to, the engine draws it once more in the box grown that way.
        reference, vision = self.reference_files()
        vision.touch()
        picture = self.directory / "large.png"
        Image.new("RGB", (640, 960), (15, 18, 29)).save(picture)
        reference = dict(reference, path=str(picture))
        mask = self.directory / "dab.png"
        region = Image.new("L", (640, 960), 0)
        region.paste(255, (300, 460, 340, 500))
        region.save(mask)

        class Nobody:
            def mask(self, image, phrase):
                return Image.new("L", image.size, 0)

            def instances(self, image, phrase):
                return []

        self.enterContext(patch("worker.SEGMENT_MODEL", self.segment_model()))
        self.enterContext(patch("aigc_engine.segment.Segmenter", lambda _: Nobody()))
        boxes = []

        def run(name, paint, **extra):
            self.backend.paint = paint
            self.backend.calls.clear()
            self.generate(name, model="moss", reference=reference, local=str(mask), prompt="put black stockings on her", width=64,
                          height=64, edit_model="qwen", **extra)
            while self.events.get(timeout=5)["event"] != "started":  # loaded once, for the first
                pass
            progress = []
            while (event := self.events.get(timeout=5))["event"] == "progress":
                progress.append(event)
            self.assertEqual((event["event"], event["id"]), ("image", name), event)
            self.event("done", name)
            boxes.append(self.backend.last_args["_hold"].box)
            draws = [call for call in self.backend.calls if call[0] == "generate"]
            return event, progress, len(draws)

        everywhere = lambda image: image.paste((250, 30, 30), (0, 0, image.width, image.height))

        def middle(image):  # the picture as it is, and the edit in the middle of the box
            image.paste((15, 18, 29), (0, 0, image.width, image.height))
            image.paste((250, 30, 30), (image.width // 3, image.height // 3, 2 * image.width // 3,
                                        2 * image.height // 3))

        # Not asked to: one drawing, whatever it ran into.
        event, progress, draws = run("off", everywhere)
        self.assertEqual((draws, boxes[-1]), (1, (160, 240, 480, 720)))
        self.assertNotIn("regrown", event)
        self.assertFalse(any("regrow" in p for p in progress))
        self.assertEqual([(p["step"], p["steps"]) for p in progress], [(1, 2), (2, 2)])
        # Asked to, and the drawing changed the picture up to every cut edge: once more, in the box grown
        # each way, within the picture; the second drawing's steps are counted on and marked.
        event, progress, draws = run("on", everywhere, regrow=True)
        self.assertEqual((draws, boxes[-1]), (2, (0, 0, 640, 960)))
        self.assertEqual(event["regrown"], 1)
        self.assertEqual([(p["step"], p["steps"], p.get("regrow", False)) for p in progress],
                         [(1, 2, False), (2, 2, False), (3, 4, True), (4, 4, True)])
        with Image.open(event["path"]) as image:
            self.assertEqual(image.text["aigc"] and json.loads(image.text["aigc"])["regrown"], 1)
            self.assertEqual(image.getpixel((40, 40)), (250, 30, 30))  # outside the first box: the second drawing
        # Asked to, and the drawing stayed in the middle of its box: one drawing, as without.
        event, progress, draws = run("within", middle, regrow=True)
        self.assertEqual((draws, boxes[-1]), (1, (160, 240, 480, 720)))
        self.assertNotIn("regrown", event)
        self.assertEqual(len(progress), 2)
        # Only on a local edit by Qwen.
        for name, extra in (("no-qwen", dict(local=str(mask), regrow=True)),
                            ("no-local", dict(edit_model="qwen", regrow=True)),
                            ("no-bool", dict(local=str(mask), edit_model="qwen", regrow=1))):
            self.generate(name, model="moss", reference=reference, prompt="x", width=64, height=64, **extra)
            self.assertEqual(self.event("error", name)["type"], "bad_request")

    def test_local_edit_unloads_another_model_before_sam3_and_releases_sam3_before_loading(self):
        reference, vision = self.reference_files(steps=1, cfg=1.0)
        vision.touch()
        mask = self.directory / "region.png"
        region = Image.new("L", (48, 32), 0)
        region.paste(255, (16, 8, 32, 24))
        region.save(mask)
        calls_at_init = []

        class RecordingSegmenter:
            def __init__(self, directory):
                calls_at_init.append(list(self.backend_calls))

            def mask(self, image, phrase):
                return Image.new("L", image.size, 0)

            def instances(self, image, phrase):
                return []

        RecordingSegmenter.backend_calls = self.backend.calls
        self.enterContext(patch("worker.SEGMENT_MODEL", self.segment_model()))
        self.enterContext(patch("aigc_engine.segment.Segmenter", RecordingSegmenter))

        self.generate("local", model="moss", reference=reference, local=str(mask))
        self.begin("local")
        self.event("progress", "local")
        self.event("image", "local")
        self.event("done", "local")
        self.assertIsNone(self.worker.segmenter)
        self.assertIsNone(self.worker.selection)
        self.assertIsNotNone(self.backend.resident)

        self.send("load", "other", model="anima", quality=False)
        self.event("loading", "other")
        self.event("loaded", "other")
        self.backend.calls.clear()
        calls_at_init.clear()
        self.generate("switch", model="moss", reference=reference, local=str(mask))
        self.begin("switch")
        self.event("progress", "switch")
        self.event("image", "switch")
        self.event("done", "switch")
        self.assertEqual(calls_at_init, [[("unload", "anima-turbo-q8")]])
        self.assertIsNone(self.worker.segmenter)
        self.assertEqual(self.backend.resident, "moss-image-q8-edit")

    def test_sam3_without_config_is_missing_and_cancelled_people_job_skips_loading(self):
        reference, vision = self.reference_files(steps=1, cfg=1.0)
        vision.touch()
        mask = self.directory / "region.png"
        region = Image.new("L", (48, 32), 0)
        region.paste(255, (16, 8, 32, 24))
        region.save(mask)
        incomplete = self.directory / "sam3-incomplete"
        incomplete.mkdir()
        with patch("worker.SEGMENT_MODEL", incomplete):
            self.send("segment", "seg", path=reference["path"], output_dir=str(self.directory), phrases=["person"])
            self.assertEqual(self.event("error", "seg")["type"], "model_missing")
            self.send("select", "sel", path=reference["path"], output_dir=str(self.directory), points=[[10, 10, True]])
            self.assertEqual(self.event("error", "sel")["type"], "model_missing")
            self.generate("loc", model="moss", reference=reference, local=str(mask))
            self.assertEqual(self.event("error", "loc")["type"], "model_missing")
            self.generate("ppl", model="moss", reference=reference, people=True)
            self.assertEqual(self.event("error", "ppl")["type"], "model_missing")
            self.generate("qwen", model="moss", reference=reference, edit_model="qwen", width=None, height=None,
                          paste_back=True)
            self.begin("qwen")
            self.event("progress", "qwen")
            self.event("progress", "qwen")
            self.event("image", "qwen")
            self.event("done", "qwen")
        self.send("unload", "drop")
        self.event("unloaded", "drop")
        self.backend.calls.clear()

        working = Event()
        resume = Event()
        phrases = []
        stop_on = "face"

        class SlowSegmenter:
            def __init__(self, directory):
                pass

            def mask(self, image, phrase):
                phrases.append(phrase)
                if phrase == stop_on:
                    working.set()
                    if not resume.wait(5):
                        raise AssertionError("The test did not release SAM 3")
                return Image.new("L", image.size, 0)

            def instances(self, image, phrase):
                phrases.append(phrase)
                if phrase == stop_on:
                    working.set()
                    if not resume.wait(5):
                        raise AssertionError("The test did not release SAM 3")
                return [Image.new("L", image.size, 255)]

        with patch("worker.SEGMENT_MODEL", self.segment_model()), \
                patch("aigc_engine.segment.Segmenter", SlowSegmenter):
            self.generate("people-cancel", model="moss", reference=reference, people=True, keep_faces=True)
            self.assertTrue(working.wait(5))
            self.send("cancel", "stop-people", target="people-cancel")
            resume.set()
            self.event("cancelled", "people-cancel")
            self.assertEqual(phrases, ["face"])
            self.assertEqual(self.backend.calls, [])

            phrases.clear()
            working.clear()
            resume.clear()
            stop_on = "person"
            self.generate("people-cancel-last", model="moss", reference=reference, people=True)
            self.assertTrue(working.wait(5))
            self.send("cancel", "stop-last", target="people-cancel-last")
            resume.set()
            self.event("cancelled", "people-cancel-last")
            self.assertEqual(phrases, ["person"])
            self.assertEqual(self.backend.calls, [])
        self.assertIsNone(self.worker.loaded)

    def test_queue_positions_and_fifo(self):
        gate = self.backend.gates["first", 1] = Event()
        self.generate("first", prompt="first", steps=1)
        self.begin("first")
        for position, job in enumerate(("second", "third"), 1):
            self.generate(job, prompt=job, steps=1)
            self.assertEqual(self.event("queued", job)["position"], position)
        gate.set()
        for job in ("first", "second", "third"):
            if job != "first":
                self.event("started", job)
            self.event("progress", job)
            self.event("image", job)
            self.event("done", job)
        self.assertEqual([call[1] for call in self.backend.calls if call[0] == "generate"],
                         ["first", "second", "third"])
        self.assertEqual([call[0] for call in self.backend.calls].count("load"), 1)

    def test_lora_request_validation(self):
        adapter = dict(name="tone", scale=0.7)
        for value in (None, "tone", {}, ["tone"], [dict(name="tone")], [dict(name=1, scale=1)],
                      [dict(name="tone", scale=True)], [dict(name="tone", scale="1")],
                      [dict(name="tone", scale=2.01)], [dict(name="tone", scale=-3)],
                      [dict(name="tone", scale=float("nan"))], [dict(name="tone", scale=float("inf"))],
                      [adapter, adapter], [dict(name=str(i), scale=1) for i in range(5)]):
            for cmd in ("load", "generate"):
                with self.subTest(cmd=cmd, value=value):
                    self.send(cmd, "invalid", **self.request(model="moss", loras=value))
                    self.assertEqual(self.event("error", "invalid")["type"], "bad_request")
        for model in ("zit", "anima"):
            self.generate("unsupported", model=model, loras=[adapter])
            self.assertEqual(self.event("error", "unsupported")["type"], "bad_request")
        loras = [dict(name="min", scale=-2), dict(name="max", scale=2)]
        self.assertEqual(parse_request(dict(cmd="load", id="limits", model="moss", quality=False,
                                            loras=loras)).loras, (("min", -2.0), ("max", 2.0)))
        self.assertEqual(parse_request(dict(cmd="load", id="empty", model="zit", quality=False, loras=[])).loras, ())

    def test_list_loras_bypasses_a_running_and_queued_job(self):
        gate = self.backend.gates["running", 1] = Event()
        self.generate("running", prompt="running", steps=1)
        self.begin("running")
        self.generate("queued", steps=1)
        self.event("queued", "queued")
        with patch("aigc_engine.loras.LORA_DIR", self.directory):
            (self.directory / "tone.safetensors").write_bytes(b"adapter")
            self.send("list_loras", "list")
            self.assertEqual(self.event("loras", "list")["items"], [
            dict(name="tone", size=7, kind="style", trigger=None, default_scale=1.0, edit_format=None,
                 steps=None, cfg=None, shift=None),
            ])
        gate.set()
        for job in ("running", "queued"):
            if job == "queued":
                self.event("started", job)
            self.event("progress", job)
            self.event("image", job)
            self.event("done", job)

    def test_loras_in_image_and_png_and_scale_changes_reload(self):
        adapters = [dict(name="tone", scale=0.7), dict(name="lines", scale=-0.5)]
        self.send("load", "warm", model="moss", quality=False, loras=adapters)
        self.event("loading", "warm")
        self.event("loaded", "warm")
        self.assertEqual(self.worker.loaded.loras, (("tone", 0.7), ("lines", -0.5)))
        for job, value in (("warm-generate", adapters), ("scale", [dict(name="tone", scale=0.8), adapters[1]]),
                           ("removed", [])):
            with self.subTest(job=job):
                self.generate(job, model="moss", loras=value, steps=1)
                if job == "warm-generate":
                    self.event("started", job)
                else:
                    self.begin(job)
                self.event("progress", job)
                image = self.event("image", job)
                self.assertEqual(image["version"], "moss-image-q8-turbo4")
                with Image.open(image["path"]) as png:
                    metadata = json.loads(png.info["aigc"])
                if value:
                    self.assertEqual(image["loras"], value)
                    self.assertEqual(metadata["loras"], value)
                else:
                    self.assertNotIn("loras", image)
                    self.assertNotIn("loras", metadata)
                self.event("done", job)

    def test_bad_lora_has_its_own_error(self):
        self.backend.load_error = BadLora("tone")
        self.generate("bad-adapter", model="moss", loras=[dict(name="tone", scale=1)])
        self.event("loading", "bad-adapter")
        self.assertEqual(self.event("error", "bad-adapter"), dict(event="error", id="bad-adapter", type="bad_lora",
                                                                  message="LoRA tone could not be applied."))

    def test_backend_prepares_adapters_and_preserves_names_on_mflux_failure(self):
        variant = model_variant("moss", False, (("tone", 0.7),))
        mlx = SimpleNamespace(core=SimpleNamespace(set_cache_limit=Mock()))
        with (patch.dict(sys.modules, {"mlx": mlx, "mlx.core": mlx.core}),
              patch.object(Path, "is_dir", return_value=True), patch.object(Path, "is_file", return_value=True),
              patch("aigc_engine.mflux_backend.resolve_lora", return_value=Path("tone.safetensors")) as resolve,
              patch("aigc_engine.mflux_backend.is_edit_lora", return_value=False),
              patch("aigc_engine.mflux_backend.prepare_lora", return_value=Path("tone-100-100.safetensors")) as prepare,
              patch("aigc_engine.mflux_backend.load_moss", side_effect=ValueError(
                  "No LoRA layers were applied from tone-100-100.safetensors.")) as load):
            with self.assertRaisesRegex(BadLora, "LoRA tone could not be applied"):
                MfluxBackend().load(variant)
        resolve.assert_called_once_with("tone")
        prepare.assert_called_once_with(Path("tone.safetensors"))
        load.assert_called_once_with("turbo4", extra_loras=[(Path("tone-100-100.safetensors"), 0.7)])

    def test_backend_loads_edit_before_style_adapters(self):
        self.reference_files()
        edit = resolve_edit_lora("edit")
        variant = model_variant("moss", True, (("tone", 0.7),), edit)
        mlx = SimpleNamespace(core=SimpleNamespace(set_cache_limit=Mock()))
        with (patch.dict(sys.modules, {"mlx": mlx, "mlx.core": mlx.core}),
              patch.object(Path, "is_dir", return_value=True),
              patch.object(Path, "is_file", side_effect=AssertionError("Tried loading a step LoRA")),
              patch("aigc_engine.mflux_backend.resolve_lora", side_effect=lambda name: Path(name + ".safetensors")),
              patch("aigc_engine.mflux_backend.is_edit_lora", return_value=False),
              patch("aigc_engine.mflux_backend.prepare_lora", side_effect=lambda path: path),
              patch("aigc_engine.mflux_backend.load_moss") as load):
            MfluxBackend().load(variant)
        load.assert_called_once_with(None, extra_loras=[(Path("edit.safetensors"), 0.95),
                                                       (Path("tone.safetensors"), 0.7)])

    def test_accel_and_moss_cfg_validation(self):
        base = dict(cmd="generate", id="a", **self.request(model="moss"))
        self.assertNotIn("accel", parse_request(base).args)
        self.assertIs(parse_request(dict(base, accel=False)).args["accel"], False)
        self.assertEqual(parse_request(dict(base, cfg=1)).args["cfg"], 1)
        for invalid in (dict(accel=0), dict(accel="no"), dict(accel=None), dict(cfg=0.5)):
            with self.assertRaises(BadRequest):
                parse_request(dict(base, **invalid))
        with self.assertRaises(BadRequest):
            parse_request(dict(cmd="generate", id="a", **self.request(model="anima", accel=False)))
        self.assertEqual(parse_request(dict(cmd="generate", id="a", **self.request(model="anima", cfg=0.5))).args["cfg"], 0.5)
        edit = dict(base, reference=dict(path="/tmp/example.png", edit_lora="edit"), cfg=0.5)
        self.assertEqual(parse_request(edit).args["cfg"], 0.5)

    def test_accel_off_loads_the_plain_model(self):
        self.generate("plain", model="moss", accel=False, quality=True, cfg=3)
        self.assertEqual(self.event("loading", "plain")["version"], "moss-image-q8")
        self.assertEqual(self.event("loaded", "plain")["version"], "moss-image-q8")
        self.event("started", "plain")
        self.assertIsNone(self.backend.last_variant.lora)

    def test_model_variant_accel(self):
        self.assertEqual(model_variant("moss", False).version, "moss-image-q8-turbo4")
        self.assertEqual(model_variant("moss", True, accel=True).version, "moss-image-q8-dmd8")
        for quality in (False, True):
            variant = model_variant("moss", quality, (("tone", 0.7),), accel=False)
            self.assertEqual((variant.version, variant.lora, variant.loras), ("moss-image-q8", None, (("tone", 0.7),)))
        self.reference_files()
        edit = resolve_edit_lora("edit")
        self.assertEqual(model_variant("moss", True, (), edit, False), model_variant("moss", True, (), edit, True))

    def moss_backend(self, variant):
        backend = MfluxBackend()
        backend.mx = Mock()
        backend.model = Mock(DEFAULT_STEPS=50, DEFAULT_GUIDANCE=3.0)
        request = dict(width=16, height=16, steps=None, prompt="p", cfg=None)
        return backend, request

    def test_backend_moss_lora_and_plain_paths(self):
        generate = lambda backend, variant, request: backend.generate(variant, request, 7, Mock(), Mock())
        turbo = model_variant("moss", False)
        backend, request = self.moss_backend(turbo)
        generate(backend, turbo, request)
        backend.model.generate_image.assert_called_once_with(
            seed=7, prompt="p", width=16, height=16, num_inference_steps=4, guidance=1.0)
        backend, request = self.moss_backend(turbo)
        generate(backend, turbo, dict(request, steps=6, cfg=2.5))
        backend.model.generate_image.assert_called_once_with(
            seed=7, prompt="p", width=16, height=16, num_inference_steps=6, guidance=2.5, negative_prompt="")

        plain = model_variant("moss", False, accel=False)
        backend, request = self.moss_backend(plain)
        generate(backend, plain, request)
        backend.model.generate_image.assert_called_once_with(
            seed=7, prompt="p", width=16, height=16, num_inference_steps=50, guidance=3.0, negative_prompt="")
        backend, request = self.moss_backend(plain)
        generate(backend, plain, dict(request, steps=20, cfg=1))
        backend.model.generate_image.assert_called_once_with(
            seed=7, prompt="p", width=16, height=16, num_inference_steps=20, guidance=1)

    def test_cancel_queued_and_running_keeps_model_loaded(self):
        gate = self.backend.gates["running", 2] = Event()
        self.generate("running", prompt="running", steps=3)
        self.begin("running")
        self.assertEqual(self.event("progress", "running")["step"], 1)
        self.generate("discard", steps=1)
        self.event("queued", "discard")
        self.send("cancel", "cancel-queued", target="discard")
        self.event("cancelled", "discard")
        self.send("cancel", "cancel-running", target="running")
        gate.set()
        self.assertEqual(self.event("progress", "running")["step"], 2)
        self.event("cancelled", "running")
        self.assertEqual(list(self.directory.iterdir()), [])

        self.generate("next", steps=1)
        self.event("started", "next")
        self.event("progress", "next")
        self.event("image", "next")
        self.event("done", "next")
        self.assertEqual([call[0] for call in self.backend.calls], ["load", "generate", "generate"])

    def test_png_collisions_metadata_and_eta(self):
        stem = "20261125-212223_anima-aesthetic-q8"
        occupied = self.directory / f"{stem}.png"
        occupied.write_bytes(b"existing file")
        self.generate("png", quality=True, negative="\u53cd\u5411", cfg=5.5, count=2)
        self.assertEqual(self.begin("png")["count"], 2)
        for index in (1, 2):
            progress = self.event("progress", "png")
            self.assertEqual((progress["index"], progress["step"], progress["steps"]), (index, 1, 2))
            self.assertEqual(progress["eta"], (2 * (2 - index) + 1) * 0.25)
            self.event("progress", "png")
            image = self.event("image", "png")
            path = Path(image["path"])
            self.assertEqual(path.name, f"{stem}-{index + 1}.png")
            with Image.open(path) as png:
                self.assertEqual(set(png.info), {"aigc"})
                self.assertIsInstance(png.info["aigc"], iTXt)
                self.assertEqual(json.loads(png.info["aigc"]), {
                    "prompt": "private prompt \u6a2a", "negative": "\u53cd\u5411", "cfg": 5.5,
                    "created": CREATED.isoformat(), "seed": 41 + index, "seconds": image["seconds"],
                    "model": "anima", "version": "anima-aesthetic-q8", "steps": 2,
                    "width": 16, "height": 16,
                })
        self.event("done", "png")
        self.assertEqual(occupied.read_bytes(), b"existing file")

    def test_nan_retry_uses_incremented_seed(self):
        self.backend.nan_seeds = {42}
        self.generate("nan", steps=1)
        self.begin("nan")
        self.event("progress", "nan")
        self.assertEqual(self.event("retry", "nan"), dict(event="retry", id="nan", index=1,
                                                          reason="nan", old_seed=42, new_seed=1042))
        self.event("progress", "nan")
        self.assertEqual(self.event("image", "nan")["seed"], 1042)
        self.event("done", "nan")

    def test_nan_retry_limit(self):
        self.backend.nan_seeds = {42, 1042, 2042, 3042}
        self.generate("nan", steps=1)
        self.begin("nan")
        for seed in (42, 1042, 2042):
            self.event("progress", "nan")
            self.assertEqual(self.event("retry", "nan")["old_seed"], seed)
        self.event("progress", "nan")
        self.assertEqual(self.event("error", "nan")["type"], "internal")
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_load_switch_unload_and_private_errors(self):
        self.backend.load_error = ModelMissing("private path")
        self.send("load", "missing", model="moss", quality=True)
        self.assertEqual(self.event("loading", "missing")["version"], "moss-image-q8-dmd8")
        self.assertEqual(self.event("error", "missing")["type"], "model_missing")

        self.backend.load_error = None
        self.send("load", "zit", model="zit", quality=True)
        self.event("loading", "zit")
        self.assertEqual(self.event("loaded", "zit")["version"], "z-image-turbo-q8")
        self.assertEqual(model_variant("zit", False), model_variant("zit", True))

        self.backend.generate_error = RuntimeError("Metal out of memory while encoding private prompt \u6a2a")
        self.generate("oom")
        self.begin("oom")
        event = self.event("error", "oom")
        self.assertEqual(event["type"], "oom")
        self.assertNotIn("private prompt", event["message"])

        self.send("unload", "free")
        self.event("unloaded", "free")
        self.assertIsNone(self.backend.resident)

    def test_shutdown_discards_pending_jobs_and_events(self):
        gate = self.backend.gates["running", 2] = Event()
        self.generate("running", prompt="running", steps=3)
        self.begin("running")
        self.event("progress", "running")
        self.generate("discard")
        self.event("queued", "discard")
        self.assertFalse(self.send("shutdown", "stop"))
        gate.set()
        self.thread.join(5)
        self.assertFalse(self.thread.is_alive())
        self.assertTrue(self.events.empty())
        self.assertEqual([call[0] for call in self.backend.calls], ["load", "generate", "unload"])
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_serve_emits_ready_and_only_json_lines(self):
        output = io.StringIO()
        serve(['{', '{"cmd":"shutdown","id":"stop"}'], output, FakeBackend())
        ready, error = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(ready["event"], "ready")
        self.assertEqual(set(ready), {"event", "engine_version", "mflux_version", "python_version", "protocol_version",
                                      "capabilities", "backend"})
        self.assertEqual((error["event"], error["type"], error["id"]), ("error", "bad_request", None))


class QwenPasteTest(unittest.TestCase):
    """What a Qwen whole-picture edit becomes on a flat ground (the app's AI Edit): a new outfit is taken whole."""

    SIZE = (400, 600)

    def setUp(self):
        self.enterContext(patch("aigc_engine.upscale.present", return_value=False))  # no real model in these tests

    class Segmenter:
        """The person is the dress and the head, found as they stand in the picture it is asked about."""

        def mask(self, image, phrase):
            mask = Image.new("L", image.size, 0)
            if phrase == "person":
                on = np.asarray(image.convert("RGB"), np.float32)
                ground = np.median(on[0], axis=0)
                far = np.abs(on - ground).max(-1) > 20
                far[:, image.width * 7 // 10:] = False  # the prop beside her is not a person
                mask = Image.fromarray(far.astype(np.uint8) * 255)
            return mask

    def pictures(self):
        still = Image.new("RGB", self.SIZE, (128, 128, 128))
        still.paste((150, 150, 150), (100, 200, 240, 520))
        still.paste((230, 190, 170), (150, 60, 200, 200))
        still.paste((35, 35, 45), (300, 120, 380, 520))
        still.paste((200, 190, 170), (30, 300, 36, 480))
        drawn = Image.new("RGB", self.SIZE, (125, 125, 125))
        drawn.paste((200, 40, 50), (110, 200, 230, 330))
        drawn.paste((235, 195, 175), (160, 330, 190, 520))
        drawn.paste((230, 190, 170), (150, 60, 200, 200))
        drawn.paste((60, 35, 45), (300, 120, 380, 520))
        return still, drawn

    def paste(self, still, drawn):
        worker = object.__new__(Worker)
        worker.segmenter = self.Segmenter()
        with patch("worker._segment_model_ready", return_value=True):
            return worker.qwen_paste(still, drawn)

    class HairSegmenter(Segmenter):
        """The hair is what has the hair's colour."""

        def mask(self, image, phrase):
            if phrase != "hair":
                return super().mask(image, phrase)
            on = np.asarray(image.convert("RGB"), np.float32)
            return Image.fromarray((np.abs(on - (200, 190, 170)).max(-1) < 12).astype(np.uint8) * 255)

    def hair_warnings(self, tail_drawn):
        still, drawn = self.pictures()
        still.paste((200, 190, 170), (60, 300, 100, 520))  # a long tail of hair over the old dress
        drawn.paste((200, 190, 170), (60, 300, 100, tail_drawn))
        worker = object.__new__(Worker)
        worker.segmenter = self.HairSegmenter()
        with patch("worker._segment_model_ready", return_value=True):
            worker.qwen_paste(still, drawn)
        return worker.warnings

    def test_hair_the_edit_cut_to_the_waist_is_reported(self):
        (item,) = self.hair_warnings(360)
        self.assertEqual((item["kind"], item["part"]), ("region_changed", "hair"))
        self.assertTrue(any(y0 <= 400 and y1 >= 500 and x0 <= 100 and x1 >= 60 for x0, y0, x1, y1 in item["boxes"]), item)

    def test_hair_the_edit_cut_is_put_back_from_the_original(self):
        still, drawn = self.pictures()
        still.paste((200, 190, 170), (60, 300, 100, 520))  # a long tail of hair beside the old dress, over the ground
        drawn.paste((200, 190, 170), (60, 300, 100, 360))
        worker = object.__new__(Worker)
        worker.segmenter = self.HairSegmenter()
        with patch("worker._segment_model_ready", return_value=True):
            pasted, moved, _ = worker.qwen_paste(still, drawn)
        self.assertEqual([w["part"] for w in worker.warnings], ["hair"])
        before = np.asarray(pasted.image).astype(int)
        self.assertGreater(int(np.abs(before[450, 80] - (200, 190, 170)).max()), 20, "cut in the paste")
        calls = []
        out, passes = worker.reattach_hair(still, moved, pasted.image, lambda p, t, w: calls.append(p) or p)
        pixels = np.asarray(out).astype(int)
        self.assertLessEqual(int(np.abs(pixels[450, 80] - (200, 190, 170)).max()), 3, "the tail is back")
        self.assertEqual(passes, len(calls))
        self.assertEqual(worker.final_hair_warnings(out), [], "hair back to its extent: no warning")
        (item,) = worker.final_hair_warnings(pasted.image)
        self.assertEqual(item["part"], "hair")

    def test_hair_the_edit_kept_is_not_reported(self):
        self.assertEqual(self.hair_warnings(520), [])
        self.assertEqual(self.hair_warnings(500), [])

    def test_a_new_outfit_on_a_flat_ground_is_taken_whole_and_leaves_no_ghost(self):
        still, drawn = self.pictures()
        pasted, moved, only = self.paste(still, drawn)
        out = np.asarray(pasted.image).astype(int)
        self.assertEqual(out[250, 150].tolist(), [200, 40, 50], "the new skirt")
        self.assertLessEqual(int(np.abs(out[400, 94:106] - 128).max()), 2, "the old dress and its outline")
        self.assertLessEqual(int(np.abs(out[320:460, 30:36] - 128).max()), 2, "the tail of hair the edit cut off")
        self.assertEqual(out[300, 340].tolist(), [35, 35, 45], "the prop is the original's")
        self.assertLessEqual(int(np.abs(out[300, 270] - 128).max()), 1, "the ground beside the prop")
        self.assertLessEqual(int(np.abs(np.asarray(moved)[5, 5].astype(int) - 128).max()), 1, "the ground matched")

    def test_a_wing_the_edit_took_out_goes_and_a_ground_of_another_colour_is_not_taken(self):
        still, drawn = self.pictures()
        still.paste((90, 60, 100), (20, 300, 80, 360))
        pasted, _, _ = self.paste(still, drawn)
        out = np.asarray(pasted.image).astype(int)
        self.assertLessEqual(int(np.abs(out[300:360, 20:80] - 128).max()), 1, "the wing")
        self.assertEqual(out[300, 340].tolist(), [35, 35, 45], "the prop")
        blue = Image.new("RGB", self.SIZE, (30, 60, 200))
        blue.paste(drawn.crop((100, 60, 240, 520)), (100, 60))
        pasted, _, _ = self.paste(still, blue)
        out = np.asarray(pasted.image).astype(int)
        self.assertLessEqual(int(np.abs(out[5, 5] - 128).max()), 1, "the original's ground stays")

    def test_rebuilt_only_takes_a_whole_new_outfit_or_nothing(self):
        still, drawn = self.pictures()
        worker = object.__new__(Worker)
        worker.segmenter = self.Segmenter()
        with patch("worker._segment_model_ready", return_value=True):
            taken = worker.qwen_paste(still, drawn, rebuilt_only=True)
            smile = still.copy()
            smile.paste((120, 30, 30), (165, 120, 185, 130))
            self.assertIsNone(worker.qwen_paste(still, smile, rebuilt_only=True), "a smile is no new outfit")
        out = np.asarray(taken[0].image).astype(int)
        self.assertEqual(out[250, 150].tolist(), [200, 40, 50], "the new skirt")
        self.assertEqual(out[300, 340].tolist(), [35, 35, 45], "the prop is the original's")

    def test_a_new_outfit_drawn_a_pixel_or_two_larger_or_smaller_than_the_original_is_pasted(self):
        # Drawn at 1568 x 2448 of a 1567 x 2446 still, the paste came out at the drawing's size and the original was
        # brought back from the still's own resolution: the two could not be laid over each other (a ValueError,
        # reported as a bad request). Smaller, the paste is at the original's resolution.
        still, drawn = self.pictures()
        for crop in ((0, 0, 399, 599), (0, 0, 398, 598)):
            pasted, moved, _ = self.paste(still.crop(crop), drawn)
            self.assertEqual(pasted.image.size, drawn.size)
            out = np.asarray(pasted.image).astype(int)
            self.assertEqual(out[250, 150].tolist(), [200, 40, 50], "the new skirt")
            self.assertEqual(out[300, 340].tolist(), [35, 35, 45], "the prop is the original's")
        pasted, _, _ = self.paste(still, drawn.resize((200, 300), Image.NEAREST))
        self.assertEqual(pasted.image.size, still.size)
        out = np.asarray(pasted.image).astype(int)
        self.assertEqual(out[300, 340].tolist(), [35, 35, 45], "the prop is the original's, at its resolution")
        self.assertLessEqual(int(np.abs(out[250, 150] - [200, 40, 50]).max()), 2, "the new skirt")

    def follow(self, still, drawn):
        worker = object.__new__(Worker)
        worker.segmenter = self.Segmenter()
        with patch("worker._segment_model_ready", return_value=True):
            return worker.follow_paste(still, drawn)

    def test_a_moss_edit_that_redrew_the_figure_is_taken_whole_and_leaves_nothing_of_the_old_one(self):
        from aigc_engine.paste_back import follow_back

        still, drawn = self.pictures()
        still.paste((136, 136, 136), (60, 250, 100, 300))  # a faint remnant of the old figure, below a change
        by_blocks = follow_back(still, drawn)
        self.assertGreater(int(np.asarray(by_blocks.image)[270, 80, 0]), 130, "block by block keeps it")
        refuse = AssertionError("followed the old outlines")
        with patch("aigc_engine.paste_back.follow_aligned", side_effect=refuse):
            out = np.asarray(self.follow(still, drawn).image).astype(int)
        self.assertEqual(out[250, 150].tolist(), [200, 40, 50], "the new skirt, where it was drawn")
        self.assertEqual(out[500, 175].tolist(), [235, 195, 175], "the new leg to the bottom of its drawing")
        self.assertLessEqual(int(np.abs(out[250:300, 60:100] - 128).max()), 1, "the old remnant")
        self.assertLessEqual(int(np.abs(out[400, 94:106] - 128).max()), 2, "the old dress and its outline")
        self.assertEqual(out[300, 340].tolist(), [35, 35, 45], "the prop is the original's")

    def test_a_partial_moss_edit_or_one_without_segmentation_is_taken_along_the_outlines(self):
        from aigc_engine.paste_back import follow_back

        still, drawn = self.pictures()
        smile = still.copy()
        smile.paste((120, 30, 30), (165, 120, 185, 130))
        self.assertEqual(self.follow(still, smile).image.tobytes(), follow_back(still, smile).image.tobytes())
        worker = object.__new__(Worker)
        worker.segmenter = None
        with patch("worker._segment_model_ready", return_value=False):
            self.assertEqual(worker.follow_paste(still, drawn).image.tobytes(), follow_back(still, drawn).image.tobytes())

    def test_the_commands_and_the_reference_pictures_are_announced(self):
        output = io.StringIO()
        serve(['{"cmd":"shutdown","id":"stop"}'], output, FakeBackend())
        ready = json.loads(output.getvalue().splitlines()[0])
        self.assertEqual(ready["capabilities"], [*COMMANDS, "reference_extra", "full_size", "reference_zones", "reference_outfit", "outfit_base",
                                                 "let_go", "change", "base_strap", "base_grown", "change_body",
                                                 "texts", "keep_prompt"])

    class FaceSegmenter(Segmenter):
        """Adds the face: the skin-coloured pixels of the head, in whichever picture it is asked about."""

        def mask(self, image, phrase):
            if phrase == "hand":
                hand = np.zeros((image.height, image.width), np.uint8)
                hand[185:235, 160:190] = 255
                return Image.fromarray(hand)
            if phrase not in ("face", "glasses"):
                return super().mask(image, phrase)
            on = np.asarray(image.convert("RGB"), np.float32)
            skin = (np.abs(on - (230, 190, 170)).max(-1) < 12) | (np.abs(on - (40, 30, 30)).max(-1) < 12)
            skin[210:] = False
            skin[:, :140] = False
            skin[:, 210:] = False
            return Image.fromarray(skin.astype(np.uint8) * 255 if phrase == "face" else np.zeros(skin.shape, np.uint8))

    def test_a_cap_over_the_forehead_is_the_edits_and_the_face_below_it_the_originals(self):
        # The brim made the whole face count as changed, so the original's face went too (eyes, their highlights).
        still, drawn = self.pictures()
        for x in (158, 180):
            still.paste((40, 30, 30), (x, 120, x + 12, 128))
            still.paste((255, 255, 255), (x + 3, 121, x + 6, 124))
            drawn.paste((46, 36, 36), (x, 120, x + 12, 128))  # drawn again, softer, without the highlight
        drawn.paste((40, 60, 160), (140, 50, 210, 96))  # the cap
        worker = object.__new__(Worker)
        worker.segmenter = self.FaceSegmenter()
        with patch("worker._segment_model_ready", return_value=True):
            pasted, _, _ = worker.qwen_paste(still, drawn)
        out = np.asarray(pasted.image).astype(int)
        self.assertEqual(out[70, 175].tolist(), [40, 60, 160], "the cap")
        self.assertEqual(out[122, 162].tolist(), [255, 255, 255], "the original's highlight")
        self.assertEqual(out[124, 182].tolist(), [40, 30, 30], "the original's eye")
        self.assertEqual(out[170, 175].tolist(), [230, 190, 170], "the original's cheek")

    def test_a_hand_held_to_the_chin_is_whole_from_one_source(self):
        # A glove under the chin: the top of it counted as the face's, the original's pixels, the rest the drawing's,
        # a sharpness seam through its knuckles.
        from PIL import ImageFilter

        still, drawn = self.pictures()
        still.paste((250, 250, 250), (160, 190, 190, 235))
        for y in range(190, 235, 8):
            still.paste((200, 200, 200), (160, y, 190, y + 3))
        drawn.paste(still.crop((160, 190, 190, 210)).filter(ImageFilter.GaussianBlur(1.2)), (160, 190))
        drawn.paste((60, 60, 200), (160, 210, 190, 235))
        worker = object.__new__(Worker)
        worker.segmenter = self.FaceSegmenter()
        with patch("worker._segment_model_ready", return_value=True):
            pasted, _, _ = worker.qwen_paste(still, drawn)
            whole = np.asarray(pasted.image).astype(int)
            with patch("aigc_engine.paste_back.hands_apart", lambda faces, *a: (faces, None)):
                split = np.asarray(worker.qwen_paste(still, drawn)[0].image).astype(int)
        for y in (192, 200, 208):
            self.assertLessEqual(int(np.abs(whole[y, 175] - np.asarray(drawn)[y, 175]).max()), 2, y)
        self.assertEqual(whole[225, 175].tolist(), [60, 60, 200])
        self.assertTrue(any(int(np.abs(split[y, 175] - np.asarray(drawn)[y, 175]).max()) > 8 for y in (192, 200, 208)),
                        "without it the top of the glove is the original's")

    def test_a_smile_on_a_flat_ground_keeps_the_original_around_it(self):
        still, _ = self.pictures()
        drawn = still.copy()
        drawn.paste((120, 30, 30), (165, 120, 185, 130))
        pasted, _, _ = self.paste(still, drawn)
        out = np.asarray(pasted.image).astype(int)
        self.assertEqual(out[400, 110].tolist(), [150, 150, 150], "the dress as it was")


if __name__ == "__main__":
    unittest.main()
