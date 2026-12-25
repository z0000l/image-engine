import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from queue import Queue
from threading import Thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

from aigc_engine.mflux_backend import MfluxBackend, ModelMissing
from aigc_engine.models import model_variant
from aigc_engine.moss_reference import ReferenceEdit, ReferenceImage
from aigc_engine.moss_refine import (
    REFINE_WORK_SIZE,
    crop_image_for_refine,
    crop_reference_for_refine,
    feather_mask,
    map_crop_box,
    mix_start_latents,
    paste_region,
    square_crop_box,
)
from worker import BadRequest, Cancelled, Worker, parse_request

CREATED = datetime.fromisoformat("2026-12-03T22:00:00+01:00")


class PureRefineTest(unittest.TestCase):
    def test_square_crop_box_scales_and_clamps_minimum_side(self):
        # 100 px face scaled by 1.5 -> 150 px centered at (450, 250).
        crop = square_crop_box([0.4, 0.2, 0.5, 0.3], (1000, 1000))
        self.assertEqual(crop, (375, 175, 525, 325))
        self.assertEqual(crop[2] - crop[0], crop[3] - crop[1])

        # Tiny 20 px hand expands to at least 128 px.
        crop = square_crop_box([0.49, 0.49, 0.51, 0.51], (1000, 1000))
        self.assertEqual(crop, (436, 436, 564, 564))

        # Non-square box takes max(width, height) * 1.5.
        crop = square_crop_box([0.4, 0.3, 0.5, 0.5], (1000, 1000))
        self.assertEqual(crop[2] - crop[0], 300)
        self.assertEqual(crop[3] - crop[1], 300)

    def test_square_crop_box_shifts_then_shrinks_within_picture(self):
        # Near top-left corner: shifts inside [0, 128] without shrinking.
        self.assertEqual(square_crop_box([0.01, 0.02, 0.05, 0.06], (1000, 800)), (0, 0, 128, 128))
        # Near bottom-right corner: shifts inside without shrinking.
        self.assertEqual(square_crop_box([0.95, 0.94, 0.99, 0.98], (1000, 800)), (872, 672, 1000, 800))

        # Side larger than narrow dimension shrinks to picture's short side and stays square.
        crop = square_crop_box([0.1, 0.1, 0.9, 0.9], (832, 1248))
        self.assertEqual(crop, (0, 208, 832, 1040))
        self.assertEqual(crop[2] - crop[0], crop[3] - crop[1])

        # Picture smaller than 128 px shrinks to fit.
        crop = square_crop_box([0.2, 0.2, 0.8, 0.8], (64, 96))
        self.assertEqual(crop, (0, 16, 64, 80))

        with self.assertRaises(ValueError):
            square_crop_box([0.1, 0.1, 0.5, 0.5], (0, 100))

    def test_map_crop_box_by_fractions(self):
        # Identity when sizes match.
        self.assertEqual(map_crop_box((100, 200, 300, 400), (1024, 1024), (1024, 1024)), (100, 200, 300, 400))
        # Scaled down and up proportionally.
        self.assertEqual(map_crop_box((100, 200, 300, 400), (1000, 1000), (500, 500)), (50, 100, 150, 200))
        self.assertEqual(map_crop_box((0, 208, 832, 1040), (832, 1248), (1000, 1500)), (0, 250, 1000, 1250))
        # Tiny destination still produces a valid non-empty box inside bounds.
        mapped = map_crop_box((999, 999, 1000, 1000), (1000, 1000), (16, 16))
        self.assertTrue(0 <= mapped[0] < mapped[2] <= 16)
        self.assertTrue(0 <= mapped[1] < mapped[3] <= 16)

    def test_feather_mask_center_falloff_and_border_edges(self):
        # Interior box: all 4 edges feathered over 15% of 200 = 30 px.
        mask = feather_mask((100, 100, 300, 300), (1000, 1000))
        self.assertEqual(mask.shape, (200, 200))
        self.assertEqual(mask.dtype, np.float32)
        self.assertTrue(np.all(mask[30:170, 30:170] == 1.0))
        self.assertEqual(mask[100, 0], 0.0)
        self.assertEqual(mask[100, 199], 0.0)
        self.assertEqual(mask[0, 100], 0.0)
        self.assertEqual(mask[199, 100], 0.0)
        # Cosine midpoint at distance margin/2 = 15 px equals 0.5.
        self.assertAlmostEqual(float(mask[100, 15]), 0.5, places=6)
        np.testing.assert_allclose(mask, mask[:, ::-1], atol=1e-6)
        np.testing.assert_allclose(mask, mask[::-1, :], atol=1e-6)

        # Edges touching picture border stay 1.0 (not feathered).
        left_top = feather_mask((0, 0, 200, 200), (1000, 1000))
        self.assertTrue(np.all(left_top[:170, 0] == 1.0))
        self.assertTrue(np.all(left_top[0, :170] == 1.0))
        self.assertEqual(left_top[0, 199], 0.0)
        self.assertEqual(left_top[199, 0], 0.0)

        right_bottom = feather_mask((800, 800, 1000, 1000), (1000, 1000))
        self.assertTrue(np.all(right_bottom[30:, 199] == 1.0))
        self.assertTrue(np.all(right_bottom[199, 30:] == 1.0))
        self.assertEqual(right_bottom[199, 0], 0.0)

        # Full-frame crop touches all 4 borders -> 1.0 everywhere.
        full = feather_mask((0, 0, 200, 200), (200, 200))
        np.testing.assert_array_equal(full, np.ones((200, 200), dtype=np.float32))

    def test_mix_start_latents_flow_matching(self):
        x0 = np.full((1, 4, 2, 2), 2.0, dtype=np.float32)
        noise = np.full((1, 4, 2, 2), -1.0, dtype=np.float32)
        np.testing.assert_allclose(mix_start_latents(x0, noise, 0.0), x0)
        np.testing.assert_allclose(mix_start_latents(x0, noise, 1.0), noise)
        mixed = mix_start_latents(x0, noise, 0.717)
        self.assertEqual(mixed.dtype, np.float32)
        np.testing.assert_allclose(mixed, 0.283 * 2.0 + 0.717 * (-1.0), rtol=1e-6)

    def test_crop_and_paste_region_blending(self):
        base = Image.fromarray(np.full((400, 400, 3), 20, dtype=np.uint8))
        patch = Image.fromarray(np.full((REFINE_WORK_SIZE, REFINE_WORK_SIZE, 3), 220, dtype=np.uint8))
        crop_box = (100, 100, 300, 300)

        cropped = crop_image_for_refine(base, crop_box)
        self.assertEqual(cropped.size, (REFINE_WORK_SIZE, REFINE_WORK_SIZE))

        ref = Image.fromarray(np.full((200, 200, 3), 128, dtype=np.uint8))
        ref_crop = crop_reference_for_refine(ref, crop_box, base.size)
        self.assertEqual(ref_crop.size, (REFINE_WORK_SIZE, REFINE_WORK_SIZE))

        pasted = paste_region(base, patch, crop_box)
        arr = np.asarray(pasted)
        # Outside crop_box is untouched.
        self.assertTrue(np.all(arr[:100, :] == 20))
        self.assertTrue(np.all(arr[300:, :] == 20))
        self.assertTrue(np.all(arr[:, :100] == 20))
        self.assertTrue(np.all(arr[:, 300:] == 20))
        # Center of crop takes patch value 220.
        self.assertTrue(np.all(arr[135:265, 135:265] == 220))
        # Outer border of crop blends back to 20 (mask == 0 on first pixel).
        self.assertTrue(np.all(arr[100, 100:300] == 20))
        # Intermediate feather pixel transitions smoothly between 20 and 220.
        self.assertTrue(20 < arr[200, 115, 0] < 220)

    def test_reference_image_from_image_preserves_size_and_distinct_hashes(self):
        img_a = Image.new("RGB", (REFINE_WORK_SIZE, REFINE_WORK_SIZE), (10, 20, 30))
        img_b = Image.new("RGB", (REFINE_WORK_SIZE, REFINE_WORK_SIZE), (10, 20, 31))
        ref_a = ReferenceImage.from_image(img_a)
        ref_b = ReferenceImage.from_image(img_b)
        self.assertEqual(ref_a.image.size, (REFINE_WORK_SIZE, REFINE_WORK_SIZE))
        self.assertNotEqual(ref_a.sha256, ref_b.sha256)


class FakeRefineBackend:
    def __init__(self, *, cancel_on_refine_step=None):
        self.calls = []
        self.resident = None
        self.cancel_on_refine_step = cancel_on_refine_step
        self.last_args = None

    def load(self, variant):
        self.resident = variant.version

    def unload(self):
        self.resident = None

    def generate(self, variant, args, seed, progress, check_cancelled):
        self.last_args = args
        self.calls.append((args["prompt"], seed, args.get("refine")))
        main_steps = args["steps"] or 4
        regions = args.get("refine") or ()
        total = main_steps + 2 * len(regions)
        step_num = 0
        for _ in range(main_steps):
            step_num += 1
            progress(step_num, total, 0.25)
            check_cancelled()
        records = []
        for idx, region in enumerate(regions, 1):
            check_cancelled()
            for _ in range(2):
                step_num += 1
                if self.cancel_on_refine_step == step_num:
                    self.worker_cancel()
                progress(step_num, total, 0.25)
                check_cancelled()
            records.append({"box": list(region["box"]), "seconds": 0.5 * idx})
        image = Image.new("RGB", (args["width"], args["height"]), (10, 20, 30))
        result = SimpleNamespace(
            image=image, steps=main_steps, guidance=args.get("cfg") or 1.0, negative_prompt="",
        )
        if records:
            result.refine = records
        return result


class WorkerRefineTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.backend = FakeRefineBackend()
        self.events = Queue()
        self.worker = Worker(self.backend, self.events.put, now=lambda: CREATED)
        self.thread = Thread(target=self.worker.run, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop_worker)

    def stop_worker(self):
        self.send("shutdown", "stop")
        self.thread.join(5)
        self.assertFalse(self.thread.is_alive())

    def send(self, cmd, req_id, **kwargs):
        return self.send_raw(dict(cmd=cmd, id=req_id, **kwargs))

    def send_raw(self, payload):
        return self.worker.receive(json.dumps(payload))

    def event(self, name, req_id):
        event = self.events.get(timeout=5)
        self.assertEqual((event["event"], event["id"]), (name, req_id), event)
        return event

    def reference_files(self, *, trigger=None):
        directory = self.directory / "loras"
        directory.mkdir(exist_ok=True)
        self.enterContext(patch("aigc_engine.loras.LORA_DIR", directory))
        weights = directory / "moss_depth_camera.safetensors"
        weights.touch()
        weights.with_suffix(".json").write_text(json.dumps(dict(
            kind="edit", edit_format="ai-toolkit", trigger=trigger, default_scale=0.6,
            step_lora=True, steps=4, cfg=1.0,
        )))
        image = self.directory / "depth.png"
        Image.new("RGB", (64, 64), (80, 80, 80)).save(image)
        vision = self.directory / "vision.safetensors"
        vision.touch()
        self.enterContext(patch("worker.VISION_WEIGHTS", vision))
        return dict(path=str(image), edit_lora="moss_depth_camera")

    def base_request(self, reference, **overrides):
        req = dict(
            cmd="generate", id="r1", model="moss", quality=False, prompt='{"summary": {}}',
            width=None, height=None, count=1, seed=42, steps=None,
            output_dir=str(self.directory), reference=reference,
        )
        req.update(overrides)
        return req

    def test_parse_request_refine_validation(self):
        ref = dict(path="/tmp/depth.png", edit_lora="moss_depth_camera")
        valid_region = dict(box=[0.1, 0.2, 0.3, 0.4], prompt="detailed face")

        # Valid: absent, empty list, 1..4 regions, integer 0/1 bounds, MOSS JSON prompt.
        parse_request(self.base_request(ref))
        parse_request(self.base_request(ref, refine=[]))
        parse_request(self.base_request(ref, refine=[valid_region] * 4))
        parse_request(self.base_request(ref, refine=[dict(box=[0, 0, 1, 1], prompt='{"face": "sharp"}')]))

        # Refine without reference (even empty list, or on load / another model) -> BadRequest.
        for bad in (
            dict(cmd="generate", id="a", model="moss", quality=False, prompt="p", width=64, height=64,
                 count=1, seed=1, steps=4, output_dir="/tmp", refine=[valid_region]),
            dict(cmd="generate", id="a", model="moss", quality=False, prompt="p", width=64, height=64,
                 count=1, seed=1, steps=4, output_dir="/tmp", refine=[]),
            dict(cmd="generate", id="a", model="anima", quality=False, prompt="p", width=64, height=64,
                 count=1, seed=1, steps=4, output_dir="/tmp", refine=[valid_region]),
            dict(cmd="load", id="a", model="moss", quality=False, refine=[valid_region]),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(BadRequest):
                    parse_request(bad)

        # Invalid refine payloads.
        for bad_refine in (
            None,
            {},
            "bad",
            [valid_region] * 5,
            ["not a dict"],
            [dict(box=[0.1, 0.2, 0.3, 0.4])],
            [dict(prompt="no box")],
            [dict(valid_region, extra=1)],
            [dict(box="0,0,1,1", prompt="p")],
            [dict(box=[0.1, 0.2, 0.3], prompt="p")],
            [dict(box=[0.1, 0.2, 0.3, 0.4, 0.5], prompt="p")],
            [dict(box=[True, 0.2, 0.3, 0.4], prompt="p")],
            [dict(box=[0.1, float("nan"), 0.3, 0.4], prompt="p")],
            [dict(box=[0.1, float("inf"), 0.3, 0.4], prompt="p")],
            [dict(box=[-0.1, 0.2, 0.3, 0.4], prompt="p")],
            [dict(box=[0.1, 0.2, 1.1, 0.4], prompt="p")],
            [dict(box=[0.3, 0.2, 0.3, 0.4], prompt="p")],
            [dict(box=[0.4, 0.2, 0.3, 0.4], prompt="p")],
            [dict(box=[0.1, 0.4, 0.3, 0.4], prompt="p")],
            [dict(box=[0.1, 0.5, 0.3, 0.4], prompt="p")],
            [dict(box=[0.1, 0.2, 0.3, 0.4], prompt="")],
            [dict(box=[0.1, 0.2, 0.3, 0.4], prompt="   \t")],
            [dict(box=[0.1, 0.2, 0.3, 0.4], prompt=123)],
        ):
            with self.subTest(bad_refine=bad_refine):
                with self.assertRaises(BadRequest):
                    parse_request(self.base_request(ref, refine=bad_refine))

    def test_absent_and_empty_refine_produce_identical_output(self):
        reference = self.reference_files()
        outputs = []
        with patch("worker.perf_counter", return_value=10.0):
            for req_id, extra in (("plain", {}), ("empty", dict(refine=[]))):
                self.send_raw(self.base_request(reference, id=req_id, **extra))
                if req_id == "plain":
                    self.event("loading", req_id)
                    self.event("loaded", req_id)
                self.event("started", req_id)
                steps = [self.event("progress", req_id) for _ in range(4)]
                self.assertEqual([s["steps"] for s in steps], [4, 4, 4, 4])
                img_ev = self.event("image", req_id)
                self.event("done", req_id)
                self.assertNotIn("refine", img_ev)
                with Image.open(img_ev["path"]) as png:
                    meta = json.loads(png.info["aigc"])
                self.assertNotIn("refine", meta)
                outputs.append((img_ev, meta, Path(img_ev["path"]).read_bytes()))
        self.assertEqual(outputs[0][1], outputs[1][1])
        self.assertEqual(outputs[0][2], outputs[1][2])

    def test_refine_progress_metadata_and_trigger(self):
        reference = self.reference_files(trigger="DEPTH_TRIG")
        regions = [
            dict(box=[0.4, 0.1, 0.6, 0.3], prompt="sharp eyes and skin"),
            dict(box=[0.2, 0.5, 0.3, 0.6], prompt='{"hand": "five fingers"}'),
        ]
        self.send_raw(self.base_request(reference, id="ref1", refine=regions))
        self.event("loading", "ref1")
        self.event("loaded", "ref1")
        self.event("started", "ref1")
        # 4 main steps + 2 * 2 refine steps = 8 total steps.
        progress = [self.event("progress", "ref1") for _ in range(8)]
        self.assertEqual([(p["step"], p["steps"]) for p in progress], [(i, 8) for i in range(1, 9)])
        image_ev = self.event("image", "ref1")
        self.event("done", "ref1")

        expected_refine = [
            {"box": [0.4, 0.1, 0.6, 0.3], "seconds": 0.5},
            {"box": [0.2, 0.5, 0.3, 0.6], "seconds": 1.0},
        ]
        self.assertEqual(image_ev["steps"], 4)
        self.assertEqual(image_ev["refine"], expected_refine)
        with Image.open(image_ev["path"]) as png:
            meta = json.loads(png.info["aigc"])
        self.assertEqual(meta["steps"], 4)
        self.assertEqual(meta["refine"], expected_refine)
        self.assertEqual(
            [r["prompt"] for r in self.backend.last_args["refine"]],
            ["DEPTH_TRIG. sharp eyes and skin", 'DEPTH_TRIG. {"hand": "five fingers"}'],
        )

    def test_cancellation_during_refine_leaves_no_output(self):
        reference = self.reference_files()
        self.backend.cancel_on_refine_step = 5
        self.backend.worker_cancel = lambda: self.send("cancel", "c1", target="ref-cancel")
        regions = [dict(box=[0.4, 0.1, 0.6, 0.3], prompt="face")]
        self.send_raw(self.base_request(reference, id="ref-cancel", refine=regions))
        self.event("loading", "ref-cancel")
        self.event("loaded", "ref-cancel")
        self.event("started", "ref-cancel")
        for _ in range(5):
            self.event("progress", "ref-cancel")
        self.event("cancelled", "ref-cancel")
        generated = [p for p in self.directory.glob("*.png") if p.name != "depth.png"]
        self.assertEqual(generated, [])


class MossEditRefineTest(unittest.TestCase):
    def setUp(self):
        try:
            import mlx.core as mx
        except ImportError as exc:
            if "No Metal device available" not in str(exc):
                raise
            self.skipTest(str(exc))
        self.mx = mx

    def test_generate_moss_edit_start_step_and_initial_latents(self):
        from aigc_engine.moss_edit import EditConditioning, generate_moss_edit

        mx = self.mx
        recorded_calls = []

        class FakeTransformer:
            def __call__(self, latents, timestep, *pos):
                recorded_calls.append(timestep)
                return mx.ones_like(latents)

        in_loop_steps = []

        class FakeContext:
            def before_loop(self, latents):
                mx.eval(latents)

            def in_loop(self, step, latents):
                in_loop_steps.append(step)

            def after_loop(self, latents):
                pass

        model = SimpleNamespace(
            model_config=SimpleNamespace(requires_sigma_shift=False),
            callbacks=SimpleNamespace(start=lambda **_: FakeContext()),
            vae=SimpleNamespace(decode_packed_latents=lambda latents, tiling_config=None: latents),
            tiling_config=None,
            bits=8,
            lora_paths=None,
            lora_scales=None,
        )
        conditioning = EditConditioning(FakeTransformer(), (mx.zeros((1, 1)), None), None)
        initial = mx.full((1, 128, 4, 4), 2.0, dtype=mx.float32)

        with (patch("aigc_engine.moss_edit.MOSSImageLatentCreator.create_noise",
                    side_effect=AssertionError("create_noise must not be called when initial_latents is given")),
              patch("aigc_engine.moss_edit.ImageUtil.to_image", side_effect=lambda **kw: kw)):
            out = generate_moss_edit(
                model, 123, "region prompt", 64, 64, 4, 1.0, None, conditioning,
                initial_latents=initial, start_step=2,
            )

        # 4-step MOSS schedule is [1.0, 0.91, 0.717, 0.024, 0.0] -> steps 2 and 3.
        self.assertEqual(in_loop_steps, [2, 3])
        self.assertEqual(len(recorded_calls), 2)
        np.testing.assert_allclose(recorded_calls, [717.0, 24.0], rtol=0, atol=1e-2)
        # noise=1 everywhere, latents starts at 2.0, total delta = (0.0 - 0.717) = -0.717 -> 1.283.
        np.testing.assert_allclose(np.array(out["decoded_latents"].astype(mx.float32)), 2.0 - 0.717, rtol=0, atol=1e-2)

        # Also check explicit shift schedule with start_step=2 (does not multiply initial_latents by sigmas[0]).
        recorded_calls.clear()
        in_loop_steps.clear()
        with (patch("aigc_engine.moss_edit.MOSSImageLatentCreator.create_noise",
                    side_effect=AssertionError("create_noise must not be called when initial_latents is given")),
              patch("aigc_engine.moss_edit.ImageUtil.to_image", side_effect=lambda **kw: kw)):
            out_shift = generate_moss_edit(
                model, 123, "region prompt", 64, 64, 4, 1.0, 2.0, conditioning,
                initial_latents=initial, start_step=2,
            )
        from aigc_engine.moss_reference import comfy_flow_sigmas
        expected_sigmas = comfy_flow_sigmas(4, 2.0)
        self.assertEqual(in_loop_steps, [2, 3])
        np.testing.assert_allclose(recorded_calls, (expected_sigmas[2:4] * 1000.0), rtol=0, atol=1e-2)
        np.testing.assert_allclose(
            np.array(out_shift["decoded_latents"].astype(mx.float32)),
            2.0 + (0.0 - float(expected_sigmas[2])), rtol=0, atol=1e-2,
        )

    def test_refine_moss_edit_pipeline_and_cancellation(self):
        from aigc_engine.moss_edit import refine_moss_edit

        mx = self.mx
        main_img = Image.new("RGB", (512, 512), (40, 50, 60))
        ref_img = Image.new("RGB", (256, 256), (180, 180, 180))
        reference = ReferenceImage("depth.png", "deadbeef", ref_img)
        result = SimpleNamespace(image=main_img, steps=4, guidance=1.0, negative_prompt="")

        model = SimpleNamespace(model_config=SimpleNamespace(requires_sigma_shift=False), vae=object())
        regions = [
            {"box": [0.25, 0.25, 0.5, 0.5], "prompt": "face"},
            {"box": [0.6, 0.6, 0.8, 0.8], "prompt": "hand"},
        ]

        seen = []

        def fake_prepare(mdl, prompt, refs, size, edit_format, strength, cfg, check_cancelled):
            self.assertEqual(len(refs), 1)
            self.assertEqual(size, (REFINE_WORK_SIZE, REFINE_WORK_SIZE))
            self.assertEqual(refs[0].image.size, (REFINE_WORK_SIZE, REFINE_WORK_SIZE))
            seen.append(("prepare", prompt, refs[0].sha256))
            return SimpleNamespace(tag=prompt)

        def fake_encode(vae, img):
            self.assertIsInstance(img, Image.Image)
            self.assertEqual(img.size, (REFINE_WORK_SIZE, REFINE_WORK_SIZE))
            return mx.ones((1, 128, 48, 48), dtype=mx.float32)

        def fake_gen(mdl, seed, prompt, width, height, steps, cfg, shift, cond, *, initial_latents, start_step):
            seen.append(("gen", seed, prompt, width, height, steps, start_step, cond.tag))
            self.assertEqual((width, height, steps, start_step), (REFINE_WORK_SIZE, REFINE_WORK_SIZE, 4, 2))
            self.assertEqual(initial_latents.shape, (1, 128, 48, 48))
            return SimpleNamespace(image=Image.new("RGB", (REFINE_WORK_SIZE, REFINE_WORK_SIZE), (200, 210, 220)))

        with (patch("aigc_engine.moss_edit.prepare_edit", side_effect=fake_prepare),
              patch("aigc_engine.moss_edit._encode_latent", side_effect=fake_encode),
              patch("aigc_engine.moss_edit.generate_moss_edit", side_effect=fake_gen)):
            refined = refine_moss_edit(
                model, result, regions, 100, reference, "ai-toolkit", 1.0, 1.0, None, lambda: None,
            )

        self.assertEqual(refined.image.size, (512, 512))
        self.assertEqual(len(refined.refine), 2)
        self.assertEqual([r["box"] for r in refined.refine], [[0.25, 0.25, 0.5, 0.5], [0.6, 0.6, 0.8, 0.8]])
        self.assertTrue(all(isinstance(r["seconds"], float) and r["seconds"] >= 0 for r in refined.refine))
        # Different region indices -> different seeds (101, 102).
        gen_calls = [c for c in seen if c[0] == "gen"]
        self.assertEqual([c[1] for c in gen_calls], [101, 102])
        # Refined pixels appear inside region centers while corners outside stay untouched.
        arr = np.asarray(refined.image)
        np.testing.assert_array_equal(arr[0, 0], [40, 50, 60])
        np.testing.assert_array_equal(arr[192, 192], [200, 210, 220])
        np.testing.assert_array_equal(arr[358, 358], [200, 210, 220])

        # Cancellation between regions aborts before region 2.
        calls_before_cancel = 0

        def cancel_after_first():
            nonlocal calls_before_cancel
            calls_before_cancel += 1
            if calls_before_cancel == 2:
                raise Cancelled()

        with (patch("aigc_engine.moss_edit.prepare_edit", side_effect=fake_prepare),
              patch("aigc_engine.moss_edit._encode_latent", side_effect=fake_encode),
              patch("aigc_engine.moss_edit.generate_moss_edit", side_effect=fake_gen)):
            with self.assertRaises(Cancelled):
                refine_moss_edit(
                    model, SimpleNamespace(image=main_img), regions, 100, reference,
                    "ai-toolkit", 1.0, 1.0, None, cancel_after_first,
                )

    def test_mflux_backend_progress_and_model_missing_during_refine(self):
        edit_lora = SimpleNamespace(name="moss_depth_camera", edit_format="ai-toolkit", default_scale=0.7,
                                    step_lora=True, steps=4, cfg=1.0, shift=None, trigger=None)
        variant = model_variant("moss", False, (), edit_lora)
        backend = MfluxBackend()
        backend.mx = self.mx
        before_list, in_list = [], []

        class FakeCallbacks:
            def register(self, cb):
                before_list.append(cb)
                in_list.append(cb)

            def before_loop_callbacks(self):
                return before_list

            def in_loop_callbacks(self):
                return in_list

        backend.model = SimpleNamespace(DEFAULT_STEPS=50, DEFAULT_GUIDANCE=3.0, callbacks=FakeCallbacks())
        ref = ReferenceImage("d.png", "abc", Image.new("RGB", (64, 64)))
        req = {
            "width": 512, "height": 512, "steps": 4, "prompt": "full body", "cfg": 1.0,
            "_edit": ReferenceEdit(ref, 1.0, None),
            "refine": [{"box": [0.2, 0.2, 0.4, 0.4], "prompt": "face"}],
        }
        progress_events = []

        def fake_main(model, seed, prompt, w, h, steps, cfg, shift, cond, ref_weights=None):
            cb = in_list[-1]
            cb.call_before_loop(latents=self.mx.zeros((1, 1)))
            for t in range(steps):
                cb.call_in_loop(t=t, latents=self.mx.zeros((1, 1)), config=SimpleNamespace(num_inference_steps=steps))
            return SimpleNamespace(image=Image.new("RGB", (w, h)))

        def fake_refine(model, result, regions, seed, reference, edit_format, strength, cfg, shift, check_cancelled):
            cb = in_list[-1]
            cb.call_before_loop(latents=self.mx.zeros((1, 1)))
            for t in (2, 3):
                cb.call_in_loop(t=t, latents=self.mx.zeros((1, 1)), config=SimpleNamespace(num_inference_steps=4))
            result.refine = [{"box": regions[0]["box"], "seconds": 0.1}]
            return result

        with (patch("aigc_engine.moss_edit.prepare_edit", return_value=object()),
              patch("aigc_engine.moss_edit.generate_moss_edit", side_effect=fake_main),
              patch("aigc_engine.moss_edit.refine_moss_edit", side_effect=fake_refine)):
            res = backend.generate(
                variant, req, 7,
                lambda s, tot, dur: progress_events.append((s, tot)),
                lambda: None,
            )

        self.assertEqual(progress_events, [(1, 6), (2, 6), (3, 6), (4, 6), (5, 6), (6, 6)])
        self.assertEqual(res.refine, [{"box": [0.2, 0.2, 0.4, 0.4], "seconds": 0.1}])

        # Absent or empty refine does not invoke refine_moss_edit and keeps main step counts.
        for empty_req in (
            {k: v for k, v in req.items() if k != "refine"},
            {**req, "refine": []},
        ):
            progress_events.clear()
            empty_req["_edit"].conditioning = object()
            with (patch("aigc_engine.moss_edit.generate_moss_edit", side_effect=fake_main),
                  patch("aigc_engine.moss_edit.refine_moss_edit",
                        side_effect=AssertionError("refine_moss_edit must not run"))):
                plain_res = backend.generate(
                    variant, empty_req, 7,
                    lambda s, tot, dur: progress_events.append((s, tot)),
                    lambda: None,
                )
            self.assertEqual(progress_events, [(1, 4), (2, 4), (3, 4), (4, 4)])
            self.assertFalse(hasattr(plain_res, "refine"))

        # Missing vision weights inside refine maps to ModelMissing.
        req["_edit"].conditioning = object()
        with (patch("aigc_engine.moss_edit.generate_moss_edit", side_effect=fake_main),
              patch("aigc_engine.moss_edit.refine_moss_edit", side_effect=FileNotFoundError("vision.safetensors"))):
            with self.assertRaises(ModelMissing):
                backend.generate(variant, req, 7, lambda *_: None, lambda: None)


if __name__ == "__main__":
    unittest.main()
