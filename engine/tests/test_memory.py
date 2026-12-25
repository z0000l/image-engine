import io
import logging
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from queue import Queue
from threading import Thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aigc_engine import memory, outpaint, paths, qwen_edit, upscale  # noqa: E402
from aigc_engine.mflux_backend import MfluxBackend  # noqa: E402
from aigc_engine.models import generate_moss, load_moss, model_variant  # noqa: E402
from test_worker import CREATED, FakeBackend  # noqa: E402
from worker import Worker  # noqa: E402


class MemoryDetectionAndCacheLimitTest(unittest.TestCase):
    def setUp(self):
        memory.unified_memory_bytes.cache_clear()
        self.addCleanup(memory.unified_memory_bytes.cache_clear)

    def test_unified_memory_reads_sysctl_once_without_subprocess(self):
        with (patch.object(subprocess, "run", side_effect=AssertionError("subprocess.run")),
              patch.object(subprocess, "Popen", side_effect=AssertionError("subprocess.Popen"))):
            first = memory.unified_memory_bytes()
            second = memory.unified_memory_bytes()
        self.assertIsNotNone(first)
        self.assertGreater(first, 0)
        self.assertEqual(first, second)
        self.assertGreaterEqual(memory.unified_memory_bytes.cache_info().hits, 1)

    def test_unified_memory_falls_back_to_os_sysconf_when_sysctl_fails(self):
        class FailingLibc:
            def sysctlbyname(self, *args):
                return -1

        with (patch.object(memory, "_libc", return_value=FailingLibc()),
              patch("os.sysconf", side_effect=[1024, 4096])):
            self.assertEqual(memory.unified_memory_bytes(), 1024 * 4096)

    def test_cache_limit_is_512_mb_at_or_below_32_gb_and_2_gb_above(self):
        for gb in (16, 24, 32):
            with self.subTest(gb=gb):
                self.assertEqual(memory.mlx_cache_limit_bytes(gb * memory.GB), 512 * memory.MB)
        for total in (32 * memory.GB + 1, 48 * memory.GB, 64 * memory.GB, 128 * memory.GB):
            with self.subTest(total=total):
                self.assertEqual(memory.mlx_cache_limit_bytes(total), 2 * memory.GB)

    def test_configure_mlx_cache_applies_machine_limit_across_backends(self):
        mlx = SimpleNamespace(core=SimpleNamespace(set_cache_limit=Mock(), clear_cache=Mock(), eval=Mock()))
        variant = model_variant("moss", False)

        for total_gb, expected in ((24, 512 * memory.MB), (64, 2 * memory.GB)):
            mlx.core.set_cache_limit.reset_mock()
            with (patch.object(memory, "unified_memory_bytes", return_value=total_gb * memory.GB),
                  patch.dict(sys.modules, {"mlx": mlx, "mlx.core": mlx.core}),
                  patch.object(Path, "is_dir", return_value=True),
                  patch.object(Path, "is_file", return_value=True),
                  patch("aigc_engine.mflux_backend.load_moss", return_value=object())):
                MfluxBackend().load(variant)
            mlx.core.set_cache_limit.assert_called_once_with(expected)

        with tempfile.TemporaryDirectory() as directory:
            picture = Path(directory) / "picture.png"
            Image.new("RGB", (64, 64)).save(picture)

            class FakeQwen:
                def __init__(self, *args, **kwargs):
                    self.callbacks = SimpleNamespace(register=lambda *a: None)
                    self._encode_prompt = lambda *a: None
                    self.text_encoder = self.vae = None

                def generate_image(self, **kwargs):
                    return SimpleNamespace(image=Image.new("RGB", (kwargs["width"], kwargs["height"])))

                def _vision_reply(self, question, images, max_tokens):
                    return "ok"

            class FakeKlein:
                def __init__(self, *args, **kwargs):
                    self.transformer = self.vae = None

            qwen_mod = SimpleNamespace(QwenImage21Edit=FakeQwen)
            klein_mod = SimpleNamespace(Flux2KleinEdit=FakeKlein)
            config_mod = SimpleNamespace(ModelConfig=SimpleNamespace(qwen_image_21_turbo=lambda: object()))
            for total_gb, expected in ((24, 512 * memory.MB), (64, 2 * memory.GB)):
                mlx.core.set_cache_limit.reset_mock()
                with (patch.object(memory, "unified_memory_bytes", return_value=total_gb * memory.GB),
                      patch.dict(sys.modules, {
                          "mlx": mlx,
                          "mlx.core": mlx.core,
                          "mflux.models.common.config.model_config": config_mod,
                          "mflux.models.qwen21.variants.edit.qwen_image_21_edit": qwen_mod,
                          "mflux.models.flux2.variants.edit.flux2_klein_edit": klein_mod,
                          "mflux.models.common.lora.mapping.lora_saver": SimpleNamespace(LoRASaver=Mock()),
                      })):
                    qwen_edit.edit(picture, "p", 64, 64, 1)
                    qwen_edit.ask(picture, "q")
                    outpaint.Outpainter(directory, Path(directory) / "lora.safetensors")
                self.assertEqual(
                    [call.args[0] for call in mlx.core.set_cache_limit.call_args_list],
                    [expected, expected, expected],
                )

    def test_process_memory_and_log_phase(self):
        stats = memory.process_memory()
        self.assertGreater(stats["rss_bytes"], 0)
        self.assertGreaterEqual(stats["peak_rss_bytes"], stats["rss_bytes"])
        with self.assertLogs("aigc_engine.memory", level="INFO") as captured:
            logged = memory.log_phase("unit_check", step=1)
        self.assertEqual(logged["peak_rss_bytes"], stats["peak_rss_bytes"])
        self.assertIn("memory phase=unit_check", captured.output[0])
        self.assertIn("rss_mb=", captured.output[0])
        self.assertIn("peak_rss_mb=", captured.output[0])
        self.assertIn("step=1", captured.output[0])


class UpscaleClearsTest(unittest.TestCase):
    def test_enlarged_clears_mlx_before_and_empties_mps_after_waifu2x(self):
        events = []
        mlx = SimpleNamespace(core=SimpleNamespace(clear_cache=lambda: events.append("mlx_clear")))
        torch = SimpleNamespace(
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
            mps=SimpleNamespace(empty_cache=lambda: events.append("mps_empty")),
        )

        class RecordingUpscaler:
            def double(self, image):
                events.append("double")
                return image.resize((image.width * 2, image.height * 2), Image.NEAREST)

            def close(self):
                events.append("close")

        with patch.dict(sys.modules, {"mlx": mlx, "mlx.core": mlx.core, "torch": torch}):
            out = upscale.enlarged(Image.new("RGB", (64, 64)), (128, 128), RecordingUpscaler())
        self.assertEqual(out.size, (128, 128))
        self.assertEqual(events, ["mlx_clear", "double", "close", "mps_empty"])

        events.clear()

        class FailingUpscaler(RecordingUpscaler):
            def double(self, image):
                events.append("double_fail")
                raise RuntimeError("boom")

        with (patch.dict(sys.modules, {"mlx": mlx, "mlx.core": mlx.core, "torch": torch}),
              patch("sys.stderr")):
            out = upscale.enlarged(Image.new("RGB", (64, 64)), (128, 128), FailingUpscaler())
        self.assertEqual(out.size, (128, 128))
        self.assertEqual(events, ["mlx_clear", "double_fail", "close", "mps_empty"])

    def test_worker_finish_image_clears_mlx_before_and_mps_after_upscale(self):
        events = []
        mlx = SimpleNamespace(core=SimpleNamespace(clear_cache=lambda: events.append("mlx_clear")))
        torch = SimpleNamespace(
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
            mps=SimpleNamespace(empty_cache=lambda: events.append("mps_empty")),
        )

        class RecordingUpscaler:
            def double(self, image):
                events.append("double")
                return image.resize((image.width * 2, image.height * 2), Image.NEAREST)

            def close(self):
                events.append("close")

        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            loras_dir = tmp / "loras"
            loras_dir.mkdir()
            edit_lora = loras_dir / "edit.safetensors"
            edit_lora.touch()
            edit_lora.with_suffix(".json").write_text('{"kind":"edit","edit_format":"Moss-Image-Edit"}')
            ref = tmp / "ref.png"
            Image.new("RGB", (256, 256), (20, 30, 40)).save(ref)

            backend = FakeBackend()
            out_events = Queue()
            worker = Worker(backend, out_events.put, now=lambda: CREATED)
            thread = Thread(target=worker.run, daemon=True)
            thread.start()
            try:
                with (patch("aigc_engine.loras.LORA_DIR", loras_dir),
                      patch("worker.qwen_edit.present", return_value=False),
                      patch("aigc_engine.upscale.present", return_value=True),
                      patch("aigc_engine.upscale.Upscaler", RecordingUpscaler),
                      patch.dict(sys.modules, {"mlx": mlx, "mlx.core": mlx.core, "torch": torch})):
                    worker.receive(
                        '{"cmd":"generate","id":"full","model":"moss","quality":false,'
                        f'"prompt":"p","width":64,"height":64,"count":1,"seed":1,"output_dir":"{tmp}",'
                        f'"reference":{{"path":"{ref}","edit_lora":"edit"}},"full_size":true}}'
                    )
                    while out_events.get(timeout=5)["event"] != "done":
                        pass
            finally:
                worker.receive('{"cmd":"shutdown","id":"stop"}')
                thread.join(5)
        self.assertIn("double", events)
        double_idx = events.index("double")
        close_idx = events.index("close")
        self.assertEqual(events[double_idx - 1], "mlx_clear")
        self.assertEqual(events[close_idx + 1], "mps_empty")

    def test_worker_paste_back_clears_mlx_before_and_mps_after_upscale(self):
        events = []
        mlx = SimpleNamespace(core=SimpleNamespace(clear_cache=lambda: events.append("mlx_clear")))
        torch = SimpleNamespace(
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
            mps=SimpleNamespace(empty_cache=lambda: events.append("mps_empty")),
        )

        class RecordingUpscaler:
            def double(self, image):
                events.append("double")
                return image.resize((image.width * 2, image.height * 2), Image.NEAREST)

            def close(self):
                events.append("close")

        class StubSegmenter:
            def __init__(self, directory):
                events.append("sam3_init")

            def mask(self, image, phrase):
                mask = Image.new("L", image.size, 0)
                if phrase == "person":
                    mask.paste(255, (10, 10, 110, 110))
                return mask

        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            loras_dir = tmp / "loras"
            loras_dir.mkdir()
            edit_lora = loras_dir / "edit.safetensors"
            edit_lora.touch()
            edit_lora.with_suffix(".json").write_text('{"kind":"edit","edit_format":"Moss-Image-Edit"}')
            sam3_dir = tmp / "sam3"
            sam3_dir.mkdir()
            (sam3_dir / "config.json").touch()
            ref = tmp / "ref.png"
            # Large reference so paste_back invokes enlarge(edited, full.size)
            Image.new("RGB", (256, 256), (20, 30, 40)).save(ref)

            backend = FakeBackend()
            backend.paint = lambda img: img.paste((240, 30, 30), (0, 0, img.width, img.height))
            out_events = Queue()
            worker = Worker(backend, out_events.put, now=lambda: CREATED)
            thread = Thread(target=worker.run, daemon=True)
            thread.start()
            try:
                with (patch("aigc_engine.loras.LORA_DIR", loras_dir),
                      patch("worker.qwen_edit.present", return_value=False),
                      patch("worker.SEGMENT_MODEL", sam3_dir),
                      patch("aigc_engine.upscale.present", return_value=True),
                      patch("aigc_engine.upscale.Upscaler", RecordingUpscaler),
                      patch("aigc_engine.segment.Segmenter", StubSegmenter),
                      patch.dict(sys.modules, {"mlx": mlx, "mlx.core": mlx.core, "torch": torch})):
                    worker.receive(
                        f'{{"cmd":"generate","id":"qwen","model":"moss","quality":false,"edit_model":"qwen",'
                        f'"prompt":"p","width":64,"height":64,"count":1,"seed":1,"output_dir":"{tmp}",'
                        f'"reference":{{"path":"{ref}","edit_lora":"edit"}},"paste_back":true}}'
                    )
                    while out_events.get(timeout=5)["event"] != "done":
                        pass
                self.assertIsNone(worker.segmenter)
            finally:
                worker.receive('{"cmd":"shutdown","id":"stop"}')
                thread.join(5)
        self.assertIn("double", events)
        double_idx = events.index("double")
        close_idx = events.index("close")
        self.assertEqual(events[double_idx - 1], "mlx_clear")
        self.assertEqual(events[close_idx + 1], "mps_empty")


class ZonesAndSegmenterLifecycleTest(unittest.TestCase):
    def test_second_moss_edit_clears_cache_before_sam3_and_releases_sam3_after_zones(self):
        events = []
        mlx = SimpleNamespace(core=SimpleNamespace(clear_cache=lambda: events.append("mlx_clear")))
        torch = SimpleNamespace(
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
            mps=SimpleNamespace(empty_cache=lambda: events.append("mps_empty")),
        )

        class RecordingBackend(FakeBackend):
            def generate(self, variant, args, seed, progress, check_cancelled):
                events.append(("generate", args["prompt"]))
                return super().generate(variant, args, seed, progress, check_cancelled)

        class RecordingSegmenter:
            def __init__(self, directory):
                events.append("sam3_init")

            def mask(self, image, phrase):
                events.append(("sam3_mask", phrase))
                mask = Image.new("L", image.size, 0)
                if phrase in ("person", "torso"):
                    mask.paste(255, (16, 16, 48, 48))
                return mask

        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            loras_dir = tmp / "loras"
            loras_dir.mkdir()
            edit_lora = loras_dir / "edit.safetensors"
            edit_lora.touch()
            edit_lora.with_suffix(".json").write_text('{"kind":"edit","edit_format":"Moss-Image-Edit"}')
            sam3_dir = tmp / "sam3"
            sam3_dir.mkdir()
            (sam3_dir / "config.json").touch()
            ref = tmp / "ref.png"
            Image.new("RGB", (64, 64), (10, 200, 10)).save(ref)
            layer = tmp / "layer.png"
            Image.new("RGBA", (64, 64), (200, 200, 200, 255)).save(layer)

            backend = RecordingBackend()
            out_events = Queue()
            worker = Worker(backend, out_events.put, now=lambda: CREATED)
            thread = Thread(target=worker.run, daemon=True)
            thread.start()
            try:
                with (patch("aigc_engine.loras.LORA_DIR", loras_dir),
                      patch("worker.qwen_edit.present", return_value=False),
                      patch("worker.SEGMENT_MODEL", sam3_dir),
                      patch("worker.POSE_MODEL", tmp / "no-pose.onnx"),
                      patch("aigc_engine.upscale.present", return_value=False),
                      patch("aigc_engine.segment.Segmenter", RecordingSegmenter),
                      patch.dict(sys.modules, {"mlx": mlx, "mlx.core": mlx.core, "torch": torch})):
                    for job_id, prompt in (("first", "p1"), ("second", "p2")):
                        if job_id == "second":
                            events.clear()
                        worker.receive(
                            f'{{"cmd":"generate","id":"{job_id}","model":"moss","quality":false,'
                            f'"prompt":"{prompt}","width":64,"height":64,"count":1,"seed":1,"output_dir":"{tmp}",'
                            f'"reference":{{"path":"{ref}","edit_lora":"edit","outfit":{{"layers":["{layer}"]}}}}}}'
                        )
                        while out_events.get(timeout=5)["event"] != "done":
                            pass
                    self.assertIsNone(worker.segmenter)
                    self.assertIsNone(worker.selection)
                    self.assertEqual([c[0] for c in backend.calls], ["load", "generate", "generate"])
            finally:
                worker.receive('{"cmd":"shutdown","id":"stop"}')
                thread.join(5)

        # Second edit keeps MOSS loaded (no unload), clears MLX before SAM 3, releases SAM 3 before generate.
        self.assertEqual([c[0] for c in backend.calls], ["load", "generate", "generate", "unload"])
        init_idx = events.index("sam3_init")
        gen_idx = events.index(("generate", "p2"))
        self.assertLess(events.index("mlx_clear"), init_idx)
        self.assertGreater(gen_idx, init_idx)
        between = events[init_idx:gen_idx]
        self.assertIn("mlx_clear", between)
        self.assertIn("mps_empty", between)

    def test_outfit_zones_failure_still_releases_sam3(self):
        class FailingSegmenter:
            def __init__(self, directory):
                pass

            def mask(self, image, phrase):
                raise RuntimeError("segmentation boom")

        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            loras_dir = tmp / "loras"
            loras_dir.mkdir()
            edit_lora = loras_dir / "edit.safetensors"
            edit_lora.touch()
            edit_lora.with_suffix(".json").write_text('{"kind":"edit","edit_format":"Moss-Image-Edit"}')
            sam3_dir = tmp / "sam3"
            sam3_dir.mkdir()
            (sam3_dir / "config.json").touch()
            ref = tmp / "ref.png"
            Image.new("RGB", (64, 64), (10, 200, 10)).save(ref)

            worker = Worker(FakeBackend(), Queue().put, now=lambda: CREATED)
            thread = Thread(target=worker.run, daemon=True)
            thread.start()
            try:
                with (patch("aigc_engine.loras.LORA_DIR", loras_dir),
                      patch("worker.qwen_edit.present", return_value=False),
                      patch("worker.SEGMENT_MODEL", sam3_dir),
                      patch("aigc_engine.segment.Segmenter", FailingSegmenter)):
                    worker.receive(
                        f'{{"cmd":"generate","id":"bad","model":"moss","quality":false,'
                        f'"prompt":"p","width":64,"height":64,"count":1,"seed":1,"output_dir":"{tmp}",'
                        f'"reference":{{"path":"{ref}","edit_lora":"edit","outfit":{{}}}}}}'
                    )
                    # Wait until job finishes with error and worker is idle again.
                    while worker.current is not None or worker.segmenter is not None:
                        thread.join(0.01)
                        if not thread.is_alive():
                            break
                        if worker.current is None:
                            break
                self.assertIsNone(worker.segmenter)
            finally:
                worker.receive('{"cmd":"shutdown","id":"stop"}')
                thread.join(5)

    def test_finish_image_releases_sam3_when_loaded_for_paste_back(self):
        events = []
        mlx = SimpleNamespace(core=SimpleNamespace(clear_cache=lambda: events.append("mlx_clear")))

        class StubSegmenter:
            def __init__(self, directory):
                events.append("sam3_init")

            def mask(self, image, phrase):
                mask = Image.new("L", image.size, 0)
                if phrase == "person":
                    mask.paste(255, (8, 8, 56, 56))
                return mask

        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            loras_dir = tmp / "loras"
            loras_dir.mkdir()
            edit_lora = loras_dir / "edit.safetensors"
            edit_lora.touch()
            edit_lora.with_suffix(".json").write_text('{"kind":"edit","edit_format":"Moss-Image-Edit"}')
            sam3_dir = tmp / "sam3"
            sam3_dir.mkdir()
            (sam3_dir / "config.json").touch()
            ref = tmp / "ref.png"
            Image.new("RGB", (64, 64), (15, 18, 29)).save(ref)

            backend = FakeBackend()
            backend.paint = lambda img: img.paste((240, 30, 30), (0, 0, img.width, img.height))
            out_events = Queue()
            worker = Worker(backend, out_events.put, now=lambda: CREATED)
            thread = Thread(target=worker.run, daemon=True)
            thread.start()
            try:
                with (patch("aigc_engine.loras.LORA_DIR", loras_dir),
                      patch("worker.qwen_edit.present", return_value=False),
                      patch("worker.SEGMENT_MODEL", sam3_dir),
                      patch("aigc_engine.upscale.present", return_value=False),
                      patch("aigc_engine.segment.Segmenter", StubSegmenter),
                      patch.dict(sys.modules, {"mlx": mlx, "mlx.core": mlx.core})):
                    worker.receive(
                        f'{{"cmd":"generate","id":"qwen","model":"moss","quality":false,"edit_model":"qwen",'
                        f'"prompt":"p","width":64,"height":64,"count":1,"seed":1,"output_dir":"{tmp}",'
                        f'"reference":{{"path":"{ref}","edit_lora":"edit"}},"paste_back":true}}'
                    )
                    while out_events.get(timeout=5)["event"] != "done":
                        pass
                self.assertIsNone(worker.segmenter)
                self.assertIn("sam3_init", events)
                init_idx = events.index("sam3_init")
                self.assertIn("mlx_clear", events[:init_idx])
                self.assertIn("mlx_clear", events[init_idx + 1:])
            finally:
                worker.receive('{"cmd":"shutdown","id":"stop"}')
                thread.join(5)


class EncoderFreeingAndProgressMemoryTest(unittest.TestCase):
    def test_qwen_edit_frees_text_encoder_and_clears_cache_before_denoising(self):
        events = []
        created_models = []

        class FakeQwen:
            def __init__(self, *args, **kwargs):
                self.text_encoder = SimpleNamespace(visual="eyes", language_model="words", lm_head="answers")
                self.transformer = "transformer"
                self.vae = SimpleNamespace(encoder="vae encoder", quant_conv="its last step",
                                           parameters=lambda: "all of the vae")
                registered = []
                self.callbacks = SimpleNamespace(register=registered.append, registered=registered)
                created_models.append(self)

            def _encode_prompt(self, text, images):
                events.append(("encode", self.text_encoder is not None))
                return ("embeds", "mask")

            def generate_image(self, **kwargs):
                encoded = self._encode_prompt(kwargs["prompt"], kwargs["image_paths"])
                events.append(("after_encode", self.text_encoder is None, encoded))
                for callback in self.callbacks.registered:
                    callback.call_after_loop(latents=None)
                events.append("decode")
                return SimpleNamespace(image=Image.new("RGB", (kwargs["width"], kwargs["height"])))

        with tempfile.TemporaryDirectory() as directory:
            picture = Path(directory) / "pic.png"
            Image.new("RGB", (64, 64)).save(picture)
            mlx = SimpleNamespace(
                set_cache_limit=lambda n: events.append(("limit", n)),
                clear_cache=lambda: events.append("clear"),
                eval=lambda *a: events.append(("eval", a)),
            )
            with patch.dict(sys.modules, {
                "mlx": SimpleNamespace(core=mlx),
                "mlx.core": mlx,
                "mflux.models.common.config.model_config": SimpleNamespace(
                    ModelConfig=SimpleNamespace(qwen_image_21_turbo=lambda: object())),
                "mflux.models.qwen21.variants.edit.qwen_image_21_edit": SimpleNamespace(QwenImage21Edit=FakeQwen),
            }):
                qwen_edit.edit(picture, "p", 64, 64, 1)

        self.assertIn(("encode", True), events)
        self.assertIn(("after_encode", True, ("embeds", "mask")), events)
        encode_idx = events.index(("encode", True))
        after_idx = events.index(("after_encode", True, ("embeds", "mask")))
        self.assertIn("clear", events[encode_idx:after_idx])
        self.assertIsNone(created_models[0].text_encoder)
        # Each part's weights are read right before it computes, and only then: the transformer's once the encoder has
        # gone, the decoder's after the last step, those of the encoder's answers never.
        self.assertLess(events.index(("eval", (["eyes", "words"],))), encode_idx)
        self.assertIn(("eval", (["vae encoder", "its last step", "transformer"],)),
                      events[events.index("clear", encode_idx):after_idx])
        self.assertEqual(events[after_idx + 1:after_idx + 3], [("eval", (["all of the vae"],)), "decode"])

    def test_outpainter_caches_prompt_and_frees_text_encoder(self):
        events = []

        class FakeKlein:
            def __init__(self, *args, bake_lora, **kwargs):
                events.append(("bakes", bake_lora))
                self.transformer, self.vae = "transformer", "vae"
                self.text_encoder = SimpleNamespace(embed_tokens="words", layers=[f"layer {n}" for n in range(1, 37)])
                self.model_config = SimpleNamespace(text_encoder_overrides={})
                self.bits = None
                before, in_loop = [], []
                self.callbacks = SimpleNamespace(
                    register=lambda c: (before.append(c), in_loop.append(c)),
                    before_loop_callbacks=lambda: before,
                    in_loop_callbacks=lambda: in_loop,
                )
                self.encode_calls = 0

            def _encode_prompt_pair(self, *, prompt, negative_prompt, guidance):
                self.encode_calls += 1
                events.append(("encode", prompt, self.text_encoder is not None))
                return ("pos", "pids", None, None)

            def generate_image(self, **kwargs):
                out = self._encode_prompt_pair(prompt=kwargs["prompt"], negative_prompt=" ", guidance=kwargs["guidance"])
                events.append(("after_encode", self.text_encoder is None, out))
                return SimpleNamespace(image=Image.new("RGB", (kwargs["width"], kwargs["height"])))

        fake_loader = SimpleNamespace(load_single_local=lambda **kw: None)
        fake_applier = SimpleNamespace(apply_and_quantize_single=lambda **kw: None)
        mlx = SimpleNamespace(
            set_cache_limit=lambda n: None,
            clear_cache=lambda: events.append("clear"),
            eval=lambda *a: events.append(("eval", a)),
        )
        saver = SimpleNamespace(bake_and_strip_lora=lambda transformer: events.append(("bake", transformer)))
        with patch.dict(sys.modules, {
                "mlx": SimpleNamespace(core=mlx),
                "mlx.core": mlx,
                "mflux.models.common.lora.mapping.lora_saver": SimpleNamespace(LoRASaver=saver),
                "mflux.models.flux2.variants.edit.flux2_klein_edit": SimpleNamespace(Flux2KleinEdit=FakeKlein),
                "mflux.models.common.weights.loading.weight_loader": SimpleNamespace(WeightLoader=fake_loader),
                "mflux.models.common.weights.loading.weight_applier": SimpleNamespace(WeightApplier=fake_applier),
                "mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder": SimpleNamespace(
                    Qwen3TextEncoder=lambda **kw: SimpleNamespace(embed_tokens="words", layers=[])),
                "mflux.models.flux2.weights.flux2_weight_definition": SimpleNamespace(
                    Flux2KleinWeightDefinition=SimpleNamespace(
                        get_components=lambda: [SimpleNamespace(name="text_encoder")])),
              }):
            painter = outpaint.Outpainter("/tmp/klein", "/tmp/lora.safetensors")
            # The weights are read before the LoRA goes into them, and the encoder's before it computes.
            self.assertEqual([event for event in events if event != "clear"], [
                ("bakes", False), ("eval", (["transformer"],)), ("bake", "transformer"), ("eval", (["transformer"],))])
            painter.render("/tmp/in.png", 64, 64, "prompt A", 2, 1, lambda *a: None, lambda: None)
            encoded = events.index(("encode", "prompt A", True))
            self.assertLess(events.index(("eval", (["words", *(f"layer {n}" for n in range(1, 28))],))), encoded)
            self.assertLess(encoded, events.index(("eval", (["vae"],))))
            self.assertIsNone(painter.pipeline.text_encoder)
            painter.render("/tmp/in.png", 64, 64, "prompt A", 2, 2, lambda *a: None, lambda: None)
            self.assertEqual(painter.pipeline.encode_calls, 1)
            painter.render("/tmp/in.png", 64, 64, "prompt B", 2, 3, lambda *a: None, lambda: None)
            self.assertEqual(painter.pipeline.encode_calls, 2)
            self.assertIsNone(painter.pipeline.text_encoder)

    def test_load_moss_clears_cache_before_and_frees_text_encoder_after_encoding(self):
        events = []

        class FakeMOSS:
            def __init__(self, **kwargs):
                self.vae = SimpleNamespace(decode_mode=None)
                self.transformer = "transformer"
                self.text_encoder = object()
                self.tokenizers = {"qwen3_5": object()}
                self.prompt_cache = {}

            @staticmethod
            def _encode_prompt(self_model, prompt):
                events.append(("encode_plain", self_model.text_encoder is not None))
                self_model.prompt_cache[prompt] = f"emb:{prompt}"
                return self_model.prompt_cache[prompt]

            def generate_image(self, prompt, negative_prompt, guidance, **_):
                events.append(("draw", self._encode_prompt(prompt), self._encode_prompt(negative_prompt)))

        mlx = SimpleNamespace(
            eval=lambda *a: events.append("transformer read") if a == (["transformer"],) else None,
            clear_cache=lambda: events.append("clear"),
        )
        fake_weight_def = SimpleNamespace(get_components=lambda: [SimpleNamespace(name="text_encoder")])
        fake_loader = SimpleNamespace(load_single_local=lambda **kw: None)
        fake_applier = SimpleNamespace(apply_and_quantize_single=lambda **kw: None)

        with (patch.dict(sys.modules, {
                "mlx": SimpleNamespace(core=mlx),
                "mlx.core": mlx,
                "mflux.models.common.config": SimpleNamespace(
                    ModelConfig=SimpleNamespace(moss_image_sft=lambda: SimpleNamespace(text_encoder_overrides={}))),
                "mflux.models.common.weights.loading.weight_applier": SimpleNamespace(WeightApplier=fake_applier),
                "mflux.models.common.weights.loading.weight_loader": SimpleNamespace(WeightLoader=fake_loader),
                "mflux.models.common_models.qwen3_5": SimpleNamespace(
                    Qwen35TextModel=lambda **kw: SimpleNamespace(parameters=lambda: [])),
                "mflux.models.moss_image.variants": SimpleNamespace(MOSSImage=FakeMOSS),
                "mflux.models.moss_image.weights.moss_image_weight_definition": SimpleNamespace(
                    MOSSImageWeightDefinition=fake_weight_def),
                "mflux.models.flux2.model.flux2_vae.vae": SimpleNamespace(
                    Flux2VAE=SimpleNamespace(DECODE_LOW_MEMORY="low")),
                "aigc_engine.moss_vision": SimpleNamespace(
                    encode_reference_images=lambda refs, side: events.append("vision") or (),
                    encode_edit_prompts=lambda prompts, tok, enc, vis: [
                        events.append(("encode_edit", enc is not None)) or (p, None) for p in prompts
                    ]),
              }),
              patch("aigc_engine.loras.enable_lokr"),
              patch("aigc_engine.models._without_moss_text_encoder")):
            model = load_moss("turbo4", apply_fix=False)
            self.assertIsNone(model.text_encoder)
            events.clear()
            out = model._encode_prompt("hello")
            self.assertEqual(out, "emb:hello")
            self.assertIsNone(model.text_encoder)
            self.assertEqual(events, ["clear", ("encode_plain", True), "clear", "transformer read"])

            # With CFG both prompts are read while the encoder is there once, not one more time beside the transformer.
            events.clear()
            generate_moss(model, 1, "a cat", 64, 64, 4, guidance=4.0)
            self.assertEqual(events, ["clear", ("encode_plain", True), ("encode_plain", True), "clear",
                                      "transformer read", ("draw", "emb:a cat", "emb:")])

            events.clear()
            ref = SimpleNamespace(sha256="abc", image=Image.new("RGB", (32, 32)))
            edit_out = model._encode_edit_prompts(["hello"], [ref], "ai-toolkit", True)
            self.assertEqual(edit_out, (("hello", None),))
            self.assertIsNone(model.text_encoder)
            self.assertEqual(events, ["clear", "vision", ("encode_edit", True), "clear", "transformer read"])

    def test_the_command_line_reads_the_model_before_it_draws(self):
        events = []

        class Command:
            @staticmethod
            def load(args):
                return "model"

            @staticmethod
            def generate(model, args, seed, prompt):
                events.append(prompt)
                return SimpleNamespace(save=lambda path, **_: events.append("saved"))

        with (tempfile.TemporaryDirectory() as out, patch.object(paths, "use_engine_python"),
              patch("aigc_engine.models.command_args", return_value=(Command, SimpleNamespace())),
              patch.object(memory, "configure_mlx_cache"),
              patch.object(memory, "read_weights", side_effect=lambda *parts: events.append(parts)),
              patch.object(sys, "argv", ["gen.py", "-m", "zit", "-o", out, "a cat"]),
              patch.object(sys, "stdout", io.StringIO()), patch.object(sys, "stderr", io.StringIO())):
            runpy.run_path(str(Path(__file__).resolve().parents[1] / "gen.py"), run_name="__main__")
        self.assertEqual(events, [("model",), "a cat", "saved"])

    def test_worker_progress_events_and_phase_logs_report_resident_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            out_events = Queue()
            worker = Worker(FakeBackend(), out_events.put, now=lambda: CREATED)
            thread = Thread(target=worker.run, daemon=True)
            thread.start()
            try:
                with self.assertLogs("aigc_engine.memory", level="INFO") as captured:
                    worker.receive(
                        f'{{"cmd":"generate","id":"mem","model":"anima","quality":false,'
                        f'"prompt":"p","width":16,"height":16,"count":1,"seed":1,"steps":2,"output_dir":"{directory}"}}'
                    )
                    seen = []
                    while True:
                        ev = out_events.get(timeout=5)
                        seen.append(ev)
                        if ev["event"] == "done":
                            break
            finally:
                worker.receive('{"cmd":"shutdown","id":"stop"}')
                thread.join(5)
        progress = [e for e in seen if e["event"] == "progress"]
        self.assertEqual(len(progress), 2)
        for p in progress:
            self.assertIsInstance(p["rss_bytes"], int)
            self.assertIsInstance(p["peak_rss_bytes"], int)
            self.assertGreater(p["rss_bytes"], 0)
            self.assertGreaterEqual(p["peak_rss_bytes"], p["rss_bytes"])
        joined = "\n".join(captured.output)
        self.assertIn("memory phase=loaded", joined)
        self.assertIn("memory phase=image_done", joined)

    def test_worker_main_wires_memory_logger_to_diagnostics(self):
        import worker as worker_mod

        memory_logger = logging.getLogger("aigc_engine.memory")
        orig_handlers = list(memory_logger.handlers)
        orig_level = memory_logger.level
        orig_propagate = memory_logger.propagate
        lora_logger = logging.getLogger("aigc_engine.loras")
        orig_lora_handlers = list(lora_logger.handlers)
        orig_lora_propagate = lora_logger.propagate
        try:
            import os
            with (tempfile.TemporaryDirectory() as directory):
                diag_path = Path(directory) / "diag.log"
                out_path = Path(directory) / "out.jsonl"
                in_path = Path(directory) / "in.jsonl"
                in_path.write_bytes(b'{"cmd":"shutdown","id":"stop"}\n')
                with (open(in_path, "rb") as in_f, open(out_path, "wb") as out_f, open(diag_path, "wb") as err_f):
                    fake_stdin = SimpleNamespace(fileno=lambda: in_f.fileno())
                    fake_stdout = SimpleNamespace(fileno=lambda: out_f.fileno())
                    fake_stderr = SimpleNamespace(fileno=lambda: err_f.fileno())

                    orig_serve = worker_mod.serve

                    def fake_serve(source, output, backend, model_lock=None):
                        memory.log_phase("diag_check")
                        orig_serve(source, output, FakeBackend(), model_lock=None)

                    with (patch.object(worker_mod.sys, "stdin", fake_stdin),
                          patch.object(worker_mod.sys, "stdout", fake_stdout),
                          patch.object(worker_mod.sys, "stderr", fake_stderr),
                          patch.object(os, "dup2"),
                          patch.object(worker_mod, "ModelLock", return_value=None),
                          patch.object(worker_mod.backends, "image_backend", FakeBackend),
                          patch.object(worker_mod, "serve", side_effect=fake_serve)):
                        worker_mod.main()
                diag_text = diag_path.read_text(encoding="utf-8")
                self.assertIn("memory phase=diag_check", diag_text)
        finally:
            memory_logger.handlers[:] = orig_handlers
            memory_logger.setLevel(orig_level)
            memory_logger.propagate = orig_propagate
            lora_logger.handlers[:] = orig_lora_handlers
            lora_logger.propagate = orig_lora_propagate


if __name__ == "__main__":
    unittest.main()
