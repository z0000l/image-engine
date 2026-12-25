"""Jobs that fail for lack of memory or because the graphics card stopped answering (fakes only)."""

import errno
import sys
import unittest
from pathlib import Path
from queue import Empty
from threading import Event
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from PIL import Image  # noqa: E402

from aigc_engine import backends, loras, memory, safe_http, upscale  # noqa: E402
from aigc_engine.moss_reference import ReferenceImage  # noqa: E402
from aigc_engine.pytorch import attention, device as devices, residency  # noqa: E402
from test_outpaint import FakeOutpainter, WorkerCase  # noqa: E402
from test_worker import CREATED  # noqa: E402
from worker import Worker  # noqa: E402


def windows_error(number):
    error = OSError(22, "Windows says no")
    error.winerror = number
    return error


RUN_OUT = dict(
    python=MemoryError(),
    card=torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB."),
    cuda=RuntimeError("CUDA error: out of memory"),
    hip=RuntimeError("HIP error: hipErrorOutOfMemory"),
    cudnn=RuntimeError("cuDNN error: CUDNN_STATUS_NOT_ENOUGH_MEMORY"),
    windows_allocator=RuntimeError("[enforce fail at alloc_cpu.cpp:121] data. DefaultCPUAllocator: not enough memory: "
                                   "you tried to allocate 201326592 bytes."),
    posix_allocator=RuntimeError("DefaultCPUAllocator: can't allocate memory: you tried to allocate 100 bytes."),
    paging_file=windows_error(1455),
    safetensors=OSError("The paging file is too small for this operation to complete. (os error 1455)"),
    # Windows in Chinese: "the paging file is too small to complete the operation".
    safetensors_chinese=OSError("\u9875\u9762\u6587\u4ef6\u592a\u5c0f\uff0c\u65e0\u6cd5\u5b8c\u6210\u64cd\u4f5c\u3002 (os error 1455)"),
    mapping=OSError(errno.ENOMEM, "Cannot allocate memory"),
    torch_mapping=RuntimeError("Couldn't map view of shared file <>, error code: <1455>"),
)
OTHER = (RuntimeError("CUDA error: an illegal memory access was encountered"), RuntimeError("CUDA error: unknown error"),
         OSError(errno.ENOENT, "No such file"), windows_error(5), ValueError("no"), KeyError("memory"))


class ClassifyTest(unittest.TestCase):
    def test_every_way_of_saying_there_is_no_memory(self):
        for name, error in RUN_OUT.items():
            self.assertTrue(memory.out_of_memory(error), name)
        for error in OTHER:
            self.assertFalse(memory.out_of_memory(error), error)

    def test_what_an_error_came_of_counts(self):
        try:
            try:
                raise MemoryError()
            except MemoryError as error:
                raise RuntimeError("could not build the model") from error
        except RuntimeError as error:
            self.assertTrue(memory.out_of_memory(error))

    def test_the_computer_s_memory_is_not_the_card_s(self):
        """Only a full card makes the keeper try again with less on it."""
        self.assertTrue(devices.is_out_of_memory(RUN_OUT["card"]))
        self.assertTrue(devices.is_out_of_memory(RUN_OUT["cudnn"]))
        self.assertFalse(devices.is_out_of_memory(RUN_OUT["windows_allocator"]))
        self.assertFalse(devices.is_out_of_memory(RUN_OUT["posix_allocator"]))

    def test_a_picture_there_is_no_memory_to_read_is_not_a_bad_picture(self):
        with patch("aigc_engine.moss_reference.Image.open", side_effect=OSError("out of memory when reading image file")), \
                self.assertRaises(MemoryError):
            ReferenceImage.read(Path(__file__))


class FailureTest(WorkerCase):
    """The worker goes on after a lack of memory, with nothing kept, and ends itself when the card is gone."""

    def make_worker(self):
        self.ended = []
        return Worker(self.backend, self.events.put, now=lambda: CREATED, outpainter=FakeOutpainter,
                      exit=self.ended.append)

    def draw(self, req_id, **overrides):
        args = dict(model="anima", quality=False, prompt="p", width=16, height=16, count=1, seed=1, steps=None,
                    output_dir=str(self.out))
        self.send("generate", req_id, **{**args, **overrides})

    def test_a_job_without_memory_is_oom_lets_go_of_everything_and_the_next_one_runs(self):
        for number, (name, error) in enumerate(RUN_OUT.items()):
            with self.subTest(name):
                self.backend.generate_error = error
                self.draw(f"a{number}")
                last = self.finish(f"a{number}")[-1]
                self.assertEqual((last["event"], last["type"]), ("error", "oom"), last)
                self.backend.generate_error = None
                self.draw(f"b{number}")
                events = self.finish(f"b{number}")
                self.assertEqual(events[-1]["event"], "done", events[-1])
                self.assertEqual(self.backend.calls[-2][0], "load")  # loaded anew: the failed job's model went
        self.assertEqual(self.ended, [])

    def test_loading_and_outpainting_without_memory(self):
        for name in ("python", "paging_file", "windows_allocator"):
            with self.subTest(name):
                self.backend.load_error = RUN_OUT[name]
                self.draw("load-" + name)
                self.assertEqual(self.finish("load-" + name)[-1]["type"], "oom")
                self.backend.load_error = None
                FakeOutpainter.error = RUN_OUT[name]
                self.outpaint("out-" + name)
                self.assertEqual(self.finish("out-" + name)[-1]["type"], "oom")
                self.assertIsNone(self.worker.outpainter)
                FakeOutpainter.error = None
                self.outpaint("again-" + name)
                self.assertEqual(self.finish("again-" + name)[-1]["event"], "done")

    def queue_two(self):
        """A job that stops at its first step until the gate opens, and one waiting behind it."""
        gate = self.backend.gates[("p", 1)] = Event()
        self.draw("a")
        for name in ("loading", "loaded", "started"):
            self.event(name, "a")
        self.draw("b")
        self.event("queued", "b")
        return gate

    def fail_at_the_end(self, error):
        def paint(_image):
            raise error
        self.backend.paint = paint

    def test_a_card_that_stopped_answering_ends_the_process_after_saying_so(self):
        gate = self.queue_two()
        self.fail_at_the_end(RuntimeError("CUDA error: unspecified launch failure"))
        with patch.object(backends, "card_lost", return_value=True):
            gate.set()
            last = self.finish("a")[-1]
            self.assertEqual((last["event"], last["type"]), ("error", "no_device"))
            waiting = self.event("error", "b")
            self.assertEqual(waiting["type"], "no_device")
            self.assertIn("stopped answering", waiting["message"])
            self.thread.join(5)
        self.assertEqual(self.ended, [3])
        self.assertRaises(Empty, self.events.get_nowait)

    def test_an_error_with_the_card_still_there_goes_on(self):
        gate = self.queue_two()
        self.fail_at_the_end(RuntimeError("something else"))
        with patch.object(backends, "card_lost", return_value=False):
            gate.set()
            self.assertEqual(self.finish("a")[-1]["type"], "internal")
            self.assertEqual(self.finish("b")[-1]["type"], "internal")
        self.assertEqual(self.ended, [])

    def test_memory_that_cannot_be_given_back_ends_the_process(self):
        def stuck():
            self.backend.unload = lambda: None  # only once: the test's own end unloads too
            raise RuntimeError("CUDA error: unknown error")

        self.backend.unload = stuck
        self.backend.generate_error = MemoryError()
        self.draw("a")
        self.assertEqual(self.finish("a")[-1]["type"], "oom")
        self.thread.join(5)
        self.assertEqual(self.ended, [3])


class CardTest(unittest.TestCase):
    """`device.lost` and what stands in for a card here: a `Device` that says it is one."""

    def setUp(self):
        card = devices.Device("nvidia", torch.device("cuda"), "a card", torch.float32)
        self.enterContext(patch.object(devices, "_current", card))
        self.enterContext(patch.object(torch.cuda, "is_initialized", return_value=True))
        self.enterContext(patch.object(torch.cuda, "synchronize"))

    def test_a_card_that_computes_or_is_only_full_is_there(self):
        ones = torch.ones(1)
        with patch.object(torch, "ones", return_value=ones):
            self.assertFalse(devices.lost())
        with patch.object(torch, "ones", side_effect=torch.OutOfMemoryError("CUDA out of memory.")):
            self.assertFalse(devices.lost())

    def test_a_card_that_fails_or_does_not_answer_is_lost(self):
        with patch.object(torch, "ones", side_effect=RuntimeError("CUDA error: unknown error")):
            self.assertTrue(devices.lost())
        never = Event()
        self.addCleanup(never.set)
        with patch.object(torch, "ones", side_effect=lambda *a, **k: never.wait(5)):
            self.assertTrue(devices.lost(seconds=0.1))

    def test_a_card_nothing_was_put_on_is_not_asked(self):
        with patch.object(torch.cuda, "is_initialized", return_value=False), \
                patch.object(torch, "ones", side_effect=AssertionError("asked")):
            self.assertFalse(devices.lost())


class StartTest(unittest.TestCase):
    def test_a_driver_that_does_not_start_the_card_is_no_card(self):
        self.addCleanup(devices.use, devices._current)
        devices.use(None)
        with patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "device_count", return_value=1), \
                patch.object(torch.cuda, "get_device_properties",
                             side_effect=RuntimeError("CUDA driver initialization failed.\nMore words.")):
            with self.assertRaisesRegex(backends.NoDevice, "driver initialization failed"):
                devices.current()

    def test_a_small_network_runs_on_the_processor_where_there_is_no_card(self):
        with patch.object(devices, "current", side_effect=backends.NoDevice("none")):
            self.assertIsNone(residency.visit(torch.nn.Linear(2, 2), 0, lambda device: self.fail("ran")))


class UpscaleTest(unittest.TestCase):
    def test_an_upscaler_without_memory_fails_the_job_on_a_pc(self):
        class Full:
            closed = False

            def double(self, _image):
                raise MemoryError()

            def close(self):
                self.closed = True

        image, upscaler = Image.new("RGB", (100, 150)), Full()
        with patch.object(backends, "on_torch", return_value=True), self.assertRaises(MemoryError):
            upscale.enlarged(image, (300, 450), upscaler)
        self.assertTrue(upscaler.closed)
        with patch.object(backends, "on_torch", return_value=False):
            self.assertEqual(upscale.enlarged(image, (300, 450), Full()).size, (300, 450))


class LoraTest(unittest.TestCase):
    def test_a_lora_there_is_no_memory_to_convert_is_not_a_bad_lora(self):
        for name in ("paging_file", "cuda"):
            with self.subTest(name), patch("safetensors.safe_open", side_effect=RUN_OUT[name]), \
                    self.assertRaises(type(RUN_OUT[name])):
                loras.prepare_lora(Path(__file__))


class CertificateTest(unittest.TestCase):
    def test_certifi_s_roots_are_added_on_windows_only(self):
        for platform, times in (("darwin", 0), ("win32", 1)):
            with self.subTest(platform), patch.object(sys, "platform", platform), \
                    patch.object(safe_http.ssl, "create_default_context") as made:
                safe_http._context()
                self.assertEqual(made.return_value.load_verify_locations.call_count, times)


class StartOnAFullCardTest(unittest.TestCase):
    def test_a_full_card_does_not_end_the_worker_before_it_said_ready(self):
        card = devices.Device("nvidia", torch.device("cuda"), "a card", torch.float32)
        full = torch.OutOfMemoryError("CUDA out of memory.")
        for where, patches in (("picking", dict(current=Mock(side_effect=full))),
                               ("asking its size", dict(current=Mock(return_value=card),
                                                        total_bytes=Mock(side_effect=RuntimeError(
                                                            "CUDA error: out of memory"))))):
            with self.subTest(where), patch.object(backends, "on_torch", return_value=True), \
                    patch.multiple(devices, **patches):
                told = backends.hardware()
                self.assertEqual((told["backend"], told["device"]), ("none", None))
                self.assertIn("out of memory", told["device_error"])
        with patch.object(backends, "on_torch", return_value=True), \
                patch.object(devices, "current", side_effect=RuntimeError("something else")), \
                self.assertRaisesRegex(RuntimeError, "something else"):
            backends.hardware()


class AttentionTest(unittest.TestCase):
    def test_a_full_card_does_not_decide_about_the_fused_kernel(self):
        with patch("torch.nn.functional.scaled_dot_product_attention",
                   side_effect=torch.OutOfMemoryError("CUDA out of memory.")), \
                self.assertRaises(torch.OutOfMemoryError):
            attention._runs_fused(devices.Device("cpu", torch.device("cpu"), "CPU", torch.float32), torch.float32)


if __name__ == "__main__":
    unittest.main()
