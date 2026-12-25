"""Where a model's weights are while it runs: all on the card, some of them, or one block at a time."""

import math
import os
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from safetensors.torch import save_file

from torch_parity import ENGINE  # noqa: F401 (puts the engine on the path)

from aigc_engine.pytorch import attention, residency
from aigc_engine.pytorch import device as devices
from aigc_engine.pytorch.checkpoint import Shards
from aigc_engine.pytorch.layers import Linear, LoRA
from aigc_engine.pytorch.residency import FromMemory, Keeper, Model, Whole

DIM, DEPTH = 64, 5


class Chain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.first = Linear(DIM, DIM)
        self.blocks = torch.nn.ModuleList(Linear(DIM, DIM, bias=False) for _ in range(DEPTH))
        self.seen = None

    def forward(self, x):
        x = self.first(x)
        for block in self.blocks:
            x = torch.tanh(block(x)) + x
            if self.seen is not None:
                self.seen.append([layer._buffers["weight"] is not None for layer in self.blocks])
        return x


class ResidencyTest(unittest.TestCase):
    DEVICE = "cpu"

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        devices.use(self.DEVICE)
        self.addCleanup(devices.use, None)
        torch.manual_seed(0)
        weights = {"first.weight": torch.randn(DIM, DIM) / 8, "first.bias": torch.randn(DIM)}
        weights.update({f"blocks.{i}.weight": torch.randn(DIM, DIM) / 8 for i in range(DEPTH)})
        save_file(weights, Path(folder.name) / "model.safetensors")
        self.folder = Path(folder.name)
        self.x = torch.randn(3, DIM)

    def model(self, name="chain"):
        module = Chain()
        model = Model(name, module, Shards(self.folder), module.blocks)
        generator = torch.Generator().manual_seed(1)
        model.add([("blocks.2", LoRA(0.7), {"down": FromMemory(torch.randn(4, DIM, generator=generator)),
                                            "up": FromMemory(torch.randn(DIM, 4, generator=generator))})])
        return model

    def run_model(self, model):
        with torch.inference_mode():
            return model.module(self.x.to(devices.current().torch)).cpu()

    def test_the_same_result_however_much_fits(self):
        model = self.model()
        model.place(math.inf)
        self.assertEqual((model.on_card, model.waiting), (model.bytes, 0))
        whole = self.run_model(model)
        block = max(pack.bytes for pack in model.packs[1:])
        first = model.packs[0].bytes
        for room, waiting in ((model.bytes, 0), (model.bytes - 1, 2), (first + 3 * block, 3), (first + block, DEPTH),
                              (0, DEPTH), (model.bytes, 0)):
            with self.subTest(room=room):
                model.place(room)
                self.assertEqual(model.waiting, waiting)
                self.assertLessEqual(model.on_card + (block if waiting else 0), max(room, first + block))
                torch.testing.assert_close(self.run_model(model), whole, rtol=0, atol=0)
        model.release()
        self.assertEqual((model.on_card, model.waiting), (0, 0))
        self.assertTrue(all(tensor is None for tensor in model.module.blocks[0]._buffers.values()))
        model.place(0)
        torch.testing.assert_close(self.run_model(model), whole, rtol=0, atol=0)

    def test_a_waiting_block_is_on_the_card_only_while_it_runs(self):
        model = self.model()
        model.place(0)
        where = []
        for block in model.module.blocks:
            block.register_forward_pre_hook(lambda *_: where.append(
                [layer._buffers["weight"].device.type if layer._buffers["weight"] is not None else None
                 for layer in model.module.blocks]))
        self.run_model(model)
        for index, seen in enumerate(where):
            self.assertEqual(seen[index], torch.device(self.DEVICE).type)
            self.assertEqual([kind for kind in seen if kind is not None], [seen[index]])
        self.assertTrue(all(block._buffers["weight"] is None for block in model.module.blocks))

    def test_a_block_that_fails_leaves_nothing_behind(self):
        model = self.model()
        model.place(0)
        with patch.object(torch, "tanh", side_effect=RuntimeError("HIP out of memory")), self.assertRaises(RuntimeError):
            self.run_model(model)
        self.assertTrue(all(block._buffers["weight"] is None for block in model.module.blocks))

    def limited(self, gigabytes):
        return patch.dict(os.environ, {residency.ENV_LIMIT: repr(gigabytes)})

    def test_what_was_used_last_goes_last(self):
        a, b, c = (self.model(name) for name in "abc")
        keeper, work = Keeper(), 1000
        with (patch.object(residency, "MARGIN", 0),
              self.limited((2 * a.bytes + work + 100) / devices.GB)):
            keeper.use(a, work)
            keeper.use(b, work)
            self.assertEqual([model.on_card for model in (a, b)], [a.bytes, b.bytes])
            keeper.use(a, work)  # b is now the one used longest ago
            keeper.use(c, work)
            self.assertEqual([model.on_card for model in (a, b, c)], [a.bytes, 0, c.bytes])
            self.assertEqual(keeper.models, [a, c])
            keeper.use(a, a.bytes + work)  # a needs more for its work: c makes room
            self.assertEqual([model.on_card for model in (a, c)], [a.bytes, 0])
            keeper.use(a, 2 * a.bytes)  # not even beside itself
            self.assertLess(a.on_card, a.bytes)
            self.assertGreater(a.waiting, 0)
            keeper.release()
            self.assertEqual((a.on_card, a.waiting, keeper.models), (0, 0, []))

    def test_no_limit_where_nobody_can_tell(self):
        a, b = self.model("a"), self.model("b")
        keeper = Keeper()
        with patch.dict(os.environ), patch.object(devices, "free_bytes", return_value=None):
            os.environ.pop(residency.ENV_LIMIT, None)
            keeper.use(a, 10**15)
            keeper.use(b, 10**15)
        self.assertEqual([model.on_card for model in (a, b)], [a.bytes, b.bytes])

    def test_out_of_memory_puts_less_on_the_card(self):
        model, keeper, seen = self.model(), Keeper(), []

        def work(failures):
            def run():
                seen.append(model.on_card)
                if len(seen) <= failures:
                    raise torch.OutOfMemoryError("CUDA out of memory.")
                return self.run_model(model)
            return run

        with (patch.object(residency, "MARGIN", 0), patch.object(devices, "GB", model.bytes // 4),
              patch.object(residency, "_limit", return_value=model.bytes + 1000)):
            model.place(math.inf)
            whole = self.run_model(model)
            result = keeper.run(model, 1000, work(2))
            torch.testing.assert_close(result, whole, rtol=0, atol=0)
            self.assertEqual(len(seen), 3)
            self.assertEqual(seen[0], model.bytes)
            self.assertTrue(seen[0] > seen[1] > seen[2], seen)
            # It remembers: the next pass does not run out first.
            keeper.run(model, 1000, lambda: seen.append(model.on_card))
            self.assertEqual(seen[3], seen[2])
            seen.clear()
            with self.assertRaises(torch.OutOfMemoryError):  # one block at a time and still too much
                keeper.run(model, 1000, work(100))
            self.assertEqual(seen[-1], model.packs[0].bytes)
            self.assertLess(len(seen), 12)

    def failing(self, *errors):
        """Bringing weights over raises these, one each time (None: it works); after that it works."""
        real, errors = Model._to_card, list(errors)

        def to_card(model, pack):
            if errors and (error := errors.pop(0)) is not None:
                raise error
            real(model, pack)
        return patch.object(Model, "_to_card", to_card)

    def test_a_model_that_did_not_get_on_the_card_does_the_next_time(self):
        model, keeper = self.model(), Keeper()
        with patch.object(residency, "_limit", return_value=model.bytes + 1000), patch.object(residency, "MARGIN", 0):
            with self.failing(None, None, RuntimeError("the driver was reset")), self.assertRaisesRegex(RuntimeError, "reset"):
                keeper.run(model, 1000, lambda: self.fail("it is not in place"))
            self.assertIsNone(model._staging)
            result = keeper.run(model, 1000, lambda: self.run_model(model))
        self.assertEqual(model.on_card, model.bytes)
        model.place(0)
        torch.testing.assert_close(result, self.run_model(model), rtol=0, atol=0)

    def test_weights_that_could_not_be_read_are_read_again(self):
        model, keeper = self.model(), Keeper()
        model.place(math.inf)
        whole = self.run_model(model)
        model.release()
        fill, errors = residency._Pack.fill, [None, OSError("the drive is gone")]

        def failing(pack, memory):
            if errors and (error := errors.pop(0)) is not None:
                raise error
            fill(pack, memory)
        with patch.object(residency, "_limit", return_value=0), patch.object(residency._Pack, "fill", failing):
            with self.assertRaisesRegex(OSError, "drive"):
                keeper.run(model, 0, lambda: self.fail("it is not in place"))
            result = keeper.run(model, 0, lambda: self.run_model(model))
        self.assertEqual(model.waiting, DEPTH)
        torch.testing.assert_close(result, whole, rtol=0, atol=0)

    def test_running_out_on_the_way_to_the_card_puts_less_there(self):
        model, keeper = self.model(), Keeper()
        with (patch.object(residency, "MARGIN", 0), patch.object(devices, "GB", model.bytes // 4),
              patch.object(residency, "_limit", return_value=model.bytes + 1000),
              self.failing(None, None, None, torch.OutOfMemoryError("CUDA out of memory."))):
            keeper.run(model, 1000, lambda: self.run_model(model))
        self.assertGreater(model.on_card, 0)
        self.assertLess(model.on_card, model.bytes)

    def test_the_others_leave_before_the_one_that_runs_gives_up_anything(self):
        other, model, small, keeper, seen = self.model("other"), self.model(), Whole("small", Chain()), Keeper(), []
        small.bytes = small.least = 10

        def once():
            seen.append((other.on_card, model.on_card))
            if len(seen) == 1:
                raise RuntimeError("HIP out of memory")

        with patch.object(residency, "MARGIN", 0), patch.object(residency, "_limit", return_value=3 * model.bytes):
            keeper.use(other, 0)
            keeper.run(model, 0, once)
            self.assertEqual(seen, [(other.bytes, model.bytes), (0, model.bytes)])
            seen.clear()
            keeper.run(small, 0, once)  # one that is there as a whole or not at all
            self.assertEqual(seen, [(0, model.bytes), (0, 0)])
            self.assertEqual(keeper.models, [small])
            seen.clear()
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                keeper.run(small, 0, once)  # nothing is left that could leave
            self.assertEqual(len(seen), 1)

    def test_a_small_model_that_only_got_there_in_part_is_not_there(self):
        layer = torch.nn.Linear(4, 4)
        small, keeper, moves = Whole("small", layer), Keeper(), []

        def to(where):
            moves.append(str(where))
            if len(moves) == 1:
                raise RuntimeError("the driver was reset")
        with patch.object(layer, "to", to), patch.object(residency, "_limit", return_value=devices.GB):
            with self.assertRaisesRegex(RuntimeError, "reset"):
                keeper.run(small, 0, lambda: self.fail("it is not in place"))
            self.assertEqual((small.on_card, moves), (0, [str(devices.current().torch), "cpu"]))
            keeper.run(small, 0, lambda: None)
        self.assertEqual((small.on_card, len(moves)), (small.bytes, 3))

    def test_how_much_work_has_room_beside_all_of_a_model(self):
        model, other, keeper = self.model(), self.model("other"), Keeper()
        with patch.object(residency, "_limit", return_value=2 * model.bytes + residency.MARGIN):
            self.assertEqual(keeper.spare(model), model.bytes)
            keeper.use(other, 0)
            self.assertEqual(keeper.spare(model), model.bytes, "the other one would leave")
            model.extra = 100  # it once needed more than was thought
            self.assertEqual(keeper.spare(model), model.bytes - 100)
        with patch.object(Keeper, "free", return_value=None):
            self.assertIsNone(keeper.spare(model))

    def test_other_errors_are_not_tried_again(self):
        model, keeper, calls = self.model(), Keeper(), []

        def fail():
            calls.append(1)
            raise RuntimeError("mat1 and mat2 shapes cannot be multiplied")

        with self.assertRaisesRegex(RuntimeError, "shapes"):
            keeper.run(model, 0, fail)
        self.assertEqual(len(calls), 1)


class PinnedTest(unittest.TestCase):
    """What the card says about the computer's memory it is to read by itself, with a card that is not there."""

    def setUp(self):
        self.addCleanup(devices.use, None)
        devices.use(devices.Device("amd", torch.device("cuda:1"), "card", torch.bfloat16))
        self.card = SimpleNamespace(cudaHostRegister=lambda *_: 0, cudaHostUnregister=Mock())
        self.where = []

        @contextmanager
        def device(which):
            self.where.append(str(which))
            yield
        for name, stand_in in (("device", device), ("cudart", lambda: self.card), ("synchronize", Mock())):
            self.enterContext(patch.object(torch.cuda, name, stand_in))

    def test_it_is_asked_of_the_card_in_use(self):
        self.assertTrue(devices.pin(4096, 1 << 20))
        devices.unpin(4096)
        self.assertEqual(self.where, ["cuda:1", "cuda:1"])
        self.card.cudaHostUnregister.assert_called_once_with(4096)

    def test_a_pytorch_that_cannot_do_without(self):
        del self.card.cudaHostRegister, self.card.cudaHostUnregister
        self.assertFalse(devices.pin(4096, 1 << 20))
        devices.unpin(4096)

    def test_a_card_that_failed_keeps_no_memory(self):
        torch.cuda.synchronize.side_effect = RuntimeError("HIP error")
        devices.unpin(4096)
        self.card.cudaHostUnregister.assert_called_once_with(4096)

    def test_small_pieces_are_not_worth_it(self):
        with patch.object(devices, "pin", return_value=True) as pin, patch.object(devices, "unpin"):
            residency._host_memory(devices.MB - 1)
            pin.assert_not_called()
            residency._host_memory(devices.MB)
            pin.assert_called_once()


class FusedTest(unittest.TestCase):
    def test_every_kind_of_number_is_tried_by_itself(self):
        """An AMD card may run a kernel for half numbers and none for whole ones."""
        self.addCleanup(devices.use, None)
        devices.use(devices.Device("amd", torch.device("cuda:0"), "card", torch.float32))
        tried = []

        def runs(_device, dtype):
            tried.append(dtype)
            return dtype == torch.float16
        with patch.object(attention, "_runs_fused", runs), patch.dict(attention._fused, clear=True):
            self.assertEqual([attention.fused(dtype) for dtype in (torch.float16, torch.float32) * 2], [True, False] * 2)
            self.assertFalse(attention.fused(torch.float16, 512))
        self.assertEqual(tried, [torch.float16, torch.float32])


@unittest.skipUnless(torch.backends.mps.is_available(), "needs a graphics card")
class OnTheMacsCardTest(ResidencyTest):
    """The same with real transfers between two memories."""
    DEVICE = "mps"


if __name__ == "__main__":
    unittest.main()
