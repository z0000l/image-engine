"""Which card is picked and how it is used, without having one."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from torch_parity import ENGINE  # noqa: F401 (puts the engine on the path)

from aigc_engine.backends import NoDevice
from aigc_engine.pytorch import device as devices
from aigc_engine.pytorch import residency

GB = 2**30


def card(name, memory, major=8, arch="", inside=False, minor=0):
    return SimpleNamespace(name=name, total_memory=memory * GB, major=major, minor=minor,
                           gcnArchName=arch, is_integrated=int(inside))


class DeviceTest(unittest.TestCase):
    def test_the_largest_card_the_build_is_made_for(self):
        for hip, built, cards, picked in (
                (None, ["sm_75", "sm_80", "sm_90"], [card("old", 11, 6, minor=1), card("new", 8, 8, minor=9)], 1),
                (None, ["sm_50", "sm_75", "sm_90"], [card("blackwell", 32, 12), card("turing", 8, 7, minor=5)], 1),
                (None, [], [card("small", 8), card("large", 24)], 1),
                ("7.0", ["gfx1100"], [card("9060", 32, arch="gfx1200:xnack-"), card("7900", 16, arch="gfx1100")], 1),
                (None, ["sm_75"], [card("old", 11, 6, minor=1)], 0)):  # none of them: the largest says why
            with self.subTest(built=built, hip=hip), patch.object(torch.cuda, "device_count", lambda: len(cards)), \
                    patch.object(torch.cuda, "get_device_properties", lambda i: cards[i]), \
                    patch.object(torch.cuda, "get_arch_list", lambda: built), patch.object(torch.version, "hip", hip):
                self.assertEqual(devices._largest(), picked)

    def setUp(self):
        self.addCleanup(devices.use, None)
        self.addCleanup(setattr, torch.backends.cudnn, "enabled", torch.backends.cudnn.enabled)
        torch.backends.cudnn.enabled = True
        environment = {name: value for name, value in os.environ.items() if not name.startswith("AIGC_ENGINE_D")}
        clean = patch.dict(os.environ, environment, clear=True)
        clean.start()
        self.addCleanup(clean.stop)

    def picked(self, *cards, hip=None, **environment):
        devices.use(None)
        with patch.multiple(torch.cuda, is_available=lambda: bool(cards), device_count=lambda: len(cards),
                            get_device_properties=lambda which: cards[torch.device(which).index if not isinstance(
                                which, int) else which]), \
                patch.object(torch.version, "hip", hip), patch.dict(os.environ, environment):
            return devices.current()

    def test_an_nvidia_card_computes_in_bfloat16_from_the_rtx_30_on(self):
        device = self.picked(card("NVIDIA GeForce RTX 3060", 12))
        self.assertEqual((device.vendor, device.backend, device.dtype), ("nvidia", "cuda", torch.bfloat16))
        device = self.picked(card("NVIDIA GeForce RTX 2080", 8, major=7))
        self.assertEqual((device.backend, device.dtype), ("cuda", torch.float32))
        self.assertTrue(torch.backends.cudnn.enabled)

    def test_an_amd_card_from_rdna_3_on_does_without_miopen(self):
        device = self.picked(card("AMD Radeon RX 9070 XT", 16, arch="gfx1201"), hip="7.2")
        self.assertEqual((device.vendor, device.backend, device.arch, device.dtype),
                         ("amd", "rocm", "gfx1201", torch.bfloat16))
        self.assertFalse(torch.backends.cudnn.enabled)

    def test_an_older_amd_card_keeps_it_and_has_no_bfloat16(self):
        device = self.picked(card("AMD Radeon RX 6800", 16, arch="gfx1030:sramecc-"), hip="7.2")
        self.assertEqual((device.arch, device.dtype), ("gfx1030", torch.float32))
        self.assertTrue(torch.backends.cudnn.enabled)

    def test_the_card_with_the_most_memory_is_taken_and_another_when_asked_for(self):
        cards = card("AMD Radeon 780M", 4, arch="gfx1103"), card("AMD Radeon RX 7900 XTX", 24, arch="gfx1100")
        self.assertEqual(self.picked(*cards, hip="7.2").torch, torch.device("cuda:1"))
        self.assertEqual(self.picked(*cards, hip="7.2", AIGC_ENGINE_DEVICE="cuda:0").name, "AMD Radeon 780M")

    def test_graphics_inside_a_processor_only_where_there_is_no_card(self):
        inside = card("AMD Radeon 780M", 32, arch="gfx1103", inside=True)
        self.assertEqual(self.picked(inside, card("AMD Radeon RX 7600", 8, arch="gfx1102"), hip="7.2").arch, "gfx1102")
        self.assertEqual(self.picked(inside, hip="7.2").arch, "gfx1103")

    def test_no_card_is_told_and_the_cpu_only_when_asked_for(self):
        with self.assertRaises(NoDevice):
            self.picked()
        self.assertEqual(self.picked(AIGC_ENGINE_DEVICE="cpu").backend, "cpu")


class PinnedMemoryTest(unittest.TestCase):
    """The computer's memory the card reads by itself, with a card that is not there."""

    def setUp(self):
        self.pinned, self.refuse = {}, False
        self.addCleanup(devices.use, None)
        devices.use(devices.Device("nvidia", torch.device("cuda:0"), "card", torch.bfloat16))

        def pin(address, size):
            if not self.refuse:
                self.pinned[address] = size
            return not self.refuse

        for target, name, stand_in in ((devices, "pin", pin), (devices, "unpin", lambda address: self.pinned.pop(address)),
                                       (residency, "unified_memory_bytes", lambda: 10 * 2**20)):
            fake = patch.object(target, name, stand_in)
            fake.start()
            self.addCleanup(fake.stop)

    def test_it_is_given_back_when_nobody_uses_it(self):
        memory = residency._host_memory(1 << 20)
        self.assertEqual(self.pinned, {memory.data_ptr(): 1 << 20})
        del memory
        self.assertEqual((self.pinned, residency._pinned), ({}, 0))

    def test_a_part_of_the_computers_memory_stays_free_for_everything_else(self):
        held = [residency._host_memory(1 << 20) for _ in range(6)]
        self.assertEqual(sum(self.pinned.values()), 4 << 20)
        self.assertEqual({len(memory) for memory in held}, {1 << 20})

    def test_ordinary_memory_does_when_the_system_refuses(self):
        self.refuse = True
        self.assertEqual(len(residency._host_memory(1 << 20)), 1 << 20)
        self.assertEqual(residency._pinned, 0)


if __name__ == "__main__":
    unittest.main()
