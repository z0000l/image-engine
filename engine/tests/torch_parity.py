"""For the tests of the PyTorch models: the same weights in the Mac's MLX model and in its PyTorch twin, through a
checkpoint file as the real ones are."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

try:
    import mlx.core as mx
    from mlx.utils import tree_flatten
except ImportError as error:  # no MLX: not a Mac, or no graphics card for it
    mx, missing = None, str(error)

import torch

from aigc_engine.pytorch import device as devices
from aigc_engine.pytorch.checkpoint import Shards
from aigc_engine.pytorch.residency import Model


def array(tensor):
    """Anything of either library as float32 numbers."""
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().float().cpu().numpy()
    if isinstance(tensor, np.ndarray):
        return tensor.astype(np.float32)
    return np.array(tensor.astype(mx.float32) if mx.issubdtype(tensor.dtype, mx.floating) else tensor)


def both(shape, seed, scale=1.0):
    """The same random numbers for both: (MLX, PyTorch)."""
    values = (np.random.default_rng(seed).standard_normal(shape) * scale).astype(np.float32)
    return mx.array(values), torch.from_numpy(values)


class ParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if mx is None:
            raise unittest.SkipTest(f"MLX is unavailable: {missing}")
        cls.directory = Path(cls.enterClassContext(TemporaryDirectory()))
        devices.use("cpu")
        cls.addClassCleanup(devices.use, None)
        mx.random.seed(0)

    def setUp(self):
        mx.random.seed(0)  # a new layer's own bias is random too, and MLX starts from the clock

    def randomized(self, module, seed=0, scale=None):
        """Fills every weight of an MLX `module`, those that start as ones or zeros too."""
        mx.random.seed(seed)
        weights = []
        for name, value in tree_flatten(module.parameters()):
            if not mx.issubdtype(value.dtype, mx.floating) or name.endswith("inv_freq"):
                continue
            spread = scale or (0.2 if value.ndim == 1 else 1 / max(value.shape[-1], 1) ** 0.5)
            fresh = mx.random.normal(value.shape) * spread
            weights.append((name, value + fresh if value.ndim == 1 else fresh))
        module.load_weights(weights, strict=False)
        mx.eval(module.parameters())
        return module

    def twin(self, module, twin, blocks=(), name="model", room=float("inf"), **options):
        """`twin` with the weights of `module`, by way of a file; its `Model` keeps them in place."""
        path = self.directory / f"{self.id()}.{name}.safetensors"
        mx.save_safetensors(str(path), dict(tree_flatten(module.parameters())))
        held = Model(name, twin, Shards(path), blocks, **options)
        held.place(room)
        return held

    def assertClose(self, theirs, ours, tolerance):
        theirs, ours = array(theirs), array(ours)
        self.assertEqual(theirs.shape, ours.shape)
        self.assertTrue(np.isfinite(ours).all(), "not all numbers are finite")
        largest = np.abs(theirs - ours).max() / max(np.abs(theirs).max(), 1e-12)
        self.assertLessEqual(largest, tolerance)
        self.assertGreater(np.abs(theirs).max(), 0, "nothing to compare")
