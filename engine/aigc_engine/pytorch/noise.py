"""The noise a seed stands for, the same on every system.

A picture is drawn from its seed's noise, and the Mac takes that noise from MLX's generator. This is that generator
(Threefry-2x32, the same order of draws) in numpy, so a seed gives the same start, and nearly the same picture, on a
Windows card. PyTorch's own generator would differ even between two cards."""

import numpy as np
import torch

_ROTATIONS = ((13, 15, 26, 6), (17, 29, 16, 24))


def _threefry(key, first, second):
    ks = (key[0], key[1], np.uint32(0x1BD11BDA) ^ key[0] ^ key[1])
    with np.errstate(over="ignore"):
        first, second = first + ks[0], second + ks[1]
        for i in range(5):
            for r in _ROTATIONS[i % 2]:
                first = first + second
                second = ((second << np.uint32(r)) | (second >> np.uint32(32 - r))) ^ first
            first = first + ks[(i + 1) % 3]
            second = second + ks[(i + 2) % 3] + np.uint32(i + 1)
    return first, second


def random_bits(count, seed):
    """`count` draws of 32 bits (MLX `random.bits` with `random.key(seed)`)."""
    seed %= 2**64
    key = (np.uint32(seed >> 32), np.uint32(seed & 0xFFFFFFFF))
    half, odd = count // 2, count % 2
    index = np.arange(half + odd, dtype=np.uint32)
    other = index + np.uint32(half + odd)
    if odd:
        other[-1] = 0
    first, second = _threefry(key, index, other)
    return np.concatenate((first, second[:half]))


def uniform(count, seed, low, high):
    """`count` float32 draws in [`low`, `high`) (MLX `random.uniform`)."""
    draws = random_bits(count, seed).astype(np.float32) / np.float32(2**32 - 1)
    draws = np.minimum(draws, np.nextafter(np.float32(1), np.float32(0)))
    low, high = np.float32(low), np.float32(high)
    return (high - low) * draws + low


def normal(shape, seed):
    """Standard normal noise of `shape` as a float32 tensor on the CPU (MLX `random.normal`)."""
    count = int(np.prod(shape))
    draws = uniform(count, seed, np.nextafter(np.float32(-1), np.float32(0)), 1.0)
    values = torch.erfinv(torch.from_numpy(draws.astype(np.float64))) * 2**0.5
    return values.to(torch.float32).reshape(tuple(shape))


def split(seed):
    """The two seeds a seed stands for (MLX `random.split`)."""
    words = [int(word) for word in random_bits(4, seed)]
    return words[0] << 32 | words[1], words[2] << 32 | words[3]


def first_normal(shape, seed):
    """What MLX's own generator gives first once it is seeded (`mx.random.seed(seed)`, then `mx.random.normal(shape)`):
    it draws from the second half of the seed's key split in two."""
    return normal(shape, split(seed)[1])
