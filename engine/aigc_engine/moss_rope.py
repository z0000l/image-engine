"""Four-axis RoPE for the reference-conditioned MOSS transformer."""

import numpy as np

from .moss_reference import TEXT_START


def reference_offset(method, text_length):
    return 0 if method == TEXT_START else -text_length


def rope_ids(height, width, text_length, ref_shapes=(), f_offset=0):
    ids = np.zeros((1, height * width + text_length + sum(h * w for h, w in ref_shapes), 4),
                   dtype=np.float32)

    def place_grid(tokens, h, w, r, f):
        tokens[:, 0] = r
        tokens[:, 1] = f
        tokens[:, 2] = np.repeat(np.arange(h) - (h - 1) / 2, w)
        tokens[:, 3] = np.tile(np.arange(w) - (w - 1) / 2, h)

    start = height * width
    place_grid(ids[0, :start], height, width, 0, text_length + f_offset)
    ids[0, start:start + text_length, 1] = np.arange(text_length) + f_offset
    start += text_length
    for index, (h, w) in enumerate(ref_shapes, 1):
        place_grid(ids[0, start:start + h * w], h, w, index, 0)
        start += h * w
    return ids


def rope_components(ids, head_dim):
    bands = head_dim // 8
    frequencies = 10000.0 ** (-np.arange(bands, dtype=np.float64) / bands)
    phase = (ids[..., None] * frequencies).reshape(*ids.shape[:-1], head_dim // 2)
    return np.cos(phase).astype(np.float32), np.sin(phase).astype(np.float32)


def rope_pe(ids, head_dim):
    """Return ComfyUI's split-half rotation matrices, including the head axis."""
    cos, sin = rope_components(ids, head_dim)
    return np.stack((cos, -sin, sin, cos), axis=-1).reshape(*cos.shape[:2], 1, cos.shape[-1], 2, 2)
