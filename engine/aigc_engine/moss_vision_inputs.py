"""Pixel and token positions for ComfyUI's Qwen3.5 still-image conditioning."""

from math import ceil, floor, sqrt

import numpy as np

PATCH_SIZE = 16
TEMPORAL_PATCH_SIZE = 2
MERGE_SIZE = 2
IMAGE_MARKER = "<|vision_start|><|image_pad|><|vision_end|>"
CHAT_TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n"


def edit_prompt(prompt, num_images):
    prompt = "".join(f"Picture {i}: {IMAGE_MARKER}" for i in range(1, num_images + 1)) + prompt
    return prompt if prompt.startswith("<|im_start|>") else CHAT_TEMPLATE.format(prompt.strip())


def _area_resize_axis(pixels, size, axis):
    length = pixels.shape[axis]
    if length == size:
        return pixels
    # torch interpolate(area) uses adaptive average pooling with overlapping bins.
    start = np.arange(size) * length // size
    stop = ((np.arange(size) + 1) * length + size - 1) // size
    pixels = np.moveaxis(pixels, axis, 0)
    integral = np.concatenate((np.zeros_like(pixels[:1]), pixels.cumsum(axis=0, dtype=np.float64)))
    average = (integral[stop] - integral[start]) / (stop - start)[:, None, None]
    return np.moveaxis(average, 0, axis)


def _bilinear_resize_axis(pixels, size, axis):
    length = pixels.shape[axis]
    if length == size:
        return pixels
    # Half-pixel centers, align_corners=False, with edge replication.
    coords = np.maximum(0, (np.arange(size, dtype=np.float32) + 0.5) * (length / size) - 0.5)
    lower = coords.astype(np.int32)
    upper = np.minimum(lower + 1, length - 1)
    fraction = (coords - lower).astype(np.float32)[:, None, None]
    pixels = np.moveaxis(pixels, axis, 0)
    return np.moveaxis(pixels[lower] * (1 - fraction) + pixels[upper] * fraction, 0, axis)


def _smart_size(height, width):
    factor = PATCH_SIZE * MERGE_SIZE
    min_pixels, max_pixels = 3136, 12845056
    h = max(factor, round(height / factor) * factor)
    w = max(factor, round(width / factor) * factor)
    if h * w < min_pixels:
        beta = sqrt(min_pixels / (height * width))
        return ceil(height * beta / factor) * factor, ceil(width * beta / factor) * factor
    if h * w > max_pixels:
        beta = sqrt(height * width / max_pixels)
        return (max(factor, floor(height / beta / factor) * factor),
                max(factor, floor(width / beta / factor) * factor))
    return h, w


def vision_patches(pixels, side=384):
    """Patchify RGB float pixels in [0, 1] after the node's area downscale to at most `side`x`side` pixels."""
    height, width, channels = pixels.shape
    scale = min(1, sqrt(side * side / (height * width)))
    h, w = max(1, round(height * scale)), max(1, round(width * scale))
    pixels = _area_resize_axis(_area_resize_axis(pixels, h, 0), w, 1).astype(np.float32)
    h, w = _smart_size(h, w)
    pixels = _bilinear_resize_axis(_bilinear_resize_axis(pixels, w, 1), h, 0)
    pixels = (pixels - 0.5) * 2
    gh, gw = h // PATCH_SIZE, w // PATCH_SIZE
    pixels = np.broadcast_to(pixels.transpose(2, 0, 1)[:, None], (channels, TEMPORAL_PATCH_SIZE, h, w))
    patches = pixels.reshape(channels, TEMPORAL_PATCH_SIZE, gh // MERGE_SIZE, MERGE_SIZE, PATCH_SIZE,
                             gw // MERGE_SIZE, MERGE_SIZE, PATCH_SIZE)
    patches = patches.transpose(2, 5, 3, 6, 0, 1, 4, 7).reshape(gh * gw, -1)
    return patches, (1, gh, gw)


def multimodal_positions(length, spans):
    """MRoPE IDs for a sequence with merged image tokens replacing image pads."""
    ids = np.broadcast_to(np.arange(length, dtype=np.float32), (3, length)).copy()
    offset = 0
    for start, (_, gh, gw) in spans:
        h, w = gh // MERGE_SIZE, gw // MERGE_SIZE
        end = start + h * w
        base = start + offset
        ids[0, start:end] = base
        ids[1, start:end] = base + np.repeat(np.arange(h), w)
        ids[2, start:end] = base + np.tile(np.arange(w), h)
        offset += max(h, w) - h * w
        ids[:, end:] = np.arange(end, length) + offset
    return ids


def multimodal_rope(positions, rotary_dim, theta, sections=(11, 10)):
    # Qwen3.5 (and Qwen3-VL, with other `sections`) interleaves H and W into the temporal frequency stream.
    channels = np.arange(rotary_dim // 2)
    axes = np.zeros_like(channels)
    axes[1:3 * sections[0]:3] = 1
    axes[2:3 * sections[1]:3] = 2
    freqs = 1.0 / theta ** (channels.astype(np.float32) * 2 / rotary_dim)
    phase = positions[axes].T * freqs
    return np.cos(phase), np.sin(phase)
