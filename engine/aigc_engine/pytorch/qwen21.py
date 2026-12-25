"""Qwen-Image-2.1's transformer, as an edit uses it.

It works on one row of tokens: the prompt's words, each reference's latents where the text encoder had its picture, and
at the end the picture that is drawn. No token sees what comes after it (the latents of one reference see each other),
and what stands before the picture knows nothing of the noise. So that part runs through the blocks once, and every
step runs the picture alone and looks at the keys and values that part left behind."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..qwen_levels import LEVELS, sigmas
from .attention import attention
from .layers import LayerNorm, Linear, RMSNorm

FREQUENCIES = 256


def seen_level(sigma, dtype=torch.bfloat16):
    """`sigma` as the model is told it: in thousandths rounded to `dtype`, divided, and rounded again. The model
    learned its steps from numbers that went this way in bfloat16, up to 0.2 % off."""
    return float((torch.tensor(np.float32(sigma) * np.float32(1000)).to(dtype) / 1000).float())


@dataclass
class Layout:
    parts: list  # what stands before the picture, in order: (first word, last word + 1, None or the reference's number)
    rope: tuple  # the turns (cosines, sines) of those tokens
    picture_rope: tuple


def layout(slots, shapes, axes=(16, 56, 56)):
    """`slots`: which of the prompt's tokens show a reference (boolean); each stands for 2×2 latents. `shapes`: rows
    and columns of the latents of each reference and, last, of the picture drawn."""
    slots = np.asarray(slots, bool).reshape(-1)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], slots.astype(np.int8), [0]))))
    runs = list(zip(edges[::2].tolist(), edges[1::2].tolist()))
    *references, picture = shapes
    if [4 * (stop - start) for start, stop in runs] != [rows * columns for rows, columns in references]:
        raise ValueError("The references' places in the prompt do not match their latents.")
    parts, places, word, position = [], [], 0, 0

    def grid(rows, columns):
        """A picture's tokens: all at one place in the row of words, spread around the middle by row and column."""
        return np.stack((np.full(rows * columns, position),
                         np.repeat(np.arange(rows) - (rows - rows // 2), columns),
                         np.tile(np.arange(columns) - (columns - columns // 2), rows)))

    for index, (start, stop) in enumerate((*runs, (len(slots), None))):
        if start > word:
            places.append(np.tile(np.arange(position, position + start - word), (3, 1)))
            parts.append((word, start, None))
            position += start - word
        if stop is not None:
            places.append(grid(*references[index]))
            parts.append((start, stop, index))
            position, word = position + max(references[index]), stop
    places.append(grid(*picture))

    def rope(places):
        angles = np.concatenate([axis[:, None].astype(np.float32)
                                 * (10000.0 ** (-np.arange(0, width, 2, dtype=np.float32) / width))[None]
                                 for axis, width in zip(places, axes)], axis=-1).astype(np.float32)
        return torch.from_numpy(np.cos(angles)), torch.from_numpy(np.sin(angles))

    before = np.concatenate(places[:-1], axis=1) if parts else np.zeros((3, 0))
    return Layout(parts, rope(before), rope(places[-1]))


def turned(x, rope):
    """The numbers of each head turned in neighbouring pairs, in float32."""
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = rope
    return torch.stack((a * cos - b * sin, b * cos + a * sin), dim=-1).flatten(-2).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, dim, heads, width, eps):
        super().__init__()
        self.heads = heads
        self.to_q, self.to_k, self.to_v = (Linear(dim, heads * width, bias=False) for _ in range(3))
        self.to_out = nn.ModuleList((Linear(heads * width, dim, bias=False),))
        self.norm_q, self.norm_k = RMSNorm(width, eps), RMSNorm(width, eps)

    def forward(self, x, rope, segments, before):
        """`segments`: of what stands before the picture, (start, stop, whether it is words). `before`: the keys and
        values that part left behind, for the picture's own pass. Gives the result and the own keys and values."""
        batch, length, _ = x.shape
        q, k, v = (layer(x).reshape(batch, length, self.heads, -1).transpose(1, 2)
                   for layer in (self.to_q, self.to_k, self.to_v))
        q, k = turned(self.norm_q(q), rope), turned(self.norm_k(k), rope)
        own = (k, v)
        if before is not None:
            k, v = (torch.cat((first.to(mine.device), mine), dim=2) for first, mine in zip(before, own))
            y = attention(q, k, v)
        else:
            parts = []
            for start, stop, words in segments:
                mask = None
                if words:
                    mask = (torch.arange(stop, device=x.device)[None]
                            <= torch.arange(start, stop, device=x.device)[:, None])[None, None]
                parts.append(attention(q[:, :, start:stop], k[:, :, :stop], v[:, :, :stop], mask))
            y = torch.cat(parts, dim=2)
        return self.to_out[0](y.transpose(1, 2).reshape(batch, length, -1)), own


class FeedForward(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate_layer, self.proj = Linear(dim, hidden, bias=False), Linear(dim, hidden, bias=False)
        self.out = Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.out(F.silu(self.gate_layer(x)).mul_(self.proj(x)))


class Block(nn.Module):
    def __init__(self, dim, heads, width, hidden, eps):
        super().__init__()
        self.img_norm1, self.img_norm2 = LayerNorm(dim, eps, affine=False), LayerNorm(dim, eps, affine=False)
        self.attn, self.img_mlp = Attention(dim, heads, width, eps), FeedForward(dim, hidden)

    def forward(self, x, modulation, rope, segments=None, before=None):
        scale1, gate1, scale2, gate2 = modulation
        y, own = self.attn(self.img_norm1(x) * (1 + scale1), rope, segments, before)
        x = x + gate1.tanh() * y
        return x + gate2.tanh() * self.img_mlp(self.img_norm2(x) * (1 + scale2)), own


class Transformer(nn.Module):
    def __init__(self, in_channels=64, out_channels=64, num_layers=32, attention_head_dim=128, num_attention_heads=32,
                 context_in_dim=4096, mlp_ratio=3, axes_dims_rope=(16, 56, 56), eps=1e-6, **_):
        super().__init__()
        self.dim, self.channels, self.axes = attention_head_dim * num_attention_heads, in_channels, axes_dims_rope
        self.hidden = self.dim * mlp_ratio
        self.time_text_embed = nn.ModuleDict({"timestep_embedder": nn.ModuleDict({
            "linear_1": Linear(FREQUENCIES, self.dim, bias=False), "linear_2": Linear(self.dim, self.dim, bias=False)})})
        self.txt_in = nn.ModuleDict({
            "text_norm": RMSNorm(context_in_dim, eps, offset=True),
            "in_layer": Linear(context_in_dim, self.dim, bias=False),
            "out_layer": Linear(self.dim, self.dim, bias=False)})
        self.img_in = Linear(in_channels, self.dim, bias=False)
        self.modulation = nn.ModuleDict({"layers": nn.ModuleDict({"1": Linear(self.dim, 4 * self.dim, bias=False)})})
        self.transformer_blocks = nn.ModuleList(
            Block(self.dim, num_attention_heads, attention_head_dim, self.hidden, eps) for _ in range(num_layers))
        self.norm_out = nn.ModuleDict({"linear": Linear(self.dim, self.dim, bias=False),
                                       "norm": LayerNorm(self.dim, eps, affine=False)})
        self.proj_out = Linear(self.dim, out_channels, bias=False)

    def _time(self, level, dtype, device):
        """What the noise level (0 to 1) says to every block, and the embedding it comes from."""
        half = FREQUENCIES // 2
        frequencies = np.exp(-np.log(np.float32(10000)) * np.arange(half, dtype=np.float32) / half)
        phase = np.float32(level) * np.float32(1000) * frequencies
        wave = torch.from_numpy(np.concatenate((np.cos(phase), np.sin(phase)))).to(device, dtype)
        embedder = self.time_text_embed["timestep_embedder"]
        time = F.silu(embedder["linear_2"](F.silu(embedder["linear_1"](wave[None]))))
        return self.modulation["layers"]["1"](time).chunk(4, dim=-1), time

    def read(self, words, references, layout, dtype, check_cancelled=lambda: None, aside=None):
        """Runs what stands before the picture: `words` (1, length, size) from the text encoder and the packed latents
        of `references`. Gives each block's keys and values of it, on the device `aside` if one is named."""
        text = self.txt_in["in_layer"](self.txt_in["text_norm"](words.to(dtype)))
        text = self.txt_in["out_layer"](F.gelu(text, approximate="tanh"))
        x = torch.cat([text[:, start:stop] if index is None else self.img_in(references[index].to(dtype))
                       for start, stop, index in layout.parts], dim=1)
        segments, place = [], 0
        for start, stop, index in layout.parts:
            length = stop - start if index is None else references[index].shape[1]
            segments.append((place, place + length, index is None))
            place += length
        modulation, _ = self._time(0.0, dtype, x.device)
        rope = tuple(part.to(x.device) for part in layout.rope)
        left = []
        for block in self.transformer_blocks:
            check_cancelled()
            x, own = block(x, modulation, rope, segments)
            left.append(tuple(part.to(aside) for part in own) if aside else own)
        return left

    def forward(self, latents, level, rope, before, dtype):
        """The velocity of the picture's packed `latents` at the noise `level`; `before` as `read` gave it."""
        x = self.img_in(latents.to(dtype))
        modulation, time = self._time(level, dtype, x.device)
        rope = tuple(part.to(x.device) for part in rope)
        for block, left in zip(self.transformer_blocks, before):
            x = block(x, modulation, rope, before=left)[0]
        return self.proj_out(self.norm_out["norm"](x) * (1 + self.norm_out["linear"](time)))
