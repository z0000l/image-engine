"""MOSS-Image's transformer, alone or with the references of an edit.

It draws in latents packed 2×2 by the VAE, one token for 16 pixels square. The tokens of the picture and of the words
run through the same blocks; a reference's tokens are either run along (`JOINT`) or run once by themselves, and the
picture then looks at the keys and values they left behind."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..moss_reference import JOINT
from ..moss_rope import reference_offset, rope_components, rope_ids
from .attention import attention
from .layers import Linear, RMSNorm

TRAIN_STEPS = 1000
SHIFT = 5.0


def situ(hidden, gate):
    """The gated activation of its feed-forward layers, bounded on both sides."""
    return (4 * torch.tanh(gate / 4) * torch.sigmoid(gate)) * (25 * torch.tanh(hidden / 25))


def rope_at(ids, head_width, device):
    return tuple(torch.from_numpy(part)[:, None].to(device) for part in rope_components(ids, head_width))


def attend(layer, q, k, v, rope, mask, reference=None):
    """The attention of one block over its own tokens and `reference` (keys, values). Gives the result and the block's
    own turned keys and values."""
    batch, length, _ = q.shape
    cos, sin = rope

    def turned(x, norm):
        a, b = norm(x.reshape(batch, length, layer.heads, -1)).transpose(1, 2).float().chunk(2, dim=-1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(v.dtype)

    q, k = turned(q, layer.q_norm), turned(k, layer.k_norm)
    v = v.reshape(batch, length, layer.heads, -1).transpose(1, 2)
    own = (k, v)
    if reference is not None:
        k, v = (torch.cat((mine, other.to(mine.device).expand(batch, -1, -1, -1)), dim=2)
                for mine, other in zip(own, reference))
    if mask is not None:
        mask = mask[:, None, None].to(v.dtype)
    return attention(q, k, v, mask).transpose(1, 2).reshape(batch, length, -1), own


class Block(nn.Module):
    def __init__(self, dim, hidden, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
        self.q_norm, self.k_norm = RMSNorm(dim // heads), RMSNorm(dim // heads)
        self.proj = nn.ModuleDict({
            **{name: Linear(dim, dim, bias=False) for name in ("q", "k", "v", "o")},
            "ffn_up_gate": Linear(dim, 2 * hidden, bias=False), "ffn_down": Linear(hidden, dim, bias=False)})

    def forward(self, x, rope, modulation, late=None, reference=None, mask=None):
        """`modulation`: (batch, 6, dim). `late`: (place, modulation) of tokens at the end that have their own.
        Gives the tokens and the turned keys and values."""
        def each(function, tokens, i):
            if late is None:
                return function(tokens, modulation, i)
            start, other = late
            return torch.cat((function(tokens[:, :start], modulation, i), function(tokens[:, start:], other, i)), dim=1)

        def modulated(tokens, m, i):
            return tokens * (1 + m[:, i + 1:i + 2]) + m[:, i:i + 1]

        def gated(tokens, m, i):
            return tokens * m[:, i:i + 1]

        y = each(modulated, self.norm1(x), 0)
        y, own = attend(self, self.proj["q"](y), self.proj["k"](y), self.proj["v"](y), rope, mask, reference)
        x = x + each(gated, self.proj["o"](y), 2)
        hidden, gate = self.proj["ffn_up_gate"](each(modulated, self.norm2(x), 3)).chunk(2, dim=-1)
        return x + each(gated, self.proj["ffn_down"](situ(hidden, gate)), 5), own


class TextBlock(nn.Module):
    def __init__(self, dim, hidden, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
        self.q_norm, self.k_norm = RMSNorm(dim // heads), RMSNorm(dim // heads)
        self.qkv, self.proj = Linear(dim, 3 * dim), Linear(dim, dim)
        self.ffn_gate, self.ffn_up, self.ffn_down = Linear(dim, hidden), Linear(dim, hidden), Linear(hidden, dim)

    def forward(self, x, rope, mask):
        y, _ = attend(self, *self.qkv(self.norm1(x)).chunk(3, dim=-1), rope, mask)
        x = x + self.proj(y)
        y = self.norm2(x)
        return x + self.ffn_down(situ(self.ffn_up(y), self.ffn_gate(y)))


class TextEmbedder(nn.Module):
    def __init__(self, inputs, dim, hidden, heads, depth=2):
        super().__init__()
        self.proj = Linear(inputs, dim)
        self.blocks = nn.ModuleList(TextBlock(dim, hidden, heads) for _ in range(depth))

    def forward(self, x, rope, mask=None):
        x = self.proj(x)
        for block in self.blocks:
            x = block(x, rope, mask)
        return x


class Transformer(nn.Module):
    def __init__(self, dim=3072, hidden=8192, heads=24, depth=42, text_dim=4096, freq_dim=256, channels=128):
        super().__init__()
        self.dim, self.heads, self.freq_dim, self.channels = dim, heads, freq_dim, channels
        self.video_embedder = Linear(channels, dim)
        self.text_embedder = TextEmbedder(text_dim, dim, hidden, heads)
        self.time_embedding = nn.ModuleDict({"0": Linear(freq_dim, dim), "2": Linear(dim, dim)})
        self.shared_block_modulation = Linear(dim, 6 * dim)
        self.layers = nn.ModuleList(Block(dim, hidden, heads) for _ in range(depth))
        self.final_norm_video = RMSNorm(dim)
        self.final_linear_video = Linear(dim, channels, bias=False)
        self.video_head_modulation = Linear(dim, 2 * dim)

    def modulation(self, timestep, batch, dtype, device):
        """What the noise level (0 to 1000) sets in every block, and at the end."""
        half = self.freq_dim // 2
        phase = float(timestep) * 10000.0 ** (-np.arange(half, dtype=np.float64) / half)
        wave = np.concatenate((np.cos(phase), np.sin(phase))).astype(np.float32)
        time = self.time_embedding["0"](torch.from_numpy(wave)[None].to(device, dtype))
        time = self.time_embedding["2"](torch.nn.functional.silu(time))
        return (self.shared_block_modulation(time).reshape(1, 6, self.dim).expand(batch, -1, -1),
                self.video_head_modulation(time).reshape(1, 2, self.dim).expand(batch, -1, -1))

    def embed(self, latents, dtype):
        if latents.shape[1] < self.channels:
            latents = torch.nn.functional.pad(latents, (0, 0, 0, 0, 0, self.channels - latents.shape[1]))
        return self.video_embedder(latents.flatten(2).transpose(1, 2).to(dtype))

    def finished(self, x, head, shape):
        x = self.final_norm_video(x)
        x = self.final_linear_video(x * (1 + head[:, 1:2]) + head[:, 0:1])
        return x.transpose(1, 2).reshape(shape)

    def forward(self, latents, timestep, context, skip=frozenset()):
        """The velocity at `latents` (batch, 128, rows, columns) for the words `context` (batch, length, text_dim)."""
        batch, _, height, width = latents.shape
        length, device, dtype = height * width, latents.device, context.dtype
        modulation, head = self.modulation(timestep, batch, dtype, device)
        rope = rope_at(rope_ids(height, width, context.shape[1]), self.dim // self.heads, device)
        text = self.text_embedder(context, tuple(part[:, :, length:] for part in rope))
        x = torch.cat((self.embed(latents, dtype), text), dim=1)
        for index, layer in enumerate(self.layers):
            if index not in skip:
                x, _ = layer(x, rope, modulation)
        return self.finished(x[:, :length], head, latents.shape)


class ReferenceTransformer:
    """The transformer looking at `references` (their packed latents) in the way `method` its edit LoRA was trained.

    `ref_bias` is added to every attention score on a reference token: the logarithm of the reference's weight, one
    number or one for each token. `ref_bias_steps`: the first step's and the later steps' own. `aside`: the device the
    references' keys and values are kept on between passes (None: where they are)."""

    ref_bias_steps = None

    def __init__(self, transformer, references, method, dtype, check_cancelled, aside=None):
        self.model, self.method, self.dtype, self.aside = transformer, method, dtype, aside
        self.head_width = transformer.dim // transformer.heads
        self.ref_shapes = tuple(tuple(reference.shape[-2:]) for reference in references)
        self.ref_length = sum(height * width for height, width in self.ref_shapes)
        self.rotations = {}
        self.ref_bias = 0.0
        self.still, _ = transformer.modulation(0.0, 1, dtype, references[0].device)
        self.refs = torch.cat([transformer.embed(reference, dtype) for reference in references], dim=1)
        self.ref_kv = ()
        if method != JOINT:
            self.ref_kv = self._run_references(check_cancelled)
            self.refs = None

    def _run_references(self, check_cancelled):
        rope = rope_at(rope_ids(0, 0, 0, self.ref_shapes), self.head_width, self.refs.device)
        x, kept = self.refs, []
        for layer in self.model.layers:
            check_cancelled()
            x, own = layer(x, rope, self.still)
            kept.append(own if self.aside is None else tuple(part.to(self.aside) for part in own))
        return tuple(kept)

    def __call__(self, latents, timestep, context, bias):
        batch, _, height, width = latents.shape
        length, text_length, device = height * width, context.shape[1], latents.device
        end = length + text_length
        key = (height, width, text_length)
        if key not in self.rotations:
            shapes = self.ref_shapes if self.method == JOINT else ()
            ids = rope_ids(height, width, text_length, shapes, reference_offset(self.method, text_length))
            self.rotations[key] = rope_at(ids, self.head_width, device)
        rope = self.rotations[key]
        per_token = isinstance(self.ref_bias, torch.Tensor)
        if per_token or self.ref_bias:
            on_text = torch.zeros((batch, text_length), device=device) if bias is None else bias
            on_reference = (self.ref_bias.reshape(1, -1).expand(batch, -1) if per_token
                            else torch.full((batch, self.ref_length), self.ref_bias, device=device))
            mask = torch.cat((torch.zeros((batch, length), device=device), on_text, on_reference), dim=1)
        else:
            mask = None if bias is None else torch.nn.functional.pad(bias, (length, self.ref_length))
        modulation, head = self.model.modulation(timestep, batch, self.dtype, device)
        tokens = [self.model.embed(latents, self.dtype),
                  self.model.text_embedder(context, tuple(part[:, :, length:end] for part in rope), bias)]
        late = None
        if self.method == JOINT:
            tokens.append(self.refs.expand(batch, -1, -1))
            late = (end, self.still)
        x = torch.cat(tokens, dim=1)
        for index, layer in enumerate(self.model.layers):
            x, _ = layer(x, rope, modulation, late=late, mask=mask,
                         reference=self.ref_kv[index] if self.ref_kv else None)
        return self.model.finished(x[:, :length], head, latents.shape)


def sigmas(steps):
    """The noise levels of `steps` steps (float32, one more, the last 0): the shifted schedule the model was trained
    with, each at the nearest point of the training's thousand."""
    if steps < 1:
        raise ValueError(f"MOSS-Image needs at least 1 step, got {steps}.")

    def grid(count, shift):
        values = np.linspace(1.0, shift / (TRAIN_STEPS + shift - 1), count)
        return shift * values / (1 + (shift - 1) * values)

    wanted, training = grid(steps, SHIFT), grid(TRAIN_STEPS, 1.0)[::-1]
    upper = np.clip(np.searchsorted(training, wanted), None, TRAIN_STEPS - 1)
    lower = np.clip(upper - 1, 0, None)
    nearest = np.where(np.abs(wanted - training[lower]) <= np.abs(training[upper] - wanted), lower, upper)
    snapped = training[nearest]
    if len(np.unique(snapped)) != steps:
        raise ValueError(f"MOSS-Image cannot run {steps} steps: the training grid gives only "
                         f"{len(np.unique(snapped))} distinct steps. Use fewer steps.")
    return np.append(snapped, 0.0).astype(np.float32)
