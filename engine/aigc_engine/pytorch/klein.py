"""FLUX.2 klein 4B: its text encoder and its transformer, from the checkpoint as its makers give it (bfloat16, the names
diffusers uses).

The transformer works on the words and the picture's packed latents, a reference's latents behind them: a few blocks
with layers for each of the two, then many that treat all tokens alike and do attention and feed-forward at once."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .attention import attention
from .layers import LayerNorm, Linear, RMSNorm
from .qwen3 import TextLayers
from .qwen21 import turned

SHOWN = (9, 18, 27)  # the text encoder's layers whose output the transformer is given, side by side
EPS = 1e-5


class TextEncoder(TextLayers):
    """Qwen3-4B up to the last layer that is needed. `config`: the checkpoint's."""

    def __init__(self, config):
        super().__init__(config, SHOWN[-1])

    def forward(self, ids, words, dtype, device):
        """`ids`: a text of `words` words and what fills it up to its full length, which sees the words and is seen by
        none (the transformer was made with it there)."""
        place = torch.arange(len(ids), device=device)
        mask = ((place[None] <= place[:, None]) & (place[None] < words))[None, None]
        outputs = enumerate(self.outputs(ids, dtype, device, mask), 1)
        return torch.cat([x for number, x in outputs if number in SHOWN], dim=-1)


def places(rows, columns, picture=0):
    """The places of a picture's tokens on the transformer's four axes. `picture`: 0 for the one drawn, 10 for the
    first reference."""
    out = np.zeros((rows * columns, 4), np.float32)
    out[:, 0] = picture
    out[:, 1] = np.repeat(np.arange(rows), columns)
    out[:, 2] = np.tile(np.arange(columns), rows)
    return out


def heads_of(x, heads):
    return x.unflatten(-1, (heads, -1)).transpose(1, 2)


class Attention(nn.Module):
    """The words' tokens and the pictures', with layers of their own, look at both."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.to_q, self.to_k, self.to_v = (Linear(dim, dim, bias=False) for _ in range(3))
        self.add_q_proj, self.add_k_proj, self.add_v_proj = (Linear(dim, dim, bias=False) for _ in range(3))
        self.to_out, self.to_add_out = nn.ModuleList((Linear(dim, dim, bias=False),)), Linear(dim, dim, bias=False)
        self.norm_q, self.norm_k, self.norm_added_q, self.norm_added_k = (
            RMSNorm(dim // heads, EPS) for _ in range(4))

    def forward(self, x, words, rope):
        def both(of_words, of_x, norms=None):
            parts = [heads_of(layer(tokens), self.heads) for layer, tokens in ((of_words, words), (of_x, x))]
            return torch.cat([norm(part) for norm, part in zip(norms, parts)] if norms else parts, dim=2)

        q = both(self.add_q_proj, self.to_q, (self.norm_added_q, self.norm_q))
        k = both(self.add_k_proj, self.to_k, (self.norm_added_k, self.norm_k))
        y = attention(turned(q, rope), turned(k, rope), both(self.add_v_proj, self.to_v)).transpose(1, 2).flatten(2)
        return self.to_out[0](y[:, words.shape[1]:]), self.to_add_out(y[:, :words.shape[1]])


class FeedForward(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.linear_in, self.linear_out = Linear(dim, 2 * hidden, bias=False), Linear(hidden, dim, bias=False)

    def forward(self, x):
        gate, x = self.linear_in(x).chunk(2, dim=-1)
        return self.linear_out(F.silu(gate).mul_(x))


class DoubleBlock(nn.Module):
    def __init__(self, dim, heads, hidden, eps):
        super().__init__()
        self.norm = LayerNorm(dim, eps, affine=False)
        self.attn = Attention(dim, heads)
        self.ff, self.ff_context = FeedForward(dim, hidden), FeedForward(dim, hidden)

    def forward(self, x, words, picture_modulation, words_modulation, rope):
        shift, scale, gate, shift2, scale2, gate2 = picture_modulation
        w_shift, w_scale, w_gate, w_shift2, w_scale2, w_gate2 = words_modulation
        y, w = self.attn(self.norm(x) * (1 + scale) + shift, self.norm(words) * (1 + w_scale) + w_shift, rope)
        x, words = x + gate * y, words + w_gate * w
        x = x + gate2 * self.ff(self.norm(x) * (1 + scale2) + shift2)
        return x, words + w_gate2 * self.ff_context(self.norm(words) * (1 + w_scale2) + w_shift2)


class ParallelAttention(nn.Module):
    def __init__(self, dim, heads, hidden):
        super().__init__()
        self.heads, self.sizes = heads, (dim, dim, dim, hidden, hidden)
        self.to_qkv_mlp_proj = Linear(dim, sum(self.sizes), bias=False)
        self.norm_q, self.norm_k = RMSNorm(dim // heads, EPS), RMSNorm(dim // heads, EPS)
        self.to_out = Linear(dim + hidden, dim, bias=False)

    def forward(self, x, rope):
        q, k, v, gate, hidden = self.to_qkv_mlp_proj(x).split(self.sizes, dim=-1)
        q, k, v = (heads_of(part, self.heads) for part in (q, k, v))
        y = attention(turned(self.norm_q(q), rope), turned(self.norm_k(k), rope), v).transpose(1, 2).flatten(2)
        return self.to_out(torch.cat((y, F.silu(gate).mul_(hidden)), dim=-1))


class SingleBlock(nn.Module):
    def __init__(self, dim, heads, hidden, eps):
        super().__init__()
        self.norm, self.attn = LayerNorm(dim, eps, affine=False), ParallelAttention(dim, heads, hidden)

    def forward(self, x, modulation, rope):
        shift, scale, gate = modulation
        return x + gate * self.attn(self.norm(x) * (1 + scale) + shift, rope)


class Transformer(nn.Module):
    def __init__(self, in_channels=128, num_layers=5, num_single_layers=20, attention_head_dim=128,
                 num_attention_heads=24, joint_attention_dim=7680, timestep_guidance_channels=256, mlp_ratio=3.0,
                 axes_dims_rope=(32, 32, 32, 32), rope_theta=2000, eps=1e-6, **_):
        super().__init__()
        dim = attention_head_dim * num_attention_heads
        self.channels, self.frequencies = in_channels, timestep_guidance_channels
        self.axes, self.theta = axes_dims_rope, rope_theta
        self.dim, self.hidden = dim, int(dim * mlp_ratio)
        self.time_guidance_embed = nn.ModuleDict({"timestep_embedder": nn.ModuleDict({
            "linear_1": Linear(timestep_guidance_channels, dim, bias=False),
            "linear_2": Linear(dim, dim, bias=False)})})
        for name, count in (("double_stream_modulation_img", 6), ("double_stream_modulation_txt", 6),
                            ("single_stream_modulation", 3), ("norm_out", 2)):
            setattr(self, name, nn.ModuleDict({"linear": Linear(dim, count * dim, bias=False)}))
        self.x_embedder = Linear(in_channels, dim, bias=False)
        self.context_embedder = Linear(joint_attention_dim, dim, bias=False)
        self.transformer_blocks = nn.ModuleList(
            DoubleBlock(dim, num_attention_heads, self.hidden, eps) for _ in range(num_layers))
        self.single_transformer_blocks = nn.ModuleList(
            SingleBlock(dim, num_attention_heads, self.hidden, eps) for _ in range(num_single_layers))
        self.last_norm = LayerNorm(dim, eps, affine=False)
        self.proj_out = Linear(dim, in_channels, bias=False)

    @property
    def blocks(self):
        return [*self.transformer_blocks, *self.single_transformer_blocks]

    def rope(self, words, *pictures):
        """The turns of `words` words and then the tokens of `pictures` (their `places`)."""
        of_words = np.zeros((words, 4), np.float32)
        of_words[:, 3] = np.arange(words)
        angles = np.concatenate([axis[:, None] * (self.theta ** (-np.arange(0, width, 2, dtype=np.float32) / width))
                                 for axis, width in zip(np.concatenate((of_words, *pictures)).T, self.axes)], axis=-1)
        return torch.from_numpy(np.cos(angles)), torch.from_numpy(np.sin(angles))

    def _time(self, level, dtype, device):
        half = self.frequencies // 2
        phase = np.float32(level) * np.exp(-np.log(np.float32(10000)) * np.arange(half, dtype=np.float32) / half)
        wave = torch.from_numpy(np.concatenate((np.cos(phase), np.sin(phase)))).to(device)
        embedder = self.time_guidance_embed["timestep_embedder"]
        return F.silu(embedder["linear_2"](F.silu(embedder["linear_1"](wave[None, None]))).to(dtype))

    def forward(self, latents, references, words, level, rope, dtype):
        """The velocity of the packed `latents` (1, tokens, channels) at the noise `level` (0 to 1000), beside the
        latents of the `references` (the same shape) and the text encoder's `words`."""
        time = self._time(level, dtype, latents.device)
        of_pictures, of_words, of_all, last = (getattr(self, name)["linear"](time).chunk(count, dim=-1) for name, count in (
            ("double_stream_modulation_img", 6), ("double_stream_modulation_txt", 6), ("single_stream_modulation", 3),
            ("norm_out", 2)))
        x = self.x_embedder(torch.cat((latents.to(dtype), references.to(dtype)), dim=1))
        words = self.context_embedder(words.to(dtype))
        rope = tuple(part.to(x.device) for part in rope)
        for block in self.transformer_blocks:
            x, words = block(x, words, of_pictures, of_words, rope)
        x = torch.cat((words, x), dim=1)
        for block in self.single_transformer_blocks:
            x = block(x, of_all, rope)
        scale, shift = last
        return self.proj_out(self.last_norm(x[:, words.shape[1]:words.shape[1] + latents.shape[1]]) * (1 + scale) + shift)


def sigmas(steps, tokens):
    """The noise level each step starts at, and 0 at the end: spread evenly, then pushed up, the more the larger the
    picture (`tokens` of it)."""
    many, few = 0.00016927 * tokens + 0.45666666, 8.73809524e-05 * tokens + 1.89833333
    slope = (many - few) / 190
    shift = many if tokens > 4300 else slope * steps + many - 200 * slope
    even = np.linspace(1, 1 / steps, steps, dtype=np.float32)
    raised = np.exp(np.float32(shift))
    return np.append(raised / (raised + (1 / even - 1)), np.float32(0))
