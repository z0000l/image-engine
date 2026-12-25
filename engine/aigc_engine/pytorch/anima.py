"""Anima: its transformer (Cosmos-Predict2's, 2B), the adapter that gives it a text, its VAE, and its way from noise to
a picture, from mflux's 8-bit files.

A text is read twice: Qwen3-0.6B gives what it makes of each of its words, and the adapter, which starts from the
numbers T5 has for the words, looks at that and gives what the transformer's blocks look at."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import noise, qwen21_vae
from .attention import attention
from .klein import heads_of
from .layers import Conv, Embedding, LayerNorm, Linear, RMSNorm, convolved
from .qwen3 import TextLayers
from .qwen35 import rotated

# Qwen3-0.6B.
TEXT = dict(vocab_size=151936, hidden_size=1024, num_hidden_layers=28, num_attention_heads=16, num_key_value_heads=8,
            intermediate_size=3072, head_dim=128, rope_theta=1000000.0, rms_norm_eps=1e-6)
SHORTEST = 512  # the text is filled up with zeros to this many words, which take their share of the attention
LARGEST = float(np.finfo(np.float32).max)
STRETCHED = 4.0  # the picture's places are this much closer together than the ones the transformer first learnt


def text_encoder(config=TEXT):
    return TextLayers(config, config["num_hidden_layers"], normed=True)


# MARK: the text

def weighted(prompt):
    r"""[(part, weight)] of a prompt: (part) counts 1.1 times, (part:1.3) as much as it says, and \( \) are brackets
    of the text. Brackets in brackets multiply."""
    def parts(text):
        start = depth = 0
        for place, char in enumerate(text):
            if char == "(":
                if depth == 0:
                    yield text[start:place]
                    start = place
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    yield text[start:place + 1]
                    start = place + 1
        yield text[start:]

    def read(text, weight):
        for part in filter(None, parts(text)):
            if len(part) < 2 or part[0] != "(" or part[-1] != ")":
                yield part, weight
                continue
            inner, given = part[1:-1], weight * 1.1
            words, colon, number = inner.rpartition(":")
            if words:
                try:
                    inner, given = words, float(number)
                except ValueError:
                    pass
            if not math.isfinite(given) or abs(given) > LARGEST:
                raise ValueError(f"The prompt weight in {part} is not a number that can be used.")
            yield from read(inner, given)

    hidden = prompt.replace("\\)", "\0\1").replace("\\(", "\0\2")
    return [(part.replace("\0\1", ")").replace("\0\2", "("), weight) for part, weight in read(hidden, 1.0)]


class AdapterAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = (Linear(dim, dim, bias=False) for _ in range(4))
        self.q_norm, self.k_norm = RMSNorm(dim // heads), RMSNorm(dim // heads)

    def forward(self, x, source, ropes):
        q, k, v = (heads_of(layer(tokens), self.heads) for layer, tokens in (
            (self.q_proj, x), (self.k_proj, source), (self.v_proj, source)))
        y = attention(rotated(self.q_norm(q), *ropes[0]), rotated(self.k_norm(k), *ropes[1]), v)
        return self.o_proj(y.transpose(1, 2).flatten(2))


class AdapterBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm_self_attn, self.self_attn = RMSNorm(dim), AdapterAttention(dim, heads)
        self.norm_cross_attn, self.cross_attn = RMSNorm(dim), AdapterAttention(dim, heads)
        self.norm_mlp, self.mlp = RMSNorm(dim), nn.ModuleDict({"0": Linear(dim, 4 * dim), "2": Linear(4 * dim, dim)})

    def forward(self, x, source, own, others):
        y = self.norm_self_attn(x)
        x = x + self.self_attn(y, y, (own, own))
        x = x + self.cross_attn(self.norm_cross_attn(x), source, (own, others))
        return x + self.mlp["2"](F.gelu(self.mlp["0"](self.norm_mlp(x))))


class Adapter(nn.Module):
    def __init__(self, dim=1024, vocabulary=32128, layers=6, heads=16):
        super().__init__()
        self.width = dim // heads
        self.embed = Embedding(vocabulary, dim)
        self.blocks = nn.ModuleList(AdapterBlock(dim, heads) for _ in range(layers))
        self.out_proj, self.norm = Linear(dim, dim), RMSNorm(dim)

    def _rope(self, length, device):
        speeds = 10000.0 ** (-np.arange(0, self.width, 2, dtype=np.float32) / self.width)
        angles = np.arange(length, dtype=np.float32)[:, None] * speeds
        return torch.from_numpy(np.cos(angles)).to(device), torch.from_numpy(np.sin(angles)).to(device)

    def forward(self, source, ids, weights=None):
        """What the transformer looks at, for the text encoder's `source` (1, length, size) and T5's numbers of the
        same text, each with its weight."""
        x = self.embed(ids, source.dtype, source.device)
        own, others = self._rope(x.shape[1], x.device), self._rope(source.shape[1], x.device)
        for block in self.blocks:
            x = block(x, source, own, others)
        x = self.norm(self.out_proj(x))
        if weights is not None:
            x = x * x.new_tensor(weights)[None, :, None]
        return F.pad(x, (0, 0, 0, max(0, SHORTEST - x.shape[1])))


# MARK: the transformer

class Attention(nn.Module):
    def __init__(self, dim, seen, heads):
        super().__init__()
        self.heads = heads
        self.q_proj, self.output_proj = Linear(dim, dim, bias=False), Linear(dim, dim, bias=False)
        self.k_proj, self.v_proj = Linear(seen, dim, bias=False), Linear(seen, dim, bias=False)
        self.q_norm, self.k_norm = RMSNorm(dim // heads), RMSNorm(dim // heads)

    def forward(self, x, seen, rope=None):
        q, k, v = (heads_of(layer(tokens), self.heads) for layer, tokens in (
            (self.q_proj, x), (self.k_proj, seen), (self.v_proj, seen)))
        q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:
            q, k = rotated(q, *rope), rotated(k, *rope)
        return self.output_proj(attention(q, k, v).transpose(1, 2).flatten(2))


class FeedForward(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.layer1, self.layer2 = Linear(dim, 4 * dim, bias=False), Linear(4 * dim, dim, bias=False)

    def forward(self, x):
        return self.layer2(F.gelu(self.layer1(x)))


class Modulation(nn.ModuleDict):
    """`count` sets of numbers that the noise level gives: a part for each place by way of a narrow layer, and a part
    that is the same everywhere."""

    def __init__(self, dim, narrow, count):
        super().__init__({"1": Linear(dim, narrow, bias=False), "2": Linear(narrow, count * dim, bias=False)})
        self.count = count

    def forward(self, time, everywhere):
        out = self["2"](self["1"](F.silu(time)))
        return (out + everywhere[..., :out.shape[-1]]).chunk(self.count, dim=-1)


class Block(nn.Module):
    def __init__(self, dim, words, heads, narrow):
        super().__init__()
        self.norm = LayerNorm(dim, affine=False)
        self.self_attn, self.cross_attn, self.mlp = Attention(dim, dim, heads), Attention(dim, words, heads), FeedForward(dim)
        self.adaln_modulation_self_attn, self.adaln_modulation_cross_attn, self.adaln_modulation_mlp = (
            Modulation(dim, narrow, 3) for _ in range(3))

    def forward(self, x, time, everywhere, words, rope):
        shift, scale, gate = self.adaln_modulation_self_attn(time, everywhere)
        y = self.norm(x) * (1 + scale) + shift
        x = x + gate * self.self_attn(y, y, rope)
        shift, scale, gate = self.adaln_modulation_cross_attn(time, everywhere)
        x = x + gate * self.cross_attn(self.norm(x) * (1 + scale) + shift, words)
        shift, scale, gate = self.adaln_modulation_mlp(time, everywhere)
        return x + gate * self.mlp(self.norm(x) * (1 + scale) + shift)


class Transformer(nn.Module):
    channels = 16

    def __init__(self, dim=2048, layers=28, heads=16, words=1024, narrow=256):
        super().__init__()
        self.dim, self.width = dim, dim // heads
        # A fifth channel of each 2×2 square says where the picture ends; it never does here.
        self.x_embedder = nn.ModuleDict({"proj": nn.ModuleDict({"1": Linear(4 * (self.channels + 1), dim, bias=False)})})
        self.t_embedder = nn.ModuleDict({"1": nn.ModuleDict({
            "linear_1": Linear(dim, dim, bias=False), "linear_2": Linear(dim, 3 * dim, bias=False)})})
        self.t_embedding_norm = RMSNorm(dim)
        self.blocks = nn.ModuleList(Block(dim, words, heads, narrow) for _ in range(layers))
        self.last_norm = LayerNorm(dim, affine=False)
        self.final_layer = nn.ModuleDict({"adaln_modulation": Modulation(dim, narrow, 2),
                                          "linear": Linear(dim, 4 * self.channels, bias=False)})

    def rope(self, rows, columns):
        """The turns of a picture's tokens: some numbers of a head for the time in a film, which stands still here,
        then some for the row and some for the column."""
        side = self.width // 6 * 2
        base = 10000.0 * STRETCHED ** (side / (side - 2))
        speeds = (1.0 / base ** (np.arange(0, side, 2, dtype=np.float32) / side)).astype(np.float32)
        still = np.zeros((rows * columns, (self.width - 2 * side) // 2), np.float32)
        angles = np.concatenate((still, np.repeat(np.arange(rows, dtype=np.float32), columns)[:, None] * speeds,
                                 np.tile(np.arange(columns, dtype=np.float32), rows)[:, None] * speeds), axis=-1)
        return torch.from_numpy(np.cos(angles)), torch.from_numpy(np.sin(angles))

    def forward(self, latents, words, level, rope):
        """The velocity of `latents` (1, 16, height, width) at the noise `level` (0 to 1) for the adapter's `words`, in
        whose type it is worked out."""
        rows, columns = latents.shape[2] // 2, latents.shape[3] // 2
        dtype, device = words.dtype, latents.device
        half = self.dim // 2
        phase = np.float32(level) * np.exp(-np.log(np.float32(10000)) * np.arange(half, dtype=np.float32) / half)
        time = torch.from_numpy(np.concatenate((np.cos(phase), np.sin(phase)))[None, None]).to(device, dtype)
        embedder = self.t_embedder["1"]
        everywhere, time = embedder["linear_2"](F.silu(embedder["linear_1"](time))), self.t_embedding_norm(time)
        x = F.pixel_unshuffle(F.pad(latents.to(dtype), (0, 0, 0, 0, 0, 1)), 2).flatten(2).transpose(1, 2)
        x = self.x_embedder["proj"]["1"](x)
        rope = tuple(part.to(device) for part in rope)
        for block in self.blocks:
            x = block(x, time, everywhere, words, rope)
        shift, scale = self.final_layer["adaln_modulation"](time, everywhere)
        x = self.final_layer["linear"](self.last_norm(x) * (1 + scale) + shift)
        return x.reshape(1, rows, columns, 2, 2, self.channels).permute(0, 5, 1, 3, 2, 4).reshape(latents.shape)


# MARK: the VAE

class FrameConv(Conv):
    """A convolution over a film's frames up to each, for a film of one picture: before it there is nothing, so of the
    kernel only the last frame counts."""

    def __init__(self, inputs, outputs, kernel, padding=0):
        super().__init__(inputs, outputs, kernel, padding=padding, dims=3)

    def forward(self, x):
        return convolved(x, self.weight[:, :, -1].to(x.dtype), self.bias.to(x.dtype), 1, self.padding)


class UpBlock(nn.Module):
    def __init__(self, inputs, outputs, up):
        super().__init__()
        self.resnets = nn.ModuleList(
            qwen21_vae.ResidualBlock(inputs if i == 0 else outputs, outputs, FrameConv) for i in range(3))
        self.upsampler = qwen21_vae.Resample(outputs, True, outputs // 2) if up else None

    def forward(self, x):
        for resnet in self.resnets:
            x = resnet(x)
        return x if self.upsampler is None else self.upsampler(x)


class Decoder(qwen21_vae.Decoder):
    low_rows, strip_pixels = 128, 32768  # fewer numbers a pixel than its successor has, so longer strips

    def __init__(self, width=96):
        nn.Module.__init__(self)
        self.conv_in, self.mid_block = FrameConv(16, 4 * width, 3, 1), qwen21_vae.MidBlock(4 * width, FrameConv)
        self.up_blocks = nn.ModuleList(UpBlock(inputs * width, outputs * width, up) for inputs, outputs, up in (
            (4, 4, True), (2, 4, True), (2, 2, True), (1, 1, False)))
        self.norm_out, self.conv_out = qwen21_vae.ChannelNorm(width), FrameConv(width, 3, 3, 1)


class VAE(nn.Module):
    """Qwen-Image's first VAE, latents of 16 channels to pictures of eight times their side. In float32, as on the
    Mac."""

    MIDDLE = (-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517, -0.3632,
              -0.1922, -0.9497, 0.2503, -0.2921)
    DEVIATION = (2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579, 1.6382,
                 1.1253, 2.8251, 1.916)

    def __init__(self):
        super().__init__()
        self.decoder, self.post_quant_conv = Decoder(), FrameConv(16, 16, 1)

    @staticmethod
    def stored(name):
        """What mflux's file calls the tensor `name`."""
        for ours, theirs in ((".up_blocks.", ".up_block"), (".conv_shortcut.", ".skip_conv."), (".gamma", ".weight"),
                             (".upsampler.resample.1.", ".upsamplers.0.resample_conv.")):
            name = name.replace(ours, theirs)
        path, _, tensor = name.rpartition(".")
        frames = path.rpartition(".")[2] in ("conv_in", "conv_out", "conv1", "conv2", "skip_conv", "post_quant_conv")
        return f"{path}.conv3d.{tensor}" if frames else name

    def work(self, width, height):
        """About the memory a picture of this size takes beside the weights: a few times the widest layer over a strip
        of the first blocks or of the last, and what comes between them, which is there whole."""
        low = 4 * 384 * (width // 4) * min(height // 4, 2 * (128 + 24))
        high = 48 * width * height + 5 * 96 * width * min(height, 2 * (64 + 24))
        return 4 * max(low, high) + 512 * 2**20

    def decode(self, latents):
        middle, deviation = (latents.new_tensor(numbers)[:, None, None] for numbers in (self.MIDDLE, self.DEVIATION))
        return self.decoder(self.post_quant_conv(latents.float() * deviation + middle))


# MARK: from noise to a picture

def shifted(level):
    return np.float32(3) * level / (np.float32(1) + np.float32(2) * level)


def sigmas(steps):
    """The noise level each step starts at, and 0 at the end: every so many of the 1000 the model was made with."""
    if not 1 <= steps <= 1000:
        raise ValueError(f"Anima takes 1 to 1000 steps, not {steps}.")
    grid = shifted(np.arange(1, 1001, dtype=np.float32) / np.float32(1000))
    return np.array([*(grid[-1 - int(i * (1000 / steps))] for i in range(steps)), 0], np.float32)


class Sampler:
    """ER-SDE-Solver-3 (arXiv 2309.06169): each step goes on from what the last three made of the picture, and puts new
    noise in, from a stream of its own."""

    POINTS = np.arange(200, dtype=np.float64)

    def __init__(self, steps, seed):
        levels = sigmas(steps)
        levels[0] = shifted(np.float32(1 - 1e-4))  # at 1 there is only noise, and the ratio below has no end
        self.levels = [float(level) for level in levels]
        self.ratios = [level / (1 - level) for level in self.levels]
        self.key = seed ^ 0xA41A
        self.last = self.last_change = None

    @staticmethod
    def _spread(ratio):
        return ratio * (math.exp(ratio ** 0.3) + 10)

    def step(self, i, x, picture):
        """`x` a step on, given the `picture` the model sees in it."""
        if self.levels[i + 1] == 0:
            return picture
        now, then = self.ratios[i], self.ratios[i + 1]
        share_now, share_then = self.levels[i] / now, self.levels[i + 1] / then
        kept = self._spread(then) / self._spread(now)
        x = share_then / share_now * kept * x + share_then * (1 - kept) * picture
        if self.last is not None:
            way = then - now
            width = -way / len(self.POINTS)
            places = then + self.POINTS * width
            spreads = places * (np.exp(places ** 0.3) + 10)
            change = (picture - self.last) / (now - self.ratios[i - 1])
            x = x + share_then * (way + float(np.sum(1 / spreads)) * width * self._spread(then)) * change
            if self.last_change is not None:
                bend = (change - self.last_change) / ((now - self.ratios[i - 2]) / 2)
                bent = float(np.sum((places - now) / spreads)) * width
                x = x + share_then * (way ** 2 / 2 + bent * self._spread(then)) * bend
            self.last_change = change
        self.last = picture
        self.key, fresh = noise.split(self.key)
        strength = share_then * math.sqrt(max(then ** 2 - now ** 2 * kept ** 2, 0.0))
        return x + noise.normal(x.shape, fresh).to(x.device) * strength
