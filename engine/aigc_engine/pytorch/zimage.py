"""Z-Image-Turbo: its transformer, and what it needs of a text encoder and a VAE, from mflux's 8-bit files.

The transformer works on a picture's latents in 2×2 squares and on the words. A few blocks for each of the two alone
come first, then all look at both. Both are filled up to a multiple of 32 tokens with a token of their own."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .attention import attention
from .flux2_vae import FULL_DECODER, Decoder
from .klein import heads_of
from .layers import LayerNorm, Linear, RMSNorm, Stored
from .qwen3 import TextLayers
from .qwen21 import turned

EPS = 1e-5
FILLED = 32
FREQUENCIES = 256
# Qwen3-4B. The transformer was made with what its last layer but one gives.
TEXT = dict(vocab_size=151936, hidden_size=2560, num_hidden_layers=36, num_attention_heads=32, num_key_value_heads=8,
            intermediate_size=9728, head_dim=128, rope_theta=1000000.0, rms_norm_eps=1e-6, head_norm_eps=1e-5)


def text_encoder(config=TEXT):
    return TextLayers(config, config["num_hidden_layers"] - 1)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.to_q, self.to_k, self.to_v = (Linear(dim, dim, bias=False) for _ in range(3))
        self.to_out = nn.ModuleList((Linear(dim, dim, bias=False),))
        self.norm_q, self.norm_k = RMSNorm(dim // heads, EPS), RMSNorm(dim // heads, EPS)

    def forward(self, x, rope):
        q, k, v = (heads_of(layer(x), self.heads) for layer in (self.to_q, self.to_k, self.to_v))
        y = attention(turned(self.norm_q(q), rope), turned(self.norm_k(k), rope), v)
        return self.to_out[0](y.transpose(1, 2).flatten(2))


class FeedForward(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w1, self.w3 = Linear(dim, hidden, bias=False), Linear(dim, hidden, bias=False)
        self.w2 = Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)).mul_(self.w3(x)))


class Block(nn.Module):
    """`timed`: the noise level scales what goes into attention and feed-forward, and how much of them counts."""

    def __init__(self, dim, heads, hidden, timed):
        super().__init__()
        self.attention, self.feed_forward = Attention(dim, heads), FeedForward(dim, hidden)
        for name in ("attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"):
            setattr(self, name, RMSNorm(dim, EPS))
        self.adaLN_modulation = nn.ModuleList((Linear(min(dim, FREQUENCIES), 4 * dim),) if timed else ())

    def forward(self, x, rope, time=None):
        if time is None:
            x = x + self.attention_norm2(self.attention(self.attention_norm1(x), rope))
            return x + self.ffn_norm2(self.feed_forward(self.ffn_norm1(x)))
        scale, gate, scale2, gate2 = self.adaLN_modulation[0](time)[:, None].chunk(4, dim=-1)
        x = x + gate.tanh() * self.attention_norm2(self.attention(self.attention_norm1(x) * (1 + scale), rope))
        return x + gate2.tanh() * self.ffn_norm2(self.feed_forward(self.ffn_norm1(x) * (1 + scale2)))


class FinalLayer(nn.Module):
    def __init__(self, dim, outputs):
        super().__init__()
        self.norm, self.linear = LayerNorm(dim, affine=False), Linear(dim, outputs)
        self.adaLN_modulation = nn.ModuleList((Linear(min(dim, FREQUENCIES), dim),))

    def forward(self, x, time):
        return self.linear(self.norm(x) * (1 + self.adaLN_modulation[0](F.silu(time))[:, None]))


class TimeEmbedder(nn.Module):
    def __init__(self, outputs, middle=1024):
        super().__init__()
        self.linear1, self.linear2 = Linear(FREQUENCIES, middle), Linear(middle, outputs)

    def forward(self, time, device):
        half = FREQUENCIES // 2
        phase = np.float32(time) * np.exp(-np.log(np.float32(10000)) * np.arange(half, dtype=np.float32) / half)
        wave = torch.from_numpy(np.concatenate((np.cos(phase), np.sin(phase)))[None]).to(device)
        return self.linear2(F.silu(self.linear1(wave)))


def filled(x, token):
    """`x` (1, length, size) with `token` behind it up to a multiple of 32."""
    return torch.cat((x, token.to(x.dtype)[None].expand(1, -x.shape[1] % FILLED, -1)), dim=1)


class Transformer(Stored):
    channels = 16

    def __init__(self, dim=3840, layers=30, refiners=2, heads=30, words=2560, axes=(32, 48, 48), theta=256.0):
        super().__init__()
        self.dim, self.hidden, self.axes, self.theta = dim, int(dim / 3 * 8), axes, theta
        self.shape = (1, dim)
        self._tensors("x_pad_token", "cap_pad_token")
        patch = 4 * self.channels
        self.all_x_embedder = nn.ModuleDict({"2-1": Linear(patch, dim)})
        self.all_final_layer = nn.ModuleDict({"2-1": FinalLayer(dim, patch)})
        self.t_embedder = TimeEmbedder(min(dim, FREQUENCIES))
        self.cap_embedder = nn.ModuleList((RMSNorm(words, EPS), Linear(words, dim)))
        self.noise_refiner, self.context_refiner, self.layers = (
            nn.ModuleList(Block(dim, heads, self.hidden, timed) for _ in range(count))
            for count, timed in ((refiners, True), (refiners, False), (layers, True)))

    @property
    def blocks(self):
        return [*self.noise_refiner, *self.context_refiner, *self.layers]

    def rope(self, words, rows, columns):
        """The turns of the tokens of a picture (`rows` × `columns` of them) and of `words` words, each filled up. A
        picture's tokens have the place behind the last word on the first axis, their row and column on the others."""
        def turns(places):
            angles = np.concatenate([axis[:, None] * (1 / self.theta ** (np.arange(0, width, 2, dtype=np.float32) / width))
                                     for axis, width in zip(places.T, self.axes)], axis=-1)
            return torch.from_numpy(np.cos(angles)), torch.from_numpy(np.sin(angles))

        words += -words % FILLED
        of_words = np.zeros((words, 3), np.float32)
        of_words[:, 0] = np.arange(1, words + 1)
        of_picture = np.zeros((rows * columns + -(rows * columns) % FILLED, 3), np.float32)
        of_picture[:rows * columns] = np.stack((np.full(rows * columns, words + 1), np.repeat(np.arange(rows), columns),
                                                np.tile(np.arange(columns), rows)), axis=-1)
        return turns(of_picture), turns(of_words)

    def forward(self, latents, words, time, rope, dtype):
        """The velocity of `latents` (1, 16, height, width) at `time` (0: only noise, 1: the picture) for the text
        encoder's `words` (1, length, size)."""
        rows, columns = latents.shape[2] // 2, latents.shape[3] // 2
        of_picture, of_words = (tuple(part.to(latents.device) for part in turns) for turns in rope)
        time = self.t_embedder(time * np.float32(1000), latents.device).to(dtype)
        x = latents.unflatten(3, (columns, 2)).unflatten(2, (rows, 2)).permute(0, 2, 4, 3, 5, 1)
        x = filled(self.all_x_embedder["2-1"](x.flatten(3).flatten(1, 2).to(dtype)), self.x_pad_token)
        for block in self.noise_refiner:
            x = block(x, of_picture, time)
        words = self.cap_embedder[1](self.cap_embedder[0](words.to(dtype)))
        words = filled(words, self.cap_pad_token)
        for block in self.context_refiner:
            words = block(words, of_words)
        x = torch.cat((x, words), dim=1)
        rope = tuple(torch.cat(parts) for parts in zip(of_picture, of_words))
        for block in self.layers:
            x = block(x, rope, time)
        x = -self.all_final_layer["2-1"](x[:, :rows * columns], time)
        return x.reshape(1, rows, columns, 2, 2, self.channels).permute(0, 5, 1, 3, 2, 4).reshape(latents.shape)


class VAE(nn.Module):
    """The first FLUX's VAE, latents of 16 channels to pictures of eight times their side."""

    SCALE, SHIFT = 0.3611, 0.1159

    def __init__(self):
        super().__init__()
        self.decoder = Decoder(FULL_DECODER, Transformer.channels)

    @staticmethod
    def stored(name):
        """What mflux's file calls the tensor `name`."""
        name = name.replace(".to_out.", ".to_out.0.").replace(".conv_norm_out.", ".conv_norm_out.norm.")
        for end in ("decoder.conv_in.", "decoder.conv_out."):
            name = name.replace(end, end + "conv.")
        return name

    def decode(self, latents, dtype):
        return self.decoder((latents.float() / self.SCALE + self.SHIFT).to(dtype))


def sigmas(steps, width, height):
    """The noise level each step starts at, and 0 at the end: spread evenly, then pushed up, the more the larger the
    picture."""
    slope = (1.15 - 0.5) / (4096 - 256)
    raised = np.exp(np.float32(slope * width * height / 256 + 0.5 - 256 * slope))
    even = np.linspace(1, 1 / steps, steps, dtype=np.float32)
    return np.append(raised / (raised + (1 / even - 1)), np.float32(0))
