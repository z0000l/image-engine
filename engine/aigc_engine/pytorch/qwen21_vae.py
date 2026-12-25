"""Qwen-Image-2.1's VAE: pictures with transparency (four channels) to latents of 64 channels, a sixteenth of the
picture's side, and back. It runs in float32, as on the Mac.

Its largest layers would take several GB at a megapixel. But for one layer in the middle every pixel depends only on
those a few rows away, so there the picture goes through a strip of rows at a time, with enough rows around the strip
that it comes out as it would whole."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .attention import attention
from .layers import Conv, Stored

LOW_BLOCKS = 2  # the decoder's first blocks, small and with many channels, go in strips of LOW_ROWS
LOW_ROWS = 16
STRIP_PIXELS = 16384  # of the input of the decoder's other blocks, in a strip
WIDE_BLOCKS = 2  # the encoder's first blocks, large, go in strips of WIDE_ROWS of the picture
WIDE_ROWS, WIDE_AROUND = 256, 32


def by_rows(function, x, rows, around, up=1, down=1):
    """`function(x)` for `rows` rows of `x` at a time, with `around` more on both sides. A row in is `up` / `down`
    rows out."""
    height = x.shape[2]
    if height <= rows + 2 * around:
        return function(x)
    parts = []
    for top in range(0, height, rows):
        bottom, first = min(height, top + rows), max(0, top - around)
        out = function(x[:, :, first:min(height, bottom + around)])
        parts.append(out[:, :, (top - first) * up // down:(bottom - first) * up // down].clone())
        del out
    return torch.cat(parts, dim=2)


class ChannelNorm(Stored):
    """Brings the numbers of each pixel to one length."""

    def __init__(self, channels):
        super().__init__()
        self.shape = (channels,)
        self._tensors("gamma")

    def forward(self, x):
        length = torch.linalg.vector_norm(x.float(), dim=1, keepdim=True).clamp_(min=1e-12)
        return (x.float() / length).mul_(self.gamma.float()[:, None, None] * self.shape[0] ** 0.5).to(x.dtype)


class ResidualBlock(nn.Module):
    def __init__(self, inputs, outputs, conv=Conv):
        super().__init__()
        self.norm1, self.conv1 = ChannelNorm(inputs), conv(inputs, outputs, 3, padding=1)
        self.norm2, self.conv2 = ChannelNorm(outputs), conv(outputs, outputs, 3, padding=1)
        self.conv_shortcut = conv(inputs, outputs, 1) if inputs != outputs else None

    def forward(self, x):
        y = self.conv1(F.silu(self.norm1(x), inplace=True))
        y = self.conv2(F.silu(self.norm2(y), inplace=True))
        return y.add_(x if self.conv_shortcut is None else self.conv_shortcut(x))


class AttentionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = ChannelNorm(channels)
        self.to_qkv, self.proj = Conv(channels, 3 * channels, 1), Conv(channels, channels, 1)

    def forward(self, x):
        q, k, v = (part[:, None] for part in self.to_qkv(self.norm(x)).flatten(2).transpose(1, 2).chunk(3, dim=-1))
        return x + self.proj(attention(q, k, v)[:, 0].transpose(1, 2).reshape(x.shape))


class MidBlock(nn.Module):
    def __init__(self, channels, conv=Conv):
        super().__init__()
        self.resnets = nn.ModuleList(ResidualBlock(channels, channels, conv) for _ in range(2))
        self.attentions = nn.ModuleList((AttentionBlock(channels),))

    def forward(self, x):
        return self.resnets[1](self.attentions[0](self.resnets[0](x)))


class Resample(nn.Module):
    """Half the size (padded right and below, as the VAE was trained) or twice it."""

    def __init__(self, channels, up, outputs=None):
        super().__init__()
        self.up = up
        self.resample = nn.ModuleDict({"1": Conv(channels, outputs or channels, 3, 1 if up else 2, 1 if up else 0)})

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest-exact") if self.up else F.pad(x, (0, 1, 0, 1))
        return self.resample["1"](x)


class DownBlock(nn.Module):
    """`frames`: the block also halves a film's time; a picture is then the second of two frames, the first empty."""

    def __init__(self, inputs, outputs, layers, down, frames):
        super().__init__()
        self.outputs, self.space, self.frames = outputs, 2 if down else 1, 2 if frames else 1
        self.resnets = nn.ModuleList(ResidualBlock(inputs if i == 0 else outputs, outputs) for i in range(layers))
        self.downsampler = Resample(outputs, up=False) if down else None

    def forward(self, x):
        around = self._averaged(x)
        for resnet in self.resnets:
            x = resnet(x)
        return (x if self.downsampler is None else self.downsampler(x)).add_(around)

    def _averaged(self, x):
        x = F.pixel_unshuffle(x, self.space).unflatten(1, (x.shape[1], self.space ** 2))
        if self.frames == 2:
            x = torch.cat((torch.zeros_like(x), x), dim=2)
        return x.flatten(1, 2).unflatten(1, (self.outputs, -1)).mean(2)


class UpBlock(nn.Module):
    def __init__(self, inputs, outputs, layers, up, frames):
        super().__init__()
        self.outputs, self.frames = outputs, 2 if frames else 1
        self.resnets = nn.ModuleList(ResidualBlock(inputs if i == 0 else outputs, outputs) for i in range(layers + 1))
        self.upsampler = Resample(outputs, up=True) if up else None

    def forward(self, x):
        given = x
        for resnet in self.resnets:
            x = resnet(x)
        return x if self.upsampler is None else self.upsampler(x).add_(self._spread(given))

    def _spread(self, x):
        """`x` at twice the size, its channels repeated to be enough; of two frames the second."""
        repeats = self.outputs * self.frames * 4 // x.shape[1]
        x = x.repeat_interleave(repeats, dim=1).unflatten(1, (self.outputs, self.frames, 4))[:, :, -1]
        return F.pixel_shuffle(x.flatten(1, 2), 2)


def through(blocks, x):
    for block in blocks:
        x = block(x)
    return x


class Encoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        widths = [c["base_dim"] * factor for factor in (1, *c["dim_mult"])]
        frames, last = c["temporal_downsample"], len(widths) - 2
        self.conv_in = Conv(c["in_channels"], widths[0], 3, padding=1)
        self.down_blocks = nn.ModuleList(
            DownBlock(a, b, c["num_res_blocks"], i < last, i < last and frames[i])
            for i, (a, b) in enumerate(zip(widths, widths[1:])))
        self.mid_block, self.norm_out = MidBlock(widths[-1]), ChannelNorm(widths[-1])
        self.conv_out = Conv(widths[-1], 2 * c["z_dim"], 3, padding=1)

    def forward(self, x):
        wide = self.down_blocks[:WIDE_BLOCKS]
        x = by_rows(lambda rows: through(wide, self.conv_in(rows)), x, WIDE_ROWS, WIDE_AROUND, down=2 ** WIDE_BLOCKS)
        x = self.mid_block(through(self.down_blocks[WIDE_BLOCKS:], x))
        return self.conv_out(F.silu(self.norm_out(x)))


class Decoder(nn.Module):
    low_rows, strip_pixels = LOW_ROWS, STRIP_PIXELS

    def __init__(self, c):
        super().__init__()
        widths = [c["decoder_base_dim"] * factor for factor in (c["dim_mult"][-1], *reversed(c["dim_mult"]))]
        frames, last = c["temporal_downsample"][::-1], len(widths) - 2
        self.conv_in = Conv(c["z_dim"], widths[0], 3, padding=1)
        self.mid_block = MidBlock(widths[0])
        self.up_blocks = nn.ModuleList(
            UpBlock(a, b, c["num_res_blocks"], i < last, i < last and frames[i])
            for i, (a, b) in enumerate(zip(widths, widths[1:])))
        self.norm_out = ChannelNorm(widths[-1])
        self.conv_out = Conv(widths[-1], c["out_channels"], 3, padding=1)

    def forward(self, x):
        x = self.mid_block(self.conv_in(x))
        low, high = self.up_blocks[:LOW_BLOCKS], self.up_blocks[LOW_BLOCKS:]
        x = by_rows(lambda rows: through(low, rows), x, self.low_rows, *self._reach(low, 0))
        rows = 64
        while rows > 16 and rows * x.shape[3] > self.strip_pixels:
            rows //= 2
        return by_rows(lambda part: self.conv_out(F.silu(self.norm_out(through(high, part)), inplace=True)), x, rows,
                       *self._reach(high, 1))

    @staticmethod
    def _reach(blocks, around):
        """How many rows of their input the rows that come out of `blocks` depend on, on each side, and how many come
        out for one in. `around`: how many rows of their output are looked at after them."""
        up = 1
        for block in reversed(blocks):
            if block.upsampler is not None:
                around, up = (around + 1) // 2 + 1, 2 * up
            around += 2 * len(block.resnets)
        return (around + 3) // 4 * 4, up


CONFIG = dict(base_dim=96, decoder_base_dim=144, z_dim=64, dim_mult=(1, 2, 4, 8, 8), num_res_blocks=2,
              temporal_downsample=(False, True, True, True), in_channels=4, out_channels=4)


class QwenVAE(nn.Module):
    def __init__(self, latents_mean, latents_std, temperal_downsample=None, **config):
        """The numbers of the checkpoint's `config.json`, its misspelt one too."""
        super().__init__()
        c = CONFIG | {name: value for name, value in config.items() if name in CONFIG}
        if temperal_downsample is not None:
            c["temporal_downsample"] = temperal_downsample
        self.config, self.middle, self.deviation = c, tuple(latents_mean), tuple(latents_std)
        self.encoder, self.decoder = Encoder(c), Decoder(c)
        self.quant_conv = Conv(2 * c["z_dim"], 2 * c["z_dim"], 1)
        self.post_quant_conv = Conv(c["z_dim"], c["z_dim"], 1)

    def work(self, width, height):
        """About the memory a picture of this size takes beside the weights: five times the widest layer over a strip
        of the decoder, and the layer in the middle, which sees all of the picture."""
        rows = min(height, 4 * (STRIP_PIXELS // max(1, width // 4) + 32))
        return 4 * (5 * rows * width * 2 * self.config["decoder_base_dim"] + 32 * width * height) + 512 * 2**20

    def _statistics(self, like):
        return (like.new_tensor(numbers)[:, None, None] for numbers in (self.middle, self.deviation))

    def encode(self, pixels):
        """The latents (1, 64, height/16, width/16) of a picture (1, 4, height, width) in -1…1."""
        mean = self.quant_conv(self.encoder(pixels)).chunk(2, dim=1)[0]
        middle, deviation = self._statistics(mean)
        return (mean - middle) / deviation

    def decode(self, latents):
        middle, deviation = self._statistics(latents)
        return self.decoder(self.post_quant_conv(latents * deviation + middle)).clamp_(-1, 1)
