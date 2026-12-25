"""The FLUX.2 VAE: pictures to latents and back. MOSS uses it with its small decoder, klein with the full one.

The transformer works on latents packed 2×2 (128 channels, a sixteenth of the picture's side), evened out with the
statistics in `bn`."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .attention import attention
from .layers import Conv, GroupNorm, Linear, Stored, convolved

SMALL_DECODER = (96, 192, 384, 384)
FULL_DECODER = (128, 256, 512, 512)
STRIP_ROWS = 128


def in_strips(conv, rows_of, height, width):
    """A 3×3 convolution (padding 1) worked out `STRIP_ROWS` rows at a time. `rows_of(start, stop)` gives those rows
    of its input, one more on each side of a strip than come out of it."""
    out = None
    for start in range(0, height, STRIP_ROWS):
        stop = min(start + STRIP_ROWS, height)
        first, last = max(start - 1, 0), min(stop + 1, height)
        rows = F.pad(rows_of(first, last), (1, 1, int(start == 0), int(stop == height)))
        part = convolved(rows, conv.weight.to(rows.dtype), conv.bias.to(rows.dtype), 1, 0, 1)
        if out is None:
            out = torch.empty((*part.shape[:2], height, width), dtype=part.dtype, device=part.device)
        out[:, :, start:stop] = part
    return out


def activated(norm, conv, x):
    """conv(silu(norm(x))), the normalisation in float32 with the statistics of the whole picture. In one piece it
    would hold three float32 copies of the largest layer, 2.5 GB at a megapixel; strips that were normalised each by
    itself would come out in slightly different colours."""
    batch, channels, height, width = x.shape
    groups, count = norm.groups, channels // norm.groups * height * width

    def grouped(rows):
        return rows.float().reshape(batch, groups, -1)

    strips = [x[:, :, start:start + STRIP_ROWS] for start in range(0, height, STRIP_ROWS)]
    mean = sum(grouped(rows).sum(-1) for rows in strips) / count
    variance = sum((grouped(rows) - mean[..., None]).square().sum(-1) for rows in strips) / count
    scale = torch.rsqrt(variance + norm.eps)

    def rows_of(start, stop):
        rows = ((grouped(x[:, :, start:stop]) - mean[..., None]) * scale[..., None]).reshape(batch, channels, -1, width)
        rows = rows * norm.weight.float()[:, None, None] + norm.bias.float()[:, None, None]
        return F.silu(rows.to(x.dtype))

    return in_strips(conv, rows_of, height, width)


class ResnetBlock(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.norm1, self.conv1 = GroupNorm(32, inputs), Conv(inputs, outputs, 3, padding=1)
        self.norm2, self.conv2 = GroupNorm(32, outputs), Conv(outputs, outputs, 3, padding=1)
        self.conv_shortcut = Conv(inputs, outputs, 1) if inputs != outputs else None

    def forward(self, x):
        y = activated(self.norm2, self.conv2, activated(self.norm1, self.conv1, x))
        return y.add_(x if self.conv_shortcut is None else self.conv_shortcut(x))


class AttentionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.group_norm = GroupNorm(32, channels)
        self.to_q, self.to_k, self.to_v = (Linear(channels, channels) for _ in range(3))
        self.to_out = Linear(channels, channels)

    def forward(self, x):
        batch, channels, height, width = x.shape
        y = self.group_norm(x).flatten(2).transpose(1, 2)
        q, k, v = (layer(y)[:, None] for layer in (self.to_q, self.to_k, self.to_v))
        out = self.to_out(attention(q, k, v)[:, 0])
        return x + out.transpose(1, 2).reshape(batch, channels, height, width)


class MidBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.resnets = nn.ModuleList((ResnetBlock(channels, channels), ResnetBlock(channels, channels)))
        self.attentions = nn.ModuleList((AttentionBlock(channels),))

    def forward(self, x):
        return self.resnets[1](self.attentions[0](self.resnets[0](x)))


class Resample(nn.Module):
    """Half the size (padded right and below, as the VAE was trained) or twice it."""

    def __init__(self, channels, up):
        super().__init__()
        self.up = up
        self.conv = Conv(channels, channels, 3, padding=1) if up else Conv(channels, channels, 3, stride=2)

    def forward(self, x):
        if not self.up:
            return self.conv(F.pad(x, (0, 1, 0, 1)))

        def doubled(start, stop):
            rows = x[:, :, start // 2:(stop + 1) // 2].repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
            return rows[:, :, start % 2:start % 2 + stop - start]

        return in_strips(self.conv, doubled, 2 * x.shape[2], 2 * x.shape[3])


class Level(nn.Module):
    def __init__(self, inputs, outputs, layers, resample, up):
        super().__init__()
        self.resnets = nn.ModuleList(ResnetBlock(inputs if i == 0 else outputs, outputs) for i in range(layers))
        name = "upsamplers" if up else "downsamplers"
        self.resample = name if resample else None
        setattr(self, name, nn.ModuleList((Resample(outputs, up),) if resample else ()))

    def forward(self, x):
        for resnet in self.resnets:
            x = resnet(x)
        return x if self.resample is None else getattr(self, self.resample)[0](x)


class Encoder(nn.Module):
    def __init__(self, channels=(128, 256, 512, 512), latent=32):
        super().__init__()
        last = len(channels) - 1
        self.conv_in = Conv(3, channels[0], 3, padding=1)
        self.down_blocks = nn.ModuleList(
            Level(channels[max(0, i - 1)], width, 2, i < last, up=False) for i, width in enumerate(channels))
        self.mid_block = MidBlock(channels[-1])
        self.conv_norm_out = GroupNorm(32, channels[-1])
        self.conv_out = Conv(channels[-1], 2 * latent, 3, padding=1)

    def forward(self, x):
        x = self.conv_in(x)
        for block in self.down_blocks:
            x = block(x)
        return activated(self.conv_norm_out, self.conv_out, self.mid_block(x))


class Decoder(nn.Module):
    def __init__(self, channels, latent=32):
        super().__init__()
        widths = channels[::-1]
        self.conv_in = Conv(latent, widths[0], 3, padding=1)
        self.mid_block = MidBlock(widths[0])
        self.up_blocks = nn.ModuleList(
            Level(widths[max(0, i - 1)], width, 3, i < len(widths) - 1, up=True) for i, width in enumerate(widths))
        self.conv_norm_out = GroupNorm(32, widths[-1])
        self.conv_out = Conv(widths[-1], 3, 3, padding=1)

    def forward(self, x):
        x = self.mid_block(self.conv_in(x))
        for block in self.up_blocks:
            x = block(x)
        return activated(self.conv_norm_out, self.conv_out, x)


class Statistics(Stored):
    def __init__(self, channels):
        super().__init__()
        self.shape = (channels,)
        self._tensors("running_mean", "running_var")

    def mean_and_deviation(self):
        return (self.running_mean.float().reshape(1, -1, 1, 1),
                (self.running_var.float().reshape(1, -1, 1, 1) + 1e-4).sqrt())


def packed(latents):
    """(batch, 32, height, width) with each 2×2 square on top of each other: (batch, 128, height/2, width/2)."""
    return F.pixel_unshuffle(latents, 2)


def unpacked(latents):
    return F.pixel_shuffle(latents, 2)


class Flux2VAE(nn.Module):
    def __init__(self, decoder=SMALL_DECODER):
        super().__init__()
        self.encoder, self.decoder = Encoder(), Decoder(decoder)
        self.quant_conv, self.post_quant_conv = Conv(64, 64, 1), Conv(32, 32, 1)
        self.bn = Statistics(128)

    def encode(self, pixels):
        """The packed latents (float32) of pictures (batch, 3, height, width) in -1…1, their sides multiples of 16."""
        mean = self.quant_conv(self.encoder(pixels)).chunk(2, dim=1)[0]
        middle, deviation = self.bn.mean_and_deviation()
        return (packed(mean).float() - middle) / deviation

    def decode(self, latents, dtype):
        """The pictures of packed latents, in about -1…1."""
        middle, deviation = self.bn.mean_and_deviation()
        return self.decoder(self.post_quant_conv(unpacked(latents.float() * deviation + middle).to(dtype)))
