"""waifu2x swin_unet v3 ("art", 2x, no denoise), run for inference only. Imports torch: load it lazily (`upscale.py`).

The network, its tiling and its weights format are nunif's (https://github.com/nagadomi/nunif, MIT, Copyright (C)
2019-2023 nagadomi; the notice is in `THIRD-PARTY-NOTICES.md` at the repository's root). Only what `scale2x.pth` needs is
copied here, with the training paths dropped: the layers of `waifu2x/models/swin_unet_v3.py` and what they use
(`nunif/modules` attention, rope, norm, glu, replication padding, permute) and `nunif/utils/seam_blending.py`. The
module and parameter names are nunif's own, so its weights load strictly.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SCALE = 2
OFFSET = 16  # pixels the network loses at each edge of a tile, at the output's scale
BLEND = 8  # tiles overlap by this many output pixels and are mixed there
TILE = 256
BATCH = 4
HEAD_DIM = 32
WINDOW = 8


# MARK: layers

def align_up(n, factor=1.5, mod=32):
    n = max(int(n * factor), mod)
    rem = n % mod
    return n + (mod - rem) if rem else n


def swiglu(x, dim=-1):
    x1, x2 = x.chunk(2, dim=dim)
    return F.silu(x1) * x2


def replication_pad(x, padding):
    """MPS has no replicate padding for these shapes: the same thing built by concatenation."""
    if x.device.type != "mps":
        return F.pad(x, padding, mode="replicate")
    left, right, top, bottom = padding
    if left > 0 or right > 0:
        x = torch.cat((*(x[:, :, :, :1],) * left, x, *(x[:, :, :, -1:],) * right), dim=3)
    if top > 0 or bottom > 0:
        x = torch.cat((*(x[:, :, :1, :],) * top, x, *(x[:, :, -1:, :],) * bottom), dim=2)
    return x.contiguous()


class RMSNorm1(nn.RMSNorm):
    def forward(self, x):
        return F.rms_norm(x, self.normalized_shape, self.weight + 1.0, self.eps).to(x.dtype)


class RMSNorm2d(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros((1, in_channels, 1, 1), dtype=torch.float32))

    def forward(self, x):
        scale = torch.rsqrt(torch.mean(x.float() ** 2, dim=1, keepdim=True) + 1e-5) * (1.0 + self.weight)
        return x * scale.to(x.dtype)


def to_windows(x, window):
    B, C, H, W = x.shape
    x = x.reshape(B, C, H // window, window, W // window, window).permute(0, 2, 4, 3, 5, 1)
    return x.reshape(B * (H // window) * (W // window), window * window, C)


def from_windows(x, shape, window):
    OB, OC, OH, OW = shape
    x = x.reshape(OB, OH // window, OW // window, window, window, OC).permute(0, 5, 1, 3, 2, 4)
    return x.reshape(OB, OC, OH, OW)


class RoPE2d(nn.Module):
    def __init__(self, head_dim, size, base=10000.0):
        super().__init__()
        self.height = self.width = size
        self.dim_chunk = head_dim // 2
        self.q_norm = RMSNorm1(head_dim)
        self.k_norm = RMSNorm1(head_dim)
        for name, length, shape in (("h", size, (1, 1, size, 1, self.dim_chunk)),
                                    ("w", size, (1, 1, 1, size, self.dim_chunk))):
            exp = torch.arange(0, self.dim_chunk, 2, dtype=torch.float32) / self.dim_chunk
            freqs = torch.outer(torch.arange(length, dtype=torch.float32), 1.0 / (base ** exp))
            emb = torch.cat([freqs, freqs], dim=-1)
            self.register_buffer(f"cos_{name}", emb.cos().reshape(shape), persistent=False)
            self.register_buffer(f"sin_{name}", emb.sin().reshape(shape), persistent=False)

    @staticmethod
    def rotate(x, cos, sin):
        half = x.shape[-1] // 2
        return x * cos + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin

    def apply(self, x):
        B, heads, N, _ = x.shape
        parts = []
        for part, cos, sin in ((x[..., :self.dim_chunk], self.cos_h, self.sin_h),
                               (x[..., self.dim_chunk:], self.cos_w, self.sin_w)):
            part = part.reshape(B, heads, self.height, self.width, self.dim_chunk)
            parts.append(self.rotate(part, cos.to(x.dtype), sin.to(x.dtype)).reshape(B, heads, N, self.dim_chunk))
        return torch.cat(parts, dim=-1)

    def forward(self, q, k):
        return self.apply(self.q_norm(q).to(q.dtype)), self.apply(self.k_norm(k).to(k.dtype))


class MHA(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.qkv_dim = embed_dim // num_heads
        self.qkv_proj = nn.Linear(embed_dim, self.qkv_dim * num_heads * 3, bias=False)
        self.head_proj = nn.Linear(self.qkv_dim * num_heads, embed_dim)

    def forward(self, x, attn_mask=None, rope=None):
        B, N, _ = x.shape
        q, k, v = self.qkv_proj(x).split(self.qkv_dim * self.num_heads, dim=-1)
        q, k, v = (t.view(B, N, self.num_heads, self.qkv_dim).permute(0, 2, 1, 3) for t in (q, k, v))
        if rope is not None:
            q, k = rope(q, k)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.head_proj(out.permute(0, 2, 1, 3).reshape(B, N, self.qkv_dim * self.num_heads))


def padded_attention_mask(B, H, W, window, pad, device):
    """Which tokens of each window of the zero-padded picture are real (the shifted windows)."""
    with torch.no_grad():
        mask = torch.zeros((1, 1, H + pad * 2, W + pad * 2), device=device, dtype=torch.bool)
        mask[:, :, pad:pad + H, pad:pad + W] = True
        win = to_windows(mask, window).view(-1, window * window)
        attn = (win.unsqueeze(1) & win.unsqueeze(2)).unsqueeze(1)
        windows = attn.shape[0]
        return attn.unsqueeze(0).expand(B, -1, -1, -1, -1).reshape(B * windows, 1, window * window, window * window)


class WindowMHA2dV2(nn.Module):
    def __init__(self, in_channels, num_heads, window, shift):
        super().__init__()
        self.window = window
        self.pad = window // 2 if shift else 0
        self.mha = MHA(in_channels, num_heads)

    def forward(self, x, layer_norm, rope):
        B, C, H, W = x.shape
        mask = None
        if self.pad:
            x = F.pad(x, (self.pad,) * 4, mode="constant", value=0)
            mask = padded_attention_mask(B, H, W, self.window, self.pad, x.device)
        shape = x.shape
        x = layer_norm(to_windows(x, self.window))
        x = from_windows(self.mha(x, attn_mask=mask, rope=rope), shape, self.window)
        return x[:, :, self.pad:self.pad + H, self.pad:self.pad + W] if self.pad else x


class SwiGLUConv2d(nn.Module):
    def __init__(self, in_channels, mlp_ratio=3):
        super().__init__()
        mid = align_up(in_channels, mlp_ratio * 0.5, 32)
        self.norm = RMSNorm2d(in_channels)
        self.w1 = nn.Conv2d(in_channels, mid * 2, kernel_size=1)
        self.w2 = nn.Conv2d(mid, in_channels, kernel_size=3, padding=0)

    def forward(self, x):
        x = swiglu(self.w1(self.norm(x)), dim=1)
        return self.w2(replication_pad(x, (1,) * 4))


class ResBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = SwiGLUConv2d(in_channels)

    def forward(self, x):
        return x + self.conv(x)


class ResBlocks(nn.Module):
    def __init__(self, in_channels, num_layers):
        super().__init__()
        self.blocks = nn.ModuleList([ResBlock(in_channels) for _ in range(num_layers)])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class WACBlock(nn.Module):
    def __init__(self, in_channels, num_heads, window, shift):
        super().__init__()
        self.norm1 = RMSNorm1(in_channels)
        self.rope = RoPE2d(in_channels // num_heads, size=window)
        self.mha = WindowMHA2dV2(in_channels, num_heads, window, shift)
        self.mlp = SwiGLUConv2d(in_channels)

    def forward(self, x):
        x = x + self.mha(x, layer_norm=self.norm1, rope=self.rope)
        return x + self.mlp(x)


class WACBlocks(nn.Module):
    def __init__(self, in_channels, num_heads, window, num_layers):
        super().__init__()
        self.blocks = nn.ModuleList([WACBlock(in_channels, num_heads, window, shift=i % 2 == 0)
                                     for i in range(num_layers)])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class PatchDown(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=0)

    def forward(self, x):
        return self.conv(replication_pad(x, (1,) * 4))


class PatchUp(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.fuse = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=0)

    def forward(self, x, shortcut):
        x = torch.cat((F.interpolate(x, scale_factor=2, mode="nearest"), shortcut), dim=1)
        return self.fuse(replication_pad(x, (1,) * 4))


class ToImage(nn.Module):
    def __init__(self, in_channels, out_channels, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor
        self.scale_bias = nn.Parameter(torch.zeros((1,), dtype=torch.float32))
        self.proj = nn.Conv2d(in_channels, out_channels * scale_factor ** 2, kernel_size=1)

    def forward(self, x, src):
        x = F.pixel_shuffle(self.proj(x), self.scale_factor)
        src = F.interpolate(src, scale_factor=self.scale_factor, mode="bilinear", align_corners=False)
        return src + x * self.scale_bias


class SwinUNetV3Base(nn.Module):
    def __init__(self, in_channels, out_channels, encoder_dim, middle_dim, decoder_dim, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor
        c1, c2, c3 = encoder_dim, middle_dim, decoder_dim
        self.emb = nn.Sequential(nn.Conv2d(in_channels, c1, kernel_size=3, padding=0), nn.SiLU(),
                                 nn.Conv2d(c1, c1, kernel_size=3, padding=0))
        self.res1_1 = ResBlocks(c1, num_layers=2)
        self.down1 = PatchDown(c1, c2)
        self.wac2 = WACBlocks(c2, num_heads=c2 // HEAD_DIM, window=WINDOW, num_layers=8)
        self.up1 = PatchUp(c1 + c2, c3)
        self.res1_2 = ResBlocks(c3, num_layers=3)
        self.to_image = ToImage(c3, out_channels, scale_factor)

    def forward(self, x):
        src = x
        x = self.emb(replication_pad(x, (2,) * 4))
        x1 = self.res1_1(x)
        x = self.wac2(self.down1(x1))
        x = self.res1_2(self.up1(x, x1))
        return F.pad(self.to_image(x, src), (-8 * self.scale_factor,) * 4)


class SwinUNet2xV3(nn.Module):
    """`waifu2x.swin_unet_v3_2x`: tiles of at least 64 pixels, a multiple of 32."""

    def __init__(self, in_channels=3, out_channels=3, encoder_dim=64, middle_dim=128, decoder_dim=96, **_):
        super().__init__()
        self.unet = SwinUNetV3Base(in_channels, out_channels, encoder_dim, middle_dim, decoder_dim, SCALE)

    def forward(self, x):
        return self.unet(x).clamp(0.0, 1.0)


# MARK: tiles

def tile_plan(height, width, tile=TILE):
    """How a picture of `height`×`width` is cut: the step between tiles, how many, the padding that makes them fit."""
    pad = math.ceil(OFFSET / SCALE)
    blend = math.ceil(BLEND / SCALE)
    step = tile - (pad * 2 + blend)
    rows = cols = full_h = full_w = 0
    while full_h < height + pad * 2:
        full_h = rows * step + tile
        rows += 1
    while full_w < width + pad * 2:
        full_w = cols * step + tile
        cols += 1
    return dict(step=step, rows=rows, cols=cols, pad=(pad, full_w - (width + pad), pad, full_h - (height + pad)),
                buffer=(full_h * SCALE, full_w * SCALE), out=(height * SCALE, width * SCALE))


def blend_filter(tile, channels, device):
    inner = tile * SCALE - OFFSET * 2 - BLEND * 2
    x = torch.ones((channels, inner, inner), dtype=torch.float32, device=device)
    for i in range(BLEND):
        x = F.pad(x, (1, 1, 1, 1), mode="constant", value=1 - (1 / (BLEND + 1)) * (i + 1))
    return x


@torch.inference_mode()
def render(model, x, tile=TILE, batch=BATCH):
    """`x`: a float CHW picture in 0..1 on the model's device; returns it at twice the size, same device."""
    channels, height, width = x.shape
    plan = tile_plan(height, width, tile)
    device = x.device
    pixels = torch.zeros((channels, *plan["buffer"]), dtype=torch.float32, device=device)
    weights = torch.zeros_like(pixels)
    mixing = blend_filter(tile, channels, device)
    step = plan["step"] * SCALE
    x = F.pad(x.unsqueeze(0), plan["pad"], mode="replicate")[0]
    spots = [(r, c) for r in range(plan["rows"]) for c in range(plan["cols"])]
    for start in range(0, len(spots), batch):
        group = spots[start:start + batch]
        tiles = torch.stack([x[:, r * plan["step"]:r * plan["step"] + tile, c * plan["step"]:c * plan["step"] + tile]
                             for r, c in group])
        out = model(tiles)
        for k, (r, c) in enumerate(group):
            part = out[k]
            index = (slice(None), slice(step * r, step * r + part.shape[1]), slice(step * c, step * c + part.shape[2]))
            old = weights[index]
            old = old / (old + mixing)
            pixels[index] = pixels[index] * old + part * (1 - old)
            weights[index] += mixing
    return pixels[:, :plan["out"][0], :plan["out"][1]].clamp(0.0, 1.0)


def load(path, device):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("name") != "waifu2x.swin_unet_v3_2x":
        raise ValueError(f"{path} is not a swin_unet_v3 2x model")
    model = SwinUNet2xV3(**{k: v for k, v in data["kwargs"].items() if k != "kwargs"})
    model.load_state_dict(data["state_dict"], strict=True)
    return model.to(device).eval()
