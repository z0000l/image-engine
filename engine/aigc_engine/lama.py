"""Background fill in editing a picture: Big-LaMa (advimman/lama, Apache-2.0) fills the place a shorter person left, in
PyTorch. The generator is LaMa's FFCResNetGenerator (big-lama: 3 downsamplings, 18 FFC blocks, global ratio 0.75),
written here from the paper's code; the weights are a safetensors copy of big-lama (part moss/fill, `models/lama`).
Measured: the edit model copies whatever fill it is given, so a smooth fill stayed as a smear; LaMa's fill reads as
background, in under a second at a megapixel."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from . import backends, paths

MODEL = paths.MODELS / "lama" / "big-lama.safetensors"
# LaMa works at about a megapixel; a larger picture is filled at that size and the fill scaled up (it is background).
PIXELS = 1024 * 1024
# What filling that takes on a graphics card beside the network.
WORK = 3 * 2**29


class FourierUnit(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv_layer = nn.Conv2d(cin * 2, cout * 2, 1, bias=False)
        self.bn = nn.BatchNorm2d(cout * 2)
        self.relu = nn.ReLU(True)

    def forward(self, x):
        b, c, h, w = x.shape
        f = torch.fft.rfftn(x.float(), dim=(-2, -1), norm="ortho")
        f = torch.stack((f.real, f.imag), dim=-1).permute(0, 1, 4, 2, 3).contiguous().view(b, -1, h, w // 2 + 1)
        f = self.relu(self.bn(self.conv_layer(f)))
        f = f.view(b, -1, 2, h, w // 2 + 1).permute(0, 1, 3, 4, 2).contiguous()
        return torch.fft.irfftn(torch.complex(f[..., 0], f[..., 1]), s=(h, w), dim=(-2, -1), norm="ortho")


class SpectralTransform(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.downsample = nn.AvgPool2d(2, 2) if stride == 2 else nn.Identity()
        self.conv1 = nn.Sequential(nn.Conv2d(cin, cout // 2, 1, bias=False), nn.BatchNorm2d(cout // 2), nn.ReLU(True))
        self.fu = FourierUnit(cout // 2, cout // 2)
        self.conv2 = nn.Conv2d(cout // 2, cout, 1, bias=False)

    def forward(self, x):
        x = self.conv1(self.downsample(x))
        return self.conv2(x + self.fu(x))


class FFC(nn.Module):
    def __init__(self, cin, cout, k, gin, gout, stride=1, padding=0, mode="reflect"):
        super().__init__()
        icg, ocg = int(cin * gin), int(cout * gout)
        icl, ocl = cin - icg, cout - ocg
        self.gout = gout
        conv = lambda i, o: nn.Conv2d(i, o, k, stride, padding, bias=False, padding_mode=mode) if i > 0 and o > 0 else None
        self.convl2l, self.convl2g, self.convg2l = conv(icl, ocl), conv(icl, ocg), conv(icg, ocl)
        self.convg2g = SpectralTransform(icg, ocg, stride) if icg > 0 and ocg > 0 else None

    def forward(self, x):
        xl, xg = x if isinstance(x, tuple) else (x, None)
        ol = og = 0
        if self.gout != 1:
            ol = self.convl2l(xl) + (self.convg2l(xg) if self.convg2l is not None and xg is not None else 0)
        if self.gout != 0:
            og = (self.convl2g(xl) if self.convl2g is not None else 0) + (self.convg2g(xg) if self.convg2g is not None else 0)
        return ol, og


class FFCBNAct(nn.Module):
    def __init__(self, cin, cout, k, gin, gout, stride=1, padding=0):
        super().__init__()
        self.ffc = FFC(cin, cout, k, gin, gout, stride, padding)
        ocg = int(cout * gout)
        self.bn_l = nn.BatchNorm2d(cout - ocg) if cout - ocg > 0 else nn.Identity()
        self.bn_g = nn.BatchNorm2d(ocg) if ocg > 0 else nn.Identity()
        self.act = nn.ReLU(True)

    def forward(self, x):
        l, g = self.ffc(x)
        return self.act(self.bn_l(l)), (self.act(self.bn_g(g)) if torch.is_tensor(g) else g)


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = FFCBNAct(dim, dim, 3, 0.75, 0.75, padding=1)
        self.conv2 = FFCBNAct(dim, dim, 3, 0.75, 0.75, padding=1)

    def forward(self, x):
        l, g = x
        a, b = self.conv2(self.conv1((l, g)))
        return l + a, g + b


class Concat(nn.Module):
    def forward(self, x):
        l, g = x
        return torch.cat([l, g], 1) if torch.is_tensor(g) else l


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        m = [nn.ReflectionPad2d(3), FFCBNAct(4, 64, 7, 0, 0)]
        m += [FFCBNAct(64, 128, 3, 0, 0, 2, 1), FFCBNAct(128, 256, 3, 0, 0, 2, 1), FFCBNAct(256, 512, 3, 0, 0.75, 2, 1)]
        m += [Block(512) for _ in range(18)] + [Concat()]
        for c in (512, 256, 128):
            m += [nn.ConvTranspose2d(c, c // 2, 3, 2, 1, output_padding=1), nn.BatchNorm2d(c // 2), nn.ReLU(True)]
        m += [nn.ReflectionPad2d(3), nn.Conv2d(64, 3, 7), nn.Sigmoid()]
        self.model = nn.Sequential(*m)

    def forward(self, x):
        return self.model(x)


class Filler:
    """Big-LaMa, loaded once. `fill` returns the picture with the masked place filled; the rest is the picture's own.
    On a PC it waits in the computer's memory, is on the card only while it fills, and works on the CPU (some seconds)
    beside a job and where the card has no room."""

    visits = False

    def __init__(self, path=MODEL, device=None):
        from safetensors.torch import load_file

        self.visits = device is None and backends.on_torch()
        self.device = device or ("mps" if torch.backends.mps.is_available() and not self.visits else "cpu")
        weights = {k.removeprefix("model.generator."): v for k, v in load_file(str(path)).items()}
        self.generator = Generator()
        self.generator.load_state_dict(weights, strict=True)
        self.generator.eval().to(self.device)
        if self.visits:
            from .pytorch.foreign import sparing

            sparing(self.generator)

    def _drawn(self, batch, beside_a_job):
        out = None
        if self.visits and not beside_a_job:
            from .pytorch.residency import visit

            out = visit(self.generator, WORK, lambda card: self.generator(batch.to(card)).float().cpu())
        return self.generator(batch.to(self.device)).float().cpu() if out is None else out

    @torch.no_grad()
    def fill(self, pixels, mask, beside_a_job=False):
        """`pixels` (H, W, 3 uint8), `mask` (H, W, uint8, nonzero = fill). Returns (H, W, 3 uint8)."""
        height, width = mask.shape
        scale = min(1.0, (PIXELS / (width * height)) ** 0.5)
        w, h = max(8, round(width * scale)), max(8, round(height * scale))
        image = Image.fromarray(pixels).resize((w, h), Image.LANCZOS)
        hole = Image.fromarray(((mask > 0) * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
        W, H = (w + 7) // 8 * 8, (h + 7) // 8 * 8
        img = torch.from_numpy(np.asarray(image, np.float32) / 255).permute(2, 0, 1)[None]
        m = (torch.from_numpy(np.asarray(hole, np.float32) / 255) > 0).float()[None, None]
        pad = lambda t: torch.nn.functional.pad(t, (0, W - w, 0, H - h), mode="reflect")
        img, m = pad(img), pad(m)
        out = self._drawn(torch.cat([img * (1 - m), m], 1), beside_a_job)[0, :, :h, :w]
        filled = Image.fromarray((out.permute(1, 2, 0).numpy() * 255).clip(0, 255).round().astype(np.uint8))
        filled = np.asarray(filled.resize((width, height), Image.LANCZOS))
        return np.where((mask > 0)[..., None], filled, pixels).astype(np.uint8)
