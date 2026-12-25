"""Qwen3.5-9B as MOSS reads a prompt with it: the text layers, and the vision tower for the pictures of an edit.

Three of four layers are Gated DeltaNet layers (a linear attention that carries a state along the text), the fourth is
ordinary attention. One unpadded text at a time."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..moss_vision_inputs import MERGE_SIZE, PATCH_SIZE, TEMPORAL_PATCH_SIZE, multimodal_positions, multimodal_rope
from .attention import attention
from .layers import Conv, Embedding, LayerNorm, Linear, RMSNorm, Stored, rms_normed

CHUNK = 64


def _unit_lower_solve(matrix, right):
    """X of matrix·X = right for a unit lower triangular `matrix`, by substitution. Never by powers of its strict part:
    where the keys of a chunk are alike those grow past what float32 can cancel and the text comes out as NaN."""
    try:
        return torch.linalg.solve_triangular(matrix, right, upper=False, unitriangular=True)
    except RuntimeError:  # a build without the solver for its card
        return torch.linalg.solve_triangular(matrix.cpu(), right.cpu(), upper=False, unitriangular=True).to(right.device)


def gated_delta_rule(query, key, value, g, beta):
    """The Gated DeltaNet recurrence in chunks, in float32: inside a chunk a few matrix products, from chunk to chunk
    the state. `query`, `key`, `value`: (batch, length, heads, width); `g`, `beta`: (batch, length, heads)."""
    def unit(x):
        x = x.float()
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)

    query, key, value = (x.transpose(1, 2) for x in (unit(query), unit(key), value.float()))
    g, beta = (x.float().transpose(1, 2) for x in (g, beta))
    batch, heads, length, key_width = key.shape
    pad = -length % CHUNK
    query, key, value = (F.pad(x, (0, 0, 0, pad)) for x in (query, key, value))
    g, beta = (F.pad(x, (0, pad)) for x in (g, beta))
    chunks = (length + pad) // CHUNK

    def chunked(x):
        return x.reshape(batch, heads, chunks, CHUNK, -1)

    query, value_beta, key_beta, key = (
        chunked(x) for x in (query * key_width ** -0.5, value * beta[..., None], key * beta[..., None], key))
    g = g.reshape(batch, heads, chunks, CHUNK).cumsum(-1)
    lower = torch.ones((CHUNK, CHUNK), dtype=torch.bool, device=key.device).tril()
    # Masked before the exponential too: above the diagonal the difference is positive and can overflow.
    decay = (g[..., :, None] - g[..., None, :]).masked_fill(~lower, 0).exp().masked_fill(~lower, 0)
    system = ((key_beta @ key.transpose(-1, -2)) * decay).tril(-1) + torch.eye(CHUNK, device=key.device)
    solved = _unit_lower_solve(system, torch.cat((value_beta, key_beta * g.exp()[..., None]), dim=-1))
    new_values, carried = solved.split((value_beta.shape[-1], key_width), dim=-1)

    state = torch.zeros((batch, heads, key_width, value.shape[-1]), device=key.device)
    out = []
    for i in range(chunks):
        q, k, gi = query[:, :, i], key[:, :, i], g[:, :, i]
        fresh = new_values[:, :, i] - carried[:, :, i] @ state
        out.append((q * gi.exp()[..., None]) @ state + ((q @ k.transpose(-1, -2)) * decay[:, :, i]) @ fresh)
        last = gi[..., -1:]
        state = state * last.exp()[..., None] + (k * (last - gi).exp()[..., None]).transpose(-1, -2) @ fresh
    return torch.cat(out, dim=2)[:, :, :length].transpose(1, 2)


class CausalConv(Stored):
    """A convolution over the last few words, each channel by itself."""

    def __init__(self, channels, kernel):
        super().__init__()
        self.shape, self.kernel = (channels, 1, kernel), kernel
        self._tensors("weight")

    def forward(self, x):
        length = x.shape[1]
        padded = F.pad(x.float(), (0, 0, self.kernel - 1, 0))
        weight = self.weight[:, 0].float()
        # Word by word and not as a grouped convolution: without cuDNN PyTorch does one group after another, all 8192.
        return sum(padded[:, tap:tap + length] * weight[:, tap] for tap in range(self.kernel)).to(x.dtype)


class Vector(Stored):
    """A lone row of numbers of the checkpoint."""

    def __init__(self, size):
        super().__init__()
        self.shape = (size,)
        self._tensors("weight")


class GatedDeltaNet(Stored):
    def __init__(self, size, key_heads, value_heads, key_width, value_width, kernel, eps):
        super().__init__()
        self.key_heads, self.value_heads = key_heads, value_heads
        self.key_width, self.value_width, self.eps = key_width, value_width, eps
        mixed = 2 * key_heads * key_width + value_heads * value_width
        self.shape = (value_heads,)
        self._tensors("dt_bias", "A_log")
        self.conv1d = CausalConv(mixed, kernel)
        self.norm = Vector(value_width)
        self.out_proj = Linear(value_heads * value_width, size, bias=False)
        self.in_proj_qkv = Linear(size, mixed, bias=False)
        self.in_proj_z = Linear(size, value_heads * value_width, bias=False)
        self.in_proj_b = Linear(size, value_heads, bias=False)
        self.in_proj_a = Linear(size, value_heads, bias=False)

    def forward(self, x):
        batch, length, _ = x.shape
        keys = self.key_heads * self.key_width
        q, k, v = F.silu(self.conv1d(self.in_proj_qkv(x))).split((keys, keys, self.value_heads * self.value_width), -1)
        q, k = (part.reshape(batch, length, self.key_heads, -1) for part in (q, k))
        repeats = self.value_heads // self.key_heads
        if repeats > 1:
            q, k = (part.repeat_interleave(repeats, dim=2) for part in (q, k))
        v = v.reshape(batch, length, self.value_heads, -1)
        gate = self.in_proj_z(x).reshape(batch, length, self.value_heads, -1)
        beta = self.in_proj_b(x).float().sigmoid()
        g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(x).float() + self.dt_bias.float())
        core = gated_delta_rule(q, k, v, g, beta).to(x.dtype)
        core = self.norm.weight.float() * rms_normed(core, self.eps).to(x.dtype) * F.silu(gate.float())
        return self.out_proj(core.to(x.dtype).reshape(batch, length, -1))


def rotated(x, cos, sin):
    """The leading 2·`cos.shape[-1]` numbers of each head turned in pairs half a stretch apart, in float32."""
    width = 2 * cos.shape[-1]
    a, b = x[..., :width].float().chunk(2, dim=-1)
    turned = torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(x.dtype)
    return turned if width == x.shape[-1] else torch.cat((turned, x[..., width:]), dim=-1)


class Attention(nn.Module):
    def __init__(self, size, heads, key_heads, width, eps):
        super().__init__()
        self.heads, self.key_heads, self.width = heads, key_heads, width
        self.q_proj = Linear(size, 2 * heads * width, bias=False)
        self.k_proj = Linear(size, key_heads * width, bias=False)
        self.v_proj = Linear(size, key_heads * width, bias=False)
        self.o_proj = Linear(heads * width, size, bias=False)
        self.q_norm = RMSNorm(width, eps, offset=True)
        self.k_norm = RMSNorm(width, eps, offset=True)

    def forward(self, x, rope):
        batch, length, _ = x.shape
        q, gate = self.q_proj(x).reshape(batch, length, self.heads, 2 * self.width).chunk(2, dim=-1)
        k = self.k_norm(self.k_proj(x).reshape(batch, length, self.key_heads, self.width))
        v = self.v_proj(x).reshape(batch, length, self.key_heads, self.width)
        q, k, v = (part.transpose(1, 2) for part in (self.q_norm(q), k, v))
        q, k = rotated(q, *rope), rotated(k, *rope)
        repeats = self.heads // self.key_heads
        k, v = (part.repeat_interleave(repeats, dim=1) for part in (k, v))
        out = attention(q, k, v, causal=True).transpose(1, 2).reshape(batch, length, -1)
        return self.o_proj(out * gate.reshape(batch, length, -1).sigmoid())


class MLP(nn.Module):
    def __init__(self, size, hidden):
        super().__init__()
        self.gate_proj = Linear(size, hidden, bias=False)
        self.up_proj = Linear(size, hidden, bias=False)
        self.down_proj = Linear(hidden, size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, linear, c):
        super().__init__()
        size, eps = c["hidden_size"], c["rms_norm_eps"]
        if linear:
            self.linear_attn = GatedDeltaNet(size, c["linear_num_key_heads"], c["linear_num_value_heads"],
                                             c["linear_key_head_dim"], c["linear_value_head_dim"],
                                             c["linear_conv_kernel_dim"], eps)
        else:
            self.self_attn = Attention(size, c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], eps)
        self.linear = linear
        self.mlp = MLP(size, c["intermediate_size"])
        self.input_layernorm = RMSNorm(size, eps, offset=True)
        self.post_attention_layernorm = RMSNorm(size, eps, offset=True)

    def forward(self, x, rope):
        y = self.input_layernorm(x)
        x = x + (self.linear_attn(y) if self.linear else self.self_attn(y, rope))
        return x + self.mlp(self.post_attention_layernorm(x))


CONFIG = dict(vocab_size=248320, hidden_size=4096, intermediate_size=12288, num_hidden_layers=32,
              full_attention_interval=4, num_attention_heads=16, num_key_value_heads=4, head_dim=256,
              partial_rotary_factor=0.25, rope_theta=10000000.0, linear_num_key_heads=16, linear_num_value_heads=32,
              linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4, rms_norm_eps=1e-6)


class TextModel(nn.Module):
    def __init__(self, **overrides):
        super().__init__()
        self.config = c = {**CONFIG, **overrides}
        self.embed_tokens = Embedding(c["vocab_size"], c["hidden_size"])
        every = c["full_attention_interval"]
        self.layers = nn.ModuleList(Layer(bool((i + 1) % every), c) for i in range(c["num_hidden_layers"]))
        self.norm = RMSNorm(c["hidden_size"], c["rms_norm_eps"], offset=True)

    def forward(self, ids, dtype, device, pictures=()):
        """The last layer's output for the words `ids` (a list). `pictures`: (place in `ids` of its stand-in word, its
        embedding from `VisionTower`, its patch grid), in order. Gives that and, with pictures, which places of the
        text are of a picture (boolean, (1, length)), else None."""
        words = self.embed_tokens(ids, dtype, device)
        parts, spans, start, length = [], [], 0, 0
        for place, embedding, grid in pictures:
            parts += [words[:, start:place], embedding[None].to(dtype)]
            length += place - start
            spans.append((length, grid))
            length += embedding.shape[0]
            start = place + 1
        x = torch.cat((*parts, words[:, start:]), dim=1) if pictures else words
        width = int(self.config["head_dim"] * self.config["partial_rotary_factor"])
        positions = multimodal_positions(x.shape[1], spans)
        rope = tuple(torch.from_numpy(part).float().to(device)
                     for part in multimodal_rope(positions, width, self.config["rope_theta"]))
        for layer in self.layers:
            x = layer(x, rope)
        if not pictures:
            return self.norm(x), None
        seen = torch.zeros((1, x.shape[1]), dtype=torch.bool, device=device)
        for (first, _), (_, embedding, _) in zip(spans, pictures):
            seen[0, first:first + embedding.shape[0]] = True
        return self.norm(x), seen


# MARK: pictures

class VisionAttention(nn.Module):
    def __init__(self, size, heads):
        super().__init__()
        self.heads = heads
        self.qkv = Linear(size, 3 * size)
        self.proj = Linear(size, size)

    def forward(self, x, rope):
        length = x.shape[0]
        q, k, v = self.qkv(x).reshape(length, 3, self.heads, -1).permute(1, 2, 0, 3)
        out = attention(rotated(q, *rope)[None], rotated(k, *rope)[None], v[None])
        return self.proj(out[0].transpose(0, 1).reshape(length, -1))


class VisionMLP(nn.Module):
    def __init__(self, size, hidden):
        super().__init__()
        self.linear_fc1 = Linear(size, hidden)
        self.linear_fc2 = Linear(hidden, size)

    def forward(self, x):
        return self.linear_fc2(F.gelu(self.linear_fc1(x), approximate="tanh"))


class VisionBlock(nn.Module):
    def __init__(self, size, heads, hidden):
        super().__init__()
        self.norm1, self.norm2 = LayerNorm(size), LayerNorm(size)
        self.attn, self.mlp = VisionAttention(size, heads), VisionMLP(size, hidden)

    def forward(self, x, rope):
        x = x + self.attn(self.norm1(x), rope)
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    def __init__(self, size):
        super().__init__()
        kernel = (TEMPORAL_PATCH_SIZE, PATCH_SIZE, PATCH_SIZE)
        self.proj = Conv(3, size, kernel, stride=kernel, dims=3)

    def forward(self, patches):
        # One patch in, one number per channel out: the convolution is a matrix product.
        weight, bias = self.proj.weight, self.proj.bias
        return F.linear(patches, weight.reshape(weight.shape[0], -1).to(patches.dtype), bias.to(patches.dtype))


class Merger(nn.Module):
    """2×2 neighbouring patches to one word of the text. `after`: normalised once they are together, not before."""

    def __init__(self, size, out, after=False):
        super().__init__()
        self.width = size * MERGE_SIZE ** 2
        self.norm = LayerNorm(self.width if after else size)
        self.linear_fc1 = Linear(self.width, self.width)
        self.linear_fc2 = Linear(self.width, out)

    def forward(self, x):
        x = self.norm(x.reshape(-1, *self.norm.shape)).reshape(-1, self.width)
        return self.linear_fc2(F.gelu(self.linear_fc1(x)))


def merged_order(grid):
    """`grid` (rows, columns, …) as a list in the order the tower takes its patches: 2×2 neighbours together."""
    rows, columns = grid.shape[:2]
    grid = grid.reshape(rows // MERGE_SIZE, MERGE_SIZE, columns // MERGE_SIZE, MERGE_SIZE, *grid.shape[2:])
    return grid.transpose(1, 2).reshape(rows * columns, *grid.shape[4:])


class VisionTower(nn.Module):
    """`deepstack`: the blocks whose output the text's first layers are given as well (Qwen3-VL)."""

    def __init__(self, size=1152, heads=16, hidden=4304, depth=27, positions=2304, out=4096, deepstack=()):
        super().__init__()
        self.patch_embed = PatchEmbed(size)
        self.pos_embed = Linear(size, positions, bias=False)  # a table that is all used, so read whole
        self.side, self.turn, self.deepstack = int(positions ** 0.5), size // heads // 2, tuple(deepstack)
        self.blocks = nn.ModuleList(VisionBlock(size, heads, hidden) for _ in range(depth))
        self.merger = Merger(size, out)
        self.deepstack_merger_list = nn.ModuleList(Merger(size, out, after=True) for _ in self.deepstack)

    def _positions(self, rows, columns, dtype, device):
        """The learned grid of places stretched to rows × columns, in between mixed from its four neighbours."""
        y, x = (torch.linspace(0, self.side - 1, count, device=device) for count in (rows, columns))
        y0, x0 = y.int(), x.int()
        y1, x1 = (y0 + 1).clamp(max=self.side - 1), (x0 + 1).clamp(max=self.side - 1)
        dy, dx = y - y0, x - x0
        table = self.pos_embed.dense(dtype)

        def corner(row, column, wy, wx):
            return table[(row[:, None] * self.side + column[None]).long()] * (wy[:, None] * wx[None])[..., None].to(dtype)

        return merged_order(corner(y0, x0, 1 - dy, 1 - dx) + corner(y0, x1, 1 - dy, dx)
                            + corner(y1, x0, dy, 1 - dx) + corner(y1, x1, dy, dx))

    def forward(self, patches, grid):
        """`patches` and `grid` as `moss_vision_inputs.vision_patches` gives them. Gives the picture's words and what
        each of the text's first layers adds to them (`deepstack`)."""
        _, rows, columns = grid
        device = patches.device
        x = self.patch_embed(patches) + self._positions(rows, columns, patches.dtype, device)
        frequencies = 1 / 10000 ** (torch.arange(0, self.turn, 2, device=device).float() / self.turn)
        places = torch.stack(torch.meshgrid(torch.arange(rows, device=device), torch.arange(columns, device=device),
                                            indexing="ij"), dim=-1).float()
        phase = (merged_order(places)[..., None] * frequencies).flatten(1)
        rope = (phase.cos(), phase.sin())
        added = []
        for index, block in enumerate(self.blocks):
            x = block(x, rope)
            if index in self.deepstack:
                added.append(self.deepstack_merger_list[len(added)](x))
        return self.merger(x), added
