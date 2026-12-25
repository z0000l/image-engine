"""Qwen3-VL-8B: Qwen-Image-2.1 reads a prompt and its pictures with it, and it answers questions about a picture.

Ordinary attention in every layer, unlike `qwen35`, whose vision tower it shares. What the tower saw in three of its
middle blocks is added to the pictures' places in the text after the first three layers. One unpadded text at a time."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..moss_vision_inputs import multimodal_positions, multimodal_rope
from .attention import attention
from .layers import Embedding, Linear, RMSNorm, dequantized
from .qwen35 import MLP, rotated

# The head's rows written out at a time.
ROWS = 8192


class Attention(nn.Module):
    def __init__(self, size, heads, key_heads, width, eps):
        super().__init__()
        self.heads, self.key_heads, self.width = heads, key_heads, width
        self.q_proj = Linear(size, heads * width, bias=False)
        self.k_proj = Linear(size, key_heads * width, bias=False)
        self.v_proj = Linear(size, key_heads * width, bias=False)
        self.o_proj = Linear(heads * width, size, bias=False)
        self.q_norm, self.k_norm = RMSNorm(width, eps), RMSNorm(width, eps)

    def forward(self, x, rope, before=None, mask=None):
        """`before`: a list with the keys and values of the text so far, or empty at its start; kept up to date.
        `mask`: which words each word sees, where that is not simply those up to itself."""
        batch, length, _ = x.shape
        q, k, v = (layer(x).reshape(batch, length, -1, self.width) for layer in (self.q_proj, self.k_proj, self.v_proj))
        q, k, v = (part.transpose(1, 2) for part in (self.q_norm(q), self.k_norm(k), v))
        q, k = rotated(q, *rope), rotated(k, *rope)
        causal = not before and mask is None
        if before is not None:
            if before:
                k, v = (torch.cat(parts, dim=2) for parts in zip(before, (k, v)))
            before[:] = k, v
        k, v = (part.repeat_interleave(self.heads // self.key_heads, dim=1) for part in (k, v))
        return self.o_proj(attention(q, k, v, mask, causal).transpose(1, 2).reshape(batch, length, -1))


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        size, eps = c["hidden_size"], c["rms_norm_eps"]
        self.self_attn = Attention(size, c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"],
                                   c.get("head_norm_eps", eps))
        self.mlp = MLP(size, c["intermediate_size"])
        self.input_layernorm, self.post_attention_layernorm = RMSNorm(size, eps), RMSNorm(size, eps)

    def forward(self, x, rope, before=None, mask=None):
        x = x + self.self_attn(self.input_layernorm(x), rope, before, mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class Head(Linear):
    """The score of every word of the vocabulary to come next. In float32, a few thousand words at a time: written out
    whole the weight would be 2.5 GB, and in bfloat16 the best words often tie."""

    def forward(self, x):
        x, scores = x.float(), []
        for start in range(0, self.shape[0], ROWS):
            rows = slice(start, start + ROWS)
            weight = self.weight[rows].float() if self.scales is None else dequantized(
                self.weight[rows], self.scales[rows], self.biases[rows], torch.float32)
            scores.append(F.linear(x, weight))
        return torch.cat(scores, dim=-1)


class LanguageModel(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embed_tokens = Embedding(c["vocab_size"], c["hidden_size"])
        self.layers = nn.ModuleList(Layer(c) for _ in range(c["num_hidden_layers"]))
        self.norm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])


class TextModel(nn.Module):
    """`config`: the checkpoint's `text_config`."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.language_model = LanguageModel(config)
        self.lm_head = Head(config["hidden_size"], config["vocab_size"], bias=False)

    @property
    def blocks(self):
        """In the order they run; the head last, which only an answer needs."""
        return [*self.language_model.layers, self.lm_head]

    def _start(self, ids, dtype, device, pictures):
        """The text's words with the pictures in their places, their positions, and where each picture is."""
        words = self.language_model.embed_tokens(ids, dtype, device)
        parts, spans, start, length = [], [], 0, 0
        for place, embedding, _, grid in pictures:
            parts += [words[:, start:place], embedding[None].to(dtype)]
            length += place - start
            spans.append((length, grid))
            length += embedding.shape[0]
            start = place + 1
        x = torch.cat((*parts, words[:, start:]), dim=1)
        return x, multimodal_positions(x.shape[1], spans), [first for first, _ in spans]

    def _layers(self, x, positions, places=(), pictures=(), before=None):
        _, rows, columns = self.config["rope_scaling"]["mrope_section"]
        rope = tuple(torch.from_numpy(part).float().to(x.device) for part in multimodal_rope(
            positions, self.config["head_dim"], self.config["rope_theta"], (rows, columns)))
        for index, layer in enumerate(self.language_model.layers):
            x = layer(x, rope, None if before is None else before[index])
            for first, (_, embedding, added, _) in zip(places, pictures):
                if index < len(added):
                    x[:, first:first + embedding.shape[0]] += added[index].to(x.dtype)
        return x

    def forward(self, ids, dtype, device, pictures=()):
        """The last layer's output, not normalised, for the words `ids` (a list), and which places of it are of a
        picture (boolean, (length,)). `pictures`: (place in `ids` of its stand-in word, what `VisionTower` gave for
        it, its patch grid), in order."""
        x, positions, places = self._start(ids, dtype, device, pictures)
        seen = torch.zeros(x.shape[1], dtype=torch.bool)
        for first, (_, embedding, *_) in zip(places, pictures):
            seen[first:first + embedding.shape[0]] = True
        return self._layers(x, positions, places, pictures), seen

    def answer(self, ids, dtype, device, pictures, longest, stops):
        """The words that follow `ids`, each the likeliest, until one of `stops` or `longest` of them."""
        x, positions, places = self._start(ids, dtype, device, pictures)
        before = [[] for _ in self.language_model.layers]
        x = self._layers(x, positions, places, pictures, before)
        said, place = [], positions.max() + 1
        while len(said) < longest:
            word = int(self.lm_head(self.language_model.norm(x[:, -1])).argmax())
            if word in stops:
                break
            said.append(word)
            if len(said) < longest:
                x = self._layers(self.language_model.embed_tokens([word], dtype, device),
                                 np.full((3, 1), place, np.float32), before=before)
                place += 1
        return said
