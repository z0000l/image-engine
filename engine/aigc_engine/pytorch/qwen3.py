"""Qwen3 as the smaller models read a prompt with it: the text layers alone, up to the last one that is needed."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..moss_vision_inputs import multimodal_rope
from .layers import Embedding, RMSNorm
from .qwen3vl import Layer


class TextLayers(nn.Module):
    """The first `count` layers. `config`: the numbers of the model's `config.json`. `normed`: with the normalisation
    that follows the last layer."""

    def __init__(self, config, count, normed=False):
        super().__init__()
        self.config = config
        self.embed_tokens = Embedding(config["vocab_size"], config["hidden_size"])
        self.layers = nn.ModuleList(Layer(config) for _ in range(count))
        self.norm = RMSNorm(config["hidden_size"], config["rms_norm_eps"]) if normed else None

    def outputs(self, ids, dtype, device, mask=None):
        """What each layer in turn makes of the words `ids` (a list): (1, length, size)."""
        x = self.embed_tokens(ids, dtype, device)
        rope = tuple(torch.from_numpy(part).float().to(device) for part in multimodal_rope(
            np.tile(np.arange(len(ids), dtype=np.float32), (3, 1)), self.config["head_dim"], self.config["rope_theta"],
            (0, 0)))
        for layer in self.layers:
            x = layer(x, rope, mask=mask)
            yield x

    def forward(self, ids, dtype, device):
        for x in self.outputs(ids, dtype, device):
            pass
        return x if self.norm is None else self.norm(x)

    def work(self, words, dtype):
        """About the memory `words` words take beside the weights, the widest weight written out."""
        size, hidden = self.config["hidden_size"], self.config["intermediate_size"]
        return dtype.itemsize * hidden * (8 * words + 2 * size) + 512 * 2**20
