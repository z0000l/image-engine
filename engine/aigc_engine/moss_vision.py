"""Qwen3.5 still-image encoding using the mflux Qwen3-VL components."""

import mlx.core as mx
import numpy as np
from mlx import nn
from mflux.models.common_models.qwen3_vl.qwen3_vl_vision_block import Qwen3VLVisionBlock
from mflux.models.common_models.qwen3_vl.qwen3_vl_vision_model import Qwen3VLVisionModel
from mflux.models.common_models.qwen3_vl.qwen3_vl_vision_patch_embed import Qwen3VLVisionPatchEmbed
from mflux.models.common_models.qwen3_vl.qwen3_vl_vision_rotary_embedding import Qwen3VLVisionRotaryEmbedding

from .memory import clear_mlx_cache, read_weights
from .moss_reference import VISION_WEIGHTS
from .moss_vision_inputs import (
    MERGE_SIZE, PATCH_SIZE, TEMPORAL_PATCH_SIZE, edit_prompt, multimodal_positions, multimodal_rope, vision_patches,
)


class Qwen35Vision(nn.Module):
    def __init__(self, hidden_size=1152, num_heads=16, intermediate_size=4304, depth=27,
                 num_position_embeddings=2304, out_hidden_size=4096):
        super().__init__()
        self.patch_embed = Qwen3VLVisionPatchEmbed(PATCH_SIZE, TEMPORAL_PATCH_SIZE, 3, hidden_size)
        self.pos_embed = nn.Embedding(num_position_embeddings, hidden_size)
        self.grid_side = int(num_position_embeddings**0.5)
        self._rotary = Qwen3VLVisionRotaryEmbedding(hidden_size // num_heads // 2)
        self.blocks = [Qwen3VLVisionBlock(hidden_size, num_heads, intermediate_size, preserve_input_dtype=True)
                       for _ in range(depth)]
        self.merger = Qwen35Merger(hidden_size, out_hidden_size)

    def _positions(self, height, width):
        # ComfyUI rounds each interpolation coefficient and accumulates in the embedding dtype.
        y = mx.linspace(0, self.grid_side - 1, height)
        x = mx.linspace(0, self.grid_side - 1, width)
        y0, x0 = y.astype(mx.int32), x.astype(mx.int32)
        y1, x1 = mx.minimum(y0 + 1, self.grid_side - 1), mx.minimum(x0 + 1, self.grid_side - 1)
        dy, dx = y - y0, x - x0
        dtype = self.pos_embed.weight.dtype

        def corner(row, col, weight_y, weight_x):
            indices = row[:, None] * self.grid_side + col[None, :]
            weights = (weight_y[:, None] * weight_x[None, :]).astype(dtype)
            return self.pos_embed(indices) * weights[..., None]

        pos = (corner(y0, x0, 1 - dy, 1 - dx) + corner(y0, x1, 1 - dy, dx)
               + corner(y1, x0, dy, 1 - dx) + corner(y1, x1, dy, dx))
        return pos.reshape(height // MERGE_SIZE, MERGE_SIZE, width // MERGE_SIZE, MERGE_SIZE, -1).transpose(
            0, 2, 1, 3, 4).reshape(height * width, -1)

    def __call__(self, patches, grid):
        _, height, width = grid  # Each call handles one still image.
        x = self.patch_embed(patches.astype(self.patch_embed.proj.weight.dtype))
        x = x + self._positions(height, width)
        phase = Qwen3VLVisionModel._rot_pos_emb(self._rotary, MERGE_SIZE, mx.array([grid]))
        phase = mx.concatenate((phase, phase), axis=-1)
        positions = (mx.cos(phase), mx.sin(phase))
        for block in self.blocks:
            x = block(x, cu_seqlens=None, position_embeddings=positions)
        return self.merger(x)


class Qwen35Merger(nn.Module):
    def __init__(self, hidden_size, out_hidden_size):
        super().__init__()
        self.merge_dim = hidden_size * MERGE_SIZE**2
        self.norm = nn.LayerNorm(hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.merge_dim, self.merge_dim)
        self.linear_fc2 = nn.Linear(self.merge_dim, out_hidden_size)

    def __call__(self, x):
        return self.linear_fc2(nn.gelu(self.linear_fc1(self.norm(x).reshape(-1, self.merge_dim))))


def encode_reference_images(references, side=384):
    if not VISION_WEIGHTS.is_file():
        raise FileNotFoundError(VISION_WEIGHTS)
    vision = Qwen35Vision()
    encoded = []
    try:
        vision.load_weights(str(VISION_WEIGHTS))
        read_weights(vision)
        for reference in references:
            pixels = np.asarray(reference.image, dtype=np.float32) / 255
            patches, grid = vision_patches(pixels, side)
            embeds = vision(mx.array(patches), grid)
            mx.eval(embeds)
            encoded.append((embeds, grid))
    finally:
        del vision
        clear_mlx_cache(mx)
    return encoded


def _full_attention(attn, x, rope):
    batch, length, _ = x.shape

    def project(proj, norm, heads):
        return norm(proj(x).reshape(batch, length, heads, attn.head_dim)).transpose(0, 2, 1, 3)

    def rotate(x):
        cos, sin = rope
        a, b = mx.split(x[..., :attn.rotary_dim].astype(mx.float32), 2, axis=-1)
        rotated = mx.concatenate((a * cos - b * sin, b * cos + a * sin), axis=-1)
        return mx.concatenate((rotated.astype(x.dtype), x[..., attn.rotary_dim:]), axis=-1)

    query, gate = mx.split(attn.q_proj(x).reshape(batch, length, attn.num_attention_heads, 2 * attn.head_dim),
                           2, axis=-1)
    query = rotate(attn.q_norm(query).transpose(0, 2, 1, 3))
    key = rotate(project(attn.k_proj, attn.k_norm, attn.num_key_value_heads))
    value = attn.v_proj(x).reshape(batch, length, attn.num_key_value_heads, attn.head_dim).transpose(0, 2, 1, 3)
    mixed = mx.fast.scaled_dot_product_attention(query, key, value, scale=attn.scale, mask="causal")
    return attn.o_proj(mixed.transpose(0, 2, 1, 3).reshape(batch, length, -1)
                       * mx.sigmoid(gate.reshape(batch, length, -1)))


def _multimodal_text(encoder, input_ids, image_indices, vision):
    tokens = encoder.embed_tokens(mx.array([input_ids], dtype=mx.int32))
    parts, spans = [], []
    length = start = 0
    for index, (embedding, grid) in zip(image_indices, vision, strict=True):
        parts.append(tokens[:, start:index])
        length += index - start
        spans.append((length, grid))
        parts.append(embedding[None].astype(tokens.dtype))
        length += embedding.shape[0]
        start = index + 1
    x = mx.concatenate([*parts, tokens[:, start:]], axis=1)
    positions = multimodal_positions(x.shape[1], spans)
    image_mask = np.zeros((1, x.shape[1]), dtype=bool)
    for (index, _), (embedding, _) in zip(spans, vision, strict=True):
        image_mask[0, index:index + embedding.shape[0]] = True

    rope = None
    for layer in encoder.layers:
        if layer.layer_type == "linear_attention":
            x = layer(x)
        else:
            if rope is None:
                attn = layer.self_attn
                rope = tuple(mx.array(value)[None, None]
                             for value in multimodal_rope(positions, attn.rotary_dim, attn.rope_theta))
            x = x + _full_attention(layer.self_attn, layer.input_layernorm(x), rope)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
    return encoder.norm(x), mx.array(image_mask)


def encode_edit_prompts(prompts, tokenizer, encoder, vision):
    raw_tokenizer = tokenizer.tokenizer
    image_pad_id = raw_tokenizer.convert_tokens_to_ids("<|image_pad|>")
    for prompt in prompts:
        ids = raw_tokenizer.encode(edit_prompt(prompt, len(vision)), add_special_tokens=False)
        if vision:
            image_indices = [index for index, token in enumerate(ids) if token == image_pad_id][:len(vision)]
            if len(image_indices) != len(vision):
                raise ValueError("Missing image placeholders in the MOSS tokenizer.")
            embeds, mask = _multimodal_text(encoder, ids, image_indices, vision)
        else:
            embeds, mask = encoder(mx.array([ids], dtype=mx.int32)), None
        if mask is not None:
            mx.eval(embeds, mask)
        else:
            mx.eval(embeds)
        yield embeds, mask
