"""Reference-conditioned passes over the loaded mflux MOSS weights."""

import mlx.core as mx
from mlx import nn
from mflux.models.moss_image.model.moss_image_transformer.moss_image_block import MOSSImageAttention

from .moss_reference import JOINT
from .moss_rope import reference_offset, rope_components, rope_ids


def _rope(ids, head_dim):
    return tuple(mx.array(component)[:, :, None, :] for component in rope_components(ids, head_dim))


def _attention(layer, q, k, v, rope, mask, ref_kv=None):
    batch, length, _ = q.shape
    cos, sin = rope

    def rotate(x, norm):
        x = norm(x.reshape(batch, length, layer.heads, -1)).astype(mx.float32)
        a, b = mx.split(x, 2, axis=-1)
        x = mx.concatenate((a * cos - b * sin, b * cos + a * sin), axis=-1)
        return x.astype(v.dtype).transpose(0, 2, 1, 3)

    q, k = rotate(q, layer.q_norm), rotate(k, layer.k_norm)
    v = v.reshape(batch, length, layer.heads, -1).transpose(0, 2, 1, 3)
    kv = (k, v)
    if ref_kv is not None:
        k = mx.concatenate((k, mx.broadcast_to(ref_kv[0], (batch, *ref_kv[0].shape[1:]))), axis=2)
        v = mx.concatenate((v, mx.broadcast_to(ref_kv[1], (batch, *ref_kv[1].shape[1:]))), axis=2)
    mask = None if mask is None else mask[:, None, None, :].astype(v.dtype)
    output = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5, mask=mask)
    return output.transpose(0, 2, 1, 3).reshape(batch, length, -1), kv


def edit_block(layer, x, rope, modulation, *, ref=None, ref_kv=None, mask=None):
    """Apply a MOSS block and return its post-RoPE keys and values."""
    def modulate(tokens, mod, i):
        return tokens * (1 + mod[:, i + 1:i + 2]) + mod[:, i:i + 1]

    def gate(tokens, mod, i):
        return tokens * mod[:, i:i + 1]

    def apply(function, tokens, i):
        if ref is None:
            return function(tokens, modulation, i)
        start, ref_mod = ref
        return mx.concatenate((function(tokens[:, :start], modulation, i),
                               function(tokens[:, start:], ref_mod, i)), axis=1)

    y = apply(modulate, layer.norm1(x), 0)
    q, k, v = (layer.proj[name](y) for name in ("q", "k", "v"))
    attention, kv = _attention(layer, q, k, v, rope, mask, ref_kv)
    x = x + apply(gate, layer.proj["o"](attention), 2)
    y = apply(modulate, layer.norm2(x), 3)
    hidden, ffn_gate = mx.split(layer.proj["ffn_up_gate"](y), 2, axis=-1)
    y = layer.proj["ffn_down"](MOSSImageAttention.situ(hidden, ffn_gate))
    return x + apply(gate, y, 5), kv


def _embed_text(embedder, context, rope, bias):
    x = embedder.proj(context)
    for layer in embedder.blocks:
        q, k, v = mx.split(layer.qkv(layer.norm1(x)), 3, axis=-1)
        attention, _ = _attention(layer, q, k, v, rope, bias)
        x = x + layer.proj(attention)
        y = layer.norm2(x)
        x = x + layer.ffn_down(MOSSImageAttention.situ(layer.ffn_up(y), layer.ffn_gate(y)))
    return x


class ReferenceTransformer:
    def __init__(self, transformer, refs, method, check_cancelled):
        self.model = transformer
        self.method = method
        self.head_dim = transformer.dim // transformer.layers[0].heads
        self.ref_shapes = tuple(ref.shape[-2:] for ref in refs)
        self.ref_length = sum(h * w for h, w in self.ref_shapes)
        self.rotations = {}
        # Added to every attention logit on the reference tokens: log of the reference weight, 0 at full weight. One
        # number for all of them, or an array of one per reference token (a part of the reference weighed on its own).
        self.ref_bias = 0.0
        self.mod_zero, _ = transformer._modulation(0.0, 1)
        self.refs = mx.concatenate([self._embed_video(ref, self.mod_zero.dtype) for ref in refs], axis=1)
        self.ref_kv = ()
        if method != JOINT:
            self.ref_kv = self.preprocess_refs(check_cancelled)
            self.refs = None
        else:
            mx.eval(self.refs, self.mod_zero)

    def _embed_video(self, x, dtype):
        embedder = self.model.video_embedder
        if isinstance(embedder, nn.QuantizedLinear):
            width = embedder.scales.shape[-1] * embedder.group_size
        else:
            width = embedder.weight.shape[-1]
        if x.shape[1] < width:
            x = mx.pad(x, [(0, 0), (0, width - x.shape[1]), (0, 0), (0, 0)])
        return embedder(x.flatten(2).transpose(0, 2, 1).astype(dtype))

    def preprocess_refs(self, check_cancelled):
        rope = _rope(rope_ids(0, 0, 0, self.ref_shapes), self.head_dim)
        x = self.refs
        kv = []
        for layer in self.model.layers:
            check_cancelled()
            x, pair = edit_block(layer, x, rope, self.mod_zero)
            mx.eval(x, *pair)
            kv.append(pair)
        return tuple(kv)

    def __call__(self, latents, timestep, context, bias):
        batch, channels, height, width = latents.shape
        image_length = height * width
        text_length = context.shape[1]
        end_text = image_length + text_length
        key = (height, width, text_length)
        if key not in self.rotations:
            f_offset = reference_offset(self.method, text_length)
            shapes = self.ref_shapes if self.method == JOINT else ()
            self.rotations[key] = _rope(rope_ids(height, width, text_length, shapes, f_offset), self.head_dim)
        rope = self.rotations[key]
        text_rope = tuple(component[:, image_length:end_text] for component in rope)
        per_token = isinstance(self.ref_bias, mx.array)
        if per_token or self.ref_bias:
            text_bias = mx.zeros((batch, text_length)) if bias is None else bias
            ref_bias = (mx.broadcast_to(self.ref_bias.reshape(1, -1), (batch, self.ref_length)) if per_token
                        else mx.full((batch, self.ref_length), self.ref_bias))
            mask = mx.concatenate([mx.zeros((batch, image_length)), text_bias, ref_bias], axis=1)
        else:
            mask = None if bias is None else mx.pad(bias, [(0, 0), (image_length, self.ref_length)])

        mod, head = self.model._modulation(timestep, batch)
        video = self._embed_video(latents, mod.dtype)
        text = _embed_text(self.model.text_embedder, context, text_rope, bias)
        ref = None
        tokens = [video, text]
        if self.method == JOINT:
            tokens.append(mx.broadcast_to(self.refs, (batch, *self.refs.shape[1:])))
            ref = (end_text, self.mod_zero)
        x = mx.concatenate(tokens, axis=1)
        for index, layer in enumerate(self.model.layers):
            kv = self.ref_kv[index] if self.ref_kv else None
            x, _ = edit_block(layer, x, rope, mod, ref=ref, ref_kv=kv, mask=mask)

        x = self.model.final_norm_video(x[:, :image_length])
        x = self.model.final_linear_video(x * (1 + head[:, 1:2]) + head[:, 0:1])
        return x.transpose(0, 2, 1).reshape(batch, channels, height, width)
