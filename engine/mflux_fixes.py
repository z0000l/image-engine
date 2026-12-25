"""Local fixes for mflux, applied by importing this module.

Qwen3.5 gated delta rule: mflux builds (I - A)^-1 inside each 64-token chunk as the product
(I + A)(I + A^2)...(I + A^32). That is exact on paper, but with real text consecutive keys are nearly
parallel, A has entries near -1, and the powers reach about 1e18 before cancelling. In float32 the
cancellation fails, the error is carried from chunk to chunk through the state, and prompts beyond
roughly 380 tokens come out as NaN. The reference solves the triangular system by substitution, which
is stable. This does the same with a triangular inverse.
"""
import inspect

import mlx.core as mx
from mflux.models.common_models.qwen3_5.qwen3_5_gated_delta_net import Qwen35GatedDeltaNet as _G


def _gated_delta_rule(query, key, value, g, beta):
    chunk = _G.CHUNK_SIZE
    query = _G._l2_normalize(query.astype(mx.float32))
    key = _G._l2_normalize(key.astype(mx.float32))
    query, key, value = (x.astype(mx.float32).transpose(0, 2, 1, 3) for x in (query, key, value))
    g, beta = (x.astype(mx.float32).transpose(0, 2, 1) for x in (g, beta))

    batch, heads, seq_len, key_dim = key.shape
    value_dim = value.shape[-1]
    pad = (chunk - seq_len % chunk) % chunk
    query, key, value = (mx.pad(x, [(0, 0), (0, 0), (0, pad), (0, 0)]) for x in (query, key, value))
    g, beta = (mx.pad(x, [(0, 0), (0, 0), (0, pad)]) for x in (g, beta))
    chunks = (seq_len + pad) // chunk

    query = query * (key_dim**-0.5)
    value_beta = value * beta[..., None]
    key_beta = key * beta[..., None]
    query, key, value_beta, key_beta = (
        x.reshape(batch, heads, chunks, chunk, -1) for x in (query, key, value_beta, key_beta)
    )
    g = mx.cumsum(g.reshape(batch, heads, chunks, chunk), axis=-1)

    lower = mx.tril(mx.ones((chunk, chunk), dtype=mx.bool_))
    strictly_lower = mx.tril(mx.ones((chunk, chunk), dtype=mx.bool_), k=-1)
    decay = mx.where(lower, mx.exp(mx.where(lower, g[..., :, None] - g[..., None, :], 0.0)), 0.0)

    a = mx.where(strictly_lower, -((key_beta @ key.swapaxes(-1, -2)) * decay), 0.0)
    identity = mx.eye(chunk, dtype=mx.float32)
    # (I - A) is unit lower triangular: invert it by substitution (LAPACK, on the CPU) instead of by powers of A.
    inverse = mx.linalg.tri_inv(identity - a, upper=False, stream=mx.cpu)

    value_chunks = inverse @ value_beta
    key_cumulative_decay = inverse @ (key_beta * mx.exp(g)[..., None])

    state = mx.zeros((batch, heads, key_dim, value_dim), dtype=mx.float32)
    outputs = []
    for i in range(chunks):
        q_i, k_i, g_i = query[:, :, i], key[:, :, i], g[:, :, i]
        attn = (q_i @ k_i.swapaxes(-1, -2)) * decay[:, :, i]
        v_new = value_chunks[:, :, i] - key_cumulative_decay[:, :, i] @ state
        outputs.append((q_i * mx.exp(g_i)[..., None]) @ state + attn @ v_new)
        g_last = g_i[..., -1:]
        state = state * mx.exp(g_last)[..., None] + (k_i * mx.exp(g_last - g_i)[..., None]).swapaxes(-1, -2) @ v_new
    out = mx.stack(outputs, axis=2).reshape(batch, heads, chunks * chunk, value_dim)[:, :, :seq_len]
    return out.transpose(0, 2, 1, 3)


def needed(parameters) -> bool:
    """mflux after 0.24.0 solves the system by substitution itself (and takes a chunk argument); leave it alone."""
    return "chunk" not in parameters


if needed(inspect.signature(_G._gated_delta_rule).parameters):
    _G._gated_delta_rule_original = _G._gated_delta_rule
    _G._gated_delta_rule = staticmethod(_gated_delta_rule)
