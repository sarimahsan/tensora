"""Rotary Position Embeddings (RoPE) with standard and Llama-3 scaling plus segment resets."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp


def compute_inv_freq(
    head_dim: int,
    rope_theta: float = 10000.0,
    rope_scaling: dict[str, Any] | None = None,
) -> jax.Array:
    """Compute inverse frequencies for RoPE in float32, matching Hugging Face."""
    inv_freq = 1.0 / (
        rope_theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / float(head_dim))
    )

    if rope_scaling is not None:
        rope_type = rope_scaling.get("rope_type", rope_scaling.get("type", "default"))
        if rope_type == "llama3":
            factor = float(rope_scaling["factor"])
            low_freq_factor = float(rope_scaling["low_freq_factor"])
            high_freq_factor = float(rope_scaling["high_freq_factor"])
            old_context_len = float(rope_scaling["original_max_position_embeddings"])

            low_freq_wavelen = old_context_len / low_freq_factor
            high_freq_wavelen = old_context_len / high_freq_factor

            wavelen = 2.0 * math.pi / inv_freq
            inv_freq_llama = jnp.where(wavelen > low_freq_wavelen, inv_freq / factor, inv_freq)

            smooth_factor = (old_context_len / wavelen - low_freq_factor) / (
                high_freq_factor - low_freq_factor
            )
            smoothed_inv_freq = (
                1.0 - smooth_factor
            ) * inv_freq_llama / factor + smooth_factor * inv_freq_llama
            is_medium_freq = (wavelen >= high_freq_wavelen) & (wavelen <= low_freq_wavelen)
            inv_freq = jnp.where(is_medium_freq, smoothed_inv_freq, inv_freq_llama)
        elif rope_type == "linear":
            factor = float(rope_scaling["factor"])
            inv_freq = inv_freq / factor

    return inv_freq


def rotate_half(x: jax.Array) -> jax.Array:
    """Rotate half the hidden dims of the input (Hugging Face half-split convention)."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return jnp.concatenate([-x2, x1], axis=-1)


def compute_rope_cos_sin(
    position_ids: jax.Array,
    inv_freq: jax.Array,
    dtype: jnp.dtype = jnp.float32,
) -> tuple[jax.Array, jax.Array]:
    """Compute cos and sin tensors of shape (batch, seq_len, head_dim).

    Args:
        position_ids: Integer tensor of shape (batch, seq_len).
        inv_freq: Float32 tensor of shape (head_dim // 2,).
        dtype: Output dtype (matches query/key dtype, matching HF's cast behavior).
    """
    freqs = jnp.einsum("bs,d->bsd", position_ids.astype(jnp.float32), inv_freq)
    emb = jnp.concatenate([freqs, freqs], axis=-1)
    cos = jnp.cos(emb).astype(dtype)
    sin = jnp.sin(emb).astype(dtype)
    return cos, sin


def apply_rotary_pos_emb(
    q: jax.Array,
    k: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Apply rotary position embeddings to query and key tensors.

    Args:
        q: Query tensor of shape (batch, seq_len, num_q_heads, head_dim).
        k: Key tensor of shape (batch, seq_len, num_kv_heads, head_dim).
        cos: Cosine tensor of shape (batch, seq_len, head_dim).
        sin: Sine tensor of shape (batch, seq_len, head_dim).
    """
    cos_expanded = cos[:, :, None, :]
    sin_expanded = sin[:, :, None, :]
    q_embed = (q * cos_expanded) + (rotate_half(q) * sin_expanded)
    k_embed = (k * cos_expanded) + (rotate_half(k) * sin_expanded)
    return q_embed, k_embed


def build_segment_position_ids(segment_ids: jax.Array) -> jax.Array:
    """Compute per-segment 0-indexed position IDs from packed segment_ids.

    Example:
        segment_ids = [[1, 1, 1, 2, 2, 0]]
        returns       [[0, 1, 2, 0, 1, 0]]
    """
    batch_size, seq_len = segment_ids.shape
    arange = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None, :], (batch_size, seq_len))
    same_segment = segment_ids[:, :, None] == segment_ids[:, None, :]
    causal = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))[None, :, :]
    valid_preceding = same_segment & causal
    # Position within segment is (count of preceding tokens in same segment) - 1
    pos_ids = jnp.sum(valid_preceding.astype(jnp.int32), axis=-1) - 1
    # Zero out padding segment (segment_id == 0)
    return jnp.where(segment_ids == 0, 0, pos_ids)

