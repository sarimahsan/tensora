"""Grouped-Query Attention (GQA) with causal & segment-ID masks and static KV cache."""

from __future__ import annotations

import math
from typing import NamedTuple

from flax import nnx
import jax
import jax.numpy as jnp

from tensora.model.config import ModelConfig
from tensora.model.flash_attention import flash_gqa_attention
from tensora.model.norm import RMSNorm
from tensora.model.rope import apply_rotary_pos_emb


class LayerKVCache(NamedTuple):
    """Static-shape KV cache for a single Transformer decoder layer."""

    k: jax.Array  # (batch, max_seq_len, num_kv_heads, head_dim)
    v: jax.Array  # (batch, max_seq_len, num_kv_heads, head_dim)


def repeat_kv(x: jax.Array, n_rep: int) -> jax.Array:
    """Repeat KV heads to match query heads: (B, S, H_kv, D) -> (B, S, H_q, D)."""
    if n_rep == 1:
        return x
    return jnp.repeat(x, n_rep, axis=2)


def build_attention_mask(
    q_len: int,
    kv_len: int,
    segment_ids: jax.Array | None = None,
    cache_index: jax.Array | int | None = None,
) -> jax.Array:
    """Build boolean attention mask of shape (batch or 1, 1, q_len, kv_len).

    True indicates positions that ARE allowed to attend; False indicates masked out.
    When `segment_ids` is provided (shape (batch, q_len)), builds a block-diagonal
    causal mask so packed examples never attend across segment boundaries, and
    padding tokens (segment_id == 0) only attend to themselves to avoid NaN softmax.
    """
    q_positions = jnp.arange(q_len, dtype=jnp.int32)
    if cache_index is not None:
        q_positions = q_positions + jnp.asarray(cache_index, dtype=jnp.int32)
    kv_positions = jnp.arange(kv_len, dtype=jnp.int32)

    # Causal condition: key position <= query position
    causal_mask = q_positions[:, None] >= kv_positions[None, :]  # (q_len, kv_len)

    if segment_ids is None:
        return causal_mask[None, None, :, :]

    # Block-diagonal segment condition: same non-zero segment_id
    # Shape: (batch, q_len, kv_len)
    same_segment = (segment_ids[:, :, None] == segment_ids[:, None, :]) & (
        segment_ids[:, :, None] != 0
    )
    block_causal = same_segment & causal_mask[None, :, :]
    # Ensure padding queries (segment_id == 0) attend to their own diagonal position
    # so softmax over all-masked rows never produces NaNs.
    eye = jnp.eye(q_len, kv_len, dtype=jnp.bool_)[None, :, :]
    safe_mask = jnp.where(segment_ids[:, :, None] == 0, eye, block_causal)
    return safe_mask[:, None, :, :]


class GroupedQueryAttention(nnx.Module):
    """Llama / Qwen2.5 Grouped-Query Attention (GQA) module."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        empty_init: bool = False,
        rngs: nnx.Rngs,
    ) -> None:
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.effective_head_dim
        self.num_kv_groups = config.num_key_value_groups
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.dtype = dtype
        self.use_flash_attention = True
        self.flash_block_size = 128

        q_out = self.num_heads * self.head_dim
        kv_out = self.num_kv_heads * self.head_dim

        kernel_init = (
            (lambda rng, shape, dtype: jnp.zeros((1, 1), dtype=dtype))
            if empty_init
            else nnx.initializers.lecun_normal()
        )

        self.q_proj = nnx.Linear(
            config.hidden_size,
            q_out,
            use_bias=config.qkv_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=kernel_init,
            rngs=rngs,
        )
        self.k_proj = nnx.Linear(
            config.hidden_size,
            kv_out,
            use_bias=config.qkv_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=kernel_init,
            rngs=rngs,
        )
        self.v_proj = nnx.Linear(
            config.hidden_size,
            kv_out,
            use_bias=config.qkv_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=kernel_init,
            rngs=rngs,
        )
        self.o_proj = nnx.Linear(
            q_out,
            config.hidden_size,
            use_bias=config.o_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=kernel_init,
            rngs=rngs,
        )
        if config.qk_norm:
            self.q_norm: RMSNorm | None = RMSNorm(
                self.head_dim, eps=config.rms_norm_eps, param_dtype=param_dtype
            )
            self.k_norm: RMSNorm | None = RMSNorm(
                self.head_dim, eps=config.rms_norm_eps, param_dtype=param_dtype
            )
        else:
            self.q_norm = None
            self.k_norm = None

    def __call__(
        self,
        hidden_states: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        segment_ids: jax.Array | None = None,
        layer_cache: LayerKVCache | None = None,
        cache_index: jax.Array | int | None = None,
    ) -> tuple[jax.Array, LayerKVCache | None]:
        """Forward pass of Grouped-Query Attention.

        Args:
            hidden_states: Input tensor of shape (batch, q_len, hidden_size).
            cos: RoPE cosine tensor of shape (batch, q_len, head_dim).
            sin: RoPE sine tensor of shape (batch, q_len, head_dim).
            segment_ids: Optional segment IDs of shape (batch, q_len) for packed sequences.
            layer_cache: Optional static-shape KV cache for this layer.
            cache_index: Optional starting sequence index when updating `layer_cache`.

        Returns:
            Tuple of (attn_output of shape (batch, q_len, hidden_size), updated LayerKVCache).
        """
        batch_size, q_len, _ = hidden_states.shape

        q = self.q_proj(hidden_states).reshape(
            batch_size, q_len, self.num_heads, self.head_dim
        )
        k = self.k_proj(hidden_states).reshape(
            batch_size, q_len, self.num_kv_heads, self.head_dim
        )
        v = self.v_proj(hidden_states).reshape(
            batch_size, q_len, self.num_kv_heads, self.head_dim
        )

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        updated_cache: LayerKVCache | None = None
        if layer_cache is not None and cache_index is not None:
            idx = jnp.asarray(cache_index, dtype=jnp.int32)
            k_cache = jax.lax.dynamic_update_slice(
                layer_cache.k, k.astype(layer_cache.k.dtype), (0, idx, 0, 0)
            )
            v_cache = jax.lax.dynamic_update_slice(
                layer_cache.v, v.astype(layer_cache.v.dtype), (0, idx, 0, 0)
            )
            updated_cache = LayerKVCache(k=k_cache, v=v_cache)
            k_full = k_cache
            v_full = v_cache
            kv_len = k_full.shape[1]
        else:
            k_full = k
            v_full = v
            kv_len = q_len

        # Fast path: Tiled Online-Softmax GQA FlashAttention (O(S) memory, zero repeat_kv)
        # Used during fixed-shape training and block-aligned prefill when KV cache is not active.
        if (
            layer_cache is None
            and self.use_flash_attention
            and q_len >= 64
            and q_len % 32 == 0
        ):
            attn_out = flash_gqa_attention(
                q,
                k_full,
                v_full,
                segment_ids=segment_ids,
                scale=self.scale,
                block_q=self.flash_block_size,
                block_kv=self.flash_block_size,
            )
            attn_out = attn_out.reshape(batch_size, q_len, self.num_heads * self.head_dim)
            return self.o_proj(attn_out), updated_cache

        # Zero-copy group-broadcast GQA for short sequences and KV-cached autoregressive decode:
        # Reshape Q to (B, H_kv, G, q_len, head_dim) and keep K, V as (B, H_kv, 1, kv_len, head_dim)
        # so K and V are broadcast across the GQA group dimension without `repeat_kv` copies.
        q_grouped = jnp.transpose(
            q.reshape(batch_size, q_len, self.num_kv_heads, self.num_kv_groups, self.head_dim),
            (0, 2, 3, 1, 4),
        )
        k_t = jnp.transpose(k_full, (0, 2, 1, 3))[:, :, None, :, :]
        v_t = jnp.transpose(v_full, (0, 2, 1, 3))[:, :, None, :, :]

        # Compute attention logits in float32 for numerical stability & HF parity
        attn_weights = (
            jnp.matmul(
                q_grouped.astype(jnp.float32),
                jnp.swapaxes(k_t.astype(jnp.float32), -1, -2),
                precision=jax.lax.Precision.HIGHEST,
            )
            * self.scale
        )

        mask = build_attention_mask(
            q_len=q_len,
            kv_len=kv_len,
            segment_ids=segment_ids,
            cache_index=cache_index if layer_cache is not None else None,
        )
        # Broadcast mask (B or 1, 1, q_len, kv_len) -> (B or 1, 1, 1, q_len, kv_len)
        mask_5d = mask[:, :, None, :, :]
        mask_value = jnp.finfo(jnp.float32).min
        attn_weights = jnp.where(mask_5d, attn_weights, mask_value)

        # Softmax in float32, then cast back to activation dtype (matches HF transformers)
        attn_probs = jax.nn.softmax(attn_weights, axis=-1).astype(hidden_states.dtype)

        attn_output = jnp.matmul(
            attn_probs.astype(jnp.float32),
            v_t.astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
        ).astype(hidden_states.dtype)

        # Reshape back from (B, H_kv, G, q_len, head_dim) to (B, q_len, num_heads * head_dim)
        attn_output = jnp.transpose(attn_output, (0, 3, 1, 2, 4)).reshape(
            batch_size, q_len, self.num_heads * self.head_dim
        )
        output = self.o_proj(attn_output)
        return output, updated_cache

