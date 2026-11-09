"""Tiled Online-Softmax FlashAttention-2 with Native GQA and Block-Sparse Segment Masking.

Eliminates:
  1. `repeat_kv` HBM duplication (7x-8x KV memory expansion on Qwen2.5 / Llama-3) by contracting
     Grouped-Query Attention directly in `(batch, num_kv_heads, group_size, seq_len, head_dim)`.
  2. $O(S^2)$ attention weight/probability HBM materialization via tiled online softmax
     (`jax.lax.scan`) with a custom backward pass (`@jax.custom_vjp`) that stores only the
     $O(S)$ logsumexp statistics and recomputes tile probabilities on the fly in TPU VMEM.
  3. Redundant upper-triangular and cross-segment FLOPs on packed sequences via `jax.lax.cond`
     tile skipping whenever a `(block_q, block_kv)` tile lies above the causal diagonal or spans
     disjoint packed document `segment_ids`.
"""

from __future__ import annotations

from functools import partial
import math

import jax
import jax.numpy as jnp


def _choose_block_size(seq_len: int, target_block: int) -> int:
    """Select the largest tile size <= target_block that evenly divides seq_len."""
    if seq_len <= target_block:
        return seq_len
    for b in range(min(seq_len, target_block), 0, -1):
        if seq_len % b == 0:
            return b
    return 1


def _build_tile_mask(
    q_idx: jax.Array,
    k_idx: jax.Array,
    block_q: int,
    block_kv: int,
    q_seg_tile: jax.Array,
    k_seg_tile: jax.Array,
    has_segments: bool,
) -> jax.Array:
    """Build boolean attention mask for tile (q_idx, k_idx) of shape (B or 1, 1, 1, B_q, B_kv)."""
    q_pos = q_idx * block_q + jnp.arange(block_q, dtype=jnp.int32)
    k_pos = k_idx * block_kv + jnp.arange(block_kv, dtype=jnp.int32)
    causal = q_pos[:, None] >= k_pos[None, :]  # (B_q, B_kv)

    if not has_segments:
        return causal[None, None, None, :, :]

    # q_seg_tile: (B, B_q), k_seg_tile: (B, B_kv)
    same_seg = (q_seg_tile[:, :, None] == k_seg_tile[:, None, :]) & (
        q_seg_tile[:, :, None] != 0
    )
    block_causal = same_seg & causal[None, :, :]
    is_diag = (q_pos[:, None] == k_pos[None, :])[None, :, :]
    safe_mask = jnp.where(q_seg_tile[:, :, None] == 0, is_diag, block_causal)
    return safe_mask[:, None, None, :, :]


@partial(jax.custom_vjp, nondiff_argnums=(4, 5, 6, 7))
def _flash_gqa_core(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: jax.Array,
    scale: float,
    block_q: int,
    block_kv: int,
    has_segments: bool,
) -> jax.Array:
    """Core tiled GQA FlashAttention with custom VJP.

    Args:
        q: Query tensor of shape (B, H_kv, G, Q_len, D).
        k: Key tensor of shape (B, H_kv, KV_len, D).
        v: Value tensor of shape (B, H_kv, KV_len, D).
        segment_ids: Int32 tensor of shape (B, Q_len) if has_segments else (B, 0).
        scale: Softmax scaling factor (1 / sqrt(D)).
        block_q: Query tile size (must divide Q_len).
        block_kv: Key/Value tile size (must divide KV_len).
        has_segments: Whether segment_ids masking is active.

    Returns:
        Attention output tensor of shape (B, H_kv, G, Q_len, D).
    """
    out, _ = _flash_gqa_fwd_impl(q, k, v, segment_ids, scale, block_q, block_kv, has_segments)
    return out


def _flash_gqa_fwd_impl(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: jax.Array,
    scale: float,
    block_q: int,
    block_kv: int,
    has_segments: bool,
) -> tuple[jax.Array, jax.Array]:
    """Forward implementation returning (output, logsumexp) in O(S) memory."""
    batch_size, num_kv_heads, group_size, q_len, head_dim = q.shape
    kv_len = k.shape[2]

    num_q_tiles = q_len // block_q
    num_kv_tiles = kv_len // block_kv

    # Reshape into tile-major layout for sequential scan:
    # q_tiles: (N_q, B, H_kv, G, B_q, D)
    q_tiles = q.reshape(
        batch_size, num_kv_heads, group_size, num_q_tiles, block_q, head_dim
    ).transpose(3, 0, 1, 2, 4, 5)
    # k_tiles, v_tiles: (N_kv, B, H_kv, B_kv, D)
    k_tiles = k.reshape(
        batch_size, num_kv_heads, num_kv_tiles, block_kv, head_dim
    ).transpose(2, 0, 1, 3, 4)
    v_tiles = v.reshape(
        batch_size, num_kv_heads, num_kv_tiles, block_kv, head_dim
    ).transpose(2, 0, 1, 3, 4)

    if has_segments:
        q_seg_tiles = jnp.swapaxes(
            segment_ids.reshape(batch_size, num_q_tiles, block_q), 0, 1
        )  # (N_q, B, B_q)
        k_seg_tiles = jnp.swapaxes(
            segment_ids.reshape(batch_size, num_kv_tiles, block_kv), 0, 1
        )  # (N_kv, B, B_kv)
    else:
        q_seg_tiles = jnp.zeros((num_q_tiles, batch_size, 1), dtype=jnp.int32)
        k_seg_tiles = jnp.zeros((num_kv_tiles, batch_size, 1), dtype=jnp.int32)

    q_tile_indices = jnp.arange(num_q_tiles, dtype=jnp.int32)
    kv_tile_indices = jnp.arange(num_kv_tiles, dtype=jnp.int32)
    mask_value = -1e30
    dot_precision = (
        jax.lax.Precision.HIGHEST
        if q.dtype == jnp.float32
        else jax.lax.Precision.DEFAULT
    )

    def _scan_query_tile(
        carry_unused: None,
        q_Inputs: tuple[jax.Array, jax.Array, jax.Array],
    ) -> tuple[None, tuple[jax.Array, jax.Array]]:
        q_idx, q_i, q_seg_i = q_Inputs

        m_init = jnp.full(
            (batch_size, num_kv_heads, group_size, block_q),
            mask_value,
            dtype=jnp.float32,
        )
        l_init = jnp.zeros(
            (batch_size, num_kv_heads, group_size, block_q),
            dtype=jnp.float32,
        )
        o_init = jnp.zeros(
            (batch_size, num_kv_heads, group_size, block_q, head_dim),
            dtype=jnp.float32,
        )

        def _scan_kv_tile(
            acc: tuple[jax.Array, jax.Array, jax.Array],
            kv_inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], None]:
            k_idx, k_j, v_j, k_seg_j = kv_inputs

            # Causal tile bound: minimum KV index <= maximum Q index
            is_below_causal_diag = (k_idx * block_kv) <= ((q_idx + 1) * block_q - 1)
            tile_mask = _build_tile_mask(
                q_idx, k_idx, block_q, block_kv, q_seg_i, k_seg_j, has_segments
            )
            can_attend = is_below_causal_diag & jnp.any(tile_mask)

            def _compute_tile(
                state: tuple[jax.Array, jax.Array, jax.Array],
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                m_prev, l_prev, o_prev = state

                # Native GQA contraction without repeat_kv: (B, H_kv, G, B_q, B_kv)
                s_ij = (
                    jnp.einsum(
                        "bhgqd,bhkd->bhgqk",
                        q_i,
                        k_j,
                        precision=dot_precision,
                        preferred_element_type=jnp.float32,
                    )
                    * scale
                )
                s_ij = jnp.where(tile_mask, s_ij, mask_value)

                row_any = jnp.any(tile_mask, axis=-1)
                m_ij = jnp.max(s_ij, axis=-1)
                m_new = jnp.where(row_any, jnp.maximum(m_prev, m_ij), m_prev)
                alpha = jnp.where(row_any, jnp.exp(m_prev - m_new), 1.0)
                p_ij = jnp.where(tile_mask, jnp.exp(s_ij - m_new[..., None]), 0.0)

                l_new = alpha * l_prev + jnp.sum(p_ij, axis=-1)
                pv = jnp.einsum(
                    "bhgqk,bhkd->bhgqd",
                    p_ij.astype(v_j.dtype),
                    v_j,
                    precision=dot_precision,
                    preferred_element_type=jnp.float32,
                )
                o_new = alpha[..., None] * o_prev + pv
                return m_new, l_new, o_new

            new_acc = jax.lax.cond(can_attend, _compute_tile, lambda s: s, acc)
            return new_acc, None

        (m_final, l_final, o_final), _ = jax.lax.scan(
            _scan_kv_tile,
            (m_init, l_init, o_init),
            (kv_tile_indices, k_tiles, v_tiles, k_seg_tiles),
        )

        safe_l = jnp.maximum(l_final, 1e-12)
        o_norm = (o_final / safe_l[..., None]).astype(q.dtype)
        lse_i = m_final + jnp.log(safe_l)
        return None, (o_norm, lse_i)

    _, (out_tiles, lse_tiles) = jax.lax.scan(
        _scan_query_tile,
        None,
        (q_tile_indices, q_tiles, q_seg_tiles),
    )

    # Restore (B, H_kv, G, Q_len, D) and (B, H_kv, G, Q_len)
    out = out_tiles.transpose(1, 2, 3, 0, 4, 5).reshape(
        batch_size, num_kv_heads, group_size, q_len, head_dim
    )
    lse = lse_tiles.transpose(1, 2, 3, 0, 4).reshape(
        batch_size, num_kv_heads, group_size, q_len
    )
    return out, lse


def _flash_gqa_fwd(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: jax.Array,
    scale: float,
    block_q: int,
    block_kv: int,
    has_segments: bool,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]:
    """Custom VJP forward rule saving only O(S) logsumexp statistics."""
    out, lse = _flash_gqa_fwd_impl(q, k, v, segment_ids, scale, block_q, block_kv, has_segments)
    return out, (q, k, v, out, lse, segment_ids)


def _flash_gqa_bwd(
    scale: float,
    block_q: int,
    block_kv: int,
    has_segments: bool,
    res: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    do: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, None]:
    """Custom VJP backward rule recomputing tile attention probabilities on the fly."""
    q, k, v, out, lse, segment_ids = res
    batch_size, num_kv_heads, group_size, q_len, head_dim = q.shape
    kv_len = k.shape[2]

    num_q_tiles = q_len // block_q
    num_kv_tiles = kv_len // block_kv

    # Row-wise dot product D = sum_d(dO * O) of shape (B, H_kv, G, Q_len)
    delta = jnp.sum(do.astype(jnp.float32) * out.astype(jnp.float32), axis=-1)

    q_tiles = q.reshape(
        batch_size, num_kv_heads, group_size, num_q_tiles, block_q, head_dim
    ).transpose(3, 0, 1, 2, 4, 5)
    do_tiles = do.reshape(
        batch_size, num_kv_heads, group_size, num_q_tiles, block_q, head_dim
    ).transpose(3, 0, 1, 2, 4, 5)
    lse_tiles = lse.reshape(
        batch_size, num_kv_heads, group_size, num_q_tiles, block_q
    ).transpose(3, 0, 1, 2, 4)
    delta_tiles = delta.reshape(
        batch_size, num_kv_heads, group_size, num_q_tiles, block_q
    ).transpose(3, 0, 1, 2, 4)
    k_tiles = k.reshape(
        batch_size, num_kv_heads, num_kv_tiles, block_kv, head_dim
    ).transpose(2, 0, 1, 3, 4)
    v_tiles = v.reshape(
        batch_size, num_kv_heads, num_kv_tiles, block_kv, head_dim
    ).transpose(2, 0, 1, 3, 4)

    if has_segments:
        q_seg_tiles = jnp.swapaxes(
            segment_ids.reshape(batch_size, num_q_tiles, block_q), 0, 1
        )
        k_seg_tiles = jnp.swapaxes(
            segment_ids.reshape(batch_size, num_kv_tiles, block_kv), 0, 1
        )
    else:
        q_seg_tiles = jnp.zeros((num_q_tiles, batch_size, 1), dtype=jnp.int32)
        k_seg_tiles = jnp.zeros((num_kv_tiles, batch_size, 1), dtype=jnp.int32)

    q_tile_indices = jnp.arange(num_q_tiles, dtype=jnp.int32)
    kv_tile_indices = jnp.arange(num_kv_tiles, dtype=jnp.int32)
    dot_precision = (
        jax.lax.Precision.HIGHEST
        if q.dtype == jnp.float32
        else jax.lax.Precision.DEFAULT
    )

    dk_tiles_init = jnp.zeros_like(k_tiles, dtype=jnp.float32)
    dv_tiles_init = jnp.zeros_like(v_tiles, dtype=jnp.float32)

    def _bwd_query_tile(
        dk_dv_carry: tuple[jax.Array, jax.Array],
        q_inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
        dk_tiles_curr, dv_tiles_curr = dk_dv_carry
        q_idx, q_i, do_i, lse_i, delta_i, q_seg_i = q_inputs

        dq_i_init = jnp.zeros_like(q_i, dtype=jnp.float32)

        def _bwd_kv_tile(
            dq_acc: jax.Array,
            kv_inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            k_idx, k_j, v_j, dk_j, dv_j, k_seg_j = kv_inputs

            is_below_causal_diag = (k_idx * block_kv) <= ((q_idx + 1) * block_q - 1)
            tile_mask = _build_tile_mask(
                q_idx, k_idx, block_q, block_kv, q_seg_i, k_seg_j, has_segments
            )
            can_attend = is_below_causal_diag & jnp.any(tile_mask)

            def _compute_bwd_tile(
                operands: tuple[jax.Array, jax.Array, jax.Array],
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                dq_curr, dk_curr, dv_curr = operands

                s_ij = (
                    jnp.einsum(
                        "bhgqd,bhkd->bhgqk",
                        q_i,
                        k_j,
                        precision=dot_precision,
                        preferred_element_type=jnp.float32,
                    )
                    * scale
                )
                p_ij = jnp.where(tile_mask, jnp.exp(s_ij - lse_i[..., None]), 0.0)

                # Accumulate dV directly across GQA group dimension G -> (B, H_kv, B_kv, D)
                dv_delta = jnp.einsum(
                    "bhgqk,bhgqd->bhkd",
                    p_ij.astype(do_i.dtype),
                    do_i,
                    precision=dot_precision,
                    preferred_element_type=jnp.float32,
                )
                dv_next = dv_curr + dv_delta

                dp_ij = jnp.einsum(
                    "bhgqd,bhkd->bhgqk",
                    do_i,
                    v_j,
                    precision=dot_precision,
                    preferred_element_type=jnp.float32,
                )
                ds_ij = p_ij * (dp_ij - delta_i[..., None]) * scale

                dq_delta = jnp.einsum(
                    "bhgqk,bhkd->bhgqd",
                    ds_ij.astype(k_j.dtype),
                    k_j,
                    precision=dot_precision,
                    preferred_element_type=jnp.float32,
                )
                dk_delta = jnp.einsum(
                    "bhgqk,bhgqd->bhkd",
                    ds_ij.astype(q_i.dtype),
                    q_i,
                    precision=dot_precision,
                    preferred_element_type=jnp.float32,
                )
                return dq_curr + dq_delta, dk_curr + dk_delta, dv_next

            dq_next, dk_next, dv_next = jax.lax.cond(
                can_attend,
                _compute_bwd_tile,
                lambda ops: ops,
                (dq_acc, dk_j, dv_j),
            )
            return dq_next, (dk_next, dv_next)

        dq_i_final, (dk_tiles_next, dv_tiles_next) = jax.lax.scan(
            _bwd_kv_tile,
            dq_i_init,
            (kv_tile_indices, k_tiles, v_tiles, dk_tiles_curr, dv_tiles_curr, k_seg_tiles),
        )
        return (dk_tiles_next, dv_tiles_next), dq_i_final.astype(q.dtype)

    (dk_tiles_final, dv_tiles_final), dq_tiles_final = jax.lax.scan(
        _bwd_query_tile,
        (dk_tiles_init, dv_tiles_init),
        (q_tile_indices, q_tiles, do_tiles, lse_tiles, delta_tiles, q_seg_tiles),
    )

    dq = dq_tiles_final.transpose(1, 2, 3, 0, 4, 5).reshape(
        batch_size, num_kv_heads, group_size, q_len, head_dim
    )
    dk = (
        dk_tiles_final.transpose(1, 2, 0, 3, 4)
        .reshape(batch_size, num_kv_heads, kv_len, head_dim)
        .astype(k.dtype)
    )
    dv = (
        dv_tiles_final.transpose(1, 2, 0, 3, 4)
        .reshape(batch_size, num_kv_heads, kv_len, head_dim)
        .astype(v.dtype)
    )
    return dq, dk, dv, None


_flash_gqa_core.defvjp(_flash_gqa_fwd, _flash_gqa_bwd)


def flash_gqa_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: jax.Array | None = None,
    *,
    scale: float | None = None,
    block_q: int = 128,
    block_kv: int = 128,
) -> jax.Array:
    """Compute Tiled Online-Softmax GQA FlashAttention without repeat_kv or O(S^2) HBM matrices.

    Args:
        q: Query tensor of shape (batch, q_len, num_heads, head_dim).
        k: Key tensor of shape (batch, kv_len, num_kv_heads, head_dim).
        v: Value tensor of shape (batch, kv_len, num_kv_heads, head_dim).
        segment_ids: Optional packed sequence segment IDs of shape (batch, seq_len).
        scale: Softmax scale factor; defaults to 1 / sqrt(head_dim).
        block_q: Target query tile length (automatically adjusted to divide q_len).
        block_kv: Target key/value tile length (automatically adjusted to divide kv_len).

    Returns:
        Attention output tensor of shape (batch, q_len, num_heads, head_dim).
    """
    batch_size, q_len, num_heads, head_dim = q.shape
    _, kv_len, num_kv_heads, _ = k.shape
    group_size = num_heads // num_kv_heads

    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    eff_block_q = _choose_block_size(q_len, block_q)
    eff_block_kv = _choose_block_size(kv_len, block_kv)

    # Guard against prime or odd sequence lengths falling back to tiny tile sizes (e.g. block=1):
    # Right-pad sequence dimension to a clean multiple of target block size; causal masking
    # (q_pos >= k_pos) guarantees real tokens < q_len never attend to padded future positions >= q_len.
    pad_len = 0
    if q_len == kv_len and (eff_block_q < min(16, q_len) or eff_block_kv < min(16, kv_len)):
        target_tile = min(block_q, block_kv)
        padded_len = ((q_len + target_tile - 1) // target_tile) * target_tile
        pad_len = padded_len - q_len
        q = jnp.pad(q, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
        k = jnp.pad(k, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
        v = jnp.pad(v, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
        if segment_ids is not None:
            segment_ids = jnp.pad(segment_ids, ((0, 0), (0, pad_len)), constant_values=0)
        eff_block_q = target_tile
        eff_block_kv = target_tile

    eff_q_len = q.shape[1]
    eff_kv_len = k.shape[1]

    # Transpose Q to (B, H_kv, G, Q_len, D) and K, V to (B, H_kv, KV_len, D)
    q_grouped = q.reshape(batch_size, eff_q_len, num_kv_heads, group_size, head_dim).transpose(
        0, 2, 3, 1, 4
    )
    k_heads = jnp.transpose(k, (0, 2, 1, 3))
    v_heads = jnp.transpose(v, (0, 2, 1, 3))

    has_segments = segment_ids is not None
    seg_arg = (
        jnp.asarray(segment_ids, dtype=jnp.int32)
        if segment_ids is not None
        else jnp.zeros((batch_size, 0), dtype=jnp.int32)
    )

    out_grouped = _flash_gqa_core(
        q_grouped,
        k_heads,
        v_heads,
        seg_arg,
        float(scale),
        eff_block_q,
        eff_block_kv,
        has_segments,
    )

    # Transpose back from (B, H_kv, G, Q_len, D) to (B, Q_len, num_heads, D)
    out = out_grouped.transpose(0, 3, 1, 2, 4).reshape(
        batch_size, eff_q_len, num_heads, head_dim
    )
    if pad_len > 0:
        out = out[:, :q_len, :, :]
    return out


__all__ = [
    "flash_gqa_attention",
]

