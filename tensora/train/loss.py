"""Masked and Fused Chunked Linear Cross-Entropy loss for TPU fine-tuning."""

from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp


def _choose_token_chunk_size(num_tokens: int, target_chunk: int = 128) -> int:
    """Select the largest chunk size <= target_chunk that evenly divides num_tokens."""
    if num_tokens <= target_chunk:
        return num_tokens
    for c in range(min(num_tokens, target_chunk), 0, -1):
        if num_tokens % c == 0:
            return c
    return 1


def compute_masked_cross_entropy(
    logits: jax.Array,
    labels: jax.Array,
    loss_mask: jax.Array,
) -> jax.Array:
    """Compute average cross-entropy loss only over completion tokens.

    Args:
        logits: Unnormalized vocab logits of shape (batch, seq_len, vocab_size).
        labels: Target token IDs of shape (batch, seq_len), with -100 on masked tokens.
        loss_mask: Float binary mask of shape (batch, seq_len), where 1.0 indicates
                   completion tokens to train on, and 0.0 indicates prompt/padding.

    Returns:
        Scalar float32 loss averaged over all valid completion tokens.
    """
    # Upcast logits to float32 for numerical stability in softmax
    logits_f32 = logits.astype(jnp.float32)

    # Avoid negative indices during take_along_axis for masked positions (-100 -> 0)
    safe_labels = jnp.where(loss_mask > 0.0, labels, 0)

    # Log-softmax over vocabulary dimension
    log_probs = jax.nn.log_softmax(logits_f32, axis=-1)

    # Gather log prob of target token at each sequence position: shape (batch, seq_len)
    target_log_probs = jnp.take_along_axis(
        log_probs, safe_labels[..., None], axis=-1
    ).squeeze(-1)

    # Apply completion-only loss mask
    masked_loss = -target_log_probs * loss_mask

    # Normalize by total number of active completion tokens across batch
    total_tokens = jnp.maximum(jnp.sum(loss_mask), 1.0)
    return jnp.sum(masked_loss) / total_tokens


@partial(jax.custom_vjp, nondiff_argnums=(5, 6, 7))
def _chunked_linear_ce_core(
    flat_hidden: jax.Array,
    weight: jax.Array,
    scale: jax.Array,
    flat_labels: jax.Array,
    flat_mask: jax.Array,
    chunk_size: int,
    transpose_weight: bool,
    use_w8a8: bool = False,
) -> jax.Array:
    """Fused chunked linear projection + cross-entropy without materializing (B*S, V) logits."""
    loss, _ = _chunked_linear_ce_fwd_impl(
        flat_hidden, weight, scale, flat_labels, flat_mask, chunk_size, transpose_weight, use_w8a8
    )
    return loss


def _project_chunk_logits(
    h_chunk: jax.Array,
    weight: jax.Array,
    scale: jax.Array,
    transpose_weight: bool,
    use_w8a8: bool = False,
) -> jax.Array:
    """Compute float32 vocab logits for a single token chunk of shape (C, H) -> (C, V)."""
    if weight.dtype == jnp.int8:
        rhs_dim = 1 if transpose_weight else 0
        if use_w8a8:
            from tensora.quant.int8 import _dot_int8_w8a8, quantize_activation_int8

            h_int8, h_scale = quantize_activation_int8(h_chunk)
            acc_i32 = _dot_int8_w8a8(h_int8, weight, rhs_contract_dim=rhs_dim)
            raw = acc_i32.astype(jnp.float32) * h_scale.astype(jnp.float32)
        else:
            from tensora.quant.int8 import _dot_int8

            raw = _dot_int8(h_chunk, weight, rhs_contract_dim=rhs_dim, dtype=jnp.float32)
    elif transpose_weight:
        # Tied embedding weight has shape (V, H)
        raw = jax.lax.dot_general(
            h_chunk,
            weight,
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
    else:
        # Untied lm_head kernel or QuantizedLinear qweight has shape (H, V)
        raw = jax.lax.dot_general(
            h_chunk,
            weight,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
    return raw * scale.astype(jnp.float32)


def _chunked_linear_ce_fwd_impl(
    flat_hidden: jax.Array,
    weight: jax.Array,
    scale: jax.Array,
    flat_labels: jax.Array,
    flat_mask: jax.Array,
    chunk_size: int,
    transpose_weight: bool,
    use_w8a8: bool = False,
) -> tuple[jax.Array, jax.Array]:
    num_tokens, hidden_dim = flat_hidden.shape
    num_chunks = num_tokens // chunk_size

    h_chunks = flat_hidden.reshape(num_chunks, chunk_size, hidden_dim)
    y_chunks = flat_labels.reshape(num_chunks, chunk_size)
    m_chunks = flat_mask.reshape(num_chunks, chunk_size).astype(jnp.float32)

    def _fwd_step(
        loss_acc: jax.Array,
        chunk_inputs: tuple[jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, None]:
        h_c, y_c, m_c = chunk_inputs
        logits_c = _project_chunk_logits(h_c, weight, scale, transpose_weight, use_w8a8)
        safe_y = jnp.where(m_c > 0.0, y_c, 0)
        lse_c = jax.nn.logsumexp(logits_c, axis=-1)
        target_logits = jnp.take_along_axis(logits_c, safe_y[:, None], axis=-1).squeeze(-1)
        chunk_loss = jnp.sum((lse_c - target_logits) * m_c)
        return loss_acc + chunk_loss, None

    total_loss, _ = jax.lax.scan(
        _fwd_step,
        jnp.asarray(0.0, dtype=jnp.float32),
        (h_chunks, y_chunks, m_chunks),
    )
    total_tokens = jnp.maximum(jnp.sum(m_chunks), 1.0)
    return total_loss / total_tokens, total_tokens


def _chunked_linear_ce_fwd(
    flat_hidden: jax.Array,
    weight: jax.Array,
    scale: jax.Array,
    flat_labels: jax.Array,
    flat_mask: jax.Array,
    chunk_size: int,
    transpose_weight: bool,
    use_w8a8: bool = False,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]:
    loss, total_tokens = _chunked_linear_ce_fwd_impl(
        flat_hidden, weight, scale, flat_labels, flat_mask, chunk_size, transpose_weight, use_w8a8
    )
    return loss, (flat_hidden, weight, scale, flat_labels, flat_mask, total_tokens)


def _chunked_linear_ce_bwd(
    chunk_size: int,
    transpose_weight: bool,
    use_w8a8: bool,
    res: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    g: jax.Array,
) -> tuple[jax.Array, None, None, None, None]:
    flat_hidden, weight, scale, flat_labels, flat_mask, total_tokens = res
    num_tokens, hidden_dim = flat_hidden.shape
    num_chunks = num_tokens // chunk_size

    h_chunks = flat_hidden.reshape(num_chunks, chunk_size, hidden_dim)
    y_chunks = flat_labels.reshape(num_chunks, chunk_size)
    m_chunks = flat_mask.reshape(num_chunks, chunk_size).astype(jnp.float32)

    grad_scale = g.astype(jnp.float32) / total_tokens
    token_arange = jnp.arange(chunk_size, dtype=jnp.int32)

    def _bwd_step(
        carry_unused: None,
        chunk_inputs: tuple[jax.Array, jax.Array, jax.Array],
    ) -> tuple[None, jax.Array]:
        h_c, y_c, m_c = chunk_inputs
        logits_c = _project_chunk_logits(h_c, weight, scale, transpose_weight, use_w8a8)
        probs_c = jax.nn.softmax(logits_c, axis=-1)

        safe_y = jnp.where(m_c > 0.0, y_c, 0)
        dlogits_c = probs_c.at[token_arange, safe_y].add(-1.0)
        dlogits_c = dlogits_c * (m_c[:, None] * grad_scale) * scale.astype(jnp.float32)

        # Project gradient back to hidden dimension (C, V) @ W^T -> (C, H)
        dlogits_cast = dlogits_c.astype(h_c.dtype)
        if weight.dtype == jnp.int8:
            rhs_dim = 0 if transpose_weight else 1
            if use_w8a8:
                from tensora.quant.int8 import _dot_int8_w8a8, quantize_activation_int8

                d_int8, d_scale = quantize_activation_int8(dlogits_cast)
                dh_acc = _dot_int8_w8a8(d_int8, weight, rhs_contract_dim=rhs_dim)
                dh_c = (dh_acc.astype(jnp.float32) * d_scale.astype(jnp.float32)).astype(h_c.dtype)
            else:
                from tensora.quant.int8 import _dot_int8

                dh_c = _dot_int8(dlogits_cast, weight, rhs_contract_dim=rhs_dim, dtype=h_c.dtype)
        elif transpose_weight:
            # weight is (V, H)
            dh_c = jax.lax.dot_general(
                dlogits_cast,
                weight,
                dimension_numbers=(((1,), (0,)), ((), ())),
                preferred_element_type=h_c.dtype,
            )
        else:
            # weight is (H, V)
            dh_c = jax.lax.dot_general(
                dlogits_cast,
                weight,
                dimension_numbers=(((1,), (1,)), ((), ())),
                preferred_element_type=h_c.dtype,
            )
        return None, dh_c

    _, dh_chunks = jax.lax.scan(_bwd_step, None, (h_chunks, y_chunks, m_chunks))
    dh_flat = dh_chunks.reshape(num_tokens, hidden_dim)
    return dh_flat, None, None, None, None


_chunked_linear_ce_core.defvjp(_chunked_linear_ce_fwd, _chunked_linear_ce_bwd)


def compute_chunked_cross_entropy(
    hidden_states: jax.Array,
    model: Any,
    labels: jax.Array,
    loss_mask: jax.Array,
    *,
    chunk_size: int = 128,
) -> jax.Array:
    """Compute fused chunked linear cross-entropy directly from final normalized hidden states.

    Avoids materializing the full `(batch, seq_len, vocab_size)` float32 logit and log_prob
    tensors in HBM by scanning over token chunks of size `chunk_size` and recomputing chunk
    logits inside `@jax.custom_vjp`.

    Args:
        hidden_states: Post-RMSNorm hidden states of shape (batch, seq_len, hidden_size).
        model: `CausalLM` instance holding either tied `embed_tokens` or `lm_head`
               (`nnx.Linear` or `QuantizedLinear`).
        labels: Target token IDs of shape (batch, seq_len).
        loss_mask: Float completion mask of shape (batch, seq_len).
        chunk_size: Number of tokens per vocabulary projection tile.

    Returns:
        Scalar float32 loss identical to `compute_masked_cross_entropy(logits, labels, loss_mask)`.
    """
    batch_size, seq_len, hidden_dim = hidden_states.shape
    num_tokens = batch_size * seq_len
    eff_chunk = _choose_token_chunk_size(num_tokens, chunk_size)

    flat_hidden = hidden_states.reshape(num_tokens, hidden_dim)
    flat_labels = labels.reshape(num_tokens)
    flat_mask = loss_mask.reshape(num_tokens)

    if getattr(model, "lm_head", None) is None or model.config.tie_word_embeddings:
        weight = model.embed_tokens.embedding.value
        scale = jnp.ones((1, weight.shape[0]), dtype=jnp.float32)
        transpose_weight = True
    elif hasattr(model.lm_head, "qweight") and hasattr(model.lm_head, "scale"):
        # INT8 QuantizedLinear lm_head
        weight = model.lm_head.qweight.value
        scale = model.lm_head.scale.value
        transpose_weight = False
    elif hasattr(model.lm_head, "kernel"):
        # Standard nnx.Linear lm_head
        weight = model.lm_head.kernel.value
        scale = jnp.ones((1, weight.shape[1]), dtype=jnp.float32)
        transpose_weight = False
    else:
        # Fallback for custom heads (e.g. INT4 QuantizedLinear4Bit): use standard path
        logits = model.lm_head(hidden_states)
        return compute_masked_cross_entropy(logits, labels, loss_mask)

    use_w8a8 = bool(getattr(getattr(model, "lm_head", None), "act_quant", False))
    return _chunked_linear_ce_core(
        flat_hidden,
        weight,
        scale,
        flat_labels,
        flat_mask,
        eff_chunk,
        transpose_weight,
        use_w8a8,
    )


__all__ = [
    "compute_chunked_cross_entropy",
    "compute_masked_cross_entropy",
]
