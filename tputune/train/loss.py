"""Masked cross-entropy loss computation for sequence packing and completion-only tuning."""

from __future__ import annotations

import jax
import jax.numpy as jnp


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

