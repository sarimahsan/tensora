"""Unit and gradient parity tests for Fused Chunked Linear Cross-Entropy loss."""

from __future__ import annotations

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tensora.data.packer import PackedBatch
from tensora.lora.inject import LoRAConfig, inject_lora
from tensora.lora.layer import LoRAParam
from tensora.model.config import MODEL_PRESETS
from tensora.model.decoder import CausalLM
from tensora.quant.int8 import QuantizedLinear, quantize_lora_model_int8
from tensora.train.loss import compute_chunked_cross_entropy, compute_masked_cross_entropy
from tensora.train.trainer import compute_loss


@pytest.mark.parametrize("preset_name", ["tiny-qwen2", "tiny-llama"])
@pytest.mark.parametrize("quantize_int8", [False, True])
def test_chunked_cross_entropy_value_and_gradient_parity(
    preset_name: str, quantize_int8: bool
) -> None:
    """Fused chunked cross-entropy must match dense cross-entropy loss and LoRA gradients."""
    cfg = MODEL_PRESETS[preset_name]
    model = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(11))
    inject_lora(model, LoRAConfig(r=4, lora_alpha=8.0))

    if quantize_int8:
        quantize_lora_model_int8(model, quantize_all_linear=True, compute_dtype=jnp.float32)
        if getattr(model, "lm_head", None) is not None:
            model.lm_head = QuantizedLinear.from_linear(model.lm_head, compute_dtype=jnp.float32)

    rng = np.random.default_rng(42)
    batch_size, seq_len = 2, 32
    input_ids = jnp.asarray(rng.integers(0, cfg.vocab_size, size=(batch_size, seq_len), dtype=np.int32))
    labels = jnp.asarray(rng.integers(0, cfg.vocab_size, size=(batch_size, seq_len), dtype=np.int32))
    loss_mask = jnp.asarray(
        [[0.0] * 10 + [1.0] * 18 + [0.0] * 4, [0.0] * 8 + [1.0] * 24],
        dtype=jnp.float32,
    )
    labels = jnp.where(loss_mask > 0.0, labels, -100)
    segment_ids = jnp.asarray([[1] * 28 + [0] * 4, [1] * 16 + [2] * 16], dtype=jnp.int32)
    position_ids = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (batch_size, seq_len))

    batch = PackedBatch(
        input_ids=input_ids,
        labels=labels,
        loss_mask=loss_mask,
        segment_ids=segment_ids,
        position_ids=position_ids,
    )

    # Check direct hidden_states gradient parity with chunk_size=8
    hidden = model.forward_hidden(input_ids, segment_ids=segment_ids)

    def _chunked_fn(h: jax.Array) -> jax.Array:
        return compute_chunked_cross_entropy(h, model, labels, loss_mask, chunk_size=8)

    def _dense_fn(h: jax.Array) -> jax.Array:
        logits = model._compute_logits(h)
        return compute_masked_cross_entropy(logits, labels, loss_mask)

    loss_chunked, dh_chunked = jax.value_and_grad(_chunked_fn)(hidden)
    loss_dense, dh_dense = jax.value_and_grad(_dense_fn)(hidden)

    np.testing.assert_allclose(np.asarray(loss_chunked), np.asarray(loss_dense), atol=1e-3, rtol=1e-3)
    np.testing.assert_allclose(np.asarray(dh_chunked), np.asarray(dh_dense), atol=1e-3, rtol=1e-3)

    # Check end-to-end LoRAParam gradient parity through Trainer.compute_loss
    diff_state = nnx.DiffState(0, LoRAParam)
    loss_a, grads_a = nnx.value_and_grad(
        lambda m, b: compute_loss(m, b, use_chunked_loss=True), argnums=diff_state
    )(model, batch)
    loss_b, grads_b = nnx.value_and_grad(
        lambda m, b: compute_loss(m, b, use_chunked_loss=False), argnums=diff_state
    )(model, batch)

    np.testing.assert_allclose(np.asarray(loss_a), np.asarray(loss_b), atol=1e-3, rtol=1e-3)
    for g_a, g_b in zip(
        jax.tree_util.tree_leaves(grads_a),
        jax.tree_util.tree_leaves(grads_b),
    ):
        np.testing.assert_allclose(np.asarray(g_a), np.asarray(g_b), atol=1e-3, rtol=1e-3)

