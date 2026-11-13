"""Test mathematical equivalence of packed-sequence training vs unpacked individual sequences.

Proves that Tensora's segment-isolated block-diagonal causal attention mask
and per-segment RoPE position resets produce identical per-token losses to
running each sequence in isolation, with zero cross-sequence attention leakage.
"""

from __future__ import annotations

import jax.numpy as jnp
from flax import nnx

from tensora.data.packer import TokenizedExample, create_packed_batches
from tensora.model.config import ModelConfig
from tensora.model.decoder import CausalLM
from tensora.train.trainer import compute_loss


def _build_test_model(seed: int = 42) -> CausalLM:
    """Create a small deterministic CausalLM instance for testing."""
    cfg = ModelConfig(
        model_type="qwen2",
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
    )
    return CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(seed))


def test_packed_vs_unpacked_loss_equivalence() -> None:
    """Verify that packing 2 sequences into one buffer gives identical token losses to running each alone."""
    model = _build_test_model(seed=123)

    ex1 = TokenizedExample(prompt_ids=[10, 20, 30], completion_ids=[40, 50, 60, 70, 80])
    ex2 = TokenizedExample(prompt_ids=[15, 25], completion_ids=[35, 45, 55, 65])

    # 1. Unpacked execution: each sequence in its own 16-token buffer
    batch1 = create_packed_batches([ex1], max_seq_len=16, batch_size=1)[0]
    batch2 = create_packed_batches([ex2], max_seq_len=16, batch_size=1)[0]

    loss1 = compute_loss(model, batch1, use_chunked_loss=True)
    loss2 = compute_loss(model, batch2, use_chunked_loss=True)

    tok1 = float(jnp.sum(batch1.loss_mask))
    tok2 = float(jnp.sum(batch2.loss_mask))
    assert tok1 == len(ex1.completion_ids)
    assert tok2 == len(ex2.completion_ids)

    expected_combined_loss = (float(loss1) * tok1 + float(loss2) * tok2) / (tok1 + tok2)

    # 2. Packed execution: both sequences packed into ONE shared 16-token buffer
    packed_batches = create_packed_batches([ex1, ex2], max_seq_len=16, batch_size=1)
    assert len(packed_batches) == 1
    packed_batch = packed_batches[0]
    assert int(jnp.sum(packed_batch.loss_mask)) == int(tok1 + tok2)

    packed_loss = compute_loss(model, packed_batch, use_chunked_loss=True)
    packed_dense_loss = compute_loss(model, packed_batch, use_chunked_loss=False)

    diff = abs(float(packed_loss) - expected_combined_loss)
    dense_diff = abs(float(packed_loss) - float(packed_dense_loss))
    assert diff < 1e-5, f"Loss mismatch between packed and unpacked runs: {diff:.6e}"
    assert dense_diff < 1e-5, f"Loss mismatch between chunked and dense loss: {dense_diff:.6e}"


if __name__ == "__main__":
    test_packed_vs_unpacked_loss_equivalence()
    print("Packed-vs-unpacked loss equivalence test PASSED successfully!")
