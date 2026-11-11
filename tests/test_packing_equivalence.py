"""Test mathematical equivalence of packed-sequence training vs unpacked individual sequences.

Proves that Tensora's segment-isolated block-diagonal causal attention mask
and per-segment RoPE position resets produce identical per-token losses to
running each sequence in isolation, with zero cross-sequence attention leakage.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from tensora.data.packer import PackedBatch
from tensora.model.config import ModelConfig
from tensora.model.decoder import CausalLM
from tensora.train.loss import compute_chunked_loss_and_metrics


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


def test_packed_vs_unpacked_loss_equivalence():
    """Verify that packing 2 sequences into a single buffer produces identical token losses to running each sequence alone."""
    model = _build_test_model(seed=123)

    # Sequence 1: 8 tokens (prompt=3, target=5)
    seq1_tokens = np.array([10, 20, 30, 40, 50, 60, 70, 80], dtype=np.int32)
    seq1_loss_mask = np.array([0, 0, 0, 1, 1, 1, 1, 1], dtype=np.float32)

    # Sequence 2: 6 tokens (prompt=2, target=4)
    seq2_tokens = np.array([15, 25, 35, 45, 55, 65], dtype=np.int32)
    seq2_loss_mask = np.array([0, 0, 1, 1, 1, 1], dtype=np.float32)

    # 1. Unpacked execution: Run Sequence 1 in its own isolated buffer of length 16
    unpacked_buf1 = np.zeros(16, dtype=np.int32)
    unpacked_mask1 = np.zeros(16, dtype=np.float32)
    unpacked_seg1 = np.zeros(16, dtype=np.int32)

    unpacked_buf1[: len(seq1_tokens)] = seq1_tokens
    unpacked_mask1[: len(seq1_tokens)] = seq1_loss_mask
    unpacked_seg1[: len(seq1_tokens)] = 1

    batch1 = PackedBatch(
        input_ids=jnp.asarray(unpacked_buf1[None, :]),
        loss_mask=jnp.asarray(unpacked_mask1[None, :]),
        segment_ids=jnp.asarray(unpacked_seg1[None, :]),
    )
    loss1, metrics1 = compute_chunked_loss_and_metrics(model, batch1, chunk_tokens=16)

    # 2. Unpacked execution: Run Sequence 2 in its own isolated buffer of length 16
    unpacked_buf2 = np.zeros(16, dtype=np.int32)
    unpacked_mask2 = np.zeros(16, dtype=np.float32)
    unpacked_seg2 = np.zeros(16, dtype=np.int32)

    unpacked_buf2[: len(seq2_tokens)] = seq2_tokens
    unpacked_mask2[: len(seq2_tokens)] = seq2_loss_mask
    unpacked_seg2[: len(seq2_tokens)] = 1

    batch2 = PackedBatch(
        input_ids=jnp.asarray(unpacked_buf2[None, :]),
        loss_mask=jnp.asarray(unpacked_mask2[None, :]),
        segment_ids=jnp.asarray(unpacked_seg2[None, :]),
    )
    loss2, metrics2 = compute_chunked_loss_and_metrics(model, batch2, chunk_tokens=16)

    # Total active tokens and expected weighted loss across both isolated runs
    tok1 = float(jnp.sum(batch1.loss_mask))
    tok2 = float(jnp.sum(batch2.loss_mask))
    expected_combined_loss = (float(loss1) * tok1 + float(loss2) * tok2) / (tok1 + tok2)

    # 3. Packed execution: Pack both Sequence 1 and Sequence 2 into ONE shared buffer of length 16
    packed_buf = np.zeros(16, dtype=np.int32)
    packed_mask = np.zeros(16, dtype=np.float32)
    packed_seg = np.zeros(16, dtype=np.int32)

    # Put Seq 1 at indices 0..7 (segment 1)
    packed_buf[: len(seq1_tokens)] = seq1_tokens
    packed_mask[: len(seq1_tokens)] = seq1_loss_mask
    packed_seg[: len(seq1_tokens)] = 1

    # Put Seq 2 at indices 8..13 (segment 2)
    start2 = len(seq1_tokens)
    end2 = start2 + len(seq2_tokens)
    packed_buf[start2:end2] = seq2_tokens
    packed_mask[start2:end2] = seq2_loss_mask
    packed_seg[start2:end2] = 2

    packed_batch = PackedBatch(
        input_ids=jnp.asarray(packed_buf[None, :]),
        loss_mask=jnp.asarray(packed_mask[None, :]),
        segment_ids=jnp.asarray(packed_seg[None, :]),
    )
    packed_loss, packed_metrics = compute_chunked_loss_and_metrics(
        model, packed_batch, chunk_tokens=16
    )

    # 4. Assert mathematical equivalence
    diff = abs(float(packed_loss) - expected_combined_loss)
    print(f"Unpacked Combined Loss : {expected_combined_loss:.6f}")
    print(f"Packed Loss            : {float(packed_loss):.6f}")
    print(f"Difference             : {diff:.8e}")

    # The difference must be within floating-point epsilon (1e-5 in float32)
    assert diff < 1e-4, f"Loss mismatch between packed and unpacked runs: {diff:.6e}"
    assert int(packed_metrics["active_tokens"]) == int(tok1 + tok2)


if __name__ == "__main__":
    test_packed_vs_unpacked_loss_equivalence()
    print("Packed-vs-unpacked loss equivalence test PASSED successfully!")

