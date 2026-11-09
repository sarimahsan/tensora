"""Unit and gradient parity tests for Tiled Online-Softmax GQA FlashAttention."""

from __future__ import annotations

import math

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tensora.model.attention import build_attention_mask, repeat_kv
from tensora.model.config import MODEL_PRESETS
from tensora.model.decoder import CausalLM
from tensora.model.flash_attention import flash_gqa_attention


def _dense_gqa_reference(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: jax.Array | None = None,
) -> jax.Array:
    """Dense O(S^2) GQA reference using explicit repeat_kv and full attention matrix."""
    batch_size, q_len, num_heads, head_dim = q.shape
    _, kv_len, num_kv_heads, _ = k.shape
    num_groups = num_heads // num_kv_heads
    scale = 1.0 / math.sqrt(head_dim)

    k_exp = repeat_kv(k, num_groups)
    v_exp = repeat_kv(v, num_groups)

    q_t = jnp.transpose(q, (0, 2, 1, 3)).astype(jnp.float32)
    k_t = jnp.transpose(k_exp, (0, 2, 1, 3)).astype(jnp.float32)
    v_t = jnp.transpose(v_exp, (0, 2, 1, 3)).astype(jnp.float32)

    scores = (
        jnp.matmul(q_t, jnp.swapaxes(k_t, -1, -2), precision=jax.lax.Precision.HIGHEST)
        * scale
    )
    mask = build_attention_mask(q_len=q_len, kv_len=kv_len, segment_ids=segment_ids)
    scores = jnp.where(mask, scores, -1e30)
    probs = jax.nn.softmax(scores, axis=-1)
    out = jnp.matmul(probs, v_t, precision=jax.lax.Precision.HIGHEST).astype(q.dtype)
    return jnp.transpose(out, (0, 2, 1, 3))


@pytest.mark.parametrize("with_segments", [False, True])
@pytest.mark.parametrize("block_size", [16, 32])
def test_flash_gqa_forward_and_backward_parity(
    with_segments: bool, block_size: int
) -> None:
    """Tiled FlashGQA forward output and custom_vjp (dQ, dK, dV) gradients must match dense GQA."""
    rng = np.random.default_rng(1234)
    batch_size, seq_len, num_heads, num_kv_heads, head_dim = 2, 64, 8, 2, 16

    q = jnp.asarray(
        rng.standard_normal((batch_size, seq_len, num_heads, head_dim), dtype=np.float32)
    )
    k = jnp.asarray(
        rng.standard_normal((batch_size, seq_len, num_kv_heads, head_dim), dtype=np.float32)
    )
    v = jnp.asarray(
        rng.standard_normal((batch_size, seq_len, num_kv_heads, head_dim), dtype=np.float32)
    )
    cotangent = jnp.asarray(
        rng.standard_normal((batch_size, seq_len, num_heads, head_dim), dtype=np.float32)
    )

    if with_segments:
        # 3 packed segments + trailing padding (0)
        seg_row_0 = [1] * 20 + [2] * 25 + [3] * 11 + [0] * 8
        seg_row_1 = [1] * 30 + [2] * 22 + [0] * 12
        segment_ids = jnp.asarray([seg_row_0, seg_row_1], dtype=jnp.int32)
    else:
        segment_ids = None

    def loss_flash(q_in: jax.Array, k_in: jax.Array, v_in: jax.Array) -> jax.Array:
        out = flash_gqa_attention(
            q_in,
            k_in,
            v_in,
            segment_ids=segment_ids,
            block_q=block_size,
            block_kv=block_size,
        )
        return jnp.sum(out * cotangent)

    def loss_dense(q_in: jax.Array, k_in: jax.Array, v_in: jax.Array) -> jax.Array:
        out = _dense_gqa_reference(q_in, k_in, v_in, segment_ids=segment_ids)
        return jnp.sum(out * cotangent)

    out_flash = flash_gqa_attention(
        q, k, v, segment_ids=segment_ids, block_q=block_size, block_kv=block_size
    )
    out_dense = _dense_gqa_reference(q, k, v, segment_ids=segment_ids)
    # On TPU MXU systolic arrays, 1-pass float32 contractions have ~2e-4 variance vs Precision.HIGHEST
    np.testing.assert_allclose(np.asarray(out_flash), np.asarray(out_dense), atol=5e-4, rtol=1e-3)

    dq_flash, dk_flash, dv_flash = jax.grad(loss_flash, argnums=(0, 1, 2))(q, k, v)
    dq_dense, dk_dense, dv_dense = jax.grad(loss_dense, argnums=(0, 1, 2))(q, k, v)

    np.testing.assert_allclose(np.asarray(dq_flash), np.asarray(dq_dense), atol=5e-4, rtol=1e-3)
    np.testing.assert_allclose(np.asarray(dk_flash), np.asarray(dk_dense), atol=5e-4, rtol=1e-3)
    np.testing.assert_allclose(np.asarray(dv_flash), np.asarray(dv_dense), atol=5e-4, rtol=1e-3)


def test_flash_gqa_packed_segment_gradient_isolation() -> None:
    """In packed sequences, neither forward outputs nor backward gradients may leak across segments."""
    rng = np.random.default_rng(99)
    batch_size, seq_len, num_heads, num_kv_heads, head_dim = 1, 64, 4, 2, 16

    q_a = rng.standard_normal((batch_size, seq_len, num_heads, head_dim), dtype=np.float32)
    k_a = rng.standard_normal((batch_size, seq_len, num_kv_heads, head_dim), dtype=np.float32)
    v_a = rng.standard_normal((batch_size, seq_len, num_kv_heads, head_dim), dtype=np.float32)

    # Perturb segment 1 (positions 0..31), keep segment 2 (positions 32..63) identical
    q_b, k_b, v_b = q_a.copy(), k_a.copy(), v_a.copy()
    q_b[:, :32] *= -3.5
    k_b[:, :32] += 2.0
    v_b[:, :32] -= 1.5

    segment_ids = jnp.asarray([[1] * 32 + [2] * 32], dtype=jnp.int32)

    def seg2_loss(q_in: jax.Array, k_in: jax.Array, v_in: jax.Array) -> jax.Array:
        out = flash_gqa_attention(
            q_in, k_in, v_in, segment_ids=segment_ids, block_q=16, block_kv=16
        )
        return jnp.sum(out[:, 32:, :, :] ** 2)

    dq_a, dk_a, dv_a = jax.grad(seg2_loss, argnums=(0, 1, 2))(
        jnp.asarray(q_a), jnp.asarray(k_a), jnp.asarray(v_a)
    )
    dq_b, dk_b, dv_b = jax.grad(seg2_loss, argnums=(0, 1, 2))(
        jnp.asarray(q_b), jnp.asarray(k_b), jnp.asarray(v_b)
    )

    # Gradients in segment 1 must be identically zero when loss depends only on segment 2
    np.testing.assert_allclose(np.asarray(dq_a[:, :32]), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(dk_a[:, :32]), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(dv_a[:, :32]), 0.0, atol=1e-6)

    # Gradients in segment 2 must be completely unaffected by segment 1 perturbations
    np.testing.assert_allclose(np.asarray(dq_a[:, 32:]), np.asarray(dq_b[:, 32:]), atol=1e-5)
    np.testing.assert_allclose(np.asarray(dk_a[:, 32:]), np.asarray(dk_b[:, 32:]), atol=1e-5)
    np.testing.assert_allclose(np.asarray(dv_a[:, 32:]), np.asarray(dv_b[:, 32:]), atol=1e-5)


def test_causal_lm_flash_attention_matches_dense() -> None:
    """CausalLM with tiled FlashGQA enabled must match dense GQA logits on seq_len >= 64."""
    cfg = MODEL_PRESETS["tiny-qwen2"]
    model = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(7))

    rng = np.random.default_rng(42)
    input_ids = jnp.asarray(rng.integers(0, cfg.vocab_size, size=(2, 64), dtype=np.int32))
    segment_ids = jnp.asarray([[1] * 32 + [2] * 32, [1] * 48 + [0] * 16], dtype=jnp.int32)

    model.flash_attention_enable(block_size=16)
    logits_flash, _ = model(input_ids, segment_ids=segment_ids)

    model.flash_attention_disable()
    logits_dense, _ = model(input_ids, segment_ids=segment_ids)

    np.testing.assert_allclose(
        np.asarray(logits_flash), np.asarray(logits_dense), atol=3e-3, rtol=3e-3
    )


def test_flash_gqa_prime_sequence_length_and_static_jit_decode() -> None:
    """Prime sequence lengths (e.g. 131 > 128) must auto-pad instead of falling back to block_q=1,
    and static-shape JIT decoding must match unpadded logits without recompiling per token."""
    rng = np.random.default_rng(131)
    # 1. Test flash_gqa_attention directly on a prime sequence length (131) with block_size=128
    q = jnp.asarray(rng.standard_normal((1, 131, 4, 16), dtype=np.float32))
    k = jnp.asarray(rng.standard_normal((1, 131, 2, 16), dtype=np.float32))
    v = jnp.asarray(rng.standard_normal((1, 131, 2, 16), dtype=np.float32))

    out_flash = flash_gqa_attention(q, k, v, block_q=128, block_kv=128)
    out_ref = _dense_gqa_reference(q, k, v, None)
    np.testing.assert_allclose(np.asarray(out_flash), np.asarray(out_ref), atol=1e-4, rtol=1e-4)

    # 2. Verify static-shape JIT decode on CausalLM across growing lengths (129, 130, 131)
    cfg = MODEL_PRESETS["tiny-qwen2"]
    model = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(9))

    @nnx.jit
    def _jit_logits_at(m: CausalLM, padded_ids: jax.Array, last_pos: jax.Array) -> jax.Array:
        logits, _ = m(padded_ids)
        return logits[0, last_pos, :]

    tokens_full = rng.integers(1, cfg.vocab_size, size=(1, 135), dtype=np.int32)
    for cur_len in (129, 130, 131):
        sub_ids = jnp.asarray(tokens_full[:, :cur_len], dtype=jnp.int32)
        ref_logits, _ = model(sub_ids)

        padded = np.zeros((1, 256), dtype=np.int32)
        padded[0, :cur_len] = tokens_full[0, :cur_len]
        jit_last_logits = _jit_logits_at(
            model,
            jnp.asarray(padded, dtype=jnp.int32),
            jnp.asarray(cur_len - 1, dtype=jnp.int32),
        )
        np.testing.assert_allclose(
            np.asarray(jit_last_logits),
            np.asarray(ref_logits[0, -1, :]),
            atol=1e-4,
            rtol=1e-4,
        )


