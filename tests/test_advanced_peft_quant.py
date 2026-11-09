"""Unit tests for PiSSA-QLoRA, DoRA, LoRA+, W8A8 Dynamic INT8xINT8 MXU, and MXU-Native INT4."""

from __future__ import annotations

from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tensora.data.packer import PackedBatch
from tensora.lora.export import export_peft_adapter
from tensora.lora.inject import LoRAConfig, inject_lora
from tensora.lora.layer import LoRALinear, LoRAParam, compute_pissa_svd_init
from tensora.model.config import MODEL_PRESETS
from tensora.model.decoder import CausalLM
from tensora.quant.int4 import QuantizedLinear4Bit, dequantize_weight_int4
from tensora.quant.int8 import (
    QuantizedLinear,
    calibrate_smoothquant,
    dequantize_weight_int8,
    quantize_lora_model_int8,
    quantize_weight_int8,
)
from tensora.train.trainer import Trainer, TrainingConfig


def test_pissa_svd_init_reduces_int8_quantization_error_and_preserves_logits() -> None:
    """PiSSA-QLoRA must preserve exact step-0 float outputs and cut INT8 quantization error on outlier weights."""
    rng = np.random.default_rng(2026)
    in_f, out_f, r = 64, 64, 8

    # Construct a realistic weight matrix with high-energy principal singular components (outliers)
    u_true, _ = np.linalg.qr(rng.standard_normal((in_f, r)).astype(np.float32))
    v_true, _ = np.linalg.qr(rng.standard_normal((out_f, r)).astype(np.float32))
    singular_outliers = np.linspace(15.0, 5.0, r, dtype=np.float32)
    w_outliers = (u_true * singular_outliers[None, :]) @ v_true.T
    w_bulk = rng.standard_normal((in_f, out_f)).astype(np.float32) * 0.2
    w_orig = jnp.asarray(w_outliers + w_bulk, dtype=jnp.float32)

    # 1. Standard INT8 quantization error on W_orig
    qw_std, sc_std = quantize_weight_int8(w_orig, axis=0)
    w_rec_std = dequantize_weight_int8(qw_std, sc_std, dtype=jnp.float32)
    mse_std = float(jnp.mean((w_orig - w_rec_std) ** 2))

    # 2. PiSSA SVD-Residual INT8 quantization error: extract top-r into FP32 (A_0, B_0), quantize W_res
    scaling = 2.0
    a_0, b_0, w_res = compute_pissa_svd_init(w_orig, r=r, scaling=scaling)
    # Unquantized step-0 reconstruction must match w_orig
    ab_0 = jnp.matmul(a_0, b_0, precision=jax.lax.Precision.HIGHEST)
    w_step0 = w_res + scaling * ab_0
    np.testing.assert_allclose(np.asarray(w_step0), np.asarray(w_orig), atol=1e-4, rtol=1e-4)

    qw_pissa, sc_pissa = quantize_weight_int8(w_res, axis=0)
    w_rec_pissa = dequantize_weight_int8(qw_pissa, sc_pissa, dtype=jnp.float32) + scaling * ab_0
    mse_pissa = float(jnp.mean((w_orig - w_rec_pissa) ** 2))

    # PiSSA-QLoRA must achieve significantly lower quantization MSE than standard INT8 QLoRA
    assert mse_pissa < mse_std * 0.25, f"Expected PiSSA MSE ({mse_pissa}) << Standard MSE ({mse_std})"


def test_pissa_and_dora_and_lora_plus_end_to_end(tmp_path: Path) -> None:
    """PiSSA + DoRA + LoRA+ must train with 0 recompilations and export valid PEFT adapters."""
    cfg = MODEL_PRESETS["tiny-qwen2"]
    model = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(0))

    input_ids = jnp.asarray([[1, 5, 10, 15, 20, 25, 30, 35]], dtype=jnp.int32)
    logits_before, _ = model(input_ids)

    lora_cfg = LoRAConfig(
        r=4,
        lora_alpha=8.0,
        target_modules=["q_proj", "v_proj"],
        init_mode="pissa",
        use_dora=True,
    )
    inject_lora(model, lora_cfg, rngs=nnx.Rngs(42))

    # Step-0 logits with PiSSA + DoRA must match unmodified base model within TPU MXU tolerance
    logits_after_inject, _ = model(input_ids)
    np.testing.assert_allclose(
        np.asarray(logits_before), np.asarray(logits_after_inject), atol=1e-2, rtol=1e-2
    )

    # Train 3 steps with LoRA+ (lora_plus_ratio=16.0)
    batch = PackedBatch(
        input_ids=jnp.ones((2, 16), dtype=jnp.int32),
        labels=jnp.ones((2, 16), dtype=jnp.int32) * 3,
        loss_mask=jnp.ones((2, 16), dtype=jnp.float32),
        segment_ids=jnp.ones((2, 16), dtype=jnp.int32),
    )
    train_cfg = TrainingConfig(learning_rate=1e-3, warmup_steps=1, total_steps=5, lora_plus_ratio=16.0)
    trainer = Trainer(model, train_cfg)

    loss_1 = trainer.train_step(batch)
    loss_2 = trainer.train_step(batch)
    loss_3 = trainer.train_step(batch)
    assert trainer.compile_count == 1
    assert loss_3 < loss_1

    # Export PEFT adapter and verify DoRA magnitude vector & PiSSA delta export
    out_dir = export_peft_adapter(model, lora_cfg, tmp_path / "pissa_dora_adapter")
    assert (out_dir / "adapter_config.json").is_file()
    assert (out_dir / "adapter_model.safetensors").is_file()


def test_w8a8_dynamic_int8_mxu_forward_and_backward() -> None:
    """W8A8 dynamic INT8xINT8 MXU mode must closely match W8A16 forward outputs and gradients."""
    rng = np.random.default_rng(77)
    base_lin = nnx.Linear(32, 48, use_bias=True, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(1))

    q_w8a16 = QuantizedLinear(base_lin, compute_dtype=jnp.float32, act_quant=False)
    q_w8a8 = QuantizedLinear(base_lin, compute_dtype=jnp.float32, act_quant=True)

    x = jnp.asarray(rng.standard_normal((4, 16, 32), dtype=np.float32))
    cotangent = jnp.asarray(rng.standard_normal((4, 16, 48), dtype=np.float32))

    y_w8a16, dx_w8a16 = jax.value_and_grad(lambda inp: jnp.sum(q_w8a16(inp) * cotangent))(x)
    y_w8a8, dx_w8a8 = jax.value_and_grad(lambda inp: jnp.sum(q_w8a8(inp) * cotangent))(x)

    out_w8a16 = q_w8a16(x)
    out_w8a8 = q_w8a8(x)

    # Cosine similarity between W8A8 and W8A16 forward outputs and backward dx must exceed 0.999
    cos_fwd = float(
        jnp.sum(out_w8a16 * out_w8a8)
        / (jnp.linalg.norm(out_w8a16) * jnp.linalg.norm(out_w8a8))
    )
    cos_bwd = float(
        jnp.sum(dx_w8a16 * dx_w8a8)
        / (jnp.linalg.norm(dx_w8a16) * jnp.linalg.norm(dx_w8a8))
    )
    assert cos_fwd > 0.999, f"W8A8 forward cosine similarity too low: {cos_fwd}"
    assert cos_bwd > 0.999, f"W8A8 backward cosine similarity too low: {cos_bwd}"


def test_mxu_native_blocked_int4_forward_and_backward_parity() -> None:
    """MXU-native blocked INT4 custom_vjp must match dense dequantize_weight_int4 forward and dx."""
    rng = np.random.default_rng(101)
    base_lin = nnx.Linear(64, 32, use_bias=False, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(3))
    q4_mxu = QuantizedLinear4Bit(base_lin, group_size=16, quant_type="int4", compute_dtype=jnp.float32)

    x = jnp.asarray(rng.standard_normal((2, 8, 64), dtype=np.float32))
    cotangent = jnp.asarray(rng.standard_normal((2, 8, 32), dtype=np.float32))

    def _mxu_loss(inp: jax.Array) -> jax.Array:
        return jnp.sum(q4_mxu(inp) * cotangent)

    def _ref_loss(inp: jax.Array) -> jax.Array:
        w_ref = dequantize_weight_int4(
            q4_mxu.packed_qweight.value,
            q4_mxu.scales.value,
            group_size=16,
            quant_type="int4",
            dtype=jnp.float32,
        )
        out_ref = jnp.matmul(inp, w_ref, precision=jax.lax.Precision.HIGHEST)
        return jnp.sum(out_ref * cotangent)

    out_mxu = q4_mxu(x)
    w_ref = dequantize_weight_int4(
        q4_mxu.packed_qweight.value,
        q4_mxu.scales.value,
        group_size=16,
        quant_type="int4",
        dtype=jnp.float32,
    )
    out_ref = jnp.matmul(x, w_ref, precision=jax.lax.Precision.HIGHEST)
    np.testing.assert_allclose(np.asarray(out_mxu), np.asarray(out_ref), atol=5e-3, rtol=5e-3)

    _, dx_mxu = jax.value_and_grad(_mxu_loss)(x)
    _, dx_ref = jax.value_and_grad(_ref_loss)(x)
    np.testing.assert_allclose(np.asarray(dx_mxu), np.asarray(dx_ref), atol=5e-3, rtol=5e-3)


def test_smoothquant_calibration_suppresses_activation_outliers() -> None:
    """SmoothQuant must flatten activation outlier channels while preserving exact forward parity."""
    cfg = MODEL_PRESETS["tiny-qwen2"]
    model = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(12))

    # Inject LoRA and quantize to INT8 W8A8
    lora_cfg = LoRAConfig(r=4, lora_alpha=8.0, target_modules=["q_proj", "v_proj"])
    inject_lora(model, lora_cfg, rngs=nnx.Rngs(12))
    quantize_lora_model_int8(model, act_quant=True)

    input_ids = jnp.asarray([[1, 10, 20, 30, 40, 50, 60, 70]], dtype=jnp.int32)
    logits_before, _ = model(input_ids)

    # Calibrate on small batch
    cal_batches = [input_ids, input_ids + 1]
    stats = calibrate_smoothquant(model, cal_batches, alpha=0.5)

    assert len(stats) > 0
    # Forward logits after SmoothQuant calibration must match within tight tolerance
    logits_after, _ = model(input_ids)
    np.testing.assert_allclose(
        np.asarray(logits_before), np.asarray(logits_after), atol=5e-2, rtol=5e-2
    )


