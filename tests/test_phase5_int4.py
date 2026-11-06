"""Phase 5 Stretch tests: INT4 group-wise (NF4 codebook and uniform) QLoRA on Cloud TPU."""

from __future__ import annotations

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tensora.data.packer import TokenizedExample, create_packed_batches
from tensora.lora.inject import LoRAConfig, count_lora_parameters, inject_lora
from tensora.model.config import MODEL_PRESETS
from tensora.model.decoder import CausalLM
from tensora.quant.int4 import (
    NF4_CODEBOOK_VALUES,
    QuantizedLinear4Bit,
    dequantize_weight_int4,
    get_nf4_codebook,
    quantize_lora_model_int4,
    quantize_model_int4,
    quantize_weight_int4,
)
from tensora.quant.metrics import format_memory_report, measure_model_memory
from tensora.train.trainer import Trainer, TrainingConfig


def test_nf4_codebook_properties() -> None:
    """NF4 codebook must contain 16 sorted quantile points, spanning [-1, 1], with exact 0.0."""
    cb = get_nf4_codebook(jnp.float32)
    assert cb.shape == (16,)
    cb_np = np.array(cb)
    assert np.all(np.diff(cb_np) > 0), "NF4 codebook must be monotonically increasing"
    assert cb_np[0] == -1.0
    assert cb_np[-1] == 1.0
    assert np.isclose(cb_np[7], 0.0), f"Index 7 must be exact zero, got {cb_np[7]}"


@pytest.mark.parametrize("quant_type", ["nf4", "int4"])
def test_int4_quantization_roundtrip_fidelity(quant_type: str) -> None:
    """Group-wise 4-bit quantization must preserve weight matrix direction (cosine similarity > 0.985)."""
    rng = np.random.default_rng(42)
    # LLM weights are approximately standard normal
    w_orig = jnp.asarray(rng.normal(0.0, 0.04, size=(128, 256)), dtype=jnp.float32)

    group_size = 64
    packed_qweight, scales, eff_g = quantize_weight_int4(
        w_orig, group_size=group_size, quant_type=quant_type
    )

    # 2 nibbles per byte -> half rows along in_features axis
    assert packed_qweight.dtype == jnp.uint8
    assert packed_qweight.shape == (64, 256)
    assert scales.shape == (2, 1, 256)  # 128 // 64 = 2 groups

    w_recon = dequantize_weight_int4(
        packed_qweight, scales, group_size=eff_g, quant_type=quant_type, dtype=jnp.float32
    )
    assert w_recon.shape == w_orig.shape

    # Cosine similarity must be high (> 0.99 for NF4, > 0.985 for uniform INT4)
    flat_orig = np.array(w_orig).flatten().astype(np.float64)
    flat_recon = np.array(w_recon).flatten().astype(np.float64)
    cos_sim = np.dot(flat_orig, flat_recon) / (
        np.linalg.norm(flat_orig) * np.linalg.norm(flat_recon)
    )
    min_sim = 0.990 if quant_type == "nf4" else 0.985
    assert cos_sim > min_sim, f"Low cosine similarity for {quant_type}: {cos_sim:.5f}"


def test_quantized_linear_4bit_forward_accuracy() -> None:
    """QuantizedLinear4Bit forward output must maintain >0.99 cosine agreement with full float linear."""
    rngs = nnx.Rngs(123)
    orig_linear = nnx.Linear(64, 128, use_bias=True, dtype=jnp.float32, param_dtype=jnp.float32, rngs=rngs)

    q_linear = QuantizedLinear4Bit(orig_linear, group_size=32, quant_type="nf4", compute_dtype=jnp.float32)

    x = jax.random.normal(rngs.params(), (2, 8, 64), dtype=jnp.float32)

    y_orig = orig_linear(x)
    y_quant = q_linear(x)

    # Check activation cosine similarity across output tokens
    flat_orig = np.array(y_orig).flatten().astype(np.float64)
    flat_quant = np.array(y_quant).flatten().astype(np.float64)
    cos_sim = np.dot(flat_orig, flat_quant) / (
        np.linalg.norm(flat_orig) * np.linalg.norm(flat_quant)
    )
    assert cos_sim > 0.99, f"Activation cosine similarity too low: {cos_sim:.5f}"


def test_model_memory_reduction_int4() -> None:
    """Quantizing model linear projections to INT4/NF4 must reduce model memory by > 50% on toy models."""
    cfg = MODEL_PRESETS["tiny-llama"]
    model = CausalLM(cfg, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=nnx.Rngs(0))

    mem_before = measure_model_memory(model)
    quantized_modules = quantize_model_int4(
        model, group_size=32, quant_type="nf4", compute_dtype=jnp.bfloat16
    )
    assert len(quantized_modules) > 0

    mem_after = measure_model_memory(model)

    # 4-bit packed uint8 parameters must be present and overall memory reduced
    assert "uint8 (int4/nf4)" in mem_after["params_by_dtype"]
    assert mem_after["total_memory_mb"] < mem_before["total_memory_mb"]
    # For tiny-llama (2 layers, untied float16 embeddings make up 31% of weights),
    # 75% savings on linear layers yields ~51.8% overall model savings
    assert mem_after["memory_saved_percent"] > 50.0, (
        f"Expected >50% memory savings for tiny-llama, got {mem_after['memory_saved_percent']:.1f}%"
    )


def test_qlora_training_step_on_int4_base() -> None:
    """4-bit QLoRA (NF4 group-wise base + fp32 LoRA) must train stably with zero recompilations."""
    cfg = MODEL_PRESETS["tiny-qwen2"]
    model = CausalLM(cfg, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, rngs=nnx.Rngs(42))

    # 1. Inject LoRA adapters
    lora_cfg = LoRAConfig(r=8, lora_alpha=16.0, target_modules=["q_proj", "v_proj"])
    inject_lora(model, lora_cfg, rngs=nnx.Rngs(77))

    # 2. Convert base model layers to NF4 group-wise
    quantized = quantize_lora_model_int4(
        model, group_size=32, quant_type="nf4", compute_dtype=jnp.bfloat16
    )
    assert len(quantized) > 0

    # Verify q_proj base linear is QuantizedLinear4Bit
    q_proj = model.layers[0].self_attn.q_proj
    assert isinstance(q_proj.base_linear, QuantizedLinear4Bit)
    assert q_proj.base_linear.packed_qweight.value.dtype == jnp.uint8

    initial_packed = np.array(q_proj.base_linear.packed_qweight.value)

    # 3. Prepare packed dataset
    examples = [
        TokenizedExample(prompt_ids=[10, 20], completion_ids=[30, 40, 50]),
        TokenizedExample(prompt_ids=[15, 25], completion_ids=[35, 45]),
    ]
    batch = create_packed_batches(examples, max_seq_len=16, batch_size=1)[0]

    # 4. Train with standard Trainer
    trainer = Trainer(
        model,
        TrainingConfig(learning_rate=5e-3, warmup_steps=1, total_steps=10),
    )

    losses = [trainer.train_step(batch) for _ in range(6)]

    # Assert loss decreased
    assert losses[-1] < losses[0], f"Loss did not decrease in 4-bit QLoRA: {losses}"

    # Assert base 4-bit packed weights remained completely frozen
    after_packed = np.array(q_proj.base_linear.packed_qweight.value)
    np.testing.assert_array_equal(initial_packed, after_packed)

    # Assert compile count stayed flat at 1
    metrics = trainer.get_metrics()
    assert metrics["compile_count"] == 1, (
        f"Expected compile_count == 1, got {metrics['compile_count']}"
    )

