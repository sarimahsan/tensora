"""Tests for CLI (`doctor`, `plan`), compile-once contract (train/eval/decode buckets), loss-mask preview, merged/verified export, and MFU/cost."""

from __future__ import annotations

import json
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tensora.cli.diagnostics import (
    TPU_PRICING_LAST_CHECKED,
    compute_mfu_and_cost,
    estimate_plan,
    format_doctor_report,
    format_plan_report,
    run_doctor,
)
from tensora.cli.main import main as cli_main
from tensora.data.packer import (
    PackedBatch,
    TokenizedExample,
    create_packed_batches,
    format_loss_mask_preview,
    inspect_loss_mask,
)
from tensora.lora.export import (
    export_merged_safetensors,
    export_peft_adapter,
    verify_peft_roundtrip,
)
from tensora.lora.inject import ALL_LINEAR_MODULES, LoRAConfig, inject_lora
from tensora.model.config import MODEL_PRESETS, ModelConfig
from tensora.model.decoder import CausalLM
from tensora.model.loader import load_hf_weights
from tensora.quant.int8 import quantize_lora_model_int8
from tensora.train.trainer import Trainer, TrainingConfig


def test_doctor_and_calibrated_plan_report() -> None:
    """`tensora doctor` and `tensora plan` must run without weight downloads and match measured Qwen2.5-3B INT8 footprint."""
    doc = run_doctor()
    doc_str = format_doctor_report(doc)
    assert "Tensora Environment Doctor" in doc_str
    assert "Compilation Cache" in doc_str

    # Qwen/Qwen2.5-3B exact architectural parameters
    qwen3b_cfg = ModelConfig(
        model_type="qwen2",
        vocab_size=151936,
        hidden_size=2048,
        intermediate_size=11008,
        num_hidden_layers=36,
        num_attention_heads=16,
        num_key_value_heads=2,
        tie_word_embeddings=True,
        qkv_bias=True,
    )
    plan = estimate_plan(
        qwen3b_cfg,
        precision="int8",
        seq_len=512,
        batch_size=1,
        lora_r=16,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        num_devices=1,
        device_kind="TPU v5 lite",
    )
    # Measured Qwen2.5-3B INT8 base on Cloud TPU v5e is 3241.93 MB
    assert abs(plan["base_weights_mb"] - 3241.93) < 2.0
    assert plan["status"].startswith("PASS")

    plan_text = format_plan_report(plan)
    assert "Tensora Preflight Plan" in plan_text
    assert "Chunked-CE Saved" in plan_text

    # CLI invocation: `tensora plan --model tiny-qwen2`
    rc = cli_main(["plan", "--model", "tiny-qwen2", "--precision", "int8", "--num-devices", "1"])
    assert rc == 0


def test_loss_mask_preview_catches_silent_masking_bugs() -> None:
    """Loss-mask preview must report active token fraction and warn if 0% of tokens are trained on."""
    examples = [
        TokenizedExample(prompt_ids=[10, 11, 12, 13], completion_ids=[20, 21, 22]),
        TokenizedExample(prompt_ids=[30, 31], completion_ids=[40, 41, 42, 43]),
    ]
    batches = create_packed_batches(examples, max_seq_len=16, batch_size=1)
    stats = inspect_loss_mask(batches)
    assert stats["trained_tokens"] == 7
    assert stats["non_pad_tokens"] == 13
    assert 0.50 < stats["trained_fraction_non_pad"] < 0.60

    preview = format_loss_mask_preview(batches, max_samples=2)
    assert "-100 MASKED" in preview
    assert "TRAIN (" in preview
    assert "[WARNING]" not in preview

    # Simulate broken template where completion is empty (0% trained tokens)
    broken_batch = PackedBatch(
        input_ids=batches[0].input_ids,
        labels=jnp.full_like(batches[0].labels, -100),
        segment_ids=batches[0].segment_ids,
        loss_mask=jnp.zeros_like(batches[0].loss_mask),
    )
    broken_preview = format_loss_mask_preview([broken_batch])
    assert "[WARNING] 0.0% of tokens are trained on" in broken_preview


def test_compile_once_contract_across_train_eval_and_decode_buckets() -> None:
    """Trainer must enforce <=1 compile for train, <=1 for eval, and <=1 per decode bucket (128, 256, 512)."""
    cfg = MODEL_PRESETS["tiny-qwen2"]
    model = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(0))
    inject_lora(model, LoRAConfig(r=4, lora_alpha=8.0))

    batch = PackedBatch(
        input_ids=jnp.ones((1, 16), dtype=jnp.int32),
        labels=jnp.ones((1, 16), dtype=jnp.int32) * 3,
        loss_mask=jnp.ones((1, 16), dtype=jnp.float32),
        segment_ids=jnp.ones((1, 16), dtype=jnp.int32),
    )
    trainer = Trainer(
        model,
        TrainingConfig(learning_rate=1e-3, total_steps=5),
        decode_buckets=(32, 64),
    )

    # 1. Pre-training eval & bucketed decode
    trainer.evaluate([batch, batch])
    buf_32 = jnp.ones((1, 32), dtype=jnp.int32)
    buf_64 = jnp.ones((1, 64), dtype=jnp.int32)
    trainer.decode_next_token(buf_32, jnp.asarray(5, dtype=jnp.int32))
    trainer.decode_next_token(buf_32, jnp.asarray(6, dtype=jnp.int32))
    trainer.decode_next_token(buf_64, jnp.asarray(10, dtype=jnp.int32))

    # 2. Training steps
    trainer.train_step(batch)
    trainer.train_step(batch)

    # 3. Post-training eval & bucketed decode (must reuse compiled executables with 0 new traces!)
    trainer.evaluate([batch])
    trainer.decode_next_token(buf_32, jnp.asarray(7, dtype=jnp.int32))
    trainer.decode_next_token(buf_64, jnp.asarray(12, dtype=jnp.int32))

    contract = trainer.verify_compile_contract(strict=True)
    assert contract["passed"] is True
    assert contract["train_compiles"] == 1
    assert contract["eval_compiles"] == 1
    assert contract["decode_bucket_compiles"] == {32: 1, 64: 1}

    report_str = trainer.format_compile_report()
    assert "PASS" in report_str
    assert "bucket 32: 1/1" in report_str
    assert "bucket 64: 1/1" in report_str


def test_auto_captured_export_merge_int8_and_verify_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Export must auto-capture all-linear LoRAConfig, warn when merging INT8 to BF16, and verify round-trip."""
    cfg = MODEL_PRESETS["tiny-qwen2"]
    model = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(7))

    # Default LoRAConfig targets all 7 linear projections
    lora_cfg = LoRAConfig(r=4, lora_alpha=8.0)
    assert tuple(lora_cfg.target_modules) == ALL_LINEAR_MODULES
    inject_lora(model, lora_cfg, rngs=nnx.Rngs(42))
    quantize_lora_model_int8(model, quantize_all_linear=True, compute_dtype=jnp.float32)

    batch = PackedBatch(
        input_ids=jnp.ones((1, 16), dtype=jnp.int32),
        labels=jnp.ones((1, 16), dtype=jnp.int32) * 4,
        loss_mask=jnp.ones((1, 16), dtype=jnp.float32),
        segment_ids=jnp.ones((1, 16), dtype=jnp.int32),
    )
    trainer = Trainer(model, TrainingConfig(learning_rate=5e-3, total_steps=3))
    trainer.train_step(batch)

    # Call export_peft_adapter WITHOUT passing LoRAConfig (auto-captured from model)
    adapter_dir = tmp_path / "auto_adapter"
    export_peft_adapter(
        model,
        adapter_dir,
        base_model_name_or_path="tiny-qwen2",
        merge=True,
        verify=True,
    )

    captured = capsys.readouterr().out
    # Adjustment #5: Must explicitly state that INT8 base is dequantized and written as BF16
    assert "Dequantizing" in captured or "dequantizes" in captured
    assert "BF16" in captured
    # Adjustment #6: Verification report must state model, dtype, prompt set, and tolerance
    assert "Tensora Round-Trip Adapter Verification [PASS]" in captured
    assert "Prompt Set" in captured
    assert "Tolerance (atol)" in captured

    with open(adapter_dir / "adapter_config.json", "r", encoding="utf-8") as f:
        saved_cfg = json.load(f)
    assert saved_cfg["r"] == 4
    assert saved_cfg["lora_alpha"] == 8.0
    assert set(saved_cfg["target_modules"]) == set(ALL_LINEAR_MODULES)

    merged_dir = adapter_dir / "merged"
    assert (merged_dir / "model.safetensors").is_file()
    assert (merged_dir / "config.json").is_file()

    # Merged checkpoint must load cleanly into a fresh CausalLM and match logits
    model_merged = load_hf_weights(merged_dir, dtype=jnp.float32, param_dtype=jnp.float32)
    test_in = jnp.asarray([[1, 5, 10, 15]], dtype=jnp.int32)
    logits_live, _ = model(test_in)
    logits_merged, _ = model_merged(test_in)
    np.testing.assert_allclose(
        np.asarray(logits_live), np.asarray(logits_merged), atol=5e-2, rtol=5e-2
    )


def test_mfu_numeric_path_peak_selection_and_dated_cost_table() -> None:
    """MFU must pick 197 BF16 TFLOPs for BF16/W8A16 and 393 INT8 TOPS for W8A8 on v5e (918/1836 on v6e)."""
    cfg = MODEL_PRESETS["tiny-qwen2"]

    res_bf16 = compute_mfu_and_cost(
        cfg=cfg,
        tokens_per_sec_per_chip=4800.0,
        total_wall_time_s=60.0,
        total_tokens_processed=15360,
        device_kind="TPU v5 lite",
        precision="int8",
        act_quant=False,
    )
    res_w8a8 = compute_mfu_and_cost(
        cfg=cfg,
        tokens_per_sec_per_chip=4800.0,
        total_wall_time_s=60.0,
        total_tokens_processed=15360,
        device_kind="TPU v5 lite",
        precision="int8",
        act_quant=True,
    )
    assert res_bf16["peak_tflops"] == 197.0
    assert res_bf16["peak_unit"] == "BF16 TFLOPs"
    assert res_w8a8["peak_tflops"] == 393.0
    assert res_w8a8["peak_unit"] == "INT8 TOPS"
    assert res_w8a8["pricing_last_checked"] == TPU_PRICING_LAST_CHECKED

    res_v6e_w8a8 = compute_mfu_and_cost(
        cfg=cfg,
        tokens_per_sec_per_chip=9600.0,
        total_wall_time_s=60.0,
        total_tokens_processed=30720,
        device_kind="TPU v6e",
        precision="int8",
        act_quant=True,
    )
    assert res_v6e_w8a8["peak_tflops"] == 1836.0
    assert res_v6e_w8a8["peak_unit"] == "INT8 TOPS"

