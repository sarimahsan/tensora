"""Phase 2 unit and integration tests: LoRA injection, sequence packing, training step, and compile accounting."""

from __future__ import annotations

import json
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tensora.data.packer import (
    PackedBatch,
    TokenizedExample,
    create_packed_batches,
    pack_examples_into_rows,
)
from tensora.lora.export import export_peft_adapter, load_peft_adapter
from tensora.lora.inject import (
    LoRAConfig,
    count_lora_parameters,
    inject_lora,
    merge_lora_weights,
)
from tensora.lora.layer import LoRAParam
from tensora.model.config import MODEL_PRESETS
from tensora.model.decoder import CausalLM
from tensora.train.loss import compute_masked_cross_entropy
from tensora.train.trainer import Trainer, TrainingConfig


def test_lora_initial_output_matches_base() -> None:
    """Because LoRA B is initialized to zeros, initial output must equal base model output."""
    cfg = MODEL_PRESETS["tiny-qwen2"]
    model = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(10))

    input_ids = jnp.asarray([[1, 10, 20, 30, 40]], dtype=jnp.int32)
    base_logits, _ = model(input_ids)

    lora_cfg = LoRAConfig(r=8, lora_alpha=16.0, target_modules=["q_proj", "v_proj"])
    inject_lora(model, lora_cfg, rngs=nnx.Rngs(42))

    lora_logits, _ = model(input_ids)

    np.testing.assert_allclose(
        np.asarray(base_logits),
        np.asarray(lora_logits),
        atol=1e-6,
    )


def test_lora_parameter_partitioning() -> None:
    """LoRA parameters must be only a small fraction of the total model parameter count."""
    cfg = MODEL_PRESETS["tiny-qwen2"]
    model = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(0))

    counts_before = count_lora_parameters(model)
    assert counts_before["trainable_params"] == 0

    lora_cfg = LoRAConfig(r=4, target_modules=["q_proj", "v_proj"])
    inject_lora(model, lora_cfg)

    counts_after = count_lora_parameters(model)
    assert counts_after["trainable_params"] > 0
    assert counts_after["trainable_percent"] < 10.0


def test_sequence_packer_and_masks() -> None:
    """Packer must assign correct segment IDs, prompt masks (-100), and fixed row lengths."""
    examples = [
        TokenizedExample(prompt_ids=[1, 2], completion_ids=[3, 4]),
        TokenizedExample(prompt_ids=[5], completion_ids=[6, 7, 8]),
    ]
    max_seq_len = 16
    rows = pack_examples_into_rows(examples, max_seq_len=max_seq_len, pad_token_id=0)

    assert len(rows) == 1
    inputs, labels, segments, mask = rows[0]

    assert inputs.shape == (max_seq_len,)
    assert labels.shape == (max_seq_len,)
    assert segments.shape == (max_seq_len,)
    assert mask.shape == (max_seq_len,)

    # Segment 1 tokens: [1, 2, 3, 4] -> indices 0..3
    np.testing.assert_array_equal(segments[:4], [1, 1, 1, 1])
    # Segment 2 tokens: [5, 6, 7, 8] -> indices 4..7
    np.testing.assert_array_equal(segments[4:8], [2, 2, 2, 2])
    # Padding tokens: indices 8..15
    np.testing.assert_array_equal(segments[8:], [0] * 8)

    # Prompt tokens must have mask 0.0, completion tokens must have mask 1.0
    # Segment 1: prompt=[1,2] -> index 0 predicts token 2 (prompt, mask 0); index 1 predicts 3 (completion, mask 1);
    # index 2 predicts 4 (completion, mask 1); index 3 is boundary (mask 0)
    assert mask[0] == 0.0
    assert mask[1] == 1.0
    assert mask[2] == 1.0
    assert mask[3] == 0.0  # boundary token


def test_lora_training_step_reduces_loss() -> None:
    """Trainer must successfully decrease cross-entropy loss over multiple steps."""
    cfg = MODEL_PRESETS["tiny-qwen2"]
    model = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(21))

    lora_cfg = LoRAConfig(r=8, lora_alpha=16.0, target_modules=["q_proj", "v_proj"])
    inject_lora(model, lora_cfg, rngs=nnx.Rngs(33))

    examples = [
        TokenizedExample(prompt_ids=[10, 20], completion_ids=[30, 40, 50]),
        TokenizedExample(prompt_ids=[15, 25], completion_ids=[35, 45]),
    ]
    batches = create_packed_batches(examples, max_seq_len=16, batch_size=1)
    batch = batches[0]

    train_cfg = TrainingConfig(
        learning_rate=5e-3,
        warmup_steps=1,
        total_steps=20,
    )
    trainer = Trainer(model, train_cfg)

    losses = [trainer.train_step(batch) for _ in range(12)]

    assert losses[-1] < losses[0], f"Loss did not decrease: initial={losses[0]}, final={losses[-1]}"


def test_base_weights_remain_frozen() -> None:
    """Base weights W_0 must not change during LoRA training steps."""
    cfg = MODEL_PRESETS["tiny-llama"]
    model = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(1))

    lora_cfg = LoRAConfig(r=4, target_modules=["q_proj"])
    inject_lora(model, lora_cfg)

    # Record initial base kernel of q_proj
    initial_kernel = np.array(model.layers[0].self_attn.q_proj.base_linear.kernel.value)

    examples = [TokenizedExample(prompt_ids=[2, 4], completion_ids=[6, 8])]
    batch = create_packed_batches(examples, max_seq_len=16, batch_size=1)[0]

    trainer = Trainer(model, TrainingConfig(learning_rate=1e-2, total_steps=5))
    trainer.train_step(batch)

    after_kernel = np.array(model.layers[0].self_attn.q_proj.base_linear.kernel.value)
    np.testing.assert_array_equal(initial_kernel, after_kernel)

    # But LoRA parameters must have changed
    lora_b_val = np.array(model.layers[0].self_attn.q_proj.lora_b.value)
    assert not np.allclose(lora_b_val, 0.0), "LoRA B should have updated from zero"


def test_zero_recompilation_assertion() -> None:
    """With constant packed batch shapes, compile_count must remain exactly 1 across 10 steps."""
    cfg = MODEL_PRESETS["tiny-qwen2"]
    model = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(5))

    lora_cfg = LoRAConfig(r=4, target_modules=["q_proj", "v_proj"])
    inject_lora(model, lora_cfg)

    examples = [TokenizedExample(prompt_ids=[1, 2], completion_ids=[3, 4])]
    batch = create_packed_batches(examples, max_seq_len=16, batch_size=1)[0]

    trainer = Trainer(model, TrainingConfig(total_steps=10))

    for _ in range(8):
        trainer.train_step(batch)

    metrics = trainer.get_metrics()
    assert metrics["compile_count"] == 1, (
        f"Expected compile_count == 1, got {metrics['compile_count']}"
    )


def test_peft_export_and_reload_roundtrip(tmp_path: Path) -> None:
    """Exporting LoRA to PEFT and reloading into a fresh model must reproduce identical outputs."""
    cfg = MODEL_PRESETS["tiny-qwen2"]
    model_trained = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(10))

    lora_cfg = LoRAConfig(r=8, lora_alpha=16.0, target_modules=["q_proj", "v_proj"])
    inject_lora(model_trained, lora_cfg)

    # Run a training step to make weights non-trivial
    examples = [TokenizedExample(prompt_ids=[5, 10], completion_ids=[15, 20])]
    batch = create_packed_batches(examples, max_seq_len=16, batch_size=1)[0]
    trainer = Trainer(model_trained, TrainingConfig(learning_rate=1e-2, total_steps=5))
    trainer.train_step(batch)

    # Export to PEFT
    export_peft_adapter(model_trained, lora_cfg, tmp_path / "peft_adapter")
    assert (tmp_path / "peft_adapter" / "adapter_config.json").is_file()
    assert (tmp_path / "peft_adapter" / "adapter_model.safetensors").is_file()

    # Load into fresh base model
    model_fresh = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(10))
    load_peft_adapter(model_fresh, tmp_path / "peft_adapter")

    input_ids = jnp.asarray([[1, 5, 10, 15, 20]], dtype=jnp.int32)
    logits_trained, _ = model_trained(input_ids)
    logits_reloaded, _ = model_fresh(input_ids)

    np.testing.assert_allclose(
        np.asarray(logits_trained),
        np.asarray(logits_reloaded),
        atol=1e-6,
    )


def test_general_dataset_loader_and_trainer_evaluate(tmp_path: Path) -> None:
    """General dataset loader must parse Alpaca, ChatML, and local JSONL; Trainer.evaluate computes loss and perplexity."""
    from tensora.data.dataset import format_example_to_pair, load_finetune_dataset

    # 1. Alpaca format
    alpaca_row = {
        "instruction": "Summarize relativity.",
        "input": "Physics context",
        "output": "Spacetime is dynamic.",
    }
    pair_alpaca = format_example_to_pair(alpaca_row)
    assert pair_alpaca is not None
    assert "### Instruction:\nSummarize relativity." in pair_alpaca[0]
    assert pair_alpaca[1] == "Spacetime is dynamic."

    # 2. ChatML format
    chatml_row = {
        "messages": [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "It is 4."},
        ]
    }
    pair_chatml = format_example_to_pair(chatml_row)
    assert pair_chatml is not None
    assert "<|im_start|>user\nWhat is 2+2?<|im_end|>" in pair_chatml[0]
    assert pair_chatml[1] == "It is 4."

    # 3. Local JSONL file loading
    jsonl_path = tmp_path / "custom_data.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(alpaca_row) + "\n")
        f.write(json.dumps(chatml_row) + "\n")

    loaded_pairs = load_finetune_dataset(str(jsonl_path), max_samples=10)
    assert len(loaded_pairs) == 2

    # 4. Trainer.evaluate
    cfg = MODEL_PRESETS["tiny-qwen2"]
    model = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(10))
    lora_cfg = LoRAConfig(r=4, lora_alpha=8.0, target_modules=["q_proj"])
    inject_lora(model, lora_cfg)

    batch = PackedBatch(
        input_ids=jnp.ones((1, 16), dtype=jnp.int32),
        labels=jnp.ones((1, 16), dtype=jnp.int32) * 2,
        loss_mask=jnp.ones((1, 16), dtype=jnp.float32),
        segment_ids=jnp.ones((1, 16), dtype=jnp.int32),
    )
    trainer = Trainer(model, TrainingConfig(learning_rate=1e-3, total_steps=5))
    metrics = trainer.evaluate([batch])
    assert "val_loss" in metrics and "perplexity" in metrics
    assert metrics["val_loss"] > 0.0
    assert metrics["perplexity"] >= 1.0


