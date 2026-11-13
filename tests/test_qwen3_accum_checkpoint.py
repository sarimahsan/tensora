"""Tests for Qwen3 QK-RMSNorm support, lax.scan gradient accumulation, and resumable Trainer checkpoints."""

from __future__ import annotations

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from tensora.cli.diagnostics import estimate_plan
from tensora.data.packer import PackedBatch
from tensora.lora.inject import LoRAConfig, inject_lora
from tensora.model.config import ModelConfig
from tensora.model.decoder import CausalLM
from tensora.model.loader import export_hf_state_dict, load_hf_state_dict
from tensora.train.checkpoint import load_trainer_checkpoint, save_trainer_checkpoint
from tensora.train.trainer import Trainer, TrainingConfig, compute_loss


def _make_batch(seed: int, *, batch_size: int = 1, seq_len: int = 16, vocab: int = 128) -> PackedBatch:
    rng = np.random.default_rng(seed)
    input_ids = rng.integers(1, vocab - 1, size=(batch_size, seq_len), dtype=np.int32)
    labels = rng.integers(1, vocab - 1, size=(batch_size, seq_len), dtype=np.int32)
    seg_ids = np.ones((batch_size, seq_len), dtype=np.int32)
    loss_mask = np.ones((batch_size, seq_len), dtype=np.float32)
    return PackedBatch(
        input_ids=jnp.asarray(input_ids),
        labels=jnp.asarray(labels),
        segment_ids=jnp.asarray(seg_ids),
        loss_mask=jnp.asarray(loss_mask),
    )


def test_qwen3_qk_norm_config_forward_and_hf_roundtrip() -> None:
    """Qwen3 configs auto-enable QK-RMSNorm + custom head_dim and round-trip cleanly through HF state dicts."""
    hf_cfg = {
        "model_type": "qwen3",
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "tie_word_embeddings": False,
        "attention_bias": False,
    }
    cfg = ModelConfig.from_hf_dict(hf_cfg)
    assert cfg.qk_norm is True
    assert cfg.effective_head_dim == 32
    assert cfg.qkv_bias is False

    m1 = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(0))
    assert m1.layers[0].self_attn.q_norm is not None
    assert m1.layers[0].self_attn.k_norm is not None
    assert m1.layers[0].self_attn.q_norm.weight.value.shape == (32,)

    # Set distinct non-unit QK norm weights to verify they actually affect output and roundtrip
    for layer in m1.layers:
        layer.self_attn.q_norm.weight.value = jnp.linspace(0.5, 1.5, 32, dtype=jnp.float32)
        layer.self_attn.k_norm.weight.value = jnp.linspace(1.5, 0.5, 32, dtype=jnp.float32)

    state_dict = export_hf_state_dict(m1, export_dtype="float32")
    assert "model.layers.0.self_attn.q_norm.weight" in state_dict
    assert "model.layers.0.self_attn.k_norm.weight" in state_dict

    m2 = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, empty_init=True, rngs=nnx.Rngs(1))
    load_hf_state_dict(m2, dict(state_dict), precision="bf16", strict=True)

    ids = jnp.asarray([[1, 5, 9, 2]], dtype=jnp.int32)
    logits1, _ = m1(ids)
    logits2, _ = m2(ids)
    np.testing.assert_allclose(np.asarray(logits1), np.asarray(logits2), atol=1e-4, rtol=1e-4)

    plan = estimate_plan(cfg, precision="int8", seq_len=128, num_devices=1, device_kind="TPU v5 lite")
    assert plan["status"].startswith("PASS")


def test_grad_accum_lax_scan_compile_once_and_exact_mean_loss() -> None:
    """`grad_accum_steps > 1` compiles once via lax.scan and computes exact microbatch average loss."""
    cfg = ModelConfig(
        model_type="qwen2",
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    model = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(7))
    inject_lora(model, LoRAConfig(r=4, lora_alpha=8.0, target_modules=["q_proj", "v_proj"]))

    microbatches = [_make_batch(i) for i in range(3)]
    expected_loss = float(np.mean([float(compute_loss(model, b)) for b in microbatches]))

    trainer = Trainer(
        model,
        TrainingConfig(learning_rate=1e-3, warmup_steps=1, total_steps=5, grad_accum_steps=3),
    )
    loss1 = trainer.train_accum_step(microbatches)
    loss2 = trainer.train_accum_step([_make_batch(10 + i) for i in range(3)])

    np.testing.assert_allclose(loss1, expected_loss, atol=1e-5)
    assert np.isfinite(loss2)
    assert trainer.step_count == 2
    assert trainer.compile_count == 1
    trainer.verify_compile_contract(strict=True)


def test_trainer_checkpoint_saves_and_restores_opt_state_exactly(tmp_path) -> None:
    """Resuming from `save_trainer_checkpoint` restores LoRA + AdamW state for exact step continuation."""
    cfg = ModelConfig(
        model_type="qwen2",
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    lora_cfg = LoRAConfig(r=4, lora_alpha=8.0, target_modules=["q_proj", "v_proj"])
    t_cfg = TrainingConfig(learning_rate=1e-3, warmup_steps=2, total_steps=10)

    def _build_trainer() -> Trainer:
        m = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(42))
        inject_lora(m, lora_cfg)
        return Trainer(m, t_cfg)

    batches = [_make_batch(100 + i) for i in range(4)]

    trainer_orig = _build_trainer()
    for b in batches[:3]:
        trainer_orig.train_step(b)

    ckpt_dir = save_trainer_checkpoint(trainer_orig, lora_cfg, tmp_path / "ckpts")
    assert (ckpt_dir / "optimizer_state.safetensors").is_file()

    # Continue original trainer for step 4
    loss_step4_orig = trainer_orig.train_step(batches[3])

    # Resume a brand-new Trainer from step_3 checkpoint and run step 4
    trainer_resumed = _build_trainer()
    _, resumed_step = load_trainer_checkpoint(trainer_resumed, ckpt_dir)
    assert resumed_step == 3
    assert trainer_resumed.step_count == 3

    loss_step4_resumed = trainer_resumed.train_step(batches[3])
    np.testing.assert_allclose(loss_step4_resumed, loss_step4_orig, atol=1e-6, rtol=1e-6)
    assert trainer_resumed.step_count == 4

