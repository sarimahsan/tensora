"""Phase 4 tests: Multi-device Mesh, batch & model sharding, FSDP, and ParallelTrainer."""

from __future__ import annotations

from flax import nnx
import jax
from jax.sharding import NamedSharding, PartitionSpec as P
import jax.numpy as jnp
import numpy as np
import pytest

from tensora.data.packer import TokenizedExample, create_packed_batches
from tensora.lora.inject import LoRAConfig, inject_lora
from tensora.model.config import MODEL_PRESETS
from tensora.model.decoder import CausalLM
from tensora.parallel.mesh import create_device_mesh, get_available_devices
from tensora.parallel.sharding import shard_model_params, shard_packed_batch
from tensora.parallel.trainer import ParallelTrainer
from tensora.train.trainer import Trainer, TrainingConfig


def test_device_mesh_creation() -> None:
    """Device mesh must match available accelerators and expose named axes."""
    devices = get_available_devices()
    assert len(devices) >= 1

    mesh = create_device_mesh(axis_names=("data",))
    assert mesh.axis_names == ("data",)
    assert len(mesh.devices.reshape(-1)) == len(devices)


def test_shard_packed_batch() -> None:
    """PackedBatch arrays must be partitioned along batch dimension according to mesh."""
    mesh = create_device_mesh()

    examples = [
        TokenizedExample(prompt_ids=[1, 2], completion_ids=[3, 4]),
        TokenizedExample(prompt_ids=[5, 6], completion_ids=[7, 8]),
    ]
    # Ensure batch_size is divisible by number of devices (or padded)
    batch_size = max(2, len(mesh.devices.reshape(-1)))
    batches = create_packed_batches(examples, max_seq_len=16, batch_size=batch_size)
    batch = batches[0]

    sharded = shard_packed_batch(batch, mesh, axis_name="data")

    assert sharded.input_ids.shape == (batch_size, 16)
    assert isinstance(sharded.input_ids.sharding, NamedSharding)
    assert sharded.input_ids.sharding.spec == P("data", None)
    assert sharded.labels.sharding.spec == P("data", None)
    assert sharded.segment_ids.sharding.spec == P("data", None)
    assert sharded.loss_mask.sharding.spec == P("data", None)


def test_replicated_parallel_loss_parity_vs_single_device() -> None:
    """A parallel step on replicated model must yield identical loss to a standard Trainer."""
    cfg = MODEL_PRESETS["tiny-qwen2"]
    mesh = create_device_mesh()

    # Model 1 for single-device trainer
    model_single = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(10))
    lora_cfg = LoRAConfig(r=4, lora_alpha=8.0, target_modules=["q_proj", "v_proj"])
    inject_lora(model_single, lora_cfg, rngs=nnx.Rngs(42))

    # Model 2 for parallel trainer with identical weights
    model_parallel = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(10))
    inject_lora(model_parallel, lora_cfg, rngs=nnx.Rngs(42))

    examples = [TokenizedExample(prompt_ids=[1, 2], completion_ids=[3, 4])]
    batch_size = max(1, len(mesh.devices.reshape(-1)))
    batch = create_packed_batches(examples, max_seq_len=16, batch_size=batch_size)[0]

    trainer_single = Trainer(model_single, TrainingConfig(learning_rate=1e-3, total_steps=5))
    trainer_parallel = ParallelTrainer(
        model_parallel, mesh, TrainingConfig(learning_rate=1e-3, total_steps=5), strategy="replicated"
    )

    loss_single = trainer_single.train_step(batch)
    loss_parallel = trainer_parallel.train_step(batch)

    np.testing.assert_allclose(loss_single, loss_parallel, atol=1e-4)


def test_fsdp_weight_sharding() -> None:
    """FSDP strategy must partition linear base weights across the mesh axis."""
    cfg = MODEL_PRESETS["tiny-llama"]
    mesh = create_device_mesh(axis_names=("data",))

    model = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(1))
    lora_cfg = LoRAConfig(r=4, target_modules=["q_proj", "v_proj"])
    inject_lora(model, lora_cfg)

    shard_model_params(model, mesh, strategy="fsdp", axis_name="data")

    # Base linear weight must be sharded across ("data", None)
    q_proj = model.layers[0].self_attn.q_proj
    assert isinstance(q_proj.base_linear.kernel.value.sharding, NamedSharding)
    assert q_proj.base_linear.kernel.value.sharding.spec == P("data", None)

    # LoRA parameters remain replicated for fast all-gather
    assert q_proj.lora_a.value.sharding.spec == P()
    assert q_proj.lora_b.value.sharding.spec == P()


def test_parallel_trainer_convergence_and_zero_recompilations() -> None:
    """ParallelTrainer must decrease loss and maintain compile_count == 1 across multiple steps."""
    cfg = MODEL_PRESETS["tiny-qwen2"]
    mesh = create_device_mesh()

    model = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(25))
    lora_cfg = LoRAConfig(r=4, lora_alpha=8.0, target_modules=["q_proj", "v_proj"])
    inject_lora(model, lora_cfg, rngs=nnx.Rngs(99))

    examples = [
        TokenizedExample(prompt_ids=[5, 10], completion_ids=[15, 20]),
        TokenizedExample(prompt_ids=[7, 14], completion_ids=[21, 28]),
    ]
    batch_size = max(2, len(mesh.devices.reshape(-1)))
    batches = create_packed_batches(examples, max_seq_len=16, batch_size=batch_size)
    batch = batches[0]

    trainer = ParallelTrainer(
        model, mesh, TrainingConfig(learning_rate=5e-3, warmup_steps=1, total_steps=10)
    )

    losses = [trainer.train_step(batch) for _ in range(6)]

    # Loss must decrease
    assert losses[-1] < losses[0], f"Loss did not decrease: {losses}"

    # Compile count must stay at exactly 1
    metrics = trainer.get_metrics()
    assert metrics["compile_count"] == 1, (
        f"Expected 1 compilation, got {metrics['compile_count']}"
    )
    assert metrics["tokens_per_sec_total"] > 0
    assert metrics["tokens_per_sec_per_chip"] > 0


def test_fsdp_int8_qwen3_sharding_and_grad_accum_eval_contract() -> None:
    """FSDP sharding must handle INT8 QuantizedLinear + Qwen3 qk_norm, grad_accum, and eval."""
    from tensora.model.config import ModelConfig
    from tensora.quant.int8 import quantize_lora_model_int8

    cfg = ModelConfig(
        model_type="qwen3",
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        qk_norm=True,
        qkv_bias=False,
        o_bias=False,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    mesh = create_device_mesh(axis_names=("data",))
    model = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(7))
    lora_cfg = LoRAConfig(r=4, lora_alpha=8.0, target_modules=["q_proj", "v_proj"])
    inject_lora(model, lora_cfg, rngs=nnx.Rngs(11))
    quantize_lora_model_int8(model, quantize_all_linear=True, compute_dtype=jnp.float32)

    trainer = ParallelTrainer(
        model,
        mesh,
        TrainingConfig(learning_rate=2e-3, warmup_steps=1, total_steps=6, grad_accum_steps=2),
        strategy="fsdp",
    )

    # Verify INT8 qweight is FSDP-sharded and Qwen3 q_norm is placed on mesh
    q_proj = model.layers[0].self_attn.q_proj
    assert isinstance(q_proj.base_linear.qweight.value.sharding, NamedSharding)
    assert q_proj.base_linear.qweight.value.sharding.spec == P("data", None)
    assert isinstance(model.layers[0].self_attn.q_norm.weight.value.sharding, NamedSharding)
    assert model.layers[0].self_attn.q_norm.weight.value.sharding.mesh == mesh

    examples = [
        TokenizedExample(prompt_ids=[1, 2, 3], completion_ids=[4, 5, 6]),
        TokenizedExample(prompt_ids=[7, 8, 9], completion_ids=[10, 11, 12]),
    ]
    batch_size = max(2, len(mesh.devices.reshape(-1)))
    batch = create_packed_batches(examples, max_seq_len=16, batch_size=batch_size)[0]
    eval_batch = create_packed_batches(examples, max_seq_len=16, batch_size=1)[0]

    loss_1 = trainer.train_accum_step([batch, batch])
    loss_2 = trainer.train_accum_step([batch, batch])
    val_stats = trainer.evaluate([eval_batch])

    assert loss_2 < loss_1
    assert val_stats["val_loss"] > 0.0
    contract = trainer.verify_compile_contract(strict=True)
    assert contract["train_compiles"] == 1
    assert contract["eval_compiles"] == 1


def test_scanned_layers_exact_loss_and_grad_parity() -> None:
    """`use_scanned_layers=True` via lax.scan must match unrolled forward_hidden + backward."""
    from tensora.data.packer import PackedBatch
    from tensora.lora.layer import LoRAParam
    from tensora.train.trainer import compute_loss

    cfg = MODEL_PRESETS["tiny-qwen2"]
    m_unrolled = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, gradient_checkpointing=True, rngs=nnx.Rngs(3))
    m_scanned = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, gradient_checkpointing=True, rngs=nnx.Rngs(3))
    lora_cfg = LoRAConfig(r=4, lora_alpha=8.0, target_modules=["q_proj", "v_proj"])
    inject_lora(m_unrolled, lora_cfg, rngs=nnx.Rngs(9))
    inject_lora(m_scanned, lora_cfg, rngs=nnx.Rngs(9))
    m_scanned.use_scanned_layers = True  # type: ignore[attr-defined]

    batch = PackedBatch(
        input_ids=jnp.asarray([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=jnp.int32),
        labels=jnp.asarray([[-100, -100, 3, 4, 5, 6, 7, 8]], dtype=jnp.int32),
        segment_ids=jnp.ones((1, 8), dtype=jnp.int32),
        loss_mask=jnp.asarray([[0, 0, 1, 1, 1, 1, 1, 1]], dtype=jnp.float32),
    )

    g1, l1, f1 = nnx.split(m_unrolled, LoRAParam, ...)
    g2, l2, f2 = nnx.split(m_scanned, LoRAParam, ...)
    loss_1, grads_1 = jax.value_and_grad(lambda ls: compute_loss(nnx.merge(g1, ls, f1), batch))(l1)
    loss_2, grads_2 = jax.value_and_grad(lambda ls: compute_loss(nnx.merge(g2, ls, f2), batch))(l2)

    np.testing.assert_allclose(float(loss_1), float(loss_2), atol=1e-5)
    for ga, gb in zip(jax.tree_util.tree_leaves(grads_1), jax.tree_util.tree_leaves(grads_2)):
        np.testing.assert_allclose(np.asarray(ga), np.asarray(gb), atol=1e-5)



