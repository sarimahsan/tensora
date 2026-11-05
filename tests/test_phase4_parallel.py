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

    np.testing.assert_allclose(loss_single, loss_parallel, atol=1e-6)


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

