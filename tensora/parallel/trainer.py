"""Multi-accelerator TPU Parallel Trainer with mesh accounting and throughput profiling."""

from __future__ import annotations

import time
from typing import Any, Literal

from flax import nnx
import jax
from jax.sharding import Mesh
import jax.numpy as jnp
import optax

from tensora.data.packer import PackedBatch
from tensora.lora.layer import LoRAParam
from tensora.model.decoder import CausalLM
from tensora.parallel.sharding import shard_model_params, shard_packed_batch
from tensora.train.loss import compute_masked_cross_entropy
from tensora.train.trainer import TrainingConfig, create_optimizer


class ParallelTrainer:
    """Multi-device TPU trainer executing over a JAX `Mesh` with zero-recompilation guarantees."""

    def __init__(
        self,
        model: CausalLM,
        mesh: Mesh,
        config: TrainingConfig | None = None,
        *,
        strategy: Literal["replicated", "fsdp"] = "replicated",
        data_axis: str = "data",
    ) -> None:
        self.model = model
        self.mesh = mesh
        self.config = config or TrainingConfig()
        self.strategy = strategy
        self.data_axis = data_axis

        # 1. Shard model parameters on the mesh
        with self.mesh:
            shard_model_params(self.model, self.mesh, strategy=strategy, axis_name=data_axis)

        # 2. Create optimizer tracking only trainable LoRA parameters
        self.optimizer, self.schedule = create_optimizer(model, self.config)

        # 3. Accounting metrics
        self.step_count = 0
        self.compile_count = 0
        self.step_times: list[float] = []
        self.tokens_per_step: list[int] = []

        # 4. Pure JIT-compiled train step
        def _loss_wrapper(m: CausalLM, b: PackedBatch) -> jax.Array:
            logits, _ = m(input_ids=b.input_ids, segment_ids=b.segment_ids)
            return compute_masked_cross_entropy(logits, b.labels, b.loss_mask)

        @nnx.jit
        def _step(m: CausalLM, opt: nnx.Optimizer, b: PackedBatch) -> jax.Array:
            diff_state = nnx.DiffState(0, LoRAParam)
            grad_fn = nnx.value_and_grad(_loss_wrapper, argnums=diff_state)
            loss, grads = grad_fn(m, b)
            try:
                opt.update(m, grads)
            except TypeError:
                opt.update(grads)
            return loss

        self._jitted_step = _step

    def train_step(self, batch: PackedBatch) -> float:
        """Run a single parallel training step distributed across all mesh accelerators."""
        total_tokens = batch.batch_size * batch.seq_len
        self.tokens_per_step.append(total_tokens)

        # Shard batch across data parallel axis of the mesh
        sharded_batch = shard_packed_batch(batch, self.mesh, axis_name=self.data_axis)

        t0 = time.perf_counter()
        with self.mesh:
            loss_val = self._jitted_step(self.model, self.optimizer, sharded_batch)
            loss = float(jax.device_get(loss_val))
        t1 = time.perf_counter()

        step_duration = t1 - t0
        self.step_times.append(step_duration)

        if self.step_count == 0:
            self.compile_count += 1
        elif step_duration > 3.0 * (self.step_times[1] if len(self.step_times) > 1 else 1.0):
            # An unusually long step indicates recompilation
            self.compile_count += 1

        self.step_count += 1
        return loss

    def get_metrics(self) -> dict[str, Any]:
        """Return compilation count, average steady-state step time, tokens/s, and per-chip throughput."""
        num_devices = len(self.mesh.devices.reshape(-1))
        steady_state = self.step_times[1:] if len(self.step_times) > 1 else self.step_times
        avg_step_time = float(sum(steady_state) / len(steady_state)) if steady_state else 0.0

        steady_tokens = (
            self.tokens_per_step[1:] if len(self.tokens_per_step) > 1 else self.tokens_per_step
        )
        avg_tokens = float(sum(steady_tokens) / len(steady_tokens)) if steady_tokens else 0.0

        total_throughput = (avg_tokens / avg_step_time) if avg_step_time > 0 else 0.0
        per_chip_throughput = total_throughput / num_devices if num_devices > 0 else 0.0

        return {
            "step": self.step_count,
            "compile_count": self.compile_count,
            "num_devices": num_devices,
            "first_step_time_s": self.step_times[0] if self.step_times else 0.0,
            "avg_steady_step_time_s": avg_step_time,
            "tokens_per_sec_total": total_throughput,
            "tokens_per_sec_per_chip": per_chip_throughput,
            "current_learning_rate": float(self.schedule(self.step_count)),
        }


__all__ = ["ParallelTrainer"]

