"""Multi-accelerator TPU Parallel Trainer with FSDP/DP, frozen-state split, and compile-once contract."""

from __future__ import annotations

from functools import partial
from typing import Any, Callable, Literal, Sequence

from flax import nnx
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import jax.numpy as jnp
import optax

from tensora.data.packer import PackedBatch
from tensora.lora.layer import LoRAParam
from tensora.model.decoder import CausalLM
from tensora.parallel.sharding import (
    replicate_packed_batch,
    shard_model_params,
    shard_packed_batch,
)
from tensora.train.trainer import DEFAULT_DECODE_BUCKETS, Trainer, TrainingConfig, compute_loss


def _mesh_ctx(mesh: Mesh) -> Any:
    """Use `jax.set_mesh(mesh)` on JAX >=0.8 (avoids DeprecationWarning), else `with mesh:`."""
    if hasattr(jax, "set_mesh"):
        return jax.set_mesh(mesh)
    return mesh


class ParallelTrainer(Trainer):
    """Multi-device TPU trainer executing over a JAX `Mesh` with zero-recompilation guarantees.

    Inherits the frozen/trainable `nnx.split` + `donate_argnums=(0, 2)` JIT architecture,
    `lax.scan` microbatch gradient accumulation, validation loss/perplexity, and bucketed
    decode contract from `Trainer`, while pinning output shardings (`out_shardings`) and
    per-layer activation shardings (`P(data_axis, None, None)`) for low-RAM 8-chip SPMD
    compilation.
    """

    def __init__(
        self,
        model: CausalLM,
        mesh: Mesh,
        config: TrainingConfig | None = None,
        *,
        strategy: Literal["replicated", "fsdp"] = "replicated",
        data_axis: str = "data",
        decode_buckets: Sequence[int] = DEFAULT_DECODE_BUCKETS,
    ) -> None:
        self.mesh = mesh
        self.strategy = strategy
        self.data_axis = data_axis
        self.tokens_per_step: list[int] = []

        # 1. Shard model parameters across the mesh BEFORE splitting frozen vs LoRA state
        with _mesh_ctx(self.mesh):
            shard_model_params(model, self.mesh, strategy=strategy, axis_name=data_axis)
            super().__init__(model, config, decode_buckets=decode_buckets)
            self.sync_sharding()

        # 2. Override train JIT steps with explicit `out_shardings=(P(), P(), P())` so GSPMD
        # does not have to search output sharding layouts across 8 chips.
        replicated = NamedSharding(self.mesh, P())
        graphdef = self._graphdef
        accum_k = float(self.grad_accum_steps)

        @partial(
            jax.jit,
            donate_argnums=(0, 2),
            out_shardings=(replicated, replicated, replicated),
        )
        def _parallel_train_step(
            lora_params: nnx.State,
            frozen_state: nnx.State,
            opt_state: Any,
            batch: PackedBatch,
        ) -> tuple[jax.Array, nnx.State, Any]:
            self.compile_count += 1

            def _loss_fn(ls: nnx.State) -> jax.Array:
                model_view = nnx.merge(graphdef, ls, frozen_state)
                return compute_loss(model_view, batch, use_chunked_loss=True)

            loss, grads = jax.value_and_grad(_loss_fn)(lora_params)
            updates, new_opt_state = self.tx.update(grads, opt_state, lora_params)
            new_lora_params = optax.apply_updates(lora_params, updates)
            return loss, new_lora_params, new_opt_state

        @partial(
            jax.jit,
            donate_argnums=(0, 2),
            out_shardings=(replicated, replicated, replicated),
        )
        def _parallel_train_accum_step(
            lora_params: nnx.State,
            frozen_state: nnx.State,
            opt_state: Any,
            stacked_batch: PackedBatch,
        ) -> tuple[jax.Array, nnx.State, Any]:
            self.compile_count += 1

            def _micro_loss(ls: nnx.State, mb: PackedBatch) -> jax.Array:
                model_view = nnx.merge(graphdef, ls, frozen_state)
                return compute_loss(model_view, mb, use_chunked_loss=True)

            micro_val_grad = jax.value_and_grad(_micro_loss)
            init_loss = jnp.asarray(0.0, dtype=jnp.float32)
            init_grads = jax.tree_util.tree_map(jnp.zeros_like, lora_params)

            def _scan_body(
                carry: tuple[jax.Array, nnx.State],
                microbatch: PackedBatch,
            ) -> tuple[tuple[jax.Array, nnx.State], None]:
                loss_acc, grad_acc = carry
                mb_loss, mb_grads = micro_val_grad(lora_params, microbatch)
                new_loss = loss_acc + mb_loss
                new_grads = jax.tree_util.tree_map(lambda a, b: a + b, grad_acc, mb_grads)
                return (new_loss, new_grads), None

            (total_loss, total_grads), _ = jax.lax.scan(
                _scan_body, (init_loss, init_grads), stacked_batch
            )
            mean_loss = total_loss / accum_k
            mean_grads = jax.tree_util.tree_map(lambda g: g / accum_k, total_grads)
            updates, new_opt_state = self.tx.update(mean_grads, opt_state, lora_params)
            new_lora_params = optax.apply_updates(lora_params, updates)
            return mean_loss, new_lora_params, new_opt_state

        self._jitted_step = _parallel_train_step
        self._jitted_accum_step = _parallel_train_accum_step

    def sync_sharding(self) -> None:
        """Ensure trainable LoRA params and Optax optimizer state are replicated on `self.mesh`."""
        replicated = NamedSharding(self.mesh, P())
        with _mesh_ctx(self.mesh):
            _, lora_state, _ = nnx.split(self.model, LoRAParam, ...)
            lora_state = jax.tree_util.tree_map(
                lambda x: jax.device_put(x, replicated) if isinstance(x, jax.Array) else x,
                lora_state,
            )
            nnx.update(self.model, lora_state)
            self.opt_state = jax.tree_util.tree_map(
                lambda x: jax.device_put(x, replicated) if isinstance(x, jax.Array) else x,
                self.opt_state,
            )

    def _run_jitted_update(self, step_fn: Callable[..., Any], batch_arg: Any) -> float:
        with _mesh_ctx(self.mesh):
            return super()._run_jitted_update(step_fn, batch_arg)

    def train_step(self, batch: PackedBatch | Sequence[PackedBatch]) -> float:
        """Run a single parallel optimizer step distributed across all mesh accelerators."""
        if isinstance(batch, (list, tuple)) and not isinstance(batch, PackedBatch):
            return self.train_accum_step(batch)
        if self.grad_accum_steps > 1:
            return self.train_accum_step([batch])

        total_tokens = batch.batch_size * batch.seq_len
        self.tokens_per_step.append(total_tokens)
        sharded_batch = shard_packed_batch(batch, self.mesh, axis_name=self.data_axis)
        return self._run_jitted_update(self._jitted_step, sharded_batch)

    def train_accum_step(self, microbatches: Sequence[PackedBatch]) -> float:
        """Run a parallel gradient-accumulated step across `grad_accum_steps` microbatches via lax.scan."""
        if len(microbatches) != self.grad_accum_steps:
            raise ValueError(
                f"Expected {self.grad_accum_steps} microbatches for grad_accum_steps, "
                f"got {len(microbatches)}"
            )
        if self.grad_accum_steps == 1:
            return self.train_step(microbatches[0])

        total_tokens = sum(mb.batch_size * mb.seq_len for mb in microbatches)
        self.tokens_per_step.append(total_tokens)

        accum_sharding = NamedSharding(self.mesh, P(None, self.data_axis, None))
        stacked_batch = jax.tree_util.tree_map(
            lambda *xs: jax.device_put(jnp.stack(xs, axis=0), accum_sharding),
            *microbatches,
        )
        return self._run_jitted_update(self._jitted_accum_step, stacked_batch)

    def evaluate(self, eval_batches: Sequence[PackedBatch]) -> dict[str, float]:
        """Evaluate validation loss/perplexity across the mesh using replicated eval batches."""
        if not eval_batches:
            return {"val_loss": 0.0, "perplexity": 1.0}
        rep_batches = [replicate_packed_batch(b, self.mesh) for b in eval_batches]
        with _mesh_ctx(self.mesh):
            return super().evaluate(rep_batches)

    def decode_next_token(self, padded_ids: jax.Array, last_pos: jax.Array) -> jax.Array:
        """Predict next token on a bucket-padded input buffer replicated across `self.mesh`."""
        replicated = NamedSharding(self.mesh, P())
        rep_ids = jax.device_put(padded_ids, replicated)
        rep_pos = jax.device_put(last_pos, replicated)
        with _mesh_ctx(self.mesh):
            return super().decode_next_token(rep_ids, rep_pos)

    def get_metrics(self) -> dict[str, Any]:
        """Return compilation count, steady step time, total/per-chip throughput, and learning rate."""
        base = super().get_metrics()
        num_devices = len(self.mesh.devices.reshape(-1))
        avg_step_time = base["avg_steady_step_time_s"]

        steady_tokens = (
            self.tokens_per_step[1:] if len(self.tokens_per_step) > 1 else self.tokens_per_step
        )
        avg_tokens = float(sum(steady_tokens) / len(steady_tokens)) if steady_tokens else 0.0

        total_throughput = (avg_tokens / avg_step_time) if avg_step_time > 0 else 0.0
        per_chip_throughput = total_throughput / num_devices if num_devices > 0 else 0.0

        base.update(
            {
                "num_devices": num_devices,
                "strategy": self.strategy,
                "tokens_per_sec_total": total_throughput,
                "tokens_per_sec_per_chip": per_chip_throughput,
            }
        )
        return base


__all__ = ["ParallelTrainer"]
