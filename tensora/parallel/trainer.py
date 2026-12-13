"""Multi-accelerator TPU Parallel Trainer with pmap Data Parallelism, FSDP, and compile-once contract."""

from __future__ import annotations

from functools import partial
import time
from typing import Any, Callable, Literal, Sequence

from flax import nnx
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import jax.numpy as jnp
import numpy as np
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


def _replicate_for_pmap(tree: Any, devices: list[Any]) -> Any:
    """Replicate every JAX array leaf across `devices` with native `PmapSharding` (0 Step-2 recompile)."""
    n = len(devices)
    pmap_mesh = Mesh(devices, ("_pmap",))
    fallback_sharding = NamedSharding(pmap_mesh, P("_pmap"))

    def _rep(x: Any) -> Any:
        if isinstance(x, jax.Array):
            # Expand leading axis in host NumPy (zero XLA op dispatch!) and DMA directly to each chip
            arr_np = np.expand_dims(np.asarray(jax.device_get(x)), axis=0)
            per_dev = [jax.device_put(arr_np, d) for d in devices]
            target_shape = (n, *x.shape)
            try:
                sharding: Any = jax.sharding.PmapSharding.default(target_shape, devices=devices)
            except Exception:
                sharding = fallback_sharding
            out = jax.make_array_from_single_device_arrays(target_shape, sharding, per_dev)
            if hasattr(x, "delete"):
                try:
                    x.delete()
                except Exception:
                    pass
            return out
        return x

    return jax.tree_util.tree_map(_rep, tree)


def _unreplicate_from_pmap(tree: Any) -> Any:
    """Extract single-device (chip 0) array from every replicated pmap array leaf."""
    def _first(x: Any) -> Any:
        if isinstance(x, jax.Array):
            if getattr(x, "addressable_shards", None):
                return jnp.squeeze(x.addressable_shards[0].data, axis=0)
            return x[0]
        return x

    return jax.tree_util.tree_map(_first, tree)


class ParallelTrainer(Trainer):
    """Multi-device TPU trainer executing over a JAX `Mesh` with zero-recompilation guarantees.

    - `strategy="replicated"` (multi-chip Data Parallelism): uses `jax.pmap` with
      `jax.lax.pmean(grads)` so XLA compiles a single-chip graph (~90-115s on 3B/7B)
      without global GSPMD partitioner blowup across 28-36 unrolled layers.
    - `strategy="fsdp"`: uses GSPMD `jax.jit` with FSDP-sharded base weights (`P("data", None)`),
      per-layer activation sharding constraints, and explicit `out_shardings`.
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
        self._devices = list(mesh.devices.reshape(-1))
        self._num_devices = len(self._devices)
        self._use_pmap = (strategy == "replicated") and (self._num_devices > 1)
        if self._num_devices > 1:
            # Compile 1 scanned DecoderLayer via jax.lax.scan instead of unrolling 28-36 layers,
            # slashing XLA C++ compiler Host RAM by ~20x and compile time from minutes to ~15s.
            model.use_scanned_layers = True  # type: ignore[attr-defined]

        if self._use_pmap:
            # Clear mesh activation-sharding tag so pmap compiles a pure single-chip graph
            model._sharding_mesh = None  # type: ignore[attr-defined]
            super().__init__(model, config, decode_buckets=decode_buckets)
            self._init_pmap_state_and_fns()
        else:
            with _mesh_ctx(self.mesh):
                shard_model_params(model, self.mesh, strategy=strategy, axis_name=data_axis)
                super().__init__(model, config, decode_buckets=decode_buckets)
                self.sync_sharding()
            self._init_spmd_fns()

    def _init_pmap_state_and_fns(self) -> None:
        """Replicate frozen/LoRA/opt states across devices and build pmap train steps."""
        _, lora_state, frozen_state = nnx.split(self.model, LoRAParam, ...)
        self._pmap_lora_state = _replicate_for_pmap(lora_state, self._devices)
        self._pmap_frozen_state = _replicate_for_pmap(frozen_state, self._devices)
        self._pmap_opt_state = _replicate_for_pmap(self.opt_state, self._devices)
        import gc as _gc

        _gc.collect()

        graphdef = self._graphdef
        axis_name = self.data_axis
        accum_k = float(self.grad_accum_steps)

        @partial(jax.pmap, axis_name=axis_name, devices=self._devices, donate_argnums=(0, 2))
        def _pmap_train_step(
            lora_params: nnx.State,
            frozen_st: nnx.State,
            opt_st: Any,
            batch: PackedBatch,
        ) -> tuple[jax.Array, nnx.State, Any]:
            self.compile_count += 1

            def _loss_fn(ls: nnx.State) -> jax.Array:
                model_view = nnx.merge(graphdef, ls, frozen_st)
                return compute_loss(model_view, batch, use_chunked_loss=True)

            loss, grads = jax.value_and_grad(_loss_fn)(lora_params)
            loss = jax.lax.pmean(loss, axis_name=axis_name)
            grads = jax.lax.pmean(grads, axis_name=axis_name)
            updates, new_opt_state = self.tx.update(grads, opt_st, lora_params)
            new_lora_params = optax.apply_updates(lora_params, updates)
            return loss, new_lora_params, new_opt_state

        @partial(jax.pmap, axis_name=axis_name, devices=self._devices, donate_argnums=(0, 2))
        def _pmap_train_accum_step(
            lora_params: nnx.State,
            frozen_st: nnx.State,
            opt_st: Any,
            stacked_batch: PackedBatch,
        ) -> tuple[jax.Array, nnx.State, Any]:
            self.compile_count += 1

            def _micro_loss(ls: nnx.State, mb: PackedBatch) -> jax.Array:
                model_view = nnx.merge(graphdef, ls, frozen_st)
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
            mean_loss = jax.lax.pmean(total_loss / accum_k, axis_name=axis_name)
            mean_grads = jax.lax.pmean(
                jax.tree_util.tree_map(lambda g: g / accum_k, total_grads),
                axis_name=axis_name,
            )
            updates, new_opt_state = self.tx.update(mean_grads, opt_st, lora_params)
            new_lora_params = optax.apply_updates(lora_params, updates)
            return mean_loss, new_lora_params, new_opt_state

        self._jitted_step = _pmap_train_step
        self._jitted_accum_step = _pmap_train_accum_step

    def _init_spmd_fns(self) -> None:
        """Build GSPMD train JIT steps with explicit `out_shardings=(P(), P(), P())`."""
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
        """Ensure trainable LoRA params and Optax optimizer state are properly distributed."""
        if self._use_pmap:
            _, lora_state, _ = nnx.split(self.model, LoRAParam, ...)
            self._pmap_lora_state = _replicate_for_pmap(lora_state, self._devices)
            self._pmap_opt_state = _replicate_for_pmap(self.opt_state, self._devices)
            return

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

    def _sync_pmap_to_model(self) -> None:
        """Copy device-0 LoRA & optimizer state back to `self.model` / `self.opt_state`."""
        if self._use_pmap:
            nnx.update(self.model, _unreplicate_from_pmap(self._pmap_lora_state))
            self.opt_state = _unreplicate_from_pmap(self._pmap_opt_state)

    def _reshape_batch_for_pmap(self, batch: PackedBatch) -> PackedBatch:
        """Reshape `(B, S)` -> `(num_devices, B // num_devices, S)` for pmap."""
        n = self._num_devices
        if batch.batch_size % n != 0:
            raise ValueError(
                f"Batch size {batch.batch_size} must be divisible by num_devices={n}."
            )
        per_dev = batch.batch_size // n
        return jax.tree_util.tree_map(
            lambda x: np.reshape(np.asarray(x), (n, per_dev, *x.shape[1:])),
            batch,
        )

    def _run_jitted_update(self, step_fn: Callable[..., Any], batch_arg: Any) -> float:
        if self._use_pmap:
            t0 = time.perf_counter()
            loss_rep, self._pmap_lora_state, self._pmap_opt_state = step_fn(
                self._pmap_lora_state,
                self._pmap_frozen_state,
                self._pmap_opt_state,
                batch_arg,
            )
            loss = float(jax.device_get(loss_rep[0]))
            t1 = time.perf_counter()
            step_duration = t1 - t0
            self.step_times.append(step_duration)
            if self.step_count == 0:
                self.total_compile_time = step_duration
            self.step_count += 1
            return loss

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

        if self._use_pmap:
            pmap_batch = self._reshape_batch_for_pmap(batch)
            return self._run_jitted_update(self._jitted_step, pmap_batch)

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

        if self._use_pmap:
            per_dev_mbs = [self._reshape_batch_for_pmap(mb) for mb in microbatches]
            # Stack along axis 1 -> shape (num_devices, K, per_dev_batch, seq_len)
            stacked_pmap = jax.tree_util.tree_map(
                lambda *xs: jnp.stack(xs, axis=1), *per_dev_mbs
            )
            return self._run_jitted_update(self._jitted_accum_step, stacked_pmap)

        accum_sharding = NamedSharding(self.mesh, P(None, self.data_axis, None))
        stacked_batch = jax.tree_util.tree_map(
            lambda *xs: jax.device_put(jnp.stack(xs, axis=0), accum_sharding),
            *microbatches,
        )
        return self._run_jitted_update(self._jitted_accum_step, stacked_batch)

    def evaluate(self, eval_batches: Sequence[PackedBatch]) -> dict[str, float]:
        """Evaluate validation loss/perplexity using device-0 (pmap) or replicated mesh batches (FSDP)."""
        if not eval_batches:
            return {"val_loss": 0.0, "perplexity": 1.0}
        if self._use_pmap:
            import math

            lora_0 = _unreplicate_from_pmap(self._pmap_lora_state)
            frozen_0 = _unreplicate_from_pmap(self._pmap_frozen_state)
            dev0 = self._devices[0]
            total_loss = 0.0
            for batch in eval_batches:
                b0 = jax.tree_util.tree_map(lambda x: jax.device_put(x, dev0), batch)
                loss_val = self._jitted_eval(lora_0, frozen_0, b0)
                total_loss += float(jax.device_get(loss_val))
            avg_loss = total_loss / float(len(eval_batches))
            return {"val_loss": avg_loss, "perplexity": float(math.exp(min(avg_loss, 50.0)))}
        rep_batches = [replicate_packed_batch(b, self.mesh) for b in eval_batches]
        with _mesh_ctx(self.mesh):
            return super().evaluate(rep_batches)

    def decode_next_token(self, padded_ids: jax.Array, last_pos: jax.Array) -> jax.Array:
        """Predict next token on a bucket-padded input buffer."""
        if self._use_pmap:
            lora_0 = _unreplicate_from_pmap(self._pmap_lora_state)
            frozen_0 = _unreplicate_from_pmap(self._pmap_frozen_state)
            dev0 = self._devices[0]
            return self._jitted_decode(
                lora_0,
                frozen_0,
                jax.device_put(padded_ids, dev0),
                jax.device_put(last_pos, dev0),
            )
        replicated = NamedSharding(self.mesh, P())
        rep_ids = jax.device_put(padded_ids, replicated)
        rep_pos = jax.device_put(last_pos, replicated)
        with _mesh_ctx(self.mesh):
            return super().decode_next_token(rep_ids, rep_pos)

    def get_metrics(self) -> dict[str, Any]:
        """Return compilation count, steady step time, total/per-chip throughput, and learning rate."""
        base = super().get_metrics()
        num_devices = self._num_devices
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
                "backend": "pmap" if self._use_pmap else "gspmd",
                "tokens_per_sec_total": total_throughput,
                "tokens_per_sec_per_chip": per_chip_throughput,
            }
        )
        return base


__all__ = ["ParallelTrainer"]
