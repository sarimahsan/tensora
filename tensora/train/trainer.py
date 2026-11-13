"""LoRA trainer for TPU with Optax AdamW, warmup schedule, and compile tracking."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
import time
from typing import Any, Callable, Sequence

from flax import nnx
import jax
import jax.numpy as jnp
import optax

from tensora.data.packer import PackedBatch
from tensora.lora.layer import LoRAParam
from tensora.model.decoder import CausalLM
from tensora.train.loss import compute_chunked_cross_entropy, compute_masked_cross_entropy


@dataclass
class TrainingConfig:
    """Hyperparameters for LoRA / PiSSA / DoRA / LoRA+ fine-tuning."""

    learning_rate: float = 2e-4
    min_learning_rate: float = 1e-6
    weight_decay: float = 0.01
    warmup_steps: int = 5
    total_steps: int = 100
    max_grad_norm: float = 1.0
    grad_accum_steps: int = 1
    lora_plus_ratio: float = 1.0  # LoRA+ (ICML 2024): lr_B = lora_plus_ratio * lr_A (e.g. 16.0)


def _model_has_pissa(model: CausalLM) -> bool:
    """Return True if any adapter layer in `model` uses PiSSA initialization."""
    for layer in getattr(model, "layers", []):
        for group in (getattr(layer, "self_attn", None), getattr(layer, "mlp", None)):
            if group is None:
                continue
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                mod = getattr(group, proj, None)
                if getattr(mod, "init_mode", None) == "pissa":
                    return True
    return False


def create_optax_transform(
    model: CausalLM,
    config: TrainingConfig,
) -> tuple[optax.GradientTransformation, optax.Schedule]:
    """Create Optax AdamW transform and LR schedule (with LoRA+ / PiSSA / DoRA support)."""
    warmup_steps = min(config.warmup_steps, max(0, config.total_steps - 1))
    decay_steps = max(config.total_steps, warmup_steps + 1)
    has_pissa = _model_has_pissa(model)

    # In PiSSA, A_0 and B_0 hold pre-trained principal singular components (non-zero),
    # so decaying them toward 0 with AdamW weight decay would erase pre-trained singular values.
    eff_wd = 0.0 if has_pissa else config.weight_decay

    if abs(config.lora_plus_ratio - 1.0) <= 1e-6:
        init_lr = config.learning_rate / float(warmup_steps + 1)
        schedule_a = optax.warmup_cosine_decay_schedule(
            init_value=init_lr,
            peak_value=config.learning_rate,
            warmup_steps=warmup_steps,
            decay_steps=decay_steps,
            end_value=config.min_learning_rate,
        )
        tx = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.adamw(learning_rate=schedule_a, weight_decay=eff_wd),
        )
    else:
        # LoRA+ asymmetric learning rate: preserve geometric mean sqrt(lr_A * lr_B) == base_lr
        # while maintaining lr_B / lr_A == eff_ratio so lr_B never explodes into unstable territory.
        raw_ratio = float(config.lora_plus_ratio)
        eff_ratio = min(raw_ratio, 2.0) if has_pissa else raw_ratio
        base_lr = config.learning_rate * (0.5 if has_pissa else 1.0)
        sqrt_r = math.sqrt(max(eff_ratio, 1.0))

        lr_a = base_lr / sqrt_r
        lr_b = base_lr * sqrt_r
        init_lr_a = lr_a / float(warmup_steps + 1)
        init_lr_b = lr_b / float(warmup_steps + 1)

        schedule_a = optax.warmup_cosine_decay_schedule(
            init_value=init_lr_a,
            peak_value=lr_a,
            warmup_steps=warmup_steps,
            decay_steps=decay_steps,
            end_value=config.min_learning_rate,
        )
        schedule_b = optax.warmup_cosine_decay_schedule(
            init_value=init_lr_b,
            peak_value=lr_b,
            warmup_steps=warmup_steps,
            decay_steps=decay_steps,
            end_value=config.min_learning_rate * eff_ratio,
        )
        schedule_mag = optax.warmup_cosine_decay_schedule(
            init_value=base_lr / float(warmup_steps + 1),
            peak_value=base_lr,
            warmup_steps=warmup_steps,
            decay_steps=decay_steps,
            end_value=config.min_learning_rate,
        )

        def _label_fn(params: Any) -> Any:
            def _map_path(path: tuple[Any, ...], _: Any) -> str:
                path_str = "/".join(str(p) for p in path)
                if "dora_magnitude" in path_str:
                    return "dora_mag"
                if "lora_b" in path_str:
                    return "fast_b"
                return "base_a"

            return jax.tree_util.tree_map_with_path(_map_path, params)

        tx = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.multi_transform(
                {
                    "base_a": optax.adamw(learning_rate=schedule_a, weight_decay=eff_wd),
                    "fast_b": optax.adamw(learning_rate=schedule_b, weight_decay=eff_wd),
                    "dora_mag": optax.adamw(learning_rate=schedule_mag, weight_decay=0.0),
                },
                _label_fn,
            ),
        )

    return tx, schedule_a


def create_optimizer(
    model: CausalLM,
    config: TrainingConfig,
) -> tuple[nnx.Optimizer, optax.Schedule]:
    """Create Optax AdamW optimizer tracking only `LoRAParam` variables (with LoRA+ / PiSSA / DoRA support)."""
    tx, schedule_a = create_optax_transform(model, config)
    # Optax only tracks LoRAParam, freezing base weights and FrozenAdapterState
    optimizer = nnx.Optimizer(model, tx, wrt=LoRAParam)
    return optimizer, schedule_a


def compute_loss(
    model: CausalLM,
    batch: PackedBatch,
    use_chunked_loss: bool = True,
) -> jax.Array:
    """Forward pass computing masked cross-entropy loss for a packed batch."""
    if use_chunked_loss and hasattr(model, "forward_hidden"):
        hidden_states = model.forward_hidden(
            input_ids=batch.input_ids,
            segment_ids=batch.segment_ids,
        )
        return compute_chunked_cross_entropy(
            hidden_states, model, batch.labels, batch.loss_mask
        )

    logits, _ = model(
        input_ids=batch.input_ids,
        segment_ids=batch.segment_ids,
    )
    return compute_masked_cross_entropy(logits, batch.labels, batch.loss_mask)


DEFAULT_DECODE_BUCKETS: tuple[int, ...] = (128, 256, 512)


class Trainer:
    """tensora LoRA Trainer with enforced compile-once contract across train, eval, and bucketed decode."""

    def __init__(
        self,
        model: CausalLM,
        config: TrainingConfig | None = None,
        *,
        decode_buckets: Sequence[int] = DEFAULT_DECODE_BUCKETS,
    ) -> None:
        self.model = model
        self.config = config or TrainingConfig()
        self.tx, self.schedule = create_optax_transform(model, self.config)
        self._graphdef, lora_state, _ = nnx.split(self.model, LoRAParam, ...)
        graphdef = self._graphdef
        self.opt_state = self.tx.init(lora_state)
        self.grad_accum_steps = max(1, int(self.config.grad_accum_steps))
        self.step_count = 0
        self.compile_count = 0
        self.eval_compile_count = 0
        self.decode_buckets: tuple[int, ...] = tuple(sorted(set(int(b) for b in decode_buckets)))
        self.decode_bucket_compiles: dict[int, int] = {b: 0 for b in self.decode_buckets}
        self.total_compile_time = 0.0
        self.step_times: list[float] = []

        # Split frozen base weights from trainable LoRA params so XLA never copies or returns
        # the multi-GB frozen state across JIT boundaries (critical for 7B+ on 16GB TPU v5e).
        @partial(jax.jit, donate_argnums=(0, 2))
        def _train_step(
            lora_params: nnx.State,
            frozen_state: nnx.State,
            opt_state: Any,
            batch: PackedBatch,
        ) -> tuple[jax.Array, nnx.State, Any]:
            # Python body inside @jax.jit only executes when JAX traces/compiles a new signature
            self.compile_count += 1

            def _loss_fn(ls: nnx.State) -> jax.Array:
                model_view = nnx.merge(graphdef, ls, frozen_state)
                return compute_loss(model_view, batch, use_chunked_loss=True)

            loss, grads = jax.value_and_grad(_loss_fn)(lora_params)
            updates, new_opt_state = self.tx.update(grads, opt_state, lora_params)
            new_lora_params = optax.apply_updates(lora_params, updates)
            return loss, new_lora_params, new_opt_state

        self._jitted_step = _train_step

        accum_k = float(self.grad_accum_steps)

        @partial(jax.jit, donate_argnums=(0, 2))
        def _train_accum_step(
            lora_params: nnx.State,
            frozen_state: nnx.State,
            opt_state: Any,
            stacked_batch: PackedBatch,
        ) -> tuple[jax.Array, nnx.State, Any]:
            # Sequential scan over K microbatches keeps activation HBM == single-microbatch peak
            self.compile_count += 1

            def _micro_loss(ls: nnx.State, mb: PackedBatch) -> jax.Array:
                model_view = nnx.merge(graphdef, ls, frozen_state)
                return compute_loss(model_view, mb, use_chunked_loss=True)

            micro_val_grad = jax.value_and_grad(_micro_loss)
            init_loss = jnp.asarray(0.0, dtype=jnp.float32)
            init_grads = jax.tree_util.tree_map(jnp.zeros_like, lora_params)

            def _scan_body(
                carry: tuple[jax.Array, nnx.State],
                mb: PackedBatch,
            ) -> tuple[tuple[jax.Array, nnx.State], None]:
                acc_loss, acc_grads = carry
                m_loss, m_grads = micro_val_grad(lora_params, mb)
                new_loss = acc_loss + m_loss.astype(jnp.float32)
                new_grads = jax.tree_util.tree_map(lambda a, b: a + b, acc_grads, m_grads)
                return (new_loss, new_grads), None

            (total_loss, total_grads), _ = jax.lax.scan(
                _scan_body,
                (init_loss, init_grads),
                stacked_batch,
            )
            avg_loss = total_loss / accum_k
            avg_grads = jax.tree_util.tree_map(lambda g: g / accum_k, total_grads)
            updates, new_opt_state = self.tx.update(avg_grads, opt_state, lora_params)
            new_lora_params = optax.apply_updates(lora_params, updates)
            return avg_loss, new_lora_params, new_opt_state

        self._jitted_accum_step = _train_accum_step

        @jax.jit
        def _eval_step(
            lora_params: nnx.State,
            frozen_state: nnx.State,
            batch: PackedBatch,
        ) -> jax.Array:
            self.eval_compile_count += 1
            model_view = nnx.merge(graphdef, lora_params, frozen_state)
            return compute_loss(model_view, batch, use_chunked_loss=True)

        self._jitted_eval = _eval_step

        @jax.jit
        def _decode_step(
            lora_params: nnx.State,
            frozen_state: nnx.State,
            padded_ids: jax.Array,
            last_pos: jax.Array,
        ) -> jax.Array:
            bucket_len = int(padded_ids.shape[1])
            self.decode_bucket_compiles[bucket_len] = (
                self.decode_bucket_compiles.get(bucket_len, 0) + 1
            )
            model_view = nnx.merge(graphdef, lora_params, frozen_state)
            if hasattr(model_view, "forward_hidden") and hasattr(model_view, "_compute_logits"):
                # Avoid materializing the full [1, bucket_len, vocab] logit buffer by projecting
                # only the final active position to vocabulary logits
                hidden = model_view.forward_hidden(padded_ids)
                h_last = jnp.take(hidden, last_pos, axis=1)  # shape (batch, hidden_dim)
                logits_last = model_view._compute_logits(h_last[:, None, :])  # shape (batch, 1, vocab)
                return jnp.argmax(logits_last[0, 0, :])
            logits, _ = model_view(padded_ids)
            return jnp.argmax(logits[0, last_pos, :])

        self._jitted_decode = _decode_step

    def select_decode_bucket(self, required_len: int) -> int:
        """Select the smallest static decode bucket >= `required_len` (or the largest configured bucket)."""
        for b in self.decode_buckets:
            if b >= required_len:
                return b
        return self.decode_buckets[-1]

    def decode_next_token(self, padded_ids: jax.Array, last_pos: jax.Array) -> jax.Array:
        """Predict next token on a bucket-padded input buffer, tracking per-bucket XLA compilations."""
        _, lora_state, frozen_state = nnx.split(self.model, LoRAParam, ...)
        return self._jitted_decode(lora_state, frozen_state, padded_ids, last_pos)

    def evaluate(self, eval_batches: Sequence[PackedBatch]) -> dict[str, float]:
        """Compute average validation loss and perplexity across held-out packed batches."""
        if not eval_batches:
            return {"val_loss": 0.0, "perplexity": 1.0}
        _, lora_state, frozen_state = nnx.split(self.model, LoRAParam, ...)
        total_loss = 0.0
        for batch in eval_batches:
            loss_val = self._jitted_eval(lora_state, frozen_state, batch)
            total_loss += float(jax.device_get(loss_val))
        avg_loss = total_loss / float(len(eval_batches))
        ppl = float(math.exp(min(avg_loss, 50.0)))
        return {"val_loss": avg_loss, "perplexity": ppl}

    def _run_jitted_update(self, step_fn: Callable[..., Any], batch_arg: Any) -> float:
        """Execute a JIT-compiled update function, synchronize timing, and apply new LoRA state."""
        _, lora_state, frozen_state = nnx.split(self.model, LoRAParam, ...)
        t0 = time.perf_counter()
        loss_val, new_lora_state, self.opt_state = step_fn(
            lora_state, frozen_state, self.opt_state, batch_arg
        )
        # Block until computation is finished to measure accurate device timing
        loss = float(jax.device_get(loss_val))
        t1 = time.perf_counter()
        nnx.update(self.model, new_lora_state)

        step_duration = t1 - t0
        self.step_times.append(step_duration)
        if self.step_count == 0:
            # First step includes XLA graph compilation overhead
            self.total_compile_time = step_duration
        self.step_count += 1
        return loss

    def train_step(self, batch: PackedBatch | Sequence[PackedBatch]) -> float:
        """Run a single optimizer step on a packed batch (or `grad_accum_steps` microbatches)."""
        if isinstance(batch, (list, tuple)) and not isinstance(batch, PackedBatch):
            return self.train_accum_step(batch)
        if self.grad_accum_steps > 1:
            return self.train_accum_step([batch])
        return self._run_jitted_update(self._jitted_step, batch)

    def train_accum_step(self, microbatches: Sequence[PackedBatch]) -> float:
        """Run a gradient-accumulated optimizer step across `grad_accum_steps` microbatches via lax.scan."""
        if len(microbatches) != self.grad_accum_steps:
            raise ValueError(
                f"Expected {self.grad_accum_steps} microbatches for grad_accum_steps, "
                f"got {len(microbatches)}"
            )
        if self.grad_accum_steps == 1:
            return self.train_step(microbatches[0])

        stacked_batch = jax.tree_util.tree_map(
            lambda *xs: jnp.stack(xs, axis=0), *microbatches
        )
        return self._run_jitted_update(self._jitted_accum_step, stacked_batch)

    def verify_compile_contract(self, *, strict: bool = True) -> dict[str, Any]:
        """Check and optionally assert the compile-once contract across train, eval, and decode buckets.

        Contract:
          - Train phase: <= 1 XLA compile
          - Eval phase (loss/perplexity): <= 1 XLA compile
          - Decode phase: <= 1 XLA compile per configured static length bucket
        """
        train_ok = self.compile_count <= 1
        eval_ok = self.eval_compile_count <= 1
        unexpected_buckets = [
            b for b in self.decode_bucket_compiles if b not in self.decode_buckets
        ]
        decode_ok = (not unexpected_buckets) and all(
            c <= 1 for c in self.decode_bucket_compiles.values()
        )
        passed = train_ok and eval_ok and decode_ok

        report = {
            "passed": passed,
            "train_compiles": self.compile_count,
            "eval_compiles": self.eval_compile_count,
            "decode_buckets": list(self.decode_buckets),
            "decode_bucket_compiles": dict(self.decode_bucket_compiles),
            "first_step_compile_time_s": self.total_compile_time,
        }
        if strict and not passed:
            raise AssertionError(
                f"Compile-once contract violated: {report}"
            )
        return report

    def format_compile_report(
        self,
        cache_status: dict[str, Any] | None = None,
    ) -> str:
        """Format an inspectable Compile Contract Report covering train, eval, decode buckets, and cache."""
        contract = self.verify_compile_contract(strict=False)
        status = "PASS" if contract["passed"] else "VIOLATION"
        bucket_parts = [
            f"bucket {b}: {contract['decode_bucket_compiles'].get(b, 0)}/1"
            for b in contract["decode_buckets"]
        ]
        extra_buckets = [
            f"unbucketed {b}: {c} (!)"
            for b, c in contract["decode_bucket_compiles"].items()
            if b not in contract["decode_buckets"]
        ]
        all_bucket_str = " | ".join(bucket_parts + extra_buckets)

        lines = [
            "=== Tensora Compile-Once Contract Report [" + status + "] ===",
            f"  Train Step Compiles   : {contract['train_compiles']} / 1  (1st step latency: {contract['first_step_compile_time_s']:.2f}s)",
            f"  Eval Loss/PPL Compiles: {contract['eval_compiles']} / 1",
            f"  Decode Buckets {list(contract['decode_buckets'])} : {all_bucket_str}",
        ]
        if cache_status is not None:
            lines.append(
                f"  Compilation Cache     : {cache_status.get('status', 'N/A')} "
                f"({cache_status.get('cache_dir', 'N/A')}, persistent={cache_status.get('persistent_across_vms', False)})"
            )
        return "\n".join(lines)

    def get_metrics(self) -> dict[str, Any]:
        """Return compilation count, average steady-state step time, and learning rate."""
        steady_state = self.step_times[1:] if len(self.step_times) > 1 else self.step_times
        avg_step_time = float(sum(steady_state) / len(steady_state)) if steady_state else 0.0
        cur_lr = float(self.schedule(self.step_count))
        return {
            "step": self.step_count,
            "compile_count": self.compile_count,
            "eval_compile_count": self.eval_compile_count,
            "decode_bucket_compiles": dict(self.decode_bucket_compiles),
            "first_step_time_s": self.step_times[0] if self.step_times else 0.0,
            "avg_steady_step_time_s": avg_step_time,
            "current_learning_rate": cur_lr,
        }

    @property
    def learning_rate_fn(self) -> optax.Schedule:
        """Return the learning rate schedule function."""
        return self.schedule


