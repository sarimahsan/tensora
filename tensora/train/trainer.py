"""LoRA trainer for TPU with Optax AdamW, warmup schedule, and compile tracking."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable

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


def create_optimizer(
    model: CausalLM,
    config: TrainingConfig,
) -> tuple[nnx.Optimizer, optax.Schedule]:
    """Create Optax AdamW optimizer tracking only `LoRAParam` variables (with LoRA+ support)."""
    warmup_steps = min(config.warmup_steps, max(0, config.total_steps - 1))
    decay_steps = max(config.total_steps, warmup_steps + 1)
    init_lr = config.learning_rate / float(warmup_steps + 1)

    schedule_a = optax.warmup_cosine_decay_schedule(
        init_value=init_lr,
        peak_value=config.learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        end_value=config.min_learning_rate,
    )

    if abs(config.lora_plus_ratio - 1.0) <= 1e-6:
        tx = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.adamw(learning_rate=schedule_a, weight_decay=config.weight_decay),
        )
    else:
        # LoRA+ asymmetric learning rate: scale learning rate of lora_b / dora_magnitude by lora_plus_ratio
        ratio = float(config.lora_plus_ratio)
        schedule_b = optax.warmup_cosine_decay_schedule(
            init_value=init_lr * ratio,
            peak_value=config.learning_rate * ratio,
            warmup_steps=warmup_steps,
            decay_steps=decay_steps,
            end_value=config.min_learning_rate * ratio,
        )

        def _label_fn(params: Any) -> Any:
            def _map_path(path: tuple[Any, ...], _: Any) -> str:
                path_str = "/".join(str(p) for p in path)
                if "lora_b" in path_str or "dora_magnitude" in path_str:
                    return "fast_b"
                return "base_a"

            return jax.tree_util.tree_map_with_path(_map_path, params)

        tx = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.multi_transform(
                {
                    "base_a": optax.adamw(learning_rate=schedule_a, weight_decay=config.weight_decay),
                    "fast_b": optax.adamw(learning_rate=schedule_b, weight_decay=config.weight_decay),
                },
                _label_fn,
            ),
        )

    # Optax only tracks LoRAParam, freezing base weights and FrozenAdapterState
    optimizer = nnx.Optimizer(model, tx, wrt=LoRAParam)
    return optimizer, schedule_a


def compute_loss(
    model: CausalLM,
    batch: PackedBatch,
    *,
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


class Trainer:
    """tensora LoRA Trainer with compile accounting and step timing."""

    def __init__(
        self,
        model: CausalLM,
        config: TrainingConfig | None = None,
    ) -> None:
        self.model = model
        self.config = config or TrainingConfig()
        self.optimizer, self.schedule = create_optimizer(model, self.config)
        self.step_count = 0
        self.compile_count = 0
        self.total_compile_time = 0.0
        self.step_times: list[float] = []

        # Pure step function wrapped with nnx.jit
        @nnx.jit
        def _train_step(
            model: CausalLM,
            optimizer: nnx.Optimizer,
            batch: PackedBatch,
        ) -> jax.Array:
            diff_state = nnx.DiffState(0, LoRAParam)
            grad_fn = nnx.value_and_grad(compute_loss, argnums=diff_state)
            loss, grads = grad_fn(model, batch)
            try:
                optimizer.update(model, grads)
            except TypeError:
                optimizer.update(grads)
            return loss

        self._jitted_step = _train_step

    def train_step(self, batch: PackedBatch) -> float:
        """Run a single training step on a packed batch, recording compile and step times."""
        t0 = time.perf_counter()
        loss_val = self._jitted_step(self.model, self.optimizer, batch)
        # Block until computation is finished to measure accurate device timing
        loss = float(jax.device_get(loss_val))
        t1 = time.perf_counter()

        step_duration = t1 - t0
        self.step_times.append(step_duration)

        if self.step_count == 0:
            # First step includes XLA graph compilation overhead
            self.compile_count += 1
            self.total_compile_time = step_duration
        elif step_duration > 3.0 * (self.step_times[1] if len(self.step_times) > 1 else 1.0):
            # An unusually long step indicates recompilation
            self.compile_count += 1

        self.step_count += 1
        return loss

    def get_metrics(self) -> dict[str, Any]:
        """Return compilation count, average steady-state step time, and learning rate."""
        steady_state = self.step_times[1:] if len(self.step_times) > 1 else self.step_times
        avg_step_time = float(sum(steady_state) / len(steady_state)) if steady_state else 0.0
        cur_lr = float(self.schedule(self.step_count))
        return {
            "step": self.step_count,
            "compile_count": self.compile_count,
            "first_step_time_s": self.step_times[0] if self.step_times else 0.0,
            "avg_steady_step_time_s": avg_step_time,
            "current_learning_rate": cur_lr,
        }

    @property
    def learning_rate_fn(self) -> optax.Schedule:
        """Return the learning rate schedule function."""
        return self.schedule


