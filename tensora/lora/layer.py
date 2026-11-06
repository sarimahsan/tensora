"""LoRALinear layer module for Flax NNX."""

from __future__ import annotations

import math
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp


class LoRAParam(nnx.Param):
    """Marker type for trainable LoRA adapter parameters."""
    pass


class LoRALinear(nnx.Module):
    """Wraps an existing Linear layer with a low-rank adapter (Delta W = (alpha/r) * B @ A).

    Base weights remain frozen. Only `lora_a` and `lora_b` receive gradient updates.
    `lora_b` is initialized to zero, ensuring Delta W = 0 at the start of training.
    """

    def __init__(
        self,
        base_linear: nnx.Linear,
        r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
        *,
        adapter_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ) -> None:
        if r <= 0:
            raise ValueError(f"LoRA rank r must be positive, got {r}")

        self.base_linear = base_linear
        self.r = r
        self.lora_alpha = float(lora_alpha)
        self.scaling = self.lora_alpha / float(self.r)
        self.lora_dropout_rate = lora_dropout
        self.adapter_dtype = adapter_dtype

        if hasattr(base_linear, "in_features") and hasattr(base_linear, "out_features"):
            in_features, out_features = int(base_linear.in_features), int(base_linear.out_features)
        elif hasattr(base_linear, "kernel"):
            in_features, out_features = base_linear.kernel.shape
        elif hasattr(base_linear, "qweight"):
            in_features, out_features = base_linear.qweight.shape
        else:
            raise AttributeError(f"Cannot resolve in/out features for {type(base_linear)}")
        self.in_features = in_features
        self.out_features = out_features

        # Kaiming uniform / standard LoRA initialization for A: std = 1 / sqrt(r)
        a_std = 1.0 / math.sqrt(self.r)
        key_a = rngs.params()
        a_init = jax.random.normal(key_a, (in_features, r), dtype=adapter_dtype) * a_std

        # B is initialized to exact zeros so Delta W = 0 initially
        b_init = jnp.zeros((r, out_features), dtype=adapter_dtype)

        self.lora_a = LoRAParam(a_init)
        self.lora_b = LoRAParam(b_init)

    def __call__(self, x: jax.Array) -> jax.Array:
        # Base model forward pass (frozen weights)
        base_out = self.base_linear(x)

        # LoRA forward pass: x @ A @ B * scaling
        # Computed in adapter_dtype (float32) for numerical stability and gradient precision
        x_adapter = x.astype(self.adapter_dtype)
        lora_h = jnp.matmul(
            x_adapter,
            self.lora_a.value,
            precision=jax.lax.Precision.HIGHEST,
        )
        lora_out = jnp.matmul(
            lora_h,
            self.lora_b.value,
            precision=jax.lax.Precision.HIGHEST,
        ) * self.scaling

        return base_out + lora_out.astype(x.dtype)

    def merge_weights(self) -> None:
        """Fold LoRA weights into the base linear kernel (W_merged = W_0 + scaling * A @ B)."""
        delta_w = (
            jnp.matmul(
                self.lora_a.value,
                self.lora_b.value,
                precision=jax.lax.Precision.HIGHEST,
            )
            * self.scaling
        )
        merged_kernel = self.base_linear.kernel.value + delta_w.astype(
            self.base_linear.kernel.value.dtype
        )
        self.base_linear.kernel.value = merged_kernel

        # Zero out LoRA B so subsequent calls don't double-count the adaptation
        self.lora_b.value = jnp.zeros_like(self.lora_b.value)
