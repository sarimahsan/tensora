"""Shared normalization layers for Tensora Transformer models."""

from __future__ import annotations

from flax import nnx
import jax
import jax.numpy as jnp


class RMSNorm(nnx.Module):
    """Root Mean Square Layer Normalization matching Hugging Face Llama/Qwen2/Qwen3 RMSNorm."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        *,
        param_dtype: jnp.dtype = jnp.bfloat16,
    ) -> None:
        self.eps = eps
        self.weight = nnx.Param(jnp.ones((hidden_size,), dtype=param_dtype))

    def __call__(self, x: jax.Array) -> jax.Array:
        input_dtype = x.dtype
        x_f32 = x.astype(jnp.float32)
        variance = jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True)
        normed = (x_f32 * jax.lax.rsqrt(variance + self.eps)).astype(input_dtype)
        return self.weight.value.astype(input_dtype) * normed


__all__ = ["RMSNorm"]

