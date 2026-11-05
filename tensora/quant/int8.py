"""INT8 weight-only quantization and QLoRA layers for memory-efficient TPU fine-tuning."""

from __future__ import annotations

from typing import Any, Sequence

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from tensora.lora.layer import LoRALinear
from tensora.model.decoder import CausalLM


def quantize_weight_int8(
    weight: jax.Array,
    axis: int = 0,
) -> tuple[jax.Array, jax.Array]:
    """Symmetrically quantize a float weight tensor to INT8 with per-channel scaling.

    Args:
        weight: Float matrix of shape `(in_features, out_features)`.
        axis: Dimension along which to calculate channel max (default 0: per-column scale).

    Returns:
        Tuple of `(qweight, scale)`:
          - `qweight`: int8 array of shape `(in_features, out_features)`.
          - `scale`: float array of scale factors matching output projection dimension.
    """
    weight_f32 = weight.astype(jnp.float32)
    max_val = jnp.max(jnp.abs(weight_f32), axis=axis, keepdims=True)
    scale = jnp.maximum(max_val / 127.0, 1e-8)

    qweight = jnp.clip(jnp.round(weight_f32 / scale), -128, 127).astype(jnp.int8)
    return qweight, scale.astype(weight.dtype)


def dequantize_weight_int8(
    qweight: jax.Array,
    scale: jax.Array,
    dtype: jnp.dtype = jnp.bfloat16,
) -> jax.Array:
    """Dequantize an INT8 weight matrix back to target floating-point dtype."""
    return qweight.astype(dtype) * scale.astype(dtype)


class QuantizedLinear(nnx.Module):
    """Linear layer storing frozen base weights in INT8 with per-channel scales.

    Cuts weight memory footprint by 50% compared to bfloat16 (75% vs float32).
    XLA fuses the on-the-fly dequantization and matmul into TPU systolic array operations.
    """

    def __init__(
        self,
        base_linear: nnx.Linear,
        *,
        compute_dtype: jnp.dtype = jnp.bfloat16,
    ) -> None:
        self.compute_dtype = compute_dtype
        kernel = base_linear.kernel.value
        in_features, out_features = kernel.shape
        self.in_features = in_features
        self.out_features = out_features

        # Quantize kernel to int8
        qweight, scale = quantize_weight_int8(kernel, axis=0)

        # Store as frozen parameters (no gradients)
        self.qweight = nnx.Param(qweight)
        self.scale = nnx.Param(scale)

        if base_linear.bias is not None:
            self.bias = nnx.Param(base_linear.bias.value.astype(compute_dtype))
        else:
            self.bias = None

    def __call__(self, x: jax.Array) -> jax.Array:
        target_dtype = x.dtype
        # On-the-fly dequantization: XLA fuses dequant + matmul
        w = self.qweight.value.astype(target_dtype) * self.scale.value.astype(target_dtype)
        y = jnp.matmul(x, w, precision=jax.lax.Precision.HIGHEST)
        if self.bias is not None:
            y = y + self.bias.value.astype(target_dtype)
        return y


def quantize_model_int8(
    model: CausalLM,
    target_modules: Sequence[str] = (
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
    ),
    compute_dtype: jnp.dtype = jnp.bfloat16,
) -> list[str]:
    """Replace target linear projections in `model` with `QuantizedLinear` in-place.

    Args:
        model: `CausalLM` instance.
        target_modules: Layer names to quantize to INT8.
        compute_dtype: Target computation dtype for activations.

    Returns:
        List of quantized module paths.
    """
    quantized: list[str] = []

    for i, layer in enumerate(model.layers):
        # 1. Attention projections
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            if proj in target_modules and hasattr(layer.self_attn, proj):
                mod = getattr(layer.self_attn, proj)
                if isinstance(mod, LoRALinear):
                    # Replace base linear inside LoRALinear (QLoRA)
                    if not isinstance(mod.base_linear, QuantizedLinear):
                        mod.base_linear = QuantizedLinear(mod.base_linear, compute_dtype=compute_dtype)
                        quantized.append(f"layers.{i}.self_attn.{proj}.base_linear")
                elif isinstance(mod, nnx.Linear) and not isinstance(mod, QuantizedLinear):
                    setattr(layer.self_attn, proj, QuantizedLinear(mod, compute_dtype=compute_dtype))
                    quantized.append(f"layers.{i}.self_attn.{proj}")

        # 2. MLP projections
        for proj in ("gate_proj", "up_proj", "down_proj"):
            if proj in target_modules and hasattr(layer.mlp, proj):
                mod = getattr(layer.mlp, proj)
                if isinstance(mod, LoRALinear):
                    if not isinstance(mod.base_linear, QuantizedLinear):
                        mod.base_linear = QuantizedLinear(mod.base_linear, compute_dtype=compute_dtype)
                        quantized.append(f"layers.{i}.mlp.{proj}.base_linear")
                elif isinstance(mod, nnx.Linear) and not isinstance(mod, QuantizedLinear):
                    setattr(layer.mlp, proj, QuantizedLinear(mod, compute_dtype=compute_dtype))
                    quantized.append(f"layers.{i}.mlp.{proj}")

    # 3. Optional lm_head (if untied and explicitly targeted)
    if "lm_head" in target_modules and hasattr(model, "lm_head") and model.lm_head is not None:
        if isinstance(model.lm_head, nnx.Linear) and not isinstance(model.lm_head, QuantizedLinear):
            model.lm_head = QuantizedLinear(model.lm_head, compute_dtype=compute_dtype)
            quantized.append("lm_head")

    return quantized


def quantize_lora_model_int8(
    model: CausalLM,
    quantize_all_linear: bool = True,
    compute_dtype: jnp.dtype = jnp.bfloat16,
) -> list[str]:
    """Convert base model linear projections in a LoRA model to INT8 for QLoRA.

    Args:
        model: `CausalLM` instance with LoRA injected.
        quantize_all_linear: If True (default for QLoRA), quantizes all linear projections
            in the base model (both LoRA-adapted and frozen non-adapted projections).
            If False, only quantizes base projections inside LoRALinear modules.
        compute_dtype: Target computation dtype for activations.

    Returns:
        List of quantized module paths.
    """
    if quantize_all_linear:
        return quantize_model_int8(model, compute_dtype=compute_dtype)

    quantized: list[str] = []
    for i, layer in enumerate(model.layers):
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(layer.self_attn, proj, None)
            if isinstance(mod, LoRALinear) and not isinstance(mod.base_linear, QuantizedLinear):
                mod.base_linear = QuantizedLinear(mod.base_linear, compute_dtype=compute_dtype)
                quantized.append(f"layers.{i}.self_attn.{proj}")

        for proj in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(layer.mlp, proj, None)
            if isinstance(mod, LoRALinear) and not isinstance(mod.base_linear, QuantizedLinear):
                mod.base_linear = QuantizedLinear(mod.base_linear, compute_dtype=compute_dtype)
                quantized.append(f"layers.{i}.mlp.{proj}")

    return quantized


__all__ = [
    "QuantizedLinear",
    "dequantize_weight_int8",
    "quantize_lora_model_int8",
    "quantize_model_int8",
    "quantize_weight_int8",
]

