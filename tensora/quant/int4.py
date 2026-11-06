"""INT4 (NF4 and uniform group-wise) quantization and QLoRA layers for TPU fine-tuning.

Implements NormalFloat4 (NF4, Dettmers et al. 2023) and uniform group-wise INT4 quantization.
Weights are packed 2 nibbles per `uint8` byte in HBM (~75% parameter memory reduction vs bfloat16).
XLA fuses nibble unpacking, codebook/linear dequantization, scaling, and matrix multiplication
directly in compute registers without materializing full-precision weight buffers in HBM.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from tensora.lora.layer import LoRALinear
from tensora.model.decoder import CausalLM


# 16-point NormalFloat4 (NF4) quantile codebook for N(0, 1) normalized to [-1, 1]
# Sourced from Dettmers et al. (QLoRA: Efficient Finetuning of Quantized LLMs, 2023)
NF4_CODEBOOK_VALUES = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)


def get_nf4_codebook(dtype: jnp.dtype = jnp.float32) -> jax.Array:
    """Return the 16-point NF4 codebook as a 1D JAX array."""
    return jnp.asarray(NF4_CODEBOOK_VALUES, dtype=dtype)


def quantize_weight_int4(
    weight: jax.Array,
    group_size: int = 64,
    quant_type: str = "nf4",
) -> tuple[jax.Array, jax.Array, int]:
    """Group-wise quantize a weight matrix to 4-bit packed into uint8 bytes.

    Args:
        weight: Float matrix of shape `(in_features, out_features)`.
        group_size: Block size along `in_features` for independent scaling.
        quant_type: `"nf4"` for NormalFloat4 codebook, or `"int4"` for uniform symmetric INT4.

    Returns:
        Tuple of `(packed_qweight, scales, effective_group_size)`:
          - `packed_qweight`: `uint8` array of shape `(in_features // 2, out_features)`.
          - `scales`: Float array of shape `(num_groups, 1, out_features)`.
          - `effective_group_size`: Group size adjusted to cleanly divide `in_features`.
    """
    in_features, out_features = weight.shape
    if in_features % 2 != 0:
        raise ValueError(f"in_features ({in_features}) must be even to pack 2 nibbles per byte.")

    # Determine effective group size dividing in_features
    g = min(group_size, in_features)
    if in_features % g != 0:
        g = math.gcd(in_features, group_size)

    num_groups = in_features // g
    weight_f32 = weight.astype(jnp.float32)
    reshaped_w = jnp.reshape(weight_f32, (num_groups, g, out_features))

    # Compute group-wise absolute maximum scale
    group_max = jnp.max(jnp.abs(reshaped_w), axis=1, keepdims=True)  # (num_groups, 1, out_features)
    scales = jnp.maximum(group_max, 1e-8)

    # Normalize weights to [-1.0, 1.0] per group
    norm_w = reshaped_w / scales  # (num_groups, g, out_features)

    if quant_type.lower() == "nf4":
        codebook = get_nf4_codebook(jnp.float32)  # (16,)
        # Expand dimensions for distance calculation
        diffs = jnp.abs(norm_w[..., None] - codebook)  # (num_groups, g, out_features, 16)
        indices = jnp.argmin(diffs, axis=-1).astype(jnp.uint8)  # values in 0..15
    elif quant_type.lower() == "int4":
        # Uniform symmetric 4-bit: maps [-1, 1] to [-8, 7], offset to [0, 15]
        q_sym = jnp.clip(jnp.round(norm_w * 7.0), -8.0, 7.0)
        indices = (q_sym + 8.0).astype(jnp.uint8)
    else:
        raise ValueError(f"Unsupported quant_type: {quant_type}. Choose 'nf4' or 'int4'.")

    # Reshape indices back to (in_features, out_features)
    indices_2d = jnp.reshape(indices, (in_features, out_features))

    # Pack 2 4-bit nibbles into 1 uint8 byte along in_features axis
    even_rows = indices_2d[0::2, :]
    odd_rows = indices_2d[1::2, :]
    packed_qweight = jnp.bitwise_or(even_rows, jnp.left_shift(odd_rows, 4)).astype(jnp.uint8)

    return packed_qweight, scales.astype(weight.dtype), g


def dequantize_weight_int4(
    packed_qweight: jax.Array,
    scales: jax.Array,
    group_size: int = 64,
    quant_type: str = "nf4",
    dtype: jnp.dtype = jnp.bfloat16,
) -> jax.Array:
    """Dequantize packed 4-bit weights back to floating point on the fly.

    Args:
        packed_qweight: `uint8` array of shape `(in_features // 2, out_features)`.
        scales: Float array of shape `(num_groups, 1, out_features)`.
        group_size: Number of elements per group.
        quant_type: `"nf4"` or `"int4"`.
        dtype: Target computation dtype.

    Returns:
        Dequantized float array of shape `(in_features, out_features)`.
    """
    half_k, out_features = packed_qweight.shape
    in_features = half_k * 2

    # 1. Unpack 4-bit nibbles
    unpacked_even = jnp.bitwise_and(packed_qweight, 0x0F)
    unpacked_odd = jnp.bitwise_and(jnp.right_shift(packed_qweight, 4), 0x0F)

    # Interleave back to original row sequence (in_features, out_features)
    interleaved = jnp.stack([unpacked_even, unpacked_odd], axis=1)  # (half_k, 2, out_features)
    indices_2d = jnp.reshape(interleaved, (in_features, out_features))

    # 2. Reshape into groups
    num_groups = in_features // group_size
    indices_grouped = jnp.reshape(indices_2d, (num_groups, group_size, out_features))

    # 3. Lookup / dequantize to normalized values
    if quant_type.lower() == "nf4":
        codebook = get_nf4_codebook(dtype)
        norm_w = jnp.take(codebook, indices_grouped)
    elif quant_type.lower() == "int4":
        norm_w = (indices_grouped.astype(dtype) - jnp.asarray(8.0, dtype=dtype)) / jnp.asarray(7.0, dtype=dtype)
    else:
        raise ValueError(f"Unsupported quant_type: {quant_type}")

    # 4. Multiply by group scales
    scaled_w = norm_w * scales.astype(dtype)
    return jnp.reshape(scaled_w, (in_features, out_features))


class QuantizedLinear4Bit(nnx.Module):
    """Linear layer storing frozen base weights in INT4/NF4 with group-wise scales.

    Reduces weight memory footprint by ~75% compared to bfloat16.
    XLA fuses nibble unpacking, codebook dequantization, scaling, and matrix multiplication
    directly in compute registers without materializing full-precision weight buffers in HBM.
    """

    def __init__(
        self,
        base_linear: nnx.Linear,
        *,
        group_size: int = 64,
        quant_type: str = "nf4",
        compute_dtype: jnp.dtype = jnp.bfloat16,
    ) -> None:
        self.compute_dtype = compute_dtype
        self.group_size = group_size
        self.quant_type = quant_type.lower()

        kernel = base_linear.kernel.value
        in_features, out_features = kernel.shape
        self.in_features = in_features
        self.out_features = out_features

        # Quantize kernel to 4-bit packed uint8 + group scales
        packed_qweight, scales, effective_g = quantize_weight_int4(
            kernel, group_size=group_size, quant_type=self.quant_type
        )
        self.effective_group_size = effective_g

        # Store as frozen parameters (no optimizer gradients)
        self.packed_qweight = nnx.Param(packed_qweight)
        self.scales = nnx.Param(scales)

        if base_linear.bias is not None:
            self.bias = nnx.Param(base_linear.bias.value.astype(compute_dtype))
        else:
            self.bias = None

    def __call__(self, x: jax.Array) -> jax.Array:
        target_dtype = x.dtype
        # On-the-fly dequantization: XLA fuses unpack + lookup + scale + matmul
        w = dequantize_weight_int4(
            self.packed_qweight.value,
            self.scales.value,
            group_size=self.effective_group_size,
            quant_type=self.quant_type,
            dtype=target_dtype,
        )
        y = jnp.matmul(x, w, precision=jax.lax.Precision.HIGHEST)
        if self.bias is not None:
            y = y + self.bias.value.astype(target_dtype)
        return y


def quantize_model_int4(
    model: CausalLM,
    target_modules: Sequence[str] = (
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
    ),
    group_size: int = 64,
    quant_type: str = "nf4",
    compute_dtype: jnp.dtype = jnp.bfloat16,
) -> list[str]:
    """Replace target linear projections in `model` with `QuantizedLinear4Bit` in-place.

    Args:
        model: `CausalLM` instance.
        target_modules: Layer names to quantize to INT4/NF4.
        group_size: Quantization group size.
        quant_type: `"nf4"` or `"int4"`.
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
                    if not isinstance(mod.base_linear, QuantizedLinear4Bit):
                        mod.base_linear = QuantizedLinear4Bit(
                            mod.base_linear,
                            group_size=group_size,
                            quant_type=quant_type,
                            compute_dtype=compute_dtype,
                        )
                        quantized.append(f"layers.{i}.self_attn.{proj}.base_linear")
                elif isinstance(mod, nnx.Linear) and not isinstance(mod, QuantizedLinear4Bit):
                    setattr(
                        layer.self_attn,
                        proj,
                        QuantizedLinear4Bit(
                            mod,
                            group_size=group_size,
                            quant_type=quant_type,
                            compute_dtype=compute_dtype,
                        ),
                    )
                    quantized.append(f"layers.{i}.self_attn.{proj}")

        # 2. MLP projections
        for proj in ("gate_proj", "up_proj", "down_proj"):
            if proj in target_modules and hasattr(layer.mlp, proj):
                mod = getattr(layer.mlp, proj)
                if isinstance(mod, LoRALinear):
                    if not isinstance(mod.base_linear, QuantizedLinear4Bit):
                        mod.base_linear = QuantizedLinear4Bit(
                            mod.base_linear,
                            group_size=group_size,
                            quant_type=quant_type,
                            compute_dtype=compute_dtype,
                        )
                        quantized.append(f"layers.{i}.mlp.{proj}.base_linear")
                elif isinstance(mod, nnx.Linear) and not isinstance(mod, QuantizedLinear4Bit):
                    setattr(
                        layer.mlp,
                        proj,
                        QuantizedLinear4Bit(
                            mod,
                            group_size=group_size,
                            quant_type=quant_type,
                            compute_dtype=compute_dtype,
                        ),
                    )
                    quantized.append(f"layers.{i}.mlp.{proj}")

    # 3. Optional lm_head (if untied and explicitly targeted)
    if "lm_head" in target_modules and hasattr(model, "lm_head") and model.lm_head is not None:
        if isinstance(model.lm_head, nnx.Linear) and not isinstance(model.lm_head, QuantizedLinear4Bit):
            model.lm_head = QuantizedLinear4Bit(
                model.lm_head,
                group_size=group_size,
                quant_type=quant_type,
                compute_dtype=compute_dtype,
            )
            quantized.append("lm_head")

    return quantized


def quantize_lora_model_int4(
    model: CausalLM,
    group_size: int = 64,
    quant_type: str = "nf4",
    quantize_all_linear: bool = True,
    compute_dtype: jnp.dtype = jnp.bfloat16,
) -> list[str]:
    """Convert base model linear projections in a LoRA model to INT4/NF4 for 4-bit QLoRA.

    Args:
        model: `CausalLM` instance with LoRA injected.
        group_size: Quantization group size.
        quant_type: `"nf4"` (default) or `"int4"`.
        quantize_all_linear: If True (default for QLoRA), quantizes all linear projections
            in the base model (both LoRA-adapted and frozen non-adapted projections).
            If False, only quantizes base projections inside LoRALinear modules.
        compute_dtype: Target computation dtype for activations.

    Returns:
        List of quantized module paths.
    """
    if quantize_all_linear:
        return quantize_model_int4(
            model,
            group_size=group_size,
            quant_type=quant_type,
            compute_dtype=compute_dtype,
        )

    quantized: list[str] = []
    for i, layer in enumerate(model.layers):
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(layer.self_attn, proj, None)
            if isinstance(mod, LoRALinear) and not isinstance(mod.base_linear, QuantizedLinear4Bit):
                mod.base_linear = QuantizedLinear4Bit(
                    mod.base_linear,
                    group_size=group_size,
                    quant_type=quant_type,
                    compute_dtype=compute_dtype,
                )
                quantized.append(f"layers.{i}.self_attn.{proj}")

        for proj in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(layer.mlp, proj, None)
            if isinstance(mod, LoRALinear) and not isinstance(mod.base_linear, QuantizedLinear4Bit):
                mod.base_linear = QuantizedLinear4Bit(
                    mod.base_linear,
                    group_size=group_size,
                    quant_type=quant_type,
                    compute_dtype=compute_dtype,
                )
                quantized.append(f"layers.{i}.mlp.{proj}")

    return quantized


__all__ = [
    "NF4_CODEBOOK_VALUES",
    "QuantizedLinear4Bit",
    "dequantize_weight_int4",
    "get_nf4_codebook",
    "quantize_lora_model_int4",
    "quantize_model_int4",
    "quantize_weight_int4",
]

