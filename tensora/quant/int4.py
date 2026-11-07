"""INT4 (NF4 and uniform group-wise) quantization and QLoRA layers for TPU fine-tuning.

Implements NormalFloat4 (NF4, Dettmers et al. 2023) and uniform group-wise INT4 quantization.
Weights are packed 2 nibbles per `uint8` byte in HBM (~75% parameter memory reduction vs bfloat16).
XLA fuses nibble unpacking, codebook/linear dequantization, scaling, and matrix multiplication
directly in compute registers without materializing full-precision weight buffers in HBM.
"""

from __future__ import annotations

from functools import partial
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


def _unpack_int4_signed_grouped(
    packed_qweight: jax.Array,
    group_size: int,
) -> jax.Array:
    """Unpack packed uint8 nibbles into signed int8 tensor `(num_groups, group_size, out_features)` in [-8, 7].

    Uses pure integer bitwise shifts/masks without floating-point casts or VPU lookup tables,
    so the resulting `int8` blocks feed directly into TPU MXU `dot_general`.
    """
    half_k, out_features = packed_qweight.shape
    in_features = half_k * 2
    num_groups = in_features // group_size

    even_u8 = jnp.bitwise_and(packed_qweight, jnp.uint8(0x0F))
    odd_u8 = jnp.bitwise_and(jnp.right_shift(packed_qweight, jnp.uint8(4)), jnp.uint8(0x0F))

    even_i8 = even_u8.astype(jnp.int8) - jnp.int8(8)
    odd_i8 = odd_u8.astype(jnp.int8) - jnp.int8(8)

    interleaved = jnp.stack([even_i8, odd_i8], axis=1)  # (half_k, 2, out_features)
    return jnp.reshape(interleaved, (num_groups, group_size, out_features))


def _dot_grouped_int8(
    lhs: jax.Array,
    rhs_int8: jax.Array,
    lhs_contract_dim: int,
    rhs_contract_dim: int,
    dtype: jnp.dtype,
) -> jax.Array:
    """Batched MXU contraction over group dimension 0 with integer RHS."""
    dnums = (((lhs_contract_dim,), (rhs_contract_dim,)), ((0,), (0,)))
    try:
        return jax.lax.dot_general(
            lhs,
            rhs_int8,
            dimension_numbers=dnums,
            preferred_element_type=dtype,
        )
    except TypeError:
        return jax.lax.dot_general(
            lhs,
            rhs_int8.astype(dtype),
            dimension_numbers=dnums,
            preferred_element_type=dtype,
        )


@partial(jax.custom_vjp, nondiff_argnums=(3,))
def _int4_mxu_linear_apply(
    x: jax.Array,
    packed_qweight: jax.Array,
    scales: jax.Array,
    group_size: int,
) -> jax.Array:
    """MXU-native blocked INT4 linear projection bypassing VPU float weight dequantization.

    Factors group scales `S_{g, n}` outside the inner group contraction over `group_size`:
        y_{m, n} = sum_g (S_{g, n} / 7) * sum_{j=1}^{group_size} x_{m, g, j} * W^{int4}_{g, j, n}
    so `W^{int4}` is fed as signed `int8` directly into the TPU MXU systolic array via batched
    `dot_general`, and zero dequantized float weight matrices are materialized or hoisted in HBM.
    """
    target_dtype = x.dtype
    orig_shape = x.shape
    in_features = orig_shape[-1]
    out_features = packed_qweight.shape[1]
    num_groups = in_features // group_size
    batch_tokens = int(math.prod(orig_shape[:-1]))

    q_grouped = _unpack_int4_signed_grouped(packed_qweight, group_size)  # (G, B_g, N) int8
    x_grouped = jnp.swapaxes(
        jnp.reshape(x, (batch_tokens, num_groups, group_size)), 0, 1
    )  # (G, M, B_g)

    # Batched MXU contraction: (G, M, B_g) x (G, B_g, N) -> (G, M, N)
    partial_gmn = _dot_grouped_int8(
        x_grouped,
        q_grouped,
        lhs_contract_dim=2,
        rhs_contract_dim=1,
        dtype=jnp.float32,
    )
    eff_scales = scales.astype(jnp.float32) / 7.0  # (G, 1, N)
    out_mn = jnp.sum(partial_gmn * eff_scales, axis=0).astype(target_dtype)
    return jnp.reshape(out_mn, (*orig_shape[:-1], out_features))


def _int4_mxu_fwd(
    x: jax.Array,
    packed_qweight: jax.Array,
    scales: jax.Array,
    group_size: int,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    y = _int4_mxu_linear_apply(x, packed_qweight, scales, group_size)
    return y, (packed_qweight, scales)


def _int4_mxu_bwd(
    group_size: int,
    res: tuple[jax.Array, jax.Array],
    g: jax.Array,
) -> tuple[jax.Array, None, None]:
    packed_qweight, scales = res
    target_dtype = g.dtype
    orig_shape = g.shape
    out_features = orig_shape[-1]
    in_features = packed_qweight.shape[0] * 2
    num_groups = in_features // group_size
    batch_tokens = int(math.prod(orig_shape[:-1]))

    q_grouped = _unpack_int4_signed_grouped(packed_qweight, group_size)  # (G, B_g, N) int8
    g_2d = jnp.reshape(g.astype(jnp.float32), (batch_tokens, out_features))
    eff_scales = scales.astype(jnp.float32) / 7.0  # (G, 1, N)
    g_scaled = g_2d[None, :, :] * eff_scales  # (G, M, N)

    # Batched MXU backward contraction: (G, M, N) x (G, B_g, N) -> (G, M, B_g)
    dx_g = _dot_grouped_int8(
        g_scaled.astype(target_dtype),
        q_grouped,
        lhs_contract_dim=2,
        rhs_contract_dim=2,
        dtype=target_dtype,
    )
    dx = jnp.reshape(jnp.swapaxes(dx_g, 0, 1), (*orig_shape[:-1], in_features))
    return dx, None, None


_int4_mxu_linear_apply.defvjp(_int4_mxu_fwd, _int4_mxu_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(3,))
def _nf4_linear_apply(
    x: jax.Array,
    packed_qweight: jax.Array,
    scales: jax.Array,
    group_size: int,
) -> jax.Array:
    """Custom-VJP NF4 linear projection that prevents remat partial_eval from hoisting weights."""
    target_dtype = x.dtype
    w = dequantize_weight_int4(
        packed_qweight,
        scales,
        group_size=group_size,
        quant_type="nf4",
        dtype=target_dtype,
    )
    return jnp.matmul(x, w)


def _nf4_fwd(
    x: jax.Array,
    packed_qweight: jax.Array,
    scales: jax.Array,
    group_size: int,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    y = _nf4_linear_apply(x, packed_qweight, scales, group_size)
    return y, (packed_qweight, scales)


def _nf4_bwd(
    group_size: int,
    res: tuple[jax.Array, jax.Array],
    g: jax.Array,
) -> tuple[jax.Array, None, None]:
    packed_qweight, scales = res
    target_dtype = g.dtype
    w = dequantize_weight_int4(
        packed_qweight,
        scales,
        group_size=group_size,
        quant_type="nf4",
        dtype=target_dtype,
    )
    dx = jnp.matmul(g, jnp.swapaxes(w, 0, 1))
    return dx, None, None


_nf4_linear_apply.defvjp(_nf4_fwd, _nf4_bwd)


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
        if self.quant_type == "int4":
            # Fast MXU-native blocked INT4 path (no VPU codebook gather or float weight materialization)
            y = _int4_mxu_linear_apply(
                x,
                self.packed_qweight.value,
                self.scales.value,
                self.effective_group_size,
            )
        else:
            # NF4 codebook path wrapped in custom_vjp so remat never hoists BF16 weights
            y = _nf4_linear_apply(
                x,
                self.packed_qweight.value,
                self.scales.value,
                self.effective_group_size,
            )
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

