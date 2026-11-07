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


def quantize_activation_int8(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Dynamically quantize an activation or gradient tensor per-token along `axis=-1` to INT8.

    Returns:
        Tuple of `(x_int8, act_scale)` where `x_int8` is `jnp.int8` of shape `(..., features)`
        and `act_scale` has shape `(..., 1)` in `x.dtype`.
    """
    x_f32 = x.astype(jnp.float32)
    max_val = jnp.max(jnp.abs(x_f32), axis=-1, keepdims=True)
    act_scale = jnp.maximum(max_val / 127.0, 1e-8)
    x_int8 = jnp.clip(jnp.round(x_f32 / act_scale), -128.0, 127.0).astype(jnp.int8)
    return x_int8, act_scale.astype(x.dtype)


def _dot_int8_w8a8(
    lhs_int8: jax.Array,
    rhs_int8: jax.Array,
    rhs_contract_dim: int,
) -> jax.Array:
    """Execute native INT8 x INT8 -> INT32 systolic array matmul on TPU MXU."""
    dnums = (((lhs_int8.ndim - 1,), (rhs_contract_dim,)), ((), ()))
    return jax.lax.dot_general(
        lhs_int8,
        rhs_int8,
        dimension_numbers=dnums,
        preferred_element_type=jnp.int32,
    )


@jax.custom_vjp
def _w8a8_linear_apply(x: jax.Array, qweight: jax.Array, scale: jax.Array) -> jax.Array:
    """True W8A8 dynamic per-token INT8 x INT8 MXU linear projection with custom VJP.

    Quantizes both forward activations `x` and backward gradients `g` per-token to `int8`
    on the fly, feeding `int8 x int8 -> int32` directly into the TPU v5e/v6e MXU (2x peak
    TOPS over BF16) while saving zero dequantized weight residuals in HBM.
    """
    target_dtype = x.dtype
    x_int8, x_scale = quantize_activation_int8(x)
    acc_i32 = _dot_int8_w8a8(x_int8, qweight, rhs_contract_dim=0)
    combined_scale = x_scale.astype(jnp.float32) * scale.astype(jnp.float32)
    return (acc_i32.astype(jnp.float32) * combined_scale).astype(target_dtype)


def _w8a8_linear_fwd(
    x: jax.Array,
    qweight: jax.Array,
    scale: jax.Array,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    y = _w8a8_linear_apply(x, qweight, scale)
    return y, (qweight, scale)


def _w8a8_linear_bwd(
    res: tuple[jax.Array, jax.Array],
    g: jax.Array,
) -> tuple[jax.Array, None, None]:
    qweight, scale = res
    target_dtype = g.dtype
    g_scaled = g.astype(jnp.float32) * scale.astype(jnp.float32)
    g_int8, g_act_scale = quantize_activation_int8(g_scaled)
    dx_i32 = _dot_int8_w8a8(g_int8, qweight, rhs_contract_dim=1)
    dx = (dx_i32.astype(jnp.float32) * g_act_scale.astype(jnp.float32)).astype(target_dtype)
    return dx, None, None


_w8a8_linear_apply.defvjp(_w8a8_linear_fwd, _w8a8_linear_bwd)


def _dot_int8(
    lhs: jax.Array,
    rhs_int8: jax.Array,
    rhs_contract_dim: int,
    dtype: jnp.dtype,
) -> jax.Array:
    """Multiply float `lhs` with int8 `rhs_int8` along `rhs_contract_dim` without materializing float weights."""
    dnums = (((lhs.ndim - 1,), (rhs_contract_dim,)), ((), ()))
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


@jax.custom_vjp
def _int8_linear_apply(x: jax.Array, qweight: jax.Array, scale: jax.Array) -> jax.Array:
    """Memory-efficient INT8 linear projection: (x @ qweight) * scale with custom VJP.

    Prevents JAX autodiff and remat partial evaluation from hoisting and saving dequantized
    bfloat16 weight matrices (`qweight.astype(bf16) * scale`) across all layers in HBM.
    """
    target_dtype = x.dtype
    out = _dot_int8(x, qweight, rhs_contract_dim=0, dtype=target_dtype)
    return out * scale.astype(target_dtype)


def _int8_linear_fwd(
    x: jax.Array,
    qweight: jax.Array,
    scale: jax.Array,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    y = _int8_linear_apply(x, qweight, scale)
    # Save only the frozen int8 qweight and 1D scale references (0 bytes of extra HBM!)
    return y, (qweight, scale)


def _int8_linear_bwd(
    res: tuple[jax.Array, jax.Array],
    g: jax.Array,
) -> tuple[jax.Array, None, None]:
    qweight, scale = res
    target_dtype = g.dtype
    g_scaled = g * scale.astype(target_dtype)
    # Contract last axis of g_scaled (out_features) with axis 1 of qweight (out_features)
    dx = _dot_int8(g_scaled, qweight, rhs_contract_dim=1, dtype=target_dtype)
    return dx, None, None


_int8_linear_apply.defvjp(_int8_linear_fwd, _int8_linear_bwd)


class QuantizedLinear(nnx.Module):
    """Linear layer storing frozen base weights in INT8 with per-channel scales.

    Cuts weight memory footprint by 50% compared to bfloat16 (75% vs float32).
    XLA fuses the on-the-fly dequantization and matmul into TPU systolic array operations.
    """

    def __init__(
        self,
        base_linear: nnx.Linear | None = None,
        *,
        qweight: jax.Array | None = None,
        scale: jax.Array | None = None,
        bias: jax.Array | None = None,
        in_features: int | None = None,
        out_features: int | None = None,
        compute_dtype: jnp.dtype = jnp.bfloat16,
        act_quant: bool = False,
    ) -> None:
        self.compute_dtype = compute_dtype
        self.act_quant = act_quant

        if base_linear is not None:
            kernel = base_linear.kernel.value
            in_f, out_f = kernel.shape
            self.in_features = in_f
            self.out_features = out_f
            qw, sc = quantize_weight_int8(kernel, axis=0)
            self.qweight = nnx.Param(qw)
            self.scale = nnx.Param(sc)
            if base_linear.bias is not None:
                self.bias = nnx.Param(base_linear.bias.value.astype(compute_dtype))
            else:
                self.bias = None
        elif qweight is not None and scale is not None:
            self.in_features = in_features or qweight.shape[0]
            self.out_features = out_features or qweight.shape[1]
            self.qweight = nnx.Param(qweight)
            self.scale = nnx.Param(scale)
            self.bias = nnx.Param(bias.astype(compute_dtype)) if bias is not None else None
        else:
            raise ValueError("Either base_linear or (qweight, scale) must be provided.")

    @property
    def kernel(self) -> nnx.Param:
        """Alias so modules expecting .kernel (e.g. parameter inspection) resolve to .qweight."""
        return self.qweight

    @classmethod
    def from_kernel(
        cls,
        kernel: jax.Array | np.ndarray,
        bias: jax.Array | np.ndarray | None = None,
        compute_dtype: jnp.dtype = jnp.bfloat16,
        act_quant: bool = False,
    ) -> QuantizedLinear:
        """Construct QuantizedLinear directly from an unquantized kernel, performing quantization on-the-fly."""
        if isinstance(kernel, np.ndarray):
            # Quantize in host CPU memory with numpy to minimize TPU HBM transfer
            w_f32 = kernel.astype(np.float32)
            max_val = np.max(np.abs(w_f32), axis=0, keepdims=True)
            scale_np = np.maximum(max_val / 127.0, 1e-8)
            qweight_np = np.clip(np.round(w_f32 / scale_np), -128, 127).astype(np.int8)
            qweight = jnp.asarray(qweight_np)
            scale = jnp.asarray(scale_np, dtype=compute_dtype)
            bias_jax = jnp.asarray(bias, dtype=compute_dtype) if bias is not None else None
        else:
            qweight, scale = quantize_weight_int8(kernel, axis=0)
            bias_jax = bias.astype(compute_dtype) if bias is not None else None

        return cls(
            base_linear=None,
            qweight=qweight,
            scale=scale,
            bias=bias_jax,
            in_features=int(qweight.shape[0]),
            out_features=int(qweight.shape[1]),
            compute_dtype=compute_dtype,
            act_quant=act_quant,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        target_dtype = x.dtype
        if self.act_quant:
            y = _w8a8_linear_apply(x, self.qweight.value, self.scale.value)
        else:
            y = _int8_linear_apply(x, self.qweight.value, self.scale.value)
        if self.bias is not None:
            y = y + self.bias.value.astype(target_dtype)
        return y


def quantize_model_int8(
    model: CausalLM,
    target_modules: Sequence[str] = (
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
    ),
    compute_dtype: jnp.dtype = jnp.bfloat16,
    act_quant: bool = False,
) -> list[str]:
    """Replace target linear projections in `model` with `QuantizedLinear` in-place.

    Args:
        model: `CausalLM` instance.
        target_modules: Layer names to quantize to INT8.
        compute_dtype: Target computation dtype for activations.
        act_quant: If True, enables W8A8 dynamic per-token INT8 activation & gradient quantization.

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
                        mod.base_linear = QuantizedLinear(
                            mod.base_linear, compute_dtype=compute_dtype, act_quant=act_quant
                        )
                        quantized.append(f"layers.{i}.self_attn.{proj}.base_linear")
                    else:
                        mod.base_linear.act_quant = act_quant
                elif isinstance(mod, nnx.Linear) and not isinstance(mod, QuantizedLinear):
                    setattr(
                        layer.self_attn,
                        proj,
                        QuantizedLinear(mod, compute_dtype=compute_dtype, act_quant=act_quant),
                    )
                    quantized.append(f"layers.{i}.self_attn.{proj}")
                elif isinstance(mod, QuantizedLinear):
                    mod.act_quant = act_quant

        # 2. MLP projections
        for proj in ("gate_proj", "up_proj", "down_proj"):
            if proj in target_modules and hasattr(layer.mlp, proj):
                mod = getattr(layer.mlp, proj)
                if isinstance(mod, LoRALinear):
                    if not isinstance(mod.base_linear, QuantizedLinear):
                        mod.base_linear = QuantizedLinear(
                            mod.base_linear, compute_dtype=compute_dtype, act_quant=act_quant
                        )
                        quantized.append(f"layers.{i}.mlp.{proj}.base_linear")
                    else:
                        mod.base_linear.act_quant = act_quant
                elif isinstance(mod, nnx.Linear) and not isinstance(mod, QuantizedLinear):
                    setattr(
                        layer.mlp,
                        proj,
                        QuantizedLinear(mod, compute_dtype=compute_dtype, act_quant=act_quant),
                    )
                    quantized.append(f"layers.{i}.mlp.{proj}")
                elif isinstance(mod, QuantizedLinear):
                    mod.act_quant = act_quant

    # 3. Optional lm_head (if untied and explicitly targeted)
    if "lm_head" in target_modules and hasattr(model, "lm_head") and model.lm_head is not None:
        if isinstance(model.lm_head, nnx.Linear) and not isinstance(model.lm_head, QuantizedLinear):
            model.lm_head = QuantizedLinear(
                model.lm_head, compute_dtype=compute_dtype, act_quant=act_quant
            )
            quantized.append("lm_head")
        elif isinstance(model.lm_head, QuantizedLinear):
            model.lm_head.act_quant = act_quant

    return quantized


def quantize_lora_model_int8(
    model: CausalLM,
    quantize_all_linear: bool = True,
    compute_dtype: jnp.dtype = jnp.bfloat16,
    act_quant: bool = False,
) -> list[str]:
    """Convert base model linear projections in a LoRA model to INT8 for QLoRA (W8A16 or W8A8)."""
    if quantize_all_linear:
        return quantize_model_int8(model, compute_dtype=compute_dtype, act_quant=act_quant)

    quantized: list[str] = []
    for i, layer in enumerate(model.layers):
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(layer.self_attn, proj, None)
            if isinstance(mod, LoRALinear):
                if not isinstance(mod.base_linear, QuantizedLinear):
                    mod.base_linear = QuantizedLinear(
                        mod.base_linear, compute_dtype=compute_dtype, act_quant=act_quant
                    )
                    quantized.append(f"layers.{i}.self_attn.{proj}")
                else:
                    mod.base_linear.act_quant = act_quant

        for proj in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(layer.mlp, proj, None)
            if isinstance(mod, LoRALinear):
                if not isinstance(mod.base_linear, QuantizedLinear):
                    mod.base_linear = QuantizedLinear(
                        mod.base_linear, compute_dtype=compute_dtype, act_quant=act_quant
                    )
                    quantized.append(f"layers.{i}.mlp.{proj}")
                else:
                    mod.base_linear.act_quant = act_quant

    return quantized


__all__ = [
    "QuantizedLinear",
    "dequantize_weight_int8",
    "quantize_activation_int8",
    "quantize_lora_model_int8",
    "quantize_model_int8",
    "quantize_weight_int8",
]

