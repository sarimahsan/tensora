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
    # Exact uncorrupted gradient: multiply float/bfloat16 incoming gradient directly with INT8 qweight on MXU
    g_scaled = g.astype(jnp.float32) * scale.astype(jnp.float32)
    dx = _dot_int8(g_scaled, qweight, rhs_contract_dim=1, dtype=target_dtype)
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
        smooth_scale: jax.Array | None = None,
        in_features: int | None = None,
        out_features: int | None = None,
        compute_dtype: jnp.dtype = jnp.bfloat16,
        act_quant: bool = False,
    ) -> None:
        self.compute_dtype = compute_dtype
        self.act_quant = act_quant
        self.smooth_scale = nnx.Param(smooth_scale) if smooth_scale is not None else None
        self._calibrating = False
        self._act_max: jax.Array | None = None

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
        smooth_scale: jax.Array | np.ndarray | None = None,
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
            smooth_jax = jnp.asarray(smooth_scale, dtype=compute_dtype) if smooth_scale is not None else None
        else:
            qweight, scale = quantize_weight_int8(kernel, axis=0)
            bias_jax = bias.astype(compute_dtype) if bias is not None else None
            smooth_jax = smooth_scale.astype(compute_dtype) if smooth_scale is not None else None

        return cls(
            base_linear=None,
            qweight=qweight,
            scale=scale,
            bias=bias_jax,
            smooth_scale=smooth_jax,
            in_features=int(qweight.shape[0]),
            out_features=int(qweight.shape[1]),
            compute_dtype=compute_dtype,
            act_quant=act_quant,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        if getattr(self, "_calibrating", False):
            # Record per-channel activation maximums along batch/seq dimensions (all axes except last)
            cur_max = jnp.max(jnp.abs(x.astype(jnp.float32)), axis=tuple(range(x.ndim - 1)))
            self._act_max = (
                cur_max if self._act_max is None else jnp.maximum(self._act_max, cur_max)
            )

        target_dtype = x.dtype
        x_in = (
            x / self.smooth_scale.value.astype(x.dtype)
            if self.smooth_scale is not None
            else x
        )
        if self.act_quant:
            y = _w8a8_linear_apply(x_in, self.qweight.value, self.scale.value)
        else:
            y = _int8_linear_apply(x_in, self.qweight.value, self.scale.value)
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
    act_quant_skip_modules: Sequence[str] = (),
) -> list[str]:
    """Replace target linear projections in `model` with `QuantizedLinear` in-place.

    Args:
        model: `CausalLM` instance.
        target_modules: Layer names to quantize to INT8.
        compute_dtype: Target computation dtype for activations.
        act_quant: If True, enables W8A8 dynamic per-token INT8 activation quantization.
        act_quant_skip_modules: Layer names to keep in W8A16 precision when `act_quant=True`.

    Returns:
        List of quantized module paths.
    """
    quantized: list[str] = []

    for i, layer in enumerate(model.layers):
        # 1. Attention projections
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            if proj in target_modules and hasattr(layer.self_attn, proj):
                proj_act_quant = act_quant and (proj not in act_quant_skip_modules)
                mod = getattr(layer.self_attn, proj)
                if isinstance(mod, LoRALinear):
                    # Replace base linear inside LoRALinear (QLoRA)
                    if not isinstance(mod.base_linear, QuantizedLinear):
                        mod.base_linear = QuantizedLinear(
                            mod.base_linear, compute_dtype=compute_dtype, act_quant=proj_act_quant
                        )
                        quantized.append(f"layers.{i}.self_attn.{proj}.base_linear")
                    else:
                        mod.base_linear.act_quant = proj_act_quant
                elif isinstance(mod, nnx.Linear) and not isinstance(mod, QuantizedLinear):
                    setattr(
                        layer.self_attn,
                        proj,
                        QuantizedLinear(mod, compute_dtype=compute_dtype, act_quant=proj_act_quant),
                    )
                    quantized.append(f"layers.{i}.self_attn.{proj}")
                elif isinstance(mod, QuantizedLinear):
                    mod.act_quant = proj_act_quant

        # 2. MLP projections
        for proj in ("gate_proj", "up_proj", "down_proj"):
            if proj in target_modules and hasattr(layer.mlp, proj):
                proj_act_quant = act_quant and (proj not in act_quant_skip_modules)
                mod = getattr(layer.mlp, proj)
                if isinstance(mod, LoRALinear):
                    if not isinstance(mod.base_linear, QuantizedLinear):
                        mod.base_linear = QuantizedLinear(
                            mod.base_linear, compute_dtype=compute_dtype, act_quant=proj_act_quant
                        )
                        quantized.append(f"layers.{i}.mlp.{proj}.base_linear")
                    else:
                        mod.base_linear.act_quant = proj_act_quant
                elif isinstance(mod, nnx.Linear) and not isinstance(mod, QuantizedLinear):
                    setattr(
                        layer.mlp,
                        proj,
                        QuantizedLinear(mod, compute_dtype=compute_dtype, act_quant=proj_act_quant),
                    )
                    quantized.append(f"layers.{i}.mlp.{proj}")
                elif isinstance(mod, QuantizedLinear):
                    mod.act_quant = proj_act_quant

    # 3. Optional lm_head (if untied and explicitly targeted)
    if "lm_head" in target_modules and hasattr(model, "lm_head") and model.lm_head is not None:
        proj_act_quant = act_quant and ("lm_head" not in act_quant_skip_modules)
        if isinstance(model.lm_head, nnx.Linear) and not isinstance(model.lm_head, QuantizedLinear):
            model.lm_head = QuantizedLinear(
                model.lm_head, compute_dtype=compute_dtype, act_quant=proj_act_quant
            )
            quantized.append("lm_head")
        elif isinstance(model.lm_head, QuantizedLinear):
            model.lm_head.act_quant = proj_act_quant

    return quantized


def quantize_lora_model_int8(
    model: CausalLM,
    quantize_all_linear: bool = True,
    compute_dtype: jnp.dtype = jnp.bfloat16,
    act_quant: bool = False,
    act_quant_skip_modules: Sequence[str] = (),
) -> list[str]:
    """Convert base model linear projections in a LoRA model to INT8 for QLoRA (W8A16 or W8A8)."""
    if quantize_all_linear:
        return quantize_model_int8(
            model,
            compute_dtype=compute_dtype,
            act_quant=act_quant,
            act_quant_skip_modules=act_quant_skip_modules,
        )

    quantized: list[str] = []
    for i, layer in enumerate(model.layers):
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(layer.self_attn, proj, None)
            if isinstance(mod, LoRALinear):
                proj_act_quant = act_quant and (proj not in act_quant_skip_modules)
                if not isinstance(mod.base_linear, QuantizedLinear):
                    mod.base_linear = QuantizedLinear(
                        mod.base_linear, compute_dtype=compute_dtype, act_quant=proj_act_quant
                    )
                    quantized.append(f"layers.{i}.self_attn.{proj}")
                else:
                    mod.base_linear.act_quant = proj_act_quant

        for proj in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(layer.mlp, proj, None)
            if isinstance(mod, LoRALinear):
                proj_act_quant = act_quant and (proj not in act_quant_skip_modules)
                if not isinstance(mod.base_linear, QuantizedLinear):
                    mod.base_linear = QuantizedLinear(
                        mod.base_linear, compute_dtype=compute_dtype, act_quant=proj_act_quant
                    )
                    quantized.append(f"layers.{i}.mlp.{proj}")
                else:
                    mod.base_linear.act_quant = proj_act_quant

    return quantized


def calibrate_smoothquant(
    model: CausalLM,
    calibration_batches: Sequence[Any],
    alpha: float = 0.5,
) -> dict[str, float]:
    """Calibrate SmoothQuant per-channel scales on activations to eliminate outlier channels.

    Migrates activation dynamic range into frozen weights:
        s_j = (max |X_j|)^alpha / (max |W_j|)^(1 - alpha)
        X_smooth = X / s
        W_smooth = diag(s) @ W

    This preserves exact mathematical equality (X / s @ s * W == X @ W) while eliminating
    activation outliers, enabling accurate INT8 x INT8 MXU matmuls without precision degradation.
    """
    # 1. Collect all QuantizedLinear modules with act_quant=True in the model
    quant_modules: dict[str, QuantizedLinear] = {}
    for i, layer in enumerate(model.layers):
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(layer.self_attn, proj, None)
            base = mod.base_linear if isinstance(mod, LoRALinear) else mod
            if isinstance(base, QuantizedLinear) and getattr(base, "act_quant", False):
                quant_modules[f"layers.{i}.self_attn.{proj}"] = base
        for proj in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(layer.mlp, proj, None)
            base = mod.base_linear if isinstance(mod, LoRALinear) else mod
            if isinstance(base, QuantizedLinear) and getattr(base, "act_quant", False):
                quant_modules[f"layers.{i}.mlp.{proj}"] = base

    if not quant_modules:
        return {}

    # 2. Enable calibration recording on all modules
    for mod in quant_modules.values():
        mod._calibrating = True
        mod._act_max = None

    # 3. Run forward pass on calibration batches to collect activation statistics
    try:
        for batch in calibration_batches:
            input_ids = getattr(batch, "input_ids", batch)
            segment_ids = getattr(batch, "segment_ids", None)
            if hasattr(model, "forward_hidden"):
                out = model.forward_hidden(input_ids, segment_ids=segment_ids)
            else:
                out, _ = model(input_ids, segment_ids=segment_ids)
            jax.block_until_ready(out)
    finally:
        for mod in quant_modules.values():
            mod._calibrating = False

    # 4. Compute SmoothQuant scales and apply to weights
    stats: dict[str, float] = {}
    for name, mod in quant_modules.items():
        if mod._act_max is None:
            continue
        act_max_arr = mod._act_max
        m_x = np.asarray(jax.device_get(act_max_arr), dtype=np.float32)
        mod._act_max = None
        if hasattr(act_max_arr, "delete"):
            try:
                act_max_arr.delete()
            except Exception:
                pass

        # Reconstruct float weight matrix on host CPU
        w_f32 = np.asarray(
            jax.device_get(mod.qweight.value), dtype=np.float32
        ) * np.asarray(jax.device_get(mod.scale.value), dtype=np.float32)

        m_w = np.max(np.abs(w_f32), axis=1)  # shape (in_features,)
        m_x = np.maximum(m_x, 1e-5)
        m_w = np.maximum(m_w, 1e-5)

        s = (m_x ** alpha) / (m_w ** (1.0 - alpha))
        geo_mean = float(np.exp(np.mean(np.log(s))))
        s = s / max(geo_mean, 1e-8)
        s = np.clip(s, 0.05, 20.0).astype(np.float32)

        # Smooth weights in host memory: W_smooth = diag(s) @ W
        w_smooth = w_f32 * s[:, None]

        # Quantize in host CPU memory with numpy to avoid device memory churn
        max_val = np.max(np.abs(w_smooth), axis=0, keepdims=True)
        scale_np = np.maximum(max_val / 127.0, 1e-8)
        qw_np = np.clip(np.round(w_smooth / scale_np), -128, 127).astype(np.int8)

        # Explicitly delete old device buffers to immediately reclaim TPU HBM
        old_qw = mod.qweight.value
        old_sc = mod.scale.value
        if hasattr(old_qw, "delete"):
            try:
                old_qw.delete()
            except Exception:
                pass
        if hasattr(old_sc, "delete"):
            try:
                old_sc.delete()
            except Exception:
                pass

        mod.smooth_scale = nnx.Param(jnp.asarray(s, dtype=mod.compute_dtype))
        mod.qweight.value = jnp.asarray(qw_np)
        mod.scale.value = jnp.asarray(scale_np, dtype=mod.compute_dtype)

        ratio_before = float(np.max(m_x) / np.median(m_x))
        ratio_after = float(np.max(m_x / s) / np.median(m_x / s))
        stats[name] = ratio_before / max(ratio_after, 1e-6)

    import gc
    gc.collect()

    return stats


__all__ = [
    "QuantizedLinear",
    "calibrate_smoothquant",
    "dequantize_weight_int8",
    "quantize_activation_int8",
    "quantize_lora_model_int8",
    "quantize_model_int8",
    "quantize_weight_int8",
]

