"""LoRALinear layer module for Flax NNX supporting Standard LoRA, PiSSA-QLoRA, and DoRA."""

from __future__ import annotations

import math
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np


class LoRAParam(nnx.Param):
    """Marker type for trainable LoRA / DoRA adapter parameters."""

    pass


class FrozenAdapterState(nnx.Variable):
    """Frozen reference state (such as initial PiSSA singular factors) excluded from Optax updates."""
    pass

def compute_pissa_svd_init(
    weight: jax.Array | np.ndarray,
    r: int,
    scaling: float,
    *,
    n_iter: int = 2,
    seed: int = 42,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute Principal Singular Value Adaptation (PiSSA) initialization and outlier-stripped residual.

    Decomposes `weight` (shape `(in_features, out_features)`) via fast randomized subspace SVD:
        W = U_r @ diag(S_r) @ V_r^T + W_residual
    and sets:
        A_0 = U_r @ sqrt(S_r) / sqrt(scaling)
        B_0 = sqrt(S_r) @ V_r^T / sqrt(scaling)
        W_residual = W - scaling * (A_0 @ B_0)

    Because high-magnitude singular values (and weight outliers) are extracted into FP32 `(A_0, B_0)`,
    subsequently quantizing `W_residual` to INT8/INT4 yields significantly lower quantization error
    while preserving `W_residual + scaling * A_0 @ B_0 == W` at step 0.
    """
    w_np = np.asarray(weight, dtype=np.float32)
    in_features, out_features = w_np.shape
    min_dim = min(in_features, out_features)
    if r > min_dim:
        raise ValueError(f"PiSSA rank r={r} cannot exceed min(in_features, out_features)={min_dim}")

    # Use randomized subspace iteration when matrix is large, or exact SVD when small
    oversample = min(8, min_dim - r)
    k_sub = r + oversample
    if min_dim <= 256 or k_sub >= min_dim // 2:
        u, s, vt = np.linalg.svd(w_np, full_matrices=False)
        u_r = u[:, :r]
        s_r = s[:r]
        vt_r = vt[:r, :]
    else:
        rng = np.random.default_rng(seed)
        omega = rng.standard_normal((out_features, k_sub), dtype=np.float32)
        y = w_np @ omega
        for _ in range(max(0, n_iter)):
            q_tmp, _ = np.linalg.qr(y, mode="reduced")
            z_tmp, _ = np.linalg.qr(w_np.T @ q_tmp, mode="reduced")
            y = w_np @ z_tmp
        q_basis, _ = np.linalg.qr(y, mode="reduced")
        b_small = q_basis.T @ w_np  # (k_sub, out_features)
        u_hat, s, vt = np.linalg.svd(b_small, full_matrices=False)
        u_r = (q_basis @ u_hat)[:, :r]
        s_r = s[:r]
        vt_r = vt[:r, :]

    inv_sqrt_scale = 1.0 / math.sqrt(max(scaling, 1e-8))
    sqrt_s = np.sqrt(np.maximum(s_r, 0.0)) * inv_sqrt_scale

    a_init = jnp.asarray(u_r * sqrt_s[None, :], dtype=jnp.float32)  # (in_features, r)
    b_init = jnp.asarray(sqrt_s[:, None] * vt_r, dtype=jnp.float32)  # (r, out_features)
    w_res = jnp.asarray(w_np, dtype=jnp.float32) - float(scaling) * jnp.matmul(
        a_init, b_init, precision=jax.lax.Precision.HIGHEST
    )

    return (
        a_init,
        b_init,
        w_res.astype(weight.dtype),
    )


def _extract_base_weight_f32(base_linear: Any) -> jax.Array:
    """Reconstruct float32 weight matrix `(in_features, out_features)` from any base linear layer."""
    if hasattr(base_linear, "qweight") and hasattr(base_linear, "scale"):
        w = base_linear.qweight.value.astype(jnp.float32) * base_linear.scale.value.astype(
            jnp.float32
        )
        if getattr(base_linear, "smooth_scale", None) is not None:
            w = w / base_linear.smooth_scale.value.astype(jnp.float32)[:, None]
        return w
    if hasattr(base_linear, "packed_qweight") and hasattr(base_linear, "scales"):
        from tensora.quant.int4 import dequantize_weight_int4

        return dequantize_weight_int4(
            base_linear.packed_qweight.value,
            base_linear.scales.value,
            group_size=base_linear.effective_group_size,
            quant_type=base_linear.quant_type,
            dtype=jnp.float32,
        )
    if hasattr(base_linear, "kernel"):
        return base_linear.kernel.value.astype(jnp.float32)
    raise AttributeError(f"Unsupported base_linear type for weight extraction: {type(base_linear)}")


def _update_base_weight(base_linear: Any, new_weight: jax.Array) -> None:
    """Update `base_linear` in-place with `new_weight` (re-quantizing if INT8/INT4)."""
    if hasattr(base_linear, "qweight") and hasattr(base_linear, "scale"):
        from tensora.quant.int8 import quantize_weight_int8

        w_to_quant = new_weight
        if getattr(base_linear, "smooth_scale", None) is not None:
            w_to_quant = new_weight * base_linear.smooth_scale.value.astype(new_weight.dtype)[:, None]
        qw, sc = quantize_weight_int8(w_to_quant.astype(base_linear.compute_dtype), axis=0)
        base_linear.qweight.value = qw
        base_linear.scale.value = sc
    elif hasattr(base_linear, "packed_qweight") and hasattr(base_linear, "scales"):
        from tensora.quant.int4 import quantize_weight_int4

        pqw, sc, _ = quantize_weight_int4(
            new_weight.astype(base_linear.compute_dtype),
            group_size=base_linear.effective_group_size,
            quant_type=base_linear.quant_type,
        )
        base_linear.packed_qweight.value = pqw
        base_linear.scales.value = sc
    elif hasattr(base_linear, "kernel"):
        base_linear.kernel.value = new_weight.astype(base_linear.kernel.value.dtype)
    else:
        raise AttributeError(f"Unsupported base_linear type for weight update: {type(base_linear)}")


class LoRALinear(nnx.Module):
    """Wraps a Linear / QuantizedLinear layer with LoRA, PiSSA-QLoRA, or DoRA adaptation.

    Features:
      - `init_mode="standard"`: Kaiming normal `A`, zero `B` (`Delta W = 0` at step 0).
      - `init_mode="pissa"`: Principal Singular Value Adaptation (extracts top-`r` SVD components
        into `A_0, B_0` and leaves the outlier-stripped residual `W - scaling * A_0 @ B_0` in
        `base_linear`, reducing quantization error by ~40-60% and accelerating convergence).
      - `use_dora=True`: Weight-Decomposed Low-Rank Adaptation (decouples trainable column-wise
        magnitude vector `dora_magnitude` from directional updates).
    """

    def __init__(
        self,
        base_linear: nnx.Linear,
        r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
        *,
        init_mode: str = "standard",
        use_dora: bool = False,
        adapter_dtype: jnp.dtype = jnp.float32,
        rngs: nnx.Rngs,
    ) -> None:
        if r <= 0:
            raise ValueError(f"LoRA rank r must be positive, got {r}")
        if init_mode not in ("standard", "pissa"):
            raise ValueError(f"Unsupported init_mode='{init_mode}'. Choose 'standard' or 'pissa'.")

        self.base_linear = base_linear
        self.r = r
        self.lora_alpha = float(lora_alpha)
        self.scaling = self.lora_alpha / float(self.r)
        self.lora_dropout_rate = lora_dropout
        self.init_mode = init_mode
        self.use_dora = use_dora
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

        if init_mode == "pissa":
            w_orig = _extract_base_weight_f32(base_linear)
            a_init_f32, b_init_f32, w_res = compute_pissa_svd_init(
                w_orig, r=self.r, scaling=self.scaling
            )
            _update_base_weight(self.base_linear, w_res)
            a_init = a_init_f32.astype(adapter_dtype)
            b_init = b_init_f32.astype(adapter_dtype)
            self.pissa_a_init: FrozenAdapterState | None = FrozenAdapterState(
                jnp.array(a_init, copy=True)
            )
            self.pissa_b_init: FrozenAdapterState | None = FrozenAdapterState(
                jnp.array(b_init, copy=True)
            )
        else:
            a_std = 1.0 / math.sqrt(self.r)
            key_a = rngs.params()
            a_init = jax.random.normal(key_a, (in_features, r), dtype=adapter_dtype) * a_std
            b_init = jnp.zeros((r, out_features), dtype=adapter_dtype)
            self.pissa_a_init = None
            self.pissa_b_init = None

        self.lora_a = LoRAParam(a_init)
        self.lora_b = LoRAParam(b_init)

        if self.use_dora:
            # Initialize DoRA column-wise magnitude vector m = ||W_0 + s * A_0 @ B_0||_2
            w_eff = _extract_base_weight_f32(self.base_linear) + self.scaling * jnp.matmul(
                self.lora_a.value.astype(jnp.float32),
                self.lora_b.value.astype(jnp.float32),
                precision=jax.lax.Precision.HIGHEST,
            )
            col_norm = jnp.linalg.norm(w_eff, axis=0, keepdims=True).astype(adapter_dtype)
            self.dora_magnitude: LoRAParam | None = LoRAParam(col_norm)
        else:
            self.dora_magnitude = None

    def apply_pissa_to_quantized_base(self) -> None:
        """Extract principal SVD components and re-quantize `base_linear` when quantized after injection."""
        w_orig = _extract_base_weight_f32(self.base_linear)
        a_init_f32, b_init_f32, w_res = compute_pissa_svd_init(
            w_orig, r=self.r, scaling=self.scaling
        )
        _update_base_weight(self.base_linear, w_res)
        a_init = a_init_f32.astype(self.adapter_dtype)
        b_init = b_init_f32.astype(self.adapter_dtype)
        self.lora_a.value = a_init
        self.lora_b.value = b_init
        self.pissa_a_init = FrozenAdapterState(a_init)
        self.pissa_b_init = FrozenAdapterState(b_init)
        self.init_mode = "pissa"

    def __call__(self, x: jax.Array) -> jax.Array:
        # Base model forward pass (frozen weights)
        base_out = self.base_linear(x)

        # LoRA forward pass: x @ A @ B * scaling
        x_adapter = x.astype(self.adapter_dtype)
        lora_h = jnp.matmul(
            x_adapter,
            self.lora_a.value,
            precision=jax.lax.Precision.HIGHEST,
        )
        lora_out = (
            jnp.matmul(
                lora_h,
                self.lora_b.value,
                precision=jax.lax.Precision.HIGHEST,
            )
            * self.scaling
        )

        if not self.use_dora or self.dora_magnitude is None:
            return base_out + lora_out.astype(x.dtype)

        # DoRA (Weight-Decomposed Low-Rank Adaptation):
        # Detach column-norm gradient flow through W_0 + s * A @ B as in Liu et al. (ICML 2024 Sec 3.3)
        # so no dense float32 backward weight matrix is materialized in HBM.
        w_base = _extract_base_weight_f32(self.base_linear)
        delta_w = jax.lax.stop_gradient(
            jnp.matmul(
                self.lora_a.value.astype(jnp.float32),
                self.lora_b.value.astype(jnp.float32),
                precision=jax.lax.Precision.HIGHEST,
            )
            * self.scaling
        )
        col_norm = jnp.linalg.norm(w_base + delta_w, axis=0, keepdims=True)
        mag_scale = (self.dora_magnitude.value.astype(jnp.float32) / jnp.maximum(col_norm, 1e-8)).astype(
            x.dtype
        )

        # Handle optional bias inside base_linear when scaling direction
        bias_val = getattr(self.base_linear, "bias", None)
        if bias_val is not None and bias_val.value is not None:
            b_cast = bias_val.value.astype(x.dtype)
            dir_out = (base_out - b_cast) + lora_out.astype(x.dtype)
            return dir_out * mag_scale + b_cast

        return (base_out + lora_out.astype(x.dtype)) * mag_scale

    def get_export_factors(self) -> tuple[jax.Array, jax.Array]:
        """Return `(lora_a, lora_b)` relative to the original unmodified base weight `W_0`.

        For `init_mode == "pissa"`, the residual base weight is `W_res = W_0 - s * A_0 @ B_0`,
        so the net adaptation relative to the unmodified Hugging Face base model `W_0` is:
            Delta W = s * (A @ B - A_0 @ B_0)
        We project `A @ B - A_0 @ B_0` back to rank `r` via exact SVD on the tiny `2r x 2r` core
        so the exported adapter keeps rank `r` and loads into unmodified HF PEFT / vLLM models!
        """
        if (
            self.init_mode != "pissa"
            or self.pissa_a_init is None
            or self.pissa_b_init is None
        ):
            return self.lora_a.value, self.lora_b.value

        a_curr = np.asarray(self.lora_a.value, dtype=np.float32)
        b_curr = np.asarray(self.lora_b.value, dtype=np.float32)
        a_init = np.asarray(self.pissa_a_init.value, dtype=np.float32)
        b_init = np.asarray(self.pissa_b_init.value, dtype=np.float32)

        # Delta = A @ B - A_0 @ B_0 = [A, -A_0] @ [B; B_0]
        a_cat = np.concatenate([a_curr, -a_init], axis=1)  # (in_features, 2r)
        b_cat = np.concatenate([b_curr, b_init], axis=0)  # (2r, out_features)

        # Fast rank-r compression via QR + tiny (2r x 2r) SVD
        q_a, r_a = np.linalg.qr(a_cat, mode="reduced")
        q_b, r_b = np.linalg.qr(b_cat.T, mode="reduced")
        core = r_a @ r_b.T  # (2r, 2r)
        u_c, s_c, vt_c = np.linalg.svd(core, full_matrices=False)

        r = self.r
        sqrt_s = np.sqrt(np.maximum(s_c[:r], 0.0))
        a_exp = (q_a @ u_c[:, :r]) * sqrt_s[None, :]
        b_exp = (sqrt_s[:, None] * vt_c[:r, :]) @ q_b.T
        return (
            jnp.asarray(a_exp, dtype=self.adapter_dtype),
            jnp.asarray(b_exp, dtype=self.adapter_dtype),
        )

    def merge_weights(self) -> None:
        """Fold LoRA / PiSSA / DoRA weights back into the base linear kernel."""
        delta_w = (
            jnp.matmul(
                self.lora_a.value.astype(jnp.float32),
                self.lora_b.value.astype(jnp.float32),
                precision=jax.lax.Precision.HIGHEST,
            )
            * self.scaling
        )
        w_merged = _extract_base_weight_f32(self.base_linear) + delta_w

        if self.use_dora and self.dora_magnitude is not None:
            col_norm = jnp.linalg.norm(w_merged, axis=0, keepdims=True)
            w_merged = w_merged * (
                self.dora_magnitude.value.astype(jnp.float32) / jnp.maximum(col_norm, 1e-8)
            )
            self.dora_magnitude.value = jnp.linalg.norm(
                w_merged, axis=0, keepdims=True
            ).astype(self.adapter_dtype)

        _update_base_weight(self.base_linear, w_merged)

        # Zero out LoRA B (and clear PiSSA offset) so subsequent calls don't double-count
        self.lora_b.value = jnp.zeros_like(self.lora_b.value)
        self.pissa_a_init = None
        self.pissa_b_init = None
        self.init_mode = "standard"
