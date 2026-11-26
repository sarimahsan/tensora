"""Sharding transformations for packed batches and model parameters across a TPU mesh."""

from __future__ import annotations

import gc
from typing import Any, Literal

from flax import nnx
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from tensora.data.packer import PackedBatch
from tensora.lora.layer import LoRALinear
from tensora.model.decoder import CausalLM


def shard_packed_batch(
    batch: PackedBatch,
    mesh: Mesh,
    axis_name: str = "data",
) -> PackedBatch:
    """Shard a `PackedBatch` along the batch dimension (dim 0) across `axis_name`.

    Args:
        batch: Packed batch with shape `(batch_size, seq_len)`.
        mesh: Active JAX device mesh.
        axis_name: Name of the mesh axis to distribute the batch over (default: `"data"`).

    Returns:
        A new `PackedBatch` whose arrays are sharded according to `P(axis_name, None)`.
    """
    sharding = NamedSharding(mesh, P(axis_name, None))

    return PackedBatch(
        input_ids=jax.device_put(batch.input_ids, sharding),
        labels=jax.device_put(batch.labels, sharding),
        segment_ids=jax.device_put(batch.segment_ids, sharding),
        loss_mask=jax.device_put(batch.loss_mask, sharding),
    )


def replicate_packed_batch(
    batch: PackedBatch,
    mesh: Mesh,
) -> PackedBatch:
    """Replicate a `PackedBatch` across all devices in `mesh` (`P()`).

    Used for evaluation and bucketed decoding where `batch_size` (e.g. 1) may be
    smaller than the number of devices in the mesh.
    """
    replicated = NamedSharding(mesh, P())
    return PackedBatch(
        input_ids=jax.device_put(batch.input_ids, replicated),
        labels=jax.device_put(batch.labels, replicated),
        segment_ids=jax.device_put(batch.segment_ids, replicated),
        loss_mask=jax.device_put(batch.loss_mask, replicated),
    )


def _move_and_free(arr: jax.Array, sharding: NamedSharding) -> jax.Array:
    """Move `arr` to `sharding` and immediately delete the old buffer to reclaim Host CPU RAM."""
    old_sh = getattr(arr, "sharding", None)
    if isinstance(old_sh, NamedSharding) and old_sh == sharding:
        return arr
    new_arr = jax.device_put(arr, sharding)
    if new_arr is not arr and hasattr(arr, "delete"):
        try:
            arr.delete()
        except Exception:
            pass
    return new_arr


def _place_2d_base_weight(
    arr: jax.Array,
    *,
    strategy: Literal["replicated", "fsdp"],
    fsdp_sharding: NamedSharding,
    replicated_sharding: NamedSharding,
    axis_size: int,
) -> jax.Array:
    """Place a 2D base weight using FSDP (`P(axis, None)`) when divisible, else replicate."""
    if strategy == "fsdp" and arr.ndim == 2 and axis_size > 1 and (arr.shape[0] % axis_size == 0):
        return _move_and_free(arr, fsdp_sharding)
    if strategy == "fsdp" and arr.ndim == 2 and axis_size == 1:
        return _move_and_free(arr, fsdp_sharding)
    return _move_and_free(arr, replicated_sharding)


def _shard_linear_module(
    mod: Any,
    *,
    strategy: Literal["replicated", "fsdp"],
    fsdp_sharding: NamedSharding,
    replicated_sharding: NamedSharding,
    axis_size: int,
) -> None:
    """Shard a linear, QuantizedLinear, or LoRALinear module in place."""
    if mod is None:
        return

    if isinstance(mod, LoRALinear):
        base = mod.base_linear
        if hasattr(base, "kernel") and getattr(base, "kernel") is not None:
            base.kernel.value = _place_2d_base_weight(
                base.kernel.value,
                strategy=strategy,
                fsdp_sharding=fsdp_sharding,
                replicated_sharding=replicated_sharding,
                axis_size=axis_size,
            )
        elif (
            hasattr(base, "qweight")
            and getattr(base, "qweight") is not None
            and not hasattr(base, "group_size")
        ):
            # INT8 QuantizedLinear: qweight has shape (in_features, out_features)
            base.qweight.value = _place_2d_base_weight(
                base.qweight.value,
                strategy=strategy,
                fsdp_sharding=fsdp_sharding,
                replicated_sharding=replicated_sharding,
                axis_size=axis_size,
            )

        # LoRA parameters are small; keep replicated for low-overhead communication
        mod.lora_a.value = jax.device_put(mod.lora_a.value, replicated_sharding)
        mod.lora_b.value = jax.device_put(mod.lora_b.value, replicated_sharding)
    elif hasattr(mod, "kernel") and getattr(mod, "kernel") is not None:
        mod.kernel.value = _place_2d_base_weight(
            mod.kernel.value,
            strategy=strategy,
            fsdp_sharding=fsdp_sharding,
            replicated_sharding=replicated_sharding,
            axis_size=axis_size,
        )
    elif (
        hasattr(mod, "qweight")
        and getattr(mod, "qweight") is not None
        and not hasattr(mod, "group_size")
    ):
        mod.qweight.value = _place_2d_base_weight(
            mod.qweight.value,
            strategy=strategy,
            fsdp_sharding=fsdp_sharding,
            replicated_sharding=replicated_sharding,
            axis_size=axis_size,
        )


def shard_model_params(
    model: CausalLM,
    mesh: Mesh,
    strategy: Literal["replicated", "fsdp"] = "replicated",
    axis_name: str = "data",
) -> None:
    """In-place shard or partition model parameters across a device mesh.

    Supports BF16 `nnx.Linear`, INT8 `QuantizedLinear`, INT4 `QuantizedLinear4Bit`,
    `LoRALinear` (including PiSSA/DoRA buffers), and Qwen3 `q_norm`/`k_norm`.

    Args:
        model: `CausalLM` instance (with or without LoRA/quantization applied).
        mesh: Active JAX device mesh.
        strategy:
            - `"replicated"`: All parameters replicated across chips (`P()`).
            - `"fsdp"`: Large 2D base linear weights (`kernel` / INT8 `qweight`) partitioned
              across `axis_name` (`P(axis_name, None)`), reducing per-chip HBM usage.
        axis_name: Mesh axis name to shard along (default: `"data"`).
    """
    replicated_sharding = NamedSharding(mesh, P())
    fsdp_sharding = NamedSharding(mesh, P(axis_name, None))
    axis_size = int(mesh.shape[axis_name])

    # 1. Embeddings, Final Norm, and optional LM Head
    if hasattr(model, "embed_tokens"):
        model.embed_tokens.embedding.value = _move_and_free(
            model.embed_tokens.embedding.value, replicated_sharding
        )
    if hasattr(model, "norm"):
        model.norm.weight.value = _move_and_free(
            model.norm.weight.value, replicated_sharding
        )
    if hasattr(model, "lm_head") and model.lm_head is not None:
        _shard_linear_module(
            model.lm_head,
            strategy=strategy,
            fsdp_sharding=fsdp_sharding,
            replicated_sharding=replicated_sharding,
            axis_size=axis_size,
        )

    # 2. Decoder layers (norms, attention projections, MLP projections)
    for layer in model.layers:
        layer.input_layernorm.weight.value = jax.device_put(
            layer.input_layernorm.weight.value, replicated_sharding
        )
        layer.post_attention_layernorm.weight.value = jax.device_put(
            layer.post_attention_layernorm.weight.value, replicated_sharding
        )

        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            _shard_linear_module(
                getattr(layer.self_attn, proj_name, None),
                strategy=strategy,
                fsdp_sharding=fsdp_sharding,
                replicated_sharding=replicated_sharding,
                axis_size=axis_size,
            )

        for mlp_name in ("gate_proj", "up_proj", "down_proj"):
            _shard_linear_module(
                getattr(layer.mlp, mlp_name, None),
                strategy=strategy,
                fsdp_sharding=fsdp_sharding,
                replicated_sharding=replicated_sharding,
                axis_size=axis_size,
            )

    # 3. Guarantee every remaining array leaf (biases, Qwen3 q_norm/k_norm, SmoothQuant
    # scales, INT8/INT4 scales, PiSSA/DoRA buffers) is placed on `mesh` with no stragglers.
    def _ensure_on_mesh(x: Any) -> Any:
        if isinstance(x, jax.Array):
            sh = getattr(x, "sharding", None)
            if isinstance(sh, NamedSharding) and sh.mesh == mesh:
                return x
            return _move_and_free(x, replicated_sharding)
        return x

    full_state = nnx.state(model)
    full_state = jax.tree_util.tree_map(_ensure_on_mesh, full_state)
    nnx.update(model, full_state)

    # Record active mesh on model so forward_hidden pins per-layer activation sharding
    num_devs = len(mesh.devices.reshape(-1))
    model._sharding_mesh = mesh if num_devs > 1 else None  # type: ignore[attr-defined]
    model._sharding_axis = axis_name  # type: ignore[attr-defined]
    gc.collect()


__all__ = [
    "replicate_packed_batch",
    "shard_model_params",
    "shard_packed_batch",
]
