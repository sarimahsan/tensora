"""Sharding transformations for packed batches and model parameters across a TPU mesh."""

from __future__ import annotations

from typing import Literal

from flax import nnx
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import jax.numpy as jnp

from tensora.data.packer import PackedBatch
from tensora.lora.layer import LoRALinear, LoRAParam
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


def shard_model_params(
    model: CausalLM,
    mesh: Mesh,
    strategy: Literal["replicated", "fsdp"] = "replicated",
    axis_name: str = "data",
) -> None:
    """In-place shard or partition model parameters across a device mesh.

    Args:
        model: `CausalLM` instance (with or without LoRA injected).
        mesh: Active JAX device mesh.
        strategy:
            - `"replicated"`: All parameters replicated across chips (`P()`).
            - `"fsdp"`: Large 2D base linear kernels partitioned across `axis_name` (`P(axis_name, None)`),
              reducing per-chip HBM usage for foundation weights.
        axis_name: Mesh axis name to shard along (default: `"data"` or `"fsdp"`).
    """
    replicated_sharding = NamedSharding(mesh, P())
    fsdp_sharding = NamedSharding(mesh, P(axis_name, None))

    # 1. Embeddings & Final Norm
    if hasattr(model, "embed_tokens"):
        model.embed_tokens.embedding.value = jax.device_put(
            model.embed_tokens.embedding.value, replicated_sharding
        )
    if hasattr(model, "norm"):
        model.norm.weight.value = jax.device_put(
            model.norm.weight.value, replicated_sharding
        )
    if hasattr(model, "lm_head") and model.lm_head is not None:
        target_sharding = fsdp_sharding if strategy == "fsdp" else replicated_sharding
        model.lm_head.kernel.value = jax.device_put(
            model.lm_head.kernel.value, target_sharding
        )

    # 2. Decoder layers
    for layer in model.layers:
        # Layer norms
        layer.input_layernorm.weight.value = jax.device_put(
            layer.input_layernorm.weight.value, replicated_sharding
        )
        layer.post_attention_layernorm.weight.value = jax.device_put(
            layer.post_attention_layernorm.weight.value, replicated_sharding
        )

        # Attention projections (q_proj, k_proj, v_proj, o_proj)
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(layer.self_attn, proj_name, None)
            if mod is not None:
                if isinstance(mod, LoRALinear):
                    base_sharding = fsdp_sharding if strategy == "fsdp" else replicated_sharding
                    mod.base_linear.kernel.value = jax.device_put(
                        mod.base_linear.kernel.value, base_sharding
                    )
                    # LoRA parameters are small; keep replicated for low-overhead communication
                    mod.lora_a.value = jax.device_put(mod.lora_a.value, replicated_sharding)
                    mod.lora_b.value = jax.device_put(mod.lora_b.value, replicated_sharding)
                elif hasattr(mod, "kernel"):
                    base_sharding = fsdp_sharding if strategy == "fsdp" else replicated_sharding
                    mod.kernel.value = jax.device_put(mod.kernel.value, base_sharding)

        # MLP projections (gate_proj, up_proj, down_proj)
        for mlp_name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(layer.mlp, mlp_name, None)
            if mod is not None:
                if isinstance(mod, LoRALinear):
                    base_sharding = fsdp_sharding if strategy == "fsdp" else replicated_sharding
                    mod.base_linear.kernel.value = jax.device_put(
                        mod.base_linear.kernel.value, base_sharding
                    )
                    mod.lora_a.value = jax.device_put(mod.lora_a.value, replicated_sharding)
                    mod.lora_b.value = jax.device_put(mod.lora_b.value, replicated_sharding)
                elif hasattr(mod, "kernel"):
                    base_sharding = fsdp_sharding if strategy == "fsdp" else replicated_sharding
                    mod.kernel.value = jax.device_put(mod.kernel.value, base_sharding)


__all__ = [
    "shard_model_params",
    "shard_packed_batch",
]

