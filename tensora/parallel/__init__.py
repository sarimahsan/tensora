"""Tensora parallel package: device mesh, sharding, and multi-accelerator training."""

from tensora.runtime import apply_jax_compat_shims

apply_jax_compat_shims()

from tensora.parallel.mesh import (
    P,
    create_device_mesh,
    create_named_sharding,
    get_available_devices,
)
from tensora.parallel.sharding import (
    shard_model_params,
    shard_packed_batch,
)
from tensora.parallel.trainer import ParallelTrainer

__all__ = [
    "P",
    "ParallelTrainer",
    "create_device_mesh",
    "create_named_sharding",
    "get_available_devices",
    "shard_model_params",
    "shard_packed_batch",
]
