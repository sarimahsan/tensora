"""Device mesh topology and sharding specifications for multi-accelerator TPU scaling."""

from __future__ import annotations

import math
from typing import Sequence

import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


def get_available_devices() -> list[jax.Device]:
    """Return all available accelerator devices (TPU cores, GPUs, or CPUs)."""
    return list(jax.devices())


def create_device_mesh(
    devices: Sequence[jax.Device] | None = None,
    axis_names: tuple[str, ...] = ("data",),
    mesh_shape: tuple[int, ...] | None = None,
) -> Mesh:
    """Create a JAX `Mesh` across accelerator devices with named parallel axes.

    Args:
        devices: Optional list of `jax.Device` instances. Defaults to all `jax.devices()`.
        axis_names: Tuple of named mesh axes (e.g. `("data",)` or `("data", "fsdp")`).
        mesh_shape: Optional explicit shape tuple. Defaults to `(len(devices),)` for 1D.

    Returns:
        A configured `jax.sharding.Mesh` instance.
    """
    devs = list(devices) if devices is not None else get_available_devices()
    num_devices = len(devs)

    if mesh_shape is None:
        if len(axis_names) == 1:
            mesh_shape = (num_devices,)
        else:
            raise ValueError(
                f"mesh_shape must be explicitly specified when axis_names has {len(axis_names)} axes, "
                f"got axis_names={axis_names} for {num_devices} devices."
            )

    prod = math.prod(mesh_shape)
    if prod != num_devices:
        raise ValueError(
            f"Product of mesh_shape {mesh_shape} ({prod}) must equal the number of devices ({num_devices})."
        )

    device_array = np.array(devs).reshape(mesh_shape)
    return Mesh(device_array, axis_names)


def create_named_sharding(mesh: Mesh, spec: P) -> NamedSharding:
    """Convenience helper to create a `NamedSharding` from a mesh and `PartitionSpec`."""
    return NamedSharding(mesh, spec)


__all__ = [
    "P",
    "create_device_mesh",
    "create_named_sharding",
    "get_available_devices",
]

