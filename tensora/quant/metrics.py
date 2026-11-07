"""Memory profiling and HBM footprint calculation utilities for Tensora models."""

from __future__ import annotations

from typing import Any

from flax import nnx
import jax

from tensora.model.decoder import CausalLM


def measure_model_memory(model: CausalLM) -> dict[str, Any]:
    """Measure exact parameter count, dtype breakdown, and total memory footprint in megabytes."""
    all_leaves = jax.tree_util.tree_leaves(nnx.state(model, nnx.Param))

    bytes_by_dtype: dict[str, int] = {}
    params_by_dtype: dict[str, int] = {}
    total_bytes = 0
    total_params = 0

    for leaf in all_leaves:
        if hasattr(leaf, "size") and hasattr(leaf, "dtype"):
            dtype_str = str(leaf.dtype)
            n_elems = int(leaf.size)

            if "uint8" in dtype_str:
                # uint8 represents packed 4-bit weights (2 params per byte)
                itemsize = 1
                n_params = n_elems * 2
                label_str = "uint8 (int4/nf4)"
            elif "int8" in dtype_str:
                itemsize = 1
                n_params = n_elems
                label_str = dtype_str
            elif "16" in dtype_str:
                itemsize = 2
                n_params = n_elems
                label_str = dtype_str
            else:
                itemsize = 4
                n_params = n_elems
                label_str = dtype_str

            n_bytes = n_elems * itemsize

            total_params += n_params
            total_bytes += n_bytes

            bytes_by_dtype[label_str] = bytes_by_dtype.get(label_str, 0) + n_bytes
            params_by_dtype[label_str] = params_by_dtype.get(label_str, 0) + n_params

    total_mb = total_bytes / (1024.0 * 1024.0)
    # Hypothetical 16-bit unquantized footprint
    hypothetical_bf16_bytes = total_params * 2
    hypothetical_bf16_mb = hypothetical_bf16_bytes / (1024.0 * 1024.0)

    savings_percent = (
        (1.0 - (total_bytes / hypothetical_bf16_bytes)) * 100.0
        if hypothetical_bf16_bytes > 0 else 0.0
    )

    return {
        "total_parameters": total_params,
        "total_bytes": total_bytes,
        "total_memory_mb": total_mb,
        "hypothetical_bf16_mb": hypothetical_bf16_mb,
        "memory_saved_percent": max(0.0, savings_percent),
        "params_by_dtype": params_by_dtype,
        "bytes_by_dtype": bytes_by_dtype,
    }


def format_memory_report(metrics: dict[str, Any]) -> str:
    """Format memory metrics into a clean human-readable summary table."""
    lines = [
        "=== Tensora Model Memory Report ===",
        f"  Total Parameters     : {metrics['total_parameters']:,}",
        f"  Actual Footprint     : {metrics['total_memory_mb']:.2f} MB",
        f"  Unquantized (bf16)   : {metrics['hypothetical_bf16_mb']:.2f} MB",
        f"  Memory Reduction     : {metrics['memory_saved_percent']:.1f}%",
        "  --- Parameters by Dtype ---",
    ]
    for dt, count in metrics["params_by_dtype"].items():
        mb = metrics["bytes_by_dtype"].get(dt, 0) / (1024.0 * 1024.0)
        lines.append(f"    {dt:<18}: {count:,} params ({mb:.2f} MB)")
    return "\n".join(lines)


__all__ = [
    "format_memory_report",
    "measure_model_memory",
]

