"""Pytest configuration and environment shims for tensora."""

from __future__ import annotations

import os
from pathlib import Path
import sys

# Ensure the repository root is first on sys.path
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# 1. Block Colab's `torch_tpu` autoloader BEFORE any test or fixture imports `torch` or `jax`
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

from tensora.runtime import (
    TPUBusyError,
    apply_jax_compat_shims,
    disable_torch_tpu,
    init_devices,
)

disable_torch_tpu()
apply_jax_compat_shims()


def pytest_configure(config: object) -> None:
    """Release stale non-kernel TPU locks (and re-exec if needed), or fall back to CPU if notebook kernel holds TPU."""
    try:
        init_devices(kill_stale=True, reexec_on_kill=True, allow_kill_kernel=False)
    except TPUBusyError as exc:
        import warnings
        import jax

        warnings.warn(
            f"[tensora] TPU is held by active notebook kernel ({exc}); falling back to JAX CPU backend for pytest.",
            RuntimeWarning,
            stacklevel=1,
        )
        jax.config.update("jax_platforms", "cpu")

