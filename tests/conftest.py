"""Pytest configuration and environment shims for tensora."""

from __future__ import annotations

import os

# 1. Block Colab's `torch_tpu` autoloader BEFORE any test or fixture imports `torch` or `jax`
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

from tensora.runtime import (
    _is_notebook_kernel,
    _tpu_holders,
    apply_jax_compat_shims,
    disable_torch_tpu,
)

disable_torch_tpu()
apply_jax_compat_shims()


def pytest_configure(config: object) -> None:
    """Release stale non-kernel TPU locks before running tests, or fall back to CPU if parent notebook holds TPU."""
    holders = _tpu_holders(include_parent=False)
    for pid in sorted(holders):
        if not _is_notebook_kernel(pid):
            try:
                import signal
                import time

                os.kill(pid, signal.SIGKILL)
                time.sleep(0.5)
            except OSError:
                pass
