"""tensora: Memory-efficient, recompile-free LoRA/QLoRA fine-tuning engine for TPU."""

from __future__ import annotations

import sys

from tensora.runtime import (
    TPUBusyError,
    apply_jax_compat_shims,
    disable_torch_tpu,
    init_devices,
)

# Pre-emptively block autoloaded PyTorch TPU plugins (`torch_tpu` / `torch_xla`) without
# importing `torch` or `jax`, so importing `tensora` never touches the TPU backend.
disable_torch_tpu()

# If JAX was already imported by the user before `import tensora`, apply Flax NNX shims
if "jax" in sys.modules:
    apply_jax_compat_shims()

__version__ = "0.1.0"

__all__ = [
    "TPUBusyError",
    "__version__",
    "apply_jax_compat_shims",
    "disable_torch_tpu",
    "init_devices",
]
