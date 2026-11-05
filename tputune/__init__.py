"""TPUTune: Memory-efficient, recompile-free LoRA/QLoRA fine-tuning engine for TPU."""

import jax

# Compatibility shim: some Flax NNX versions expect `mutable_array` in `jax._src.core`
try:
    import jax._src.core as _core

    if not hasattr(_core, "mutable_array"):
        _core.mutable_array = lambda x: x
    if not hasattr(_core, "MutableArray"):
        _core.MutableArray = type("MutableArray", (), {})
except Exception:
    pass

__version__ = "0.1.0"
