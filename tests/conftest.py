"""Pytest configuration and environment shims for TPUTune."""

import jax

# Compatibility shim: some Flax NNX versions import `mutable_array` from `jax._src.core`
# which may not be present in specific JAX releases installed on Colab/Kaggle TPUs.
try:
    import jax._src.core as _core

    if not hasattr(_core, "mutable_array"):
        _core.mutable_array = lambda x: x
    if not hasattr(_core, "MutableArray"):
        _core.MutableArray = type("MutableArray", (), {})
except Exception:
    pass

