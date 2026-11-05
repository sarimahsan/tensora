"""Pytest configuration and environment shims for TPUTune."""

import functools
import jax

# Compatibility shim 1: some Flax NNX versions import `mutable_array` from `jax._src.core`
# which may not be present in specific JAX releases installed on Colab/Kaggle TPUs.
try:
    import jax._src.core as _core

    if not hasattr(_core, "mutable_array"):
        _core.mutable_array = lambda x: x
    if not hasattr(_core, "MutableArray"):
        _core.MutableArray = type("MutableArray", (), {})
except Exception:
    pass

# Compatibility shim 2: Flax NNX compilation passes `abstracted_axes=None` to `jax.jit`,
# which causes a TypeError on JAX versions where `abstracted_axes` is not a parameter.
_orig_jit = jax.jit
try:
    _orig_jit(lambda x: x, abstracted_axes=None)
except TypeError:
    @functools.wraps(_orig_jit)
    def _patched_jit(fun=None, **kwargs):
        kwargs.pop("abstracted_axes", None)
        if fun is None:
            return lambda f: _orig_jit(f, **kwargs)
        return _orig_jit(fun, **kwargs)

    jax.jit = _patched_jit
