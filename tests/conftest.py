"""Pytest configuration and environment shims for tensora."""

import functools
import jax

# Use highest matmul precision on TPU to match float32 IEEE reference
try:
    jax.config.update("jax_default_matmul_precision", "highest")
except Exception:
    pass

# Compatibility shim 1: some Flax NNX versions import `mutable_array` from `jax._src.core`
try:
    import jax._src.core as _core

    if not hasattr(_core, "mutable_array"):
        _core.mutable_array = lambda x: x
    if not hasattr(_core, "MutableArray"):
        _core.MutableArray = type("MutableArray", (), {})
except Exception:
    pass

# Compatibility shim 2: Flax NNX compilation passes `abstracted_axes=None` to `jax.jit`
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

# Compatibility shim 3: jax.core.get_opaque_trace_state was moved to jax.extend.core in modern JAX
try:
    import jax.extend.core as _extend_core

    if hasattr(_extend_core, "get_opaque_trace_state"):
        jax.core.get_opaque_trace_state = _extend_core.get_opaque_trace_state
except Exception:
    pass

# Compatibility shim 4: Prevent Colab's `torch_tpu` from colliding with JAX's TPU lock
try:
    import torch

    if hasattr(torch, "tpu"):
        torch.tpu.is_available = lambda: False
        torch.tpu.device_count = lambda: 0
        torch.tpu.manual_seed = lambda seed: None
        torch.tpu.manual_seed_all = lambda seed: None
except Exception:
    pass
