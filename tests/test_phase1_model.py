"""Phase 1 unit and parity tests: RoPE, GQA, segment isolation, safetensors, KV cache, and HF parity."""

from __future__ import annotations

import json
from pathlib import Path

# Compatibility shims for JAX/Flax version mismatch on older TPU environments
import functools
import jax
try:
    import jax._src.core as _core
    if not hasattr(_core, "mutable_array"):
        _core.mutable_array = lambda x: x
    if not hasattr(_core, "MutableArray"):
        _core.MutableArray = type("MutableArray", (), {})
except Exception:
    pass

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

try:
    import jax.extend.core as _extend_core
    if hasattr(_extend_core, "get_opaque_trace_state"):
        jax.core.get_opaque_trace_state = _extend_core.get_opaque_trace_state
except Exception:
    pass

from flax import nnx
import jax.numpy as jnp
import numpy as np
import pytest

from tputune.eval.generation import generate_greedy
from tputune.eval.parity import build_hf_reference_model, check_layerwise_parity
from tputune.model.config import MODEL_PRESETS, ModelConfig
from tputune.model.decoder import CausalLM
from tputune.model.loader import (
    load_from_pytorch_model,
    load_hf_weights,
    save_hf_safetensors,
)
from tputune.model.rope import build_segment_position_ids


def test_rope_segment_position_ids() -> None:
    """Segment position IDs must reset to 0 at each segment boundary and zero out padding."""
    segment_ids = jnp.asarray([[1, 1, 1, 2, 2, 0, 0]], dtype=jnp.int32)
    pos_ids = build_segment_position_ids(segment_ids)
    expected = np.asarray([[0, 1, 2, 0, 1, 0, 0]], dtype=np.int32)
    np.testing.assert_array_equal(np.asarray(pos_ids), expected)


def test_packed_segment_isolation() -> None:
    """Tokens in segment 2 must be completely invariant to changes in segment 1 tokens."""
    cfg = MODEL_PRESETS["tiny-qwen2"]
    model = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(7))

    segment_ids = jnp.asarray([[1, 1, 1, 2, 2, 2, 0, 0]], dtype=jnp.int32)
    ids_a = jnp.asarray([[10, 20, 30, 40, 50, 60, 0, 0]], dtype=jnp.int32)
    ids_b = jnp.asarray([[99, 88, 77, 40, 50, 60, 0, 0]], dtype=jnp.int32)

    logits_a, _ = model(ids_a, segment_ids=segment_ids)
    logits_b, _ = model(ids_b, segment_ids=segment_ids)

    # Segment 2 spans indices 3..5; its logits must be identical regardless of segment 1
    np.testing.assert_allclose(
        np.asarray(logits_a[:, 3:6, :]),
        np.asarray(logits_b[:, 3:6, :]),
        atol=1e-6,
    )


def test_safetensors_save_and_load_roundtrip(tmp_path: Path) -> None:
    """Saving a model to HF safetensors and reloading must preserve exact logits."""
    cfg = MODEL_PRESETS["tiny-llama"]
    model_orig = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(11))

    # Write config.json and model.safetensors
    config_file = tmp_path / "config.json"
    with open(config_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_type": cfg.model_type,
                "vocab_size": cfg.vocab_size,
                "hidden_size": cfg.hidden_size,
                "intermediate_size": cfg.intermediate_size,
                "num_hidden_layers": cfg.num_hidden_layers,
                "num_attention_heads": cfg.num_attention_heads,
                "num_key_value_heads": cfg.num_key_value_heads,
                "rms_norm_eps": cfg.rms_norm_eps,
                "rope_theta": cfg.rope_theta,
                "max_position_embeddings": cfg.max_position_embeddings,
                "tie_word_embeddings": cfg.tie_word_embeddings,
            },
            f,
        )
    save_hf_safetensors(model_orig, tmp_path / "model.safetensors")

    model_loaded = load_hf_weights(
        tmp_path, dtype=jnp.float32, param_dtype=jnp.float32, strict=True
    )

    input_ids = jnp.asarray([[1, 5, 9, 13, 21]], dtype=jnp.int32)
    logits_orig, _ = model_orig(input_ids)
    logits_loaded, _ = model_loaded(input_ids)

    np.testing.assert_allclose(
        np.asarray(logits_orig),
        np.asarray(logits_loaded),
        atol=1e-6,
    )


def test_kv_cache_greedy_matches_uncached() -> None:
    """Static-shape KV-cached greedy generation must produce identical tokens to uncached generation."""
    cfg = MODEL_PRESETS["tiny-qwen2"]
    model = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(99))

    prompt = jnp.asarray([[2, 14, 27, 33], [5, 19, 8, 41]], dtype=jnp.int32)
    cached_out = generate_greedy(model, prompt, max_new_tokens=6, use_cache=True)
    uncached_out = generate_greedy(model, prompt, max_new_tokens=6, use_cache=False)

    np.testing.assert_array_equal(np.asarray(cached_out), np.asarray(uncached_out))


@pytest.mark.parametrize("preset_name", ["tiny-qwen2", "tiny-llama"])
@pytest.mark.parametrize(
    "dtype_name,atol",
    [
        # On TPU hardware, float32 matrix multiplications execute on MXU systolic arrays
        # (which use bfloat16/multi-pass hardware), creating ~1e-3 variance vs CPU PyTorch
        ("float32", 5e-3),
        ("bfloat16", 5e-2),
    ],
)
def test_pytorch_layerwise_and_logit_parity(
    preset_name: str, dtype_name: str, atol: float
) -> None:
    """Verify per-layer and final logit parity against Hugging Face PyTorch Qwen2 and Llama."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from tputune import disable_torch_tpu

    disable_torch_tpu()

    cfg = MODEL_PRESETS[preset_name]
    if preset_name == "tiny-llama":
        # Also exercise Llama-3 RoPE frequency scaling in parity test
        cfg = ModelConfig(
            **{
                **cfg.__dict__,
                "max_position_embeddings": 16384,
                "rope_scaling": {
                    "factor": 32.0,
                    "high_freq_factor": 4.0,
                    "low_freq_factor": 1.0,
                    "original_max_position_embeddings": 8192,
                    "rope_type": "llama3",
                },
            }
        )

    jax_dtype = jnp.float32 if dtype_name == "float32" else jnp.bfloat16
    pt_dtype = torch.float32 if dtype_name == "float32" else torch.bfloat16

    torch.manual_seed(42)
    pt_model = build_hf_reference_model(cfg, torch_dtype=pt_dtype)

    jax_model = CausalLM(cfg, dtype=jax_dtype, param_dtype=jax_dtype, rngs=nnx.Rngs(0))
    load_from_pytorch_model(jax_model, pt_model)

    rng = np.random.default_rng(2026)
    input_ids = rng.integers(0, cfg.vocab_size, size=(2, 12), dtype=np.int32)

    report = check_layerwise_parity(jax_model, pt_model, input_ids, atol=atol)
    assert report.passed, report.format_summary()
    if dtype_name == "float32":
        assert report.top1_agreement == 1.0
        assert report.cosine_similarity > 0.99999

