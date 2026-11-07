"""Safetensors and Hugging Face weight loader for tensora CausalLM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from tensora.model.config import ModelConfig
from tensora.model.decoder import CausalLM


def _to_jax_array(tensor: Any, dtype: jnp.dtype) -> jax.Array:
    """Convert a NumPy, JAX, or PyTorch tensor (including bfloat16) to a JAX array."""
    if isinstance(tensor, jax.Array):
        return tensor.astype(dtype)
    if isinstance(tensor, np.ndarray):
        return jnp.asarray(tensor, dtype=dtype)
    # Handle PyTorch tensor without importing torch at top-level unless needed
    if hasattr(tensor, "detach"):
        t = tensor.detach().cpu()
        # NumPy does not natively support torch.bfloat16 without ml_dtypes,
        # so upcast to float32 before .numpy() and cast to target JAX dtype.
        if str(t.dtype) == "torch.bfloat16":
            t = t.to(dtype= getattr(__import__("torch"), "float32"))
        return jnp.asarray(t.numpy(), dtype=dtype)
    return jnp.asarray(tensor, dtype=dtype)


def load_hf_state_dict(
    model: CausalLM,
    state_dict: Mapping[str, Any],
    *,
    precision: str = "bf16",
    strict: bool = True,
) -> None:
    """Populate a JAX `CausalLM` in-place from a Hugging Face state_dict, supporting on-the-fly INT8 quantization."""
    from tensora.quant.int8 import QuantizedLinear

    cfg = model.config
    target_dtype = model.param_dtype
    used_keys: set[str] = set()
    is_int8 = precision.lower() == "int8"

    def _get_raw(key: str) -> Any:
        if key not in state_dict:
            raise KeyError(f"Missing expected Hugging Face weight key: '{key}'")
        used_keys.add(key)
        # Pop from mutable dict to immediately reclaim host RAM
        return state_dict.pop(key) if isinstance(state_dict, dict) else state_dict[key]

    def _get(key: str) -> jax.Array:
        val = _get_raw(key)
        return _to_jax_array(val, target_dtype)

    # 1. Token embeddings
    model.embed_tokens.embedding.value = _get("model.embed_tokens.weight")

    # 2. Decoder layers
    for i, layer in enumerate(model.layers):
        prefix = f"model.layers.{i}"
        layer.input_layernorm.weight.value = _get(f"{prefix}.input_layernorm.weight")
        layer.post_attention_layernorm.weight.value = _get(
            f"{prefix}.post_attention_layernorm.weight"
        )

        # Self-attention projections (PyTorch Linear is [out, in] -> JAX Linear is [in, out])
        for proj_name, has_bias in (
            ("q_proj", cfg.qkv_bias),
            ("k_proj", cfg.qkv_bias),
            ("v_proj", cfg.qkv_bias),
            ("o_proj", cfg.o_bias),
        ):
            raw_w = _get_raw(f"{prefix}.self_attn.{proj_name}.weight")
            # Swap axes in numpy if raw is ndarray to avoid TPU memory spikes
            if isinstance(raw_w, np.ndarray):
                kernel_w = np.swapaxes(raw_w, 0, 1)
            else:
                kernel_w = jnp.swapaxes(_to_jax_array(raw_w, target_dtype), 0, 1)

            bias_val = _get(f"{prefix}.self_attn.{proj_name}.bias") if has_bias else None

            if is_int8:
                qmod = QuantizedLinear.from_kernel(kernel_w, bias=bias_val, compute_dtype=target_dtype)
                setattr(layer.self_attn, proj_name, qmod)
            else:
                proj_mod = getattr(layer.self_attn, proj_name)
                proj_mod.kernel.value = _to_jax_array(kernel_w, target_dtype)
                if has_bias and bias_val is not None:
                    proj_mod.bias.value = bias_val

        # SwiGLU MLP projections
        for mlp_name in ("gate_proj", "up_proj", "down_proj"):
            raw_w = _get_raw(f"{prefix}.mlp.{mlp_name}.weight")
            if isinstance(raw_w, np.ndarray):
                kernel_w = np.swapaxes(raw_w, 0, 1)
            else:
                kernel_w = jnp.swapaxes(_to_jax_array(raw_w, target_dtype), 0, 1)

            bias_val = _get(f"{prefix}.mlp.{mlp_name}.bias") if cfg.mlp_bias else None

            if is_int8:
                qmod = QuantizedLinear.from_kernel(kernel_w, bias=bias_val, compute_dtype=target_dtype)
                setattr(layer.mlp, mlp_name, qmod)
            else:
                mlp_mod = getattr(layer.mlp, mlp_name)
                mlp_mod.kernel.value = _to_jax_array(kernel_w, target_dtype)
                if cfg.mlp_bias and bias_val is not None:
                    mlp_mod.bias.value = bias_val

    # 3. Final RMSNorm
    model.norm.weight.value = _get("model.norm.weight")

    # 4. LM Head
    if cfg.tie_word_embeddings:
        if "lm_head.weight" in state_dict:
            used_keys.add("lm_head.weight")
            if isinstance(state_dict, dict):
                state_dict.pop("lm_head.weight", None)
    else:
        assert model.lm_head is not None
        raw_lm = _get_raw("lm_head.weight")
        if isinstance(raw_lm, np.ndarray):
            lm_kernel = np.swapaxes(raw_lm, 0, 1)
        else:
            lm_kernel = jnp.swapaxes(_to_jax_array(raw_lm, target_dtype), 0, 1)

        if is_int8:
            model.lm_head = QuantizedLinear.from_kernel(lm_kernel, compute_dtype=target_dtype)
        else:
            model.lm_head.kernel.value = _to_jax_array(lm_kernel, target_dtype)

    if strict:
        remaining = set(state_dict.keys()) if isinstance(state_dict, dict) else set(state_dict.keys()) - used_keys
        unused = {k for k in remaining if not k.endswith(".rotary_emb.inv_freq")}
        if unused:
            raise ValueError(f"Unrecognized keys in Hugging Face state_dict: {sorted(unused)}")


def export_hf_state_dict(model: CausalLM) -> dict[str, np.ndarray]:
    """Export a JAX `CausalLM` into a Hugging Face-compatible numpy tensor dict."""
    cfg = model.config
    state_dict: dict[str, np.ndarray] = {}

    state_dict["model.embed_tokens.weight"] = np.ascontiguousarray(
        np.asarray(model.embed_tokens.embedding.value.astype(jnp.float32))
    )

    for i, layer in enumerate(model.layers):
        prefix = f"model.layers.{i}"
        state_dict[f"{prefix}.input_layernorm.weight"] = np.ascontiguousarray(
            np.asarray(layer.input_layernorm.weight.value.astype(jnp.float32))
        )
        state_dict[f"{prefix}.post_attention_layernorm.weight"] = np.ascontiguousarray(
            np.asarray(layer.post_attention_layernorm.weight.value.astype(jnp.float32))
        )

        for proj_name, has_bias in (
            ("q_proj", cfg.qkv_bias),
            ("k_proj", cfg.qkv_bias),
            ("v_proj", cfg.qkv_bias),
            ("o_proj", cfg.o_bias),
        ):
            proj_mod = getattr(layer.self_attn, proj_name)
            state_dict[f"{prefix}.self_attn.{proj_name}.weight"] = np.ascontiguousarray(
                np.asarray(jnp.swapaxes(proj_mod.kernel.value, 0, 1).astype(jnp.float32))
            )
            if has_bias and proj_mod.bias is not None:
                state_dict[f"{prefix}.self_attn.{proj_name}.bias"] = np.ascontiguousarray(
                    np.asarray(proj_mod.bias.value.astype(jnp.float32))
                )

        for mlp_name in ("gate_proj", "up_proj", "down_proj"):
            mlp_mod = getattr(layer.mlp, mlp_name)
            state_dict[f"{prefix}.mlp.{mlp_name}.weight"] = np.ascontiguousarray(
                np.asarray(jnp.swapaxes(mlp_mod.kernel.value, 0, 1).astype(jnp.float32))
            )
            if cfg.mlp_bias and mlp_mod.bias is not None:
                state_dict[f"{prefix}.mlp.{mlp_name}.bias"] = np.ascontiguousarray(
                    np.asarray(mlp_mod.bias.value.astype(jnp.float32))
                )

    state_dict["model.norm.weight"] = np.ascontiguousarray(
        np.asarray(model.norm.weight.value.astype(jnp.float32))
    )
    if not cfg.tie_word_embeddings and model.lm_head is not None:
        state_dict["lm_head.weight"] = np.ascontiguousarray(
            np.asarray(jnp.swapaxes(model.lm_head.kernel.value, 0, 1).astype(jnp.float32))
        )

    return state_dict


def load_safetensors_dir(model_dir: str | Path) -> dict[str, Any]:
    """Read single or sharded .safetensors files from a directory into host memory tensors."""
    from safetensors import safe_open

    path = Path(model_dir)
    if path.is_file() and path.suffix == ".safetensors":
        files = [path]
    else:
        index_file = path / "model.safetensors.index.json"
        if index_file.is_file():
            with open(index_file, "r", encoding="utf-8") as f:
                index_data = json.load(f)
            shard_names = sorted(set(index_data["weight_map"].values()))
            files = [path / name for name in shard_names]
        elif (path / "model.safetensors").is_file():
            files = [path / "model.safetensors"]
        else:
            files = sorted(path.glob("*.safetensors"))
            if not files:
                raise FileNotFoundError(f"No .safetensors files found in {path}")

    tensors: dict[str, Any] = {}
    for file_path in files:
        with safe_open(str(file_path), framework="numpy") as f:
            for key in f.keys():
                # Keep as numpy array in host CPU RAM; converted to JAX on-demand in load_hf_state_dict
                tensors[key] = f.get_tensor(key)
    return tensors


def load_hf_weights(
    model_or_path: str | Path,
    *,
    config: ModelConfig | None = None,
    dtype: jnp.dtype = jnp.bfloat16,
    param_dtype: jnp.dtype = jnp.bfloat16,
    precision: str = "bf16",
    empty_init: bool = True,
    strict: bool = True,
) -> CausalLM:
    """Instantiate a `CausalLM` and load Hugging Face safetensors weights from local path or Hub.

    Defaults to `empty_init=True` so random initial weights are never allocated on device HBM
    before being overwritten by the checkpoint tensors.
    """
    path = Path(model_or_path)
    if not path.exists():
        from huggingface_hub import snapshot_download

        local_dir = snapshot_download(
            repo_id=str(model_or_path),
            allow_patterns=["*.json", "*.safetensors"],
        )
        path = Path(local_dir)

    if config is None:
        config = ModelConfig.from_hf_config(path)

    model = CausalLM(
        config,
        dtype=dtype,
        param_dtype=param_dtype,
        empty_init=empty_init,
        rngs=nnx.Rngs(0),
    )
    tensors = load_safetensors_dir(path)
    load_hf_state_dict(model, tensors, precision=precision, strict=strict)
    return model


def save_hf_safetensors(model: CausalLM, file_path: str | Path) -> Path:
    """Save a `CausalLM` model's parameters into a `.safetensors` file in HF format."""
    from safetensors.numpy import save_file

    out_path = Path(file_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    state_dict = export_hf_state_dict(model)
    save_file(state_dict, str(out_path))
    return out_path


def load_from_pytorch_model(
    jax_model: CausalLM,
    pt_model: Any,
    *,
    strict: bool = True,
) -> CausalLM:
    """Copy weights from an in-memory PyTorch `transformers` CausalLM into `jax_model`."""
    pt_state = pt_model.state_dict()
    load_hf_state_dict(jax_model, pt_state, strict=strict)
    return jax_model


def load_safetensors_weights(
    target: CausalLM | str | Path,
    source: str | Path | None = None,
    *,
    dtype: jnp.dtype = jnp.bfloat16,
    param_dtype: jnp.dtype = jnp.bfloat16,
    precision: str = "bf16",
    strict: bool = True,
) -> CausalLM:
    """Load weights from local path or Hugging Face Hub, either into an existing model or creating one."""
    if isinstance(target, CausalLM):
        if source is None:
            raise ValueError("Expected weight path or model ID when target is a CausalLM.")
        path = Path(source)
        if not path.exists():
            from huggingface_hub import snapshot_download

            local_dir = snapshot_download(
                repo_id=str(source),
                allow_patterns=["*.json", "*.safetensors"],
            )
            path = Path(local_dir)
        tensors = load_safetensors_dir(path)
        load_hf_state_dict(target, tensors, precision=precision, strict=strict)
        return target
    else:
        return load_hf_weights(
            target,
            dtype=dtype,
            param_dtype=param_dtype,
            precision=precision,
            strict=strict,
        )


__all__ = [
    "export_hf_state_dict",
    "load_from_pytorch_model",
    "load_hf_state_dict",
    "load_hf_weights",
    "load_safetensors_dir",
    "load_safetensors_weights",
    "save_hf_safetensors",
]



