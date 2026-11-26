"""Safetensors and Hugging Face weight loader for tensora CausalLM."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any, Iterator, Mapping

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
            bias_val = _get(f"{prefix}.self_attn.{proj_name}.bias") if has_bias else None

            if is_int8 and hasattr(raw_w, "detach"):
                # Multi-threaded PyTorch CPU quantization (fast + low host RAM)
                t = raw_w.detach().cpu().float().transpose(0, 1)
                max_val = t.abs().amax(dim=0, keepdim=True)
                scale_t = (max_val / 127.0).clamp(min=1e-8)
                qw_t = (t / scale_t).round().clamp(-128, 127).to(dtype=__import__("torch").int8)
                qmod = QuantizedLinear(
                    base_linear=None,
                    qweight=jnp.asarray(qw_t.numpy()),
                    scale=jnp.asarray(scale_t.numpy(), dtype=target_dtype),
                    bias=bias_val.astype(target_dtype) if bias_val is not None else None,
                    in_features=int(qw_t.shape[0]),
                    out_features=int(qw_t.shape[1]),
                    compute_dtype=target_dtype,
                )
                del t, max_val, scale_t, qw_t, raw_w
                setattr(layer.self_attn, proj_name, qmod)
            else:
                if isinstance(raw_w, np.ndarray):
                    kernel_w = np.swapaxes(raw_w, 0, 1)
                elif hasattr(raw_w, "detach"):
                    t = raw_w.detach().cpu()
                    if str(t.dtype) == "torch.bfloat16":
                        t = t.float()
                    kernel_w = np.swapaxes(t.numpy(), 0, 1)
                else:
                    kernel_w = jnp.swapaxes(_to_jax_array(raw_w, target_dtype), 0, 1)

                if is_int8:
                    qmod = QuantizedLinear.from_kernel(
                        kernel_w, bias=bias_val, compute_dtype=target_dtype
                    )
                    setattr(layer.self_attn, proj_name, qmod)
                else:
                    proj_mod = getattr(layer.self_attn, proj_name)
                    proj_mod.kernel.value = _to_jax_array(kernel_w, target_dtype)
                    if has_bias and bias_val is not None:
                        proj_mod.bias.value = bias_val

        # Optional Qwen3 per-head QK RMSNorm
        for norm_name in ("q_norm", "k_norm"):
            norm_key = f"{prefix}.self_attn.{norm_name}.weight"
            norm_mod = getattr(layer.self_attn, norm_name, None)
            if cfg.qk_norm or norm_key in state_dict:
                if norm_mod is None:
                    from tensora.model.norm import RMSNorm

                    norm_mod = RMSNorm(
                        cfg.effective_head_dim, eps=cfg.rms_norm_eps, param_dtype=target_dtype
                    )
                    setattr(layer.self_attn, norm_name, norm_mod)
                norm_mod.weight.value = _get(norm_key)

        # SwiGLU MLP projections
        for mlp_name in ("gate_proj", "up_proj", "down_proj"):
            raw_w = _get_raw(f"{prefix}.mlp.{mlp_name}.weight")
            bias_val = _get(f"{prefix}.mlp.{mlp_name}.bias") if cfg.mlp_bias else None

            if is_int8 and hasattr(raw_w, "detach"):
                t = raw_w.detach().cpu().float().transpose(0, 1)
                max_val = t.abs().amax(dim=0, keepdim=True)
                scale_t = (max_val / 127.0).clamp(min=1e-8)
                qw_t = (t / scale_t).round().clamp(-128, 127).to(dtype=__import__("torch").int8)
                qmod = QuantizedLinear(
                    base_linear=None,
                    qweight=jnp.asarray(qw_t.numpy()),
                    scale=jnp.asarray(scale_t.numpy(), dtype=target_dtype),
                    bias=bias_val.astype(target_dtype) if bias_val is not None else None,
                    in_features=int(qw_t.shape[0]),
                    out_features=int(qw_t.shape[1]),
                    compute_dtype=target_dtype,
                )
                del t, max_val, scale_t, qw_t, raw_w
                setattr(layer.mlp, mlp_name, qmod)
            else:
                if isinstance(raw_w, np.ndarray):
                    kernel_w = np.swapaxes(raw_w, 0, 1)
                elif hasattr(raw_w, "detach"):
                    t = raw_w.detach().cpu()
                    if str(t.dtype) == "torch.bfloat16":
                        t = t.float()
                    kernel_w = np.swapaxes(t.numpy(), 0, 1)
                else:
                    kernel_w = jnp.swapaxes(_to_jax_array(raw_w, target_dtype), 0, 1)

                if is_int8:
                    qmod = QuantizedLinear.from_kernel(
                        kernel_w, bias=bias_val, compute_dtype=target_dtype
                    )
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


def _extract_effective_linear_f32(mod: Any) -> tuple[jax.Array, jax.Array | None]:
    """Extract effective `(in_features, out_features)` weight (folding LoRA and dequantizing INT8/INT4) and bias."""
    from tensora.lora.layer import LoRALinear, _extract_base_weight_f32

    if isinstance(mod, LoRALinear):
        w_base = _extract_base_weight_f32(mod.base_linear)
        delta_w = (
            jnp.matmul(
                mod.lora_a.value.astype(jnp.float32),
                mod.lora_b.value.astype(jnp.float32),
                precision=jax.lax.Precision.HIGHEST,
            )
            * mod.scaling
        )
        w_eff = w_base + delta_w
        if mod.use_dora and mod.dora_magnitude is not None:
            col_norm = jnp.linalg.norm(w_eff, axis=0, keepdims=True)
            w_eff = w_eff * (
                mod.dora_magnitude.value.astype(jnp.float32) / jnp.maximum(col_norm, 1e-8)
            )
        bias_param = getattr(mod.base_linear, "bias", None)
        bias_val = (
            bias_param.value.astype(jnp.float32)
            if (bias_param is not None and bias_param.value is not None)
            else None
        )
        return w_eff, bias_val

    w_eff = _extract_base_weight_f32(mod)
    bias_param = getattr(mod, "bias", None)
    bias_val = (
        bias_param.value.astype(jnp.float32)
        if (bias_param is not None and bias_param.value is not None)
        else None
    )
    return w_eff, bias_val


def _cast_export_array(arr: jax.Array, export_dtype: str) -> np.ndarray:
    """Convert a JAX array to a contiguous NumPy array in `float32` or `bfloat16`."""
    if export_dtype.lower() in ("bfloat16", "bf16"):
        try:
            import ml_dtypes

            return np.ascontiguousarray(
                np.asarray(arr.astype(jnp.float32), dtype=ml_dtypes.bfloat16)
            )
        except ImportError:
            pass
    return np.ascontiguousarray(np.asarray(arr.astype(jnp.float32), dtype=np.float32))


def export_hf_state_dict(
    model: CausalLM,
    *,
    export_dtype: str = "float32",
) -> dict[str, np.ndarray]:
    """Export a JAX `CausalLM` into a Hugging Face-compatible numpy tensor dict.

    Automatically dequantizes any INT8/INT4 base layers and folds active LoRA/PiSSA/DoRA deltas.
    """
    cfg = model.config
    state_dict: dict[str, np.ndarray] = {}

    state_dict["model.embed_tokens.weight"] = _cast_export_array(
        model.embed_tokens.embedding.value, export_dtype
    )

    for i, layer in enumerate(model.layers):
        prefix = f"model.layers.{i}"
        state_dict[f"{prefix}.input_layernorm.weight"] = _cast_export_array(
            layer.input_layernorm.weight.value, export_dtype
        )
        state_dict[f"{prefix}.post_attention_layernorm.weight"] = _cast_export_array(
            layer.post_attention_layernorm.weight.value, export_dtype
        )

        for proj_name, has_bias in (
            ("q_proj", cfg.qkv_bias),
            ("k_proj", cfg.qkv_bias),
            ("v_proj", cfg.qkv_bias),
            ("o_proj", cfg.o_bias),
        ):
            proj_mod = getattr(layer.self_attn, proj_name)
            w_eff, b_eff = _extract_effective_linear_f32(proj_mod)
            state_dict[f"{prefix}.self_attn.{proj_name}.weight"] = _cast_export_array(
                jnp.swapaxes(w_eff, 0, 1), export_dtype
            )
            if has_bias and b_eff is not None:
                state_dict[f"{prefix}.self_attn.{proj_name}.bias"] = _cast_export_array(
                    b_eff, export_dtype
                )

        for norm_name in ("q_norm", "k_norm"):
            norm_mod = getattr(layer.self_attn, norm_name, None)
            if norm_mod is not None:
                state_dict[f"{prefix}.self_attn.{norm_name}.weight"] = _cast_export_array(
                    norm_mod.weight.value, export_dtype
                )

        for mlp_name in ("gate_proj", "up_proj", "down_proj"):
            mlp_mod = getattr(layer.mlp, mlp_name)
            w_eff, b_eff = _extract_effective_linear_f32(mlp_mod)
            state_dict[f"{prefix}.mlp.{mlp_name}.weight"] = _cast_export_array(
                jnp.swapaxes(w_eff, 0, 1), export_dtype
            )
            if cfg.mlp_bias and b_eff is not None:
                state_dict[f"{prefix}.mlp.{mlp_name}.bias"] = _cast_export_array(
                    b_eff, export_dtype
                )

    state_dict["model.norm.weight"] = _cast_export_array(
        model.norm.weight.value, export_dtype
    )
    if not cfg.tie_word_embeddings and model.lm_head is not None:
        w_lm, _ = _extract_effective_linear_f32(model.lm_head)
        state_dict["lm_head.weight"] = _cast_export_array(
            jnp.swapaxes(w_lm, 0, 1), export_dtype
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
        try:
            with safe_open(str(file_path), framework="numpy") as f:
                for key in f.keys():
                    tensors[key] = f.get_tensor(key)
        except TypeError:
            try:
                with safe_open(str(file_path), framework="pt", device="cpu") as f:
                    for key in f.keys():
                        tensors[key] = f.get_tensor(key)
            except Exception:
                with safe_open(str(file_path), framework="flax", device="cpu") as f:
                    for key in f.keys():
                        tensors[key] = f.get_tensor(key)
    return tensors


class _LazySafetensorsMapping(Mapping[str, Any]):
    """On-demand safetensors reader that loads 1 tensor at a time to keep host RAM minimal."""

    def __init__(self, files: list[Path]) -> None:
        from safetensors import safe_open

        self._handles: list[Any] = []
        self._key_to_handle: dict[str, Any] = {}
        for fp in files:
            handle = None
            for fw, kw in (
                ("pt", {"device": "cpu"}),
                ("numpy", {}),
                ("flax", {"device": "cpu"}),
            ):
                try:
                    handle = safe_open(str(fp), framework=fw, **kw)
                    # Probe first key to verify dtype support (e.g. numpy fails on bfloat16)
                    keys = list(handle.keys())
                    if keys and fw == "numpy":
                        _ = handle.get_tensor(keys[0])
                    break
                except Exception:
                    if handle is not None:
                        try:
                            handle.__exit__(None, None, None)
                        except Exception:
                            pass
                    handle = None
            if handle is None:
                raise RuntimeError(f"Failed to open safetensors shard: {fp}")
            self._handles.append(handle)
            for k in handle.keys():
                self._key_to_handle[k] = handle

    def __getitem__(self, key: str) -> Any:
        return self._key_to_handle[key].get_tensor(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._key_to_handle)

    def __len__(self) -> int:
        return len(self._key_to_handle)

    def close(self) -> None:
        for h in self._handles:
            try:
                h.__exit__(None, None, None)
            except Exception:
                pass
        self._handles.clear()
        self._key_to_handle.clear()

    def __enter__(self) -> _LazySafetensorsMapping:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def _resolve_safetensors_files(model_dir: str | Path) -> list[Path]:
    path = Path(model_dir)
    if path.is_file() and path.suffix == ".safetensors":
        return [path]
    index_file = path / "model.safetensors.index.json"
    if index_file.is_file():
        with open(index_file, "r", encoding="utf-8") as f:
            index_data = json.load(f)
        shard_names = sorted(set(index_data["weight_map"].values()))
        return [path / name for name in shard_names]
    if (path / "model.safetensors").is_file():
        return [path / "model.safetensors"]
    files = sorted(path.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {path}")
    return files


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

    Streams tensors lazily from disk (1 tensor at a time) to keep Host CPU RAM minimal.
    """
    path = Path(model_or_path)
    if not path.exists():
        from huggingface_hub import snapshot_download

        try:
            local_dir = snapshot_download(
                repo_id=str(model_or_path),
                allow_patterns=["*.json", "*.safetensors"],
                local_files_only=True,
            )
        except Exception:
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
    files = _resolve_safetensors_files(path)
    with _LazySafetensorsMapping(files) as lazy_tensors:
        load_hf_state_dict(model, lazy_tensors, precision=precision, strict=strict)
    gc.collect()
    return model


def save_hf_safetensors(
    model: CausalLM,
    file_path: str | Path,
    *,
    export_dtype: str = "float32",
) -> Path:
    """Save a `CausalLM` model's parameters into a `.safetensors` file in HF format."""
    from safetensors.numpy import save_file

    out_path = Path(file_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    state_dict = export_hf_state_dict(model, export_dtype=export_dtype)
    try:
        save_file(state_dict, str(out_path))
    except TypeError:
        from safetensors.flax import save_file as flax_save_file

        target_jnp = (
            jnp.bfloat16
            if export_dtype.lower() in ("bfloat16", "bf16")
            else jnp.float32
        )
        jax_dict = {k: jnp.asarray(v, dtype=target_jnp) for k, v in state_dict.items()}
        flax_save_file(jax_dict, str(out_path))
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



