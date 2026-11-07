"""Hugging Face PEFT-compatible adapter export and import."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from tensora.lora.inject import LoRAConfig, inject_lora
from tensora.lora.layer import LoRALinear
from tensora.model.decoder import CausalLM


def export_peft_adapter(
    model: CausalLM,
    config: LoRAConfig,
    output_dir: str | Path,
    *,
    base_model_name_or_path: str = "",
) -> Path:
    """Export trained LoRA adapters in exact Hugging Face PEFT format.

    Creates:
      - `adapter_config.json`: PEFT configuration schema.
      - `adapter_model.safetensors`: Adapter weight tensors matching PEFT naming conventions.

    Naming convention:
      - `base_model.model.model.layers.{i}.self_attn.{proj}.lora_A.weight` (shape: (r, in_features))
      - `base_model.model.model.layers.{i}.self_attn.{proj}.lora_B.weight` (shape: (out_features, r))
    """
    from safetensors.numpy import save_file

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    peft_state_dict: dict[str, np.ndarray] = {}

    for i, layer in enumerate(model.layers):
        # 1. Attention projections
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(layer.self_attn, proj_name, None)
            if isinstance(mod, LoRALinear):
                prefix = f"base_model.model.model.layers.{i}.self_attn.{proj_name}"
                a_fac, b_fac = mod.get_export_factors()
                # PyTorch PEFT Linear weights are (out, in), so:
                # lora_A.weight has shape (r, in_features) -> transpose JAX (in, r)
                # lora_B.weight has shape (out_features, r) -> transpose JAX (r, out)
                a_weight = np.ascontiguousarray(
                    np.asarray(jnp.swapaxes(a_fac, 0, 1).astype(jnp.float32))
                )
                b_weight = np.ascontiguousarray(
                    np.asarray(jnp.swapaxes(b_fac, 0, 1).astype(jnp.float32))
                )
                peft_state_dict[f"{prefix}.lora_A.weight"] = a_weight
                peft_state_dict[f"{prefix}.lora_B.weight"] = b_weight
                if mod.use_dora and mod.dora_magnitude is not None:
                    peft_state_dict[f"{prefix}.lora_magnitude_vector"] = np.ascontiguousarray(
                        np.asarray(mod.dora_magnitude.value.squeeze(0).astype(jnp.float32))
                    )

        # 2. MLP projections
        for mlp_name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(layer.mlp, mlp_name, None)
            if isinstance(mod, LoRALinear):
                prefix = f"base_model.model.model.layers.{i}.mlp.{mlp_name}"
                a_fac, b_fac = mod.get_export_factors()
                a_weight = np.ascontiguousarray(
                    np.asarray(jnp.swapaxes(a_fac, 0, 1).astype(jnp.float32))
                )
                b_weight = np.ascontiguousarray(
                    np.asarray(jnp.swapaxes(b_fac, 0, 1).astype(jnp.float32))
                )
                peft_state_dict[f"{prefix}.lora_A.weight"] = a_weight
                peft_state_dict[f"{prefix}.lora_B.weight"] = b_weight
                if mod.use_dora and mod.dora_magnitude is not None:
                    peft_state_dict[f"{prefix}.lora_magnitude_vector"] = np.ascontiguousarray(
                        np.asarray(mod.dora_magnitude.value.squeeze(0).astype(jnp.float32))
                    )

    # Save tensors to adapter_model.safetensors
    weights_path = out_path / "adapter_model.safetensors"
    save_file(peft_state_dict, str(weights_path))

    # Save adapter_config.json
    config_dict = config.to_peft_dict(base_model_name_or_path=base_model_name_or_path)
    with open(out_path / "adapter_config.json", "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2)

    return out_path


def load_peft_adapter(
    model: CausalLM,
    adapter_dir: str | Path,
    *,
    adapter_dtype: jnp.dtype = jnp.float32,
) -> LoRAConfig:
    """Load an existing Hugging Face PEFT adapter directory into a `CausalLM` model.

    Injects matching `LoRALinear` layers and populates `lora_a` and `lora_b` weights.
    """
    from safetensors import safe_open

    path = Path(adapter_dir)
    config_file = path / "adapter_config.json"
    weights_file = path / "adapter_model.safetensors"

    if not config_file.is_file():
        raise FileNotFoundError(f"Missing {config_file}")
    if not weights_file.is_file():
        raise FileNotFoundError(f"Missing {weights_file}")

    with open(config_file, "r", encoding="utf-8") as f:
        cfg_dict = json.load(f)

    target_modules = cfg_dict.get("target_modules", ["q_proj", "v_proj"])
    lora_config = LoRAConfig(
        r=int(cfg_dict.get("r", 16)),
        lora_alpha=float(cfg_dict.get("lora_alpha", 32.0)),
        target_modules=list(target_modules),
        lora_dropout=float(cfg_dict.get("lora_dropout", 0.0)),
    )

    inject_lora(model, lora_config)

    tensors: dict[str, np.ndarray] = {}
    with safe_open(str(weights_file), framework="numpy") as f:
        for key in f.keys():
            tensors[key] = f.get_tensor(key)

    def _find_tensor(prefix: str, mat: str) -> np.ndarray | None:
        for key in (
            f"{prefix}.{mat}.weight",
            f"{prefix}.{mat}.default.weight",
            f"{prefix.replace('base_model.model.', '')}.{mat}.weight",
            f"{prefix.replace('base_model.model.', '')}.{mat}.default.weight",
        ):
            if key in tensors:
                return tensors[key]
        return None

    for i, layer in enumerate(model.layers):
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(layer.self_attn, proj_name, None)
            if isinstance(mod, LoRALinear):
                prefix = f"base_model.model.model.layers.{i}.self_attn.{proj_name}"
                a_arr = _find_tensor(prefix, "lora_A")
                b_arr = _find_tensor(prefix, "lora_B")
                if a_arr is not None and b_arr is not None:
                    # HF PEFT is (r, in) -> transpose back to JAX (in, r)
                    mod.lora_a.value = jnp.swapaxes(
                        jnp.asarray(a_arr, dtype=adapter_dtype), 0, 1
                    )
                    # HF PEFT is (out, r) -> transpose back to JAX (r, out)
                    mod.lora_b.value = jnp.swapaxes(
                        jnp.asarray(b_arr, dtype=adapter_dtype), 0, 1
                    )

        for mlp_name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(layer.mlp, mlp_name, None)
            if isinstance(mod, LoRALinear):
                prefix = f"base_model.model.model.layers.{i}.mlp.{mlp_name}"
                a_arr = _find_tensor(prefix, "lora_A")
                b_arr = _find_tensor(prefix, "lora_B")
                if a_arr is not None and b_arr is not None:
                    mod.lora_a.value = jnp.swapaxes(
                        jnp.asarray(a_arr, dtype=adapter_dtype), 0, 1
                    )
                    mod.lora_b.value = jnp.swapaxes(
                        jnp.asarray(b_arr, dtype=adapter_dtype), 0, 1
                    )

    return lora_config

