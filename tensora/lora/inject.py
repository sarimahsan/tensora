"""LoRA configuration and injection utilities for CausalLM."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from flax import nnx
import jax
import jax.numpy as jnp

from tensora.lora.layer import LoRALinear, LoRAParam
from tensora.model.decoder import CausalLM


@dataclass
class LoRAConfig:
    """Hyperparameters for LoRA parameter-efficient fine-tuning."""

    r: int = 16
    lora_alpha: float = 32.0
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "v_proj"]
    )
    lora_dropout: float = 0.0
    adapter_dtype: str = "float32"
    init_mode: str = "standard"  # "standard" or "pissa" (SVD-residual outlier-free init)
    use_dora: bool = False  # Weight-Decomposed Low-Rank Adaptation (DoRA)

    def to_peft_dict(self, base_model_name_or_path: str = "") -> dict[str, Any]:
        """Generate Hugging Face PEFT-compatible `adapter_config.json` dictionary."""
        return {
            "base_model_name_or_path": base_model_name_or_path,
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": self.r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "target_modules": list(self.target_modules),
            "bias": "none",
            "use_dora": self.use_dora,
            "modules_to_save": None,
            "inference_mode": True,
            "init_lora_weights": "pissa" if self.init_mode == "pissa" else True,
        }


def inject_lora(
    model: CausalLM,
    config: LoRAConfig,
    *,
    rngs: nnx.Rngs | None = None,
) -> list[str]:
    """Inject `LoRALinear` adapters into specified target modules of `model` in-place.

    Args:
        model: `CausalLM` instance from Phase 1.
        config: `LoRAConfig` specifying rank, alpha, and target modules.
        rngs: Optional `nnx.Rngs` for pseudo-random initialization.

    Returns:
        List of module path strings where LoRA was injected.
    """
    if rngs is None:
        rngs = nnx.Rngs(42)

    adapter_dtype = (
        jnp.float32 if config.adapter_dtype == "float32" else jnp.bfloat16
    )
    injected_modules: list[str] = []

    for i, layer in enumerate(model.layers):
        # 1. Target attention projections (q_proj, k_proj, v_proj, o_proj)
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            if proj_name in config.target_modules and hasattr(layer.self_attn, proj_name):
                curr_linear = getattr(layer.self_attn, proj_name)
                if not isinstance(curr_linear, LoRALinear):
                    lora_layer = LoRALinear(
                        base_linear=curr_linear,
                        r=config.r,
                        lora_alpha=config.lora_alpha,
                        lora_dropout=config.lora_dropout,
                        init_mode=config.init_mode,
                        use_dora=config.use_dora,
                        adapter_dtype=adapter_dtype,
                        rngs=rngs,
                    )
                    setattr(layer.self_attn, proj_name, lora_layer)
                    injected_modules.append(f"layers.{i}.self_attn.{proj_name}")

        # 2. Target MLP projections (gate_proj, up_proj, down_proj)
        for mlp_name in ("gate_proj", "up_proj", "down_proj"):
            if mlp_name in config.target_modules and hasattr(layer.mlp, mlp_name):
                curr_linear = getattr(layer.mlp, mlp_name)
                if not isinstance(curr_linear, LoRALinear):
                    lora_layer = LoRALinear(
                        base_linear=curr_linear,
                        r=config.r,
                        lora_alpha=config.lora_alpha,
                        lora_dropout=config.lora_dropout,
                        init_mode=config.init_mode,
                        use_dora=config.use_dora,
                        adapter_dtype=adapter_dtype,
                        rngs=rngs,
                    )
                    setattr(layer.mlp, mlp_name, lora_layer)
                    injected_modules.append(f"layers.{i}.mlp.{mlp_name}")

    return injected_modules


def count_lora_parameters(model: CausalLM) -> dict[str, int | float]:
    """Count trainable LoRA parameters versus total frozen base parameters."""
    lora_leaves = jax.tree_util.tree_leaves(nnx.state(model, LoRAParam))
    all_leaves = jax.tree_util.tree_leaves(nnx.state(model, nnx.Param))

    trainable_count = sum(int(x.size) for x in lora_leaves if hasattr(x, "size"))
    total_count = sum(int(x.size) for x in all_leaves if hasattr(x, "size"))
    frozen_count = total_count - trainable_count

    return {
        "trainable_params": trainable_count,
        "trainable": trainable_count,
        "frozen_params": frozen_count,
        "frozen": frozen_count,
        "total_params": total_count,
        "total": total_count,
        "trainable_percent": (
            (trainable_count / total_count * 100.0) if total_count > 0 else 0.0
        ),
        "percent_trainable": (
            (trainable_count / total_count * 100.0) if total_count > 0 else 0.0
        ),
    }


def merge_lora_weights(model: CausalLM) -> None:
    """Fold all injected LoRA weights back into the base linear kernels."""
    for layer in model.layers:
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(layer.self_attn, proj_name, None)
            if isinstance(mod, LoRALinear):
                mod.merge_weights()
        for mlp_name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(layer.mlp, mlp_name, None)
            if isinstance(mod, LoRALinear):
                mod.merge_weights()

