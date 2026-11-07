"""tensora LoRA module: low-rank adaptation layers, injection, and PEFT export."""

from tensora.runtime import apply_jax_compat_shims

apply_jax_compat_shims()

from tensora.lora.export import export_peft_adapter, load_peft_adapter
from tensora.lora.inject import (
    LoRAConfig,
    count_lora_parameters,
    inject_lora,
    merge_lora_weights,
)
from tensora.lora.layer import (
    FrozenAdapterState,
    LoRALinear,
    LoRAParam,
    compute_pissa_svd_init,
)

__all__ = [
    "FrozenAdapterState",
    "LoRAConfig",
    "LoRALinear",
    "LoRAParam",
    "compute_pissa_svd_init",
    "count_lora_parameters",
    "export_peft_adapter",
    "inject_lora",
    "load_peft_adapter",
    "merge_lora_weights",
]
