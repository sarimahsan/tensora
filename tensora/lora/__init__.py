"""tensora LoRA module: low-rank adaptation layers, injection, and PEFT export."""

from tensora.runtime import apply_jax_compat_shims

apply_jax_compat_shims()

from tensora.lora.export import (
    export_merged_safetensors,
    export_peft_adapter,
    load_peft_adapter,
    verify_peft_roundtrip,
)
from tensora.lora.inject import (
    ALL_LINEAR_MODULES,
    LoRAConfig,
    count_lora_parameters,
    infer_lora_config,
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
    "ALL_LINEAR_MODULES",
    "FrozenAdapterState",
    "LoRAConfig",
    "LoRALinear",
    "LoRAParam",
    "compute_pissa_svd_init",
    "count_lora_parameters",
    "export_merged_safetensors",
    "export_peft_adapter",
    "infer_lora_config",
    "inject_lora",
    "load_peft_adapter",
    "merge_lora_weights",
    "verify_peft_roundtrip",
]
