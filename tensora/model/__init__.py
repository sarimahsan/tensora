"""tensora model package: Llama & Qwen2.5 decoder, RoPE, attention, and safetensors loader."""

from tensora.runtime import apply_jax_compat_shims

apply_jax_compat_shims()

from tensora.model.attention import (
    GroupedQueryAttention,
    LayerKVCache,
    build_attention_mask,
    repeat_kv,
)
from tensora.model.config import MODEL_PRESETS, ModelConfig
from tensora.model.decoder import CausalLM, DecoderLayer, RMSNorm, SwiGLUMLP
from tensora.model.flash_attention import flash_gqa_attention
from tensora.model.loader import (
    export_hf_state_dict,
    load_from_pytorch_model,
    load_hf_state_dict,
    load_hf_weights,
    load_safetensors_dir,
    load_safetensors_weights,
    save_hf_safetensors,
)
from tensora.model.rope import (
    apply_rotary_pos_emb,
    build_segment_position_ids,
    compute_inv_freq,
    compute_rope_cos_sin,
    rotate_half,
)

__all__ = [
    "CausalLM",
    "DecoderLayer",
    "GroupedQueryAttention",
    "LayerKVCache",
    "MODEL_PRESETS",
    "ModelConfig",
    "RMSNorm",
    "SwiGLUMLP",
    "apply_rotary_pos_emb",
    "build_attention_mask",
    "build_segment_position_ids",
    "compute_inv_freq",
    "compute_rope_cos_sin",
    "export_hf_state_dict",
    "flash_gqa_attention",
    "load_from_pytorch_model",
    "load_hf_state_dict",
    "load_hf_weights",
    "load_safetensors_dir",
    "load_safetensors_weights",
    "repeat_kv",
    "rotate_half",
    "save_hf_safetensors",
]
