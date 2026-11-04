"""TPUTune model package: Llama & Qwen2.5 decoder, RoPE, attention, and safetensors loader."""

from tputune.model.attention import (
    GroupedQueryAttention,
    LayerKVCache,
    build_attention_mask,
    repeat_kv,
)
from tputune.model.config import MODEL_PRESETS, ModelConfig
from tputune.model.decoder import CausalLM, DecoderLayer, RMSNorm, SwiGLUMLP
from tputune.model.loader import (
    export_hf_state_dict,
    load_from_pytorch_model,
    load_hf_state_dict,
    load_hf_weights,
    load_safetensors_dir,
    save_hf_safetensors,
)
from tputune.model.rope import (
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
    "load_from_pytorch_model",
    "load_hf_state_dict",
    "load_hf_weights",
    "load_safetensors_dir",
    "repeat_kv",
    "rotate_half",
    "save_hf_safetensors",
]
