"""Model configuration for Llama and Qwen2.5 architectures."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for a Llama / Qwen2.5 family Transformer decoder."""

    model_type: str = "qwen2"
    vocab_size: int = 151936
    hidden_size: int = 896
    intermediate_size: int = 4864
    num_hidden_layers: int = 24
    num_attention_heads: int = 14
    num_key_value_heads: int = 2
    head_dim: int | None = None
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 32768
    tie_word_embeddings: bool = True
    qkv_bias: bool = True
    o_bias: bool = False
    mlp_bias: bool = False
    rope_scaling: dict[str, Any] | None = field(default=None)
    bos_token_id: int | None = 151643
    eos_token_id: int | list[int] | None = 151645

    @property
    def effective_head_dim(self) -> int:
        if self.head_dim is not None:
            return self.head_dim
        return self.hidden_size // self.num_attention_heads

    @property
    def num_key_value_groups(self) -> int:
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_hf_dict(cls, data: dict[str, Any]) -> ModelConfig:
        """Create a ModelConfig from a Hugging Face config.json dictionary."""
        model_type = data.get("model_type", "qwen2").lower()

        # In Hugging Face transformers:
        # - Qwen2 always uses bias on Q, K, V projections (and no bias on O projection)
        # - Llama uses `attention_bias` (defaults to False) on Q, K, V, O
        if model_type == "qwen2":
            qkv_bias = data.get("qkv_bias", True)
            o_bias = False
        else:
            attn_bias = bool(data.get("attention_bias", False))
            qkv_bias = data.get("qkv_bias", attn_bias)
            o_bias = data.get("o_bias", attn_bias)

        hidden_size = int(data["hidden_size"])
        num_attention_heads = int(data["num_attention_heads"])
        num_key_value_heads = int(data.get("num_key_value_heads", num_attention_heads))
        head_dim = data.get("head_dim")
        if head_dim is not None:
            head_dim = int(head_dim)

        return cls(
            model_type=model_type,
            vocab_size=int(data["vocab_size"]),
            hidden_size=hidden_size,
            intermediate_size=int(data["intermediate_size"]),
            num_hidden_layers=int(data["num_hidden_layers"]),
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-6)),
            rope_theta=float(data.get("rope_theta", 10000.0)),
            max_position_embeddings=int(data.get("max_position_embeddings", 32768)),
            tie_word_embeddings=bool(data.get("tie_word_embeddings", False)),
            qkv_bias=bool(qkv_bias),
            o_bias=bool(o_bias),
            mlp_bias=bool(data.get("mlp_bias", False)),
            rope_scaling=data.get("rope_scaling"),
            bos_token_id=data.get("bos_token_id"),
            eos_token_id=data.get("eos_token_id"),
        )

    @classmethod
    def from_hf_config(cls, path_or_repo_id: str | Path) -> ModelConfig:
        """Load ModelConfig from a local config.json, directory, or HF repo ID."""
        path = Path(path_or_repo_id)
        if path.is_file():
            with open(path, "r", encoding="utf-8") as f:
                return cls.from_hf_dict(json.load(f))
        if path.is_dir() and (path / "config.json").is_file():
            with open(path / "config.json", "r", encoding="utf-8") as f:
                return cls.from_hf_dict(json.load(f))

        preset_key = str(path_or_repo_id).lower()
        if preset_key in MODEL_PRESETS:
            return MODEL_PRESETS[preset_key]

        from huggingface_hub import hf_hub_download

        config_file = hf_hub_download(repo_id=str(path_or_repo_id), filename="config.json")
        with open(config_file, "r", encoding="utf-8") as f:
            return cls.from_hf_dict(json.load(f))


MODEL_PRESETS: dict[str, ModelConfig] = {
    "tiny-qwen2": ModelConfig(
        model_type="qwen2",
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        max_position_embeddings=512,
        tie_word_embeddings=True,
        qkv_bias=True,
    ),
    "tiny-llama": ModelConfig(
        model_type="llama",
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
        max_position_embeddings=512,
        tie_word_embeddings=False,
        qkv_bias=False,
    ),
    "qwen/qwen2.5-0.5b": ModelConfig(
        model_type="qwen2",
        vocab_size=151936,
        hidden_size=896,
        intermediate_size=4864,
        num_hidden_layers=24,
        num_attention_heads=14,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        max_position_embeddings=32768,
        tie_word_embeddings=True,
        qkv_bias=True,
    ),
    "qwen/qwen2.5-1.5b": ModelConfig(
        model_type="qwen2",
        vocab_size=151936,
        hidden_size=1536,
        intermediate_size=8960,
        num_hidden_layers=28,
        num_attention_heads=12,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        max_position_embeddings=32768,
        tie_word_embeddings=True,
        qkv_bias=True,
    ),
    "qwen/qwen2.5-3b": ModelConfig(
        model_type="qwen2",
        vocab_size=151936,
        hidden_size=2048,
        intermediate_size=11008,
        num_hidden_layers=36,
        num_attention_heads=16,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        max_position_embeddings=32768,
        tie_word_embeddings=True,
        qkv_bias=True,
    ),
    "qwen/qwen2.5-7b": ModelConfig(
        model_type="qwen2",
        vocab_size=152064,
        hidden_size=3584,
        intermediate_size=18944,
        num_hidden_layers=28,
        num_attention_heads=28,
        num_key_value_heads=4,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        max_position_embeddings=32768,
        tie_word_embeddings=False,
        qkv_bias=True,
    ),
    "meta-llama/llama-3.2-1b": ModelConfig(
        model_type="llama",
        vocab_size=128256,
        hidden_size=2048,
        intermediate_size=8192,
        num_hidden_layers=16,
        num_attention_heads=32,
        num_key_value_heads=8,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
        max_position_embeddings=131072,
        tie_word_embeddings=True,
        qkv_bias=False,
        rope_scaling={
            "factor": 32.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8192,
            "rope_type": "llama3",
        },
    ),
    "meta-llama/llama-3.2-3b": ModelConfig(
        model_type="llama",
        vocab_size=128256,
        hidden_size=3072,
        intermediate_size=8192,
        num_hidden_layers=28,
        num_attention_heads=24,
        num_key_value_heads=8,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
        max_position_embeddings=131072,
        tie_word_embeddings=True,
        qkv_bias=False,
        rope_scaling={
            "factor": 32.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8192,
            "rope_type": "llama3",
        },
    ),
}

