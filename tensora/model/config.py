"""Dynamic model configuration parser for Transformer decoders (Qwen2.5, Llama-3, Mistral, etc.)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for a pre-norm GQA + SwiGLU Transformer decoder.

    Parsed dynamically from any Hugging Face `config.json` via `ModelConfig.from_hf_config(...)`.
    """

    model_type: str = "qwen2"
    vocab_size: int = 32000
    hidden_size: int = 512
    intermediate_size: int = 1536
    num_hidden_layers: int = 8
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    head_dim: int | None = None
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    max_position_embeddings: int = 32768
    tie_word_embeddings: bool = True
    qkv_bias: bool = False
    o_bias: bool = False
    mlp_bias: bool = False
    qk_norm: bool = False
    rope_scaling: dict[str, Any] | None = field(default=None)
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None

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
        """Create a ModelConfig dynamically from a Hugging Face `config.json` dictionary."""
        model_type = str(data.get("model_type", "llama")).lower()

        # Resolve attention projection bias settings from config keys or architecture defaults
        if "qkv_bias" in data:
            qkv_bias = bool(data["qkv_bias"])
        elif "attention_bias" in data:
            qkv_bias = bool(data["attention_bias"])
        else:
            qkv_bias = model_type.startswith("qwen2")

        o_bias = bool(data.get("o_bias", data.get("attention_bias", False)))
        mlp_bias = bool(data.get("mlp_bias", False))
        # Qwen3 applies per-head RMSNorm to Q and K projections before RoPE
        qk_norm = bool(data.get("qk_norm", model_type == "qwen3"))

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
            qkv_bias=qkv_bias,
            o_bias=o_bias,
            mlp_bias=mlp_bias,
            qk_norm=qk_norm,
            rope_scaling=data.get("rope_scaling"),
            bos_token_id=data.get("bos_token_id"),
            eos_token_id=data.get("eos_token_id"),
        )

    @classmethod
    def from_hf_config(cls, path_or_repo_id: str | Path) -> ModelConfig:
        """Load ModelConfig dynamically from a local `config.json`, directory, or HF Hub repo ID."""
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


# Synthetic miniature configs strictly for fast, zero-network unit tests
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
}
