"""Lightweight LoRA checkpointing and resume utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tputune.lora.export import export_peft_adapter, load_peft_adapter
from tputune.lora.inject import LoRAConfig
from tputune.model.decoder import CausalLM


def save_checkpoint(
    model: CausalLM,
    config: LoRAConfig,
    step: int,
    checkpoint_dir: str | Path,
    *,
    base_model_name_or_path: str = "",
) -> Path:
    """Save LoRA weights in PEFT format along with step metadata."""
    out_dir = Path(checkpoint_dir) / f"step_{step}"
    export_peft_adapter(
        model,
        config,
        out_dir,
        base_model_name_or_path=base_model_name_or_path,
    )

    metadata = {"step": step}
    with open(out_dir / "tputune_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return out_dir


def load_checkpoint(
    model: CausalLM,
    checkpoint_dir: str | Path,
) -> tuple[LoRAConfig, int]:
    """Resume LoRA weights and extract saved training step."""
    path = Path(checkpoint_dir)
    config = load_peft_adapter(model, path)

    step = 0
    meta_file = path / "tputune_metadata.json"
    if meta_file.is_file():
        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)
            step = int(meta.get("step", 0))

    return config, step

