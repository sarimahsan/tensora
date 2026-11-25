"""Resumable LoRA & Optax optimizer-state checkpointing utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from tensora.lora.export import export_peft_adapter, load_peft_adapter
from tensora.lora.inject import LoRAConfig
from tensora.model.decoder import CausalLM

if TYPE_CHECKING:
    from tensora.train.trainer import Trainer


def _save_opt_state_safetensors(opt_state: Any, file_path: Path) -> list[str]:
    """Serialize Optax PyTree leaves to a `.safetensors` file and return leaf dtype tags."""
    from safetensors.numpy import save_file

    leaves, _ = jax.tree_util.tree_flatten(opt_state)
    tensors: dict[str, np.ndarray] = {}
    leaf_dtypes: list[str] = []
    for idx, leaf in enumerate(leaves):
        arr = np.asarray(jax.device_get(leaf))
        orig_dtype = str(arr.dtype)
        leaf_dtypes.append(orig_dtype)
        if orig_dtype == "bfloat16":
            arr = arr.astype(np.float32)
        elif arr.ndim == 0 and np.issubdtype(arr.dtype, np.bool_):
            arr = arr.astype(np.uint8)
        tensors[f"opt_leaf_{idx:05d}"] = np.ascontiguousarray(arr)

    save_file(tensors, str(file_path))
    return leaf_dtypes


def restore_optimizer_state(checkpoint_dir: str | Path, opt_state_template: Any) -> Any:
    """Restore an Optax `opt_state` PyTree matching `opt_state_template`'s structure."""
    from safetensors import safe_open

    path = Path(checkpoint_dir)
    opt_file = path / "optimizer_state.safetensors"
    if not opt_file.is_file():
        raise FileNotFoundError(f"No optimizer state found at {opt_file}")

    meta_file = path / "tensora_metadata.json"
    leaf_dtypes: list[str] = []
    if meta_file.is_file():
        with open(meta_file, "r", encoding="utf-8") as f:
            leaf_dtypes = list(json.load(f).get("opt_leaf_dtypes", []))

    _, treedef = jax.tree_util.tree_flatten(opt_state_template)
    template_leaves = jax.tree_util.tree_leaves(opt_state_template)

    restored_leaves: list[jax.Array] = []
    with safe_open(str(opt_file), framework="numpy") as f:
        keys = sorted(f.keys())
        if len(keys) != len(template_leaves):
            raise ValueError(
                f"Optimizer leaf count mismatch when restoring {opt_file}: "
                f"checkpoint has {len(keys)}, trainer expects {len(template_leaves)}."
            )
        for idx, (key, tmpl) in enumerate(zip(keys, template_leaves)):
            np_val = f.get_tensor(key)
            target_dtype = (
                leaf_dtypes[idx]
                if idx < len(leaf_dtypes)
                else str(getattr(tmpl, "dtype", np_val.dtype))
            )
            jax_dtype = getattr(jnp, target_dtype, getattr(tmpl, "dtype", jnp.float32))
            restored_leaves.append(jnp.asarray(np_val, dtype=jax_dtype))

    return jax.tree_util.tree_unflatten(treedef, restored_leaves)


def save_checkpoint(
    model: CausalLM,
    config: LoRAConfig,
    step: int,
    checkpoint_dir: str | Path,
    *,
    base_model_name_or_path: str = "",
    opt_state: Any | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save LoRA weights in PEFT format along with optional Optax state and step metadata."""
    out_dir = Path(checkpoint_dir) / f"step_{step}"
    export_peft_adapter(
        model,
        config,
        out_dir,
        base_model_name_or_path=base_model_name_or_path,
    )

    metadata: dict[str, Any] = {
        "step": int(step),
        "has_optimizer_state": opt_state is not None,
    }
    if opt_state is not None:
        metadata["opt_leaf_dtypes"] = _save_opt_state_safetensors(
            opt_state, out_dir / "optimizer_state.safetensors"
        )
    if extra_metadata:
        metadata.update(extra_metadata)

    with open(out_dir / "tensora_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return out_dir


def _resolve_checkpoint_dir(checkpoint_dir: str | Path) -> Path:
    """Resolve a step directory or auto-select the latest `step_*` subdir inside a parent dir."""
    path = Path(checkpoint_dir)
    if (path / "adapter_config.json").is_file():
        return path
    step_dirs: list[tuple[int, Path]] = []
    if path.is_dir():
        for child in path.iterdir():
            if child.is_dir() and child.name.startswith("step_") and (child / "adapter_config.json").is_file():
                try:
                    step_num = int(child.name.split("_", 1)[1])
                except ValueError:
                    step_num = -1
                step_dirs.append((step_num, child))
    if step_dirs:
        step_dirs.sort(key=lambda pair: pair[0])
        return step_dirs[-1][1]
    return path


def load_checkpoint(
    model: CausalLM,
    checkpoint_dir: str | Path,
) -> tuple[LoRAConfig, int]:
    """Resume LoRA weights and extract saved training step."""
    path = _resolve_checkpoint_dir(checkpoint_dir)
    config = load_peft_adapter(model, path)

    step = 0
    meta_file = path / "tensora_metadata.json"
    if meta_file.is_file():
        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)
            step = int(meta.get("step", 0))

    return config, step


def save_trainer_checkpoint(
    trainer: Trainer,
    lora_config: LoRAConfig,
    checkpoint_dir: str | Path,
    *,
    base_model_name_or_path: str = "",
) -> Path:
    """Save a full resumable Trainer checkpoint (LoRA adapter + AdamW state + step count)."""
    return save_checkpoint(
        trainer.model,
        lora_config,
        trainer.step_count,
        checkpoint_dir,
        base_model_name_or_path=base_model_name_or_path,
        opt_state=trainer.opt_state,
        extra_metadata={"grad_accum_steps": getattr(trainer, "grad_accum_steps", 1)},
    )


def load_trainer_checkpoint(
    trainer: Trainer,
    checkpoint_dir: str | Path,
) -> tuple[LoRAConfig, int]:
    """Restore LoRA adapter, Optax optimizer state (if present), and `trainer.step_count`."""
    resolved = _resolve_checkpoint_dir(checkpoint_dir)
    lora_cfg, step = load_checkpoint(trainer.model, resolved)
    opt_file = resolved / "optimizer_state.safetensors"
    if opt_file.is_file():
        trainer.opt_state = restore_optimizer_state(resolved, trainer.opt_state)
    trainer.step_count = step
    return lora_cfg, step


__all__ = [
    "load_checkpoint",
    "load_trainer_checkpoint",
    "restore_optimizer_state",
    "save_checkpoint",
    "save_trainer_checkpoint",
]

