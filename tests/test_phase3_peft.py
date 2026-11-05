"""Phase 3 tests: Cross-framework HF PEFT export, loading, and mathematical logit parity vs PyTorch."""

from __future__ import annotations

import json
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tensora import disable_torch_tpu
from tensora.data.packer import TokenizedExample, create_packed_batches
from tensora.eval.parity import (
    build_hf_reference_model,
    check_logit_parity,
    check_peft_parity,
)
from tensora.lora.export import export_peft_adapter, load_peft_adapter
from tensora.lora.inject import LoRAConfig, inject_lora, merge_lora_weights
from tensora.model.config import MODEL_PRESETS
from tensora.model.decoder import CausalLM
from tensora.model.loader import load_from_pytorch_model
from tensora.train.trainer import Trainer, TrainingConfig


def test_peft_adapter_files_and_schema(tmp_path: Path) -> None:
    """Exported adapter directory must contain valid adapter_config.json and adapter_model.safetensors."""
    cfg = MODEL_PRESETS["tiny-qwen2"]
    model = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(12))

    lora_cfg = LoRAConfig(r=8, lora_alpha=16.0, target_modules=["q_proj", "v_proj"])
    inject_lora(model, lora_cfg)

    adapter_dir = tmp_path / "exported_lora"
    export_peft_adapter(model, lora_cfg, adapter_dir, base_model_name_or_path="Qwen/Qwen2.5-0.5B")

    config_file = adapter_dir / "adapter_config.json"
    weights_file = adapter_dir / "adapter_model.safetensors"

    assert config_file.is_file(), "Missing adapter_config.json"
    assert weights_file.is_file(), "Missing adapter_model.safetensors"

    with open(config_file, "r", encoding="utf-8") as f:
        meta = json.load(f)

    assert meta["peft_type"] == "LORA"
    assert meta["r"] == 8
    assert meta["lora_alpha"] == 16.0
    assert "q_proj" in meta["target_modules"]
    assert meta["base_model_name_or_path"] == "Qwen/Qwen2.5-0.5B"


@pytest.mark.parametrize("preset_name", ["tiny-qwen2", "tiny-llama"])
@pytest.mark.parametrize(
    "dtype_name,atol",
    [
        ("float32", 5e-3),
        ("bfloat16", 5e-2),
    ],
)
def test_peft_pytorch_cross_framework_logit_parity(
    tmp_path: Path, preset_name: str, dtype_name: str, atol: float
) -> None:
    """An adapter trained/exported from tensora JAX must produce identical logits in PyTorch PeftModel."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")

    disable_torch_tpu()

    cfg = MODEL_PRESETS[preset_name]
    jax_dtype = jnp.float32 if dtype_name == "float32" else jnp.bfloat16
    pt_dtype = torch.float32 if dtype_name == "float32" else torch.bfloat16

    # 1. Instantiate reference base model in PyTorch and mirror into JAX
    torch.manual_seed(42)
    pt_base = build_hf_reference_model(cfg, torch_dtype=pt_dtype)
    jax_model = CausalLM(cfg, dtype=jax_dtype, param_dtype=jax_dtype, rngs=nnx.Rngs(0))
    load_from_pytorch_model(jax_model, pt_base)

    # 2. Inject LoRA into JAX model
    lora_cfg = LoRAConfig(r=8, lora_alpha=16.0, target_modules=["q_proj", "v_proj"])
    inject_lora(jax_model, lora_cfg, rngs=nnx.Rngs(7))

    # 3. Perform a training step so LoRA weights become non-trivial (B != 0, Delta W != 0)
    examples = [TokenizedExample(prompt_ids=[3, 7, 11], completion_ids=[15, 19, 23])]
    batch = create_packed_batches(examples, max_seq_len=16, batch_size=1)[0]
    trainer = Trainer(jax_model, TrainingConfig(learning_rate=1e-2, total_steps=5))
    trainer.train_step(batch)

    # 4. Export tensora adapter to disk
    adapter_dir = tmp_path / f"adapter_{preset_name}_{dtype_name}"
    export_peft_adapter(jax_model, lora_cfg, adapter_dir)

    # 5. Check cross-framework logit parity vs PyTorch PEFT
    rng = np.random.default_rng(999)
    input_ids = rng.integers(0, cfg.vocab_size, size=(2, 8), dtype=np.int32)

    report = check_peft_parity(jax_model, pt_base, adapter_dir, input_ids, atol=atol)
    assert report.passed, report.format_summary()

    if dtype_name == "float32":
        assert report.top1_agreement == 1.0
        assert report.cosine_similarity > 0.99999


def test_peft_merge_and_unload_matches_tensora_merge(tmp_path: Path) -> None:
    """Merging LoRA in JAX must match PeftModel.merge_and_unload() in PyTorch."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from peft import PeftModel

    disable_torch_tpu()

    cfg = MODEL_PRESETS["tiny-qwen2"]
    pt_base = build_hf_reference_model(cfg, torch_dtype=torch.float32)
    jax_model = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(0))
    load_from_pytorch_model(jax_model, pt_base)

    lora_cfg = LoRAConfig(r=4, lora_alpha=8.0, target_modules=["q_proj", "v_proj"])
    inject_lora(jax_model, lora_cfg, rngs=nnx.Rngs(42))

    # Run step to generate non-zero LoRA deltas
    examples = [TokenizedExample(prompt_ids=[1, 2], completion_ids=[4, 8])]
    batch = create_packed_batches(examples, max_seq_len=16, batch_size=1)[0]
    trainer = Trainer(jax_model, TrainingConfig(learning_rate=1e-2, total_steps=5))
    trainer.train_step(batch)

    # Export to disk and load in PyTorch PEFT
    adapter_dir = tmp_path / "peft_merge_test"
    export_peft_adapter(jax_model, lora_cfg, adapter_dir)

    peft_pt_model = PeftModel.from_pretrained(pt_base, str(adapter_dir))
    peft_pt_model.eval()

    # Merge LoRA weights in PyTorch and in JAX
    pt_merged = peft_pt_model.merge_and_unload()
    pt_merged.eval()
    merge_lora_weights(jax_model)

    # Verify merged standalone models produce identical logits
    rng = np.random.default_rng(42)
    input_ids = rng.integers(0, cfg.vocab_size, size=(2, 8), dtype=np.int32)

    report = check_logit_parity(jax_model, pt_merged, input_ids, atol=5e-3)
    assert report.passed, report.format_summary()
    assert report.top1_agreement == 1.0

