"""Logit and layer-by-layer parity verification against Hugging Face PyTorch reference."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from tensora.model.config import MODEL_PRESETS, ModelConfig
from tensora.model.decoder import CausalLM
from tensora.model.loader import load_from_pytorch_model, load_hf_weights


@dataclass
class ParityReport:
    """Summary of numerical parity between JAX CausalLM and PyTorch reference."""

    max_abs_diff: float
    mean_abs_diff: float
    cosine_similarity: float
    top1_agreement: float
    atol: float
    passed: bool
    layer_max_diffs: dict[str, float] = field(default_factory=dict)

    def format_summary(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        lines = [
            f"=== Parity Report [{status}] (atol={self.atol:.1e}) ===",
            f"  Max Abs Diff      : {self.max_abs_diff:.6e}",
            f"  Mean Abs Diff     : {self.mean_abs_diff:.6e}",
            f"  Cosine Similarity : {self.cosine_similarity:.8f}",
            f"  Top-1 Agreement   : {self.top1_agreement * 100.0:.2f}%",
        ]
        if self.layer_max_diffs:
            lines.append("  --- Per-Layer Max Abs Diff ---")
            for name, diff in self.layer_max_diffs.items():
                lines.append(f"    {name:<36}: {diff:.6e}")
        return "\n".join(lines)


def _pt_to_np_f32(tensor: Any) -> np.ndarray:
    """Convert a PyTorch tensor (including bfloat16) to a float32 NumPy array."""
    import torch

    from tensora import disable_torch_tpu

    disable_torch_tpu()
    return tensor.detach().cpu().to(torch.float32).numpy()


def _compute_metrics(
    jax_logits: np.ndarray,
    pt_logits: np.ndarray,
    atol: float,
    layer_max_diffs: dict[str, float] | None = None,
) -> ParityReport:
    diff = np.abs(jax_logits - pt_logits)
    max_abs = float(np.max(diff))
    mean_abs = float(np.mean(diff))

    flat_j = jax_logits.reshape(-1).astype(np.float64)
    flat_p = pt_logits.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(flat_j) * np.linalg.norm(flat_p))
    cos_sim = float(np.dot(flat_j, flat_p) / denom) if denom > 0 else 1.0

    jax_top1 = np.argmax(jax_logits, axis=-1)
    pt_top1 = np.argmax(pt_logits, axis=-1)
    top1_acc = float(np.mean(jax_top1 == pt_top1))

    return ParityReport(
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
        cosine_similarity=cos_sim,
        top1_agreement=top1_acc,
        atol=atol,
        passed=(max_abs <= atol),
        layer_max_diffs=layer_max_diffs or {},
    )


def check_logit_parity(
    jax_model: CausalLM,
    pt_model: Any,
    input_ids: np.ndarray,
    *,
    atol: float = 1e-4,
) -> ParityReport:
    """Compare final vocabulary logits between `jax_model` and `pt_model`."""
    import torch

    pt_model.eval()
    with torch.no_grad():
        pt_in = torch.as_tensor(input_ids, dtype=torch.long)
        pt_out = pt_model(pt_in)
        pt_logits = _pt_to_np_f32(pt_out.logits)

    jax_in = jnp.asarray(input_ids, dtype=jnp.int32)
    jax_logits_arr, _ = jax_model(jax_in)
    jax_logits = np.asarray(jax_logits_arr.astype(jnp.float32))

    return _compute_metrics(jax_logits, pt_logits, atol=atol)


def check_layerwise_parity(
    jax_model: CausalLM,
    pt_model: Any,
    input_ids: np.ndarray,
    *,
    atol: float = 1e-4,
) -> ParityReport:
    """Compare per-layer intermediate outputs and final logits between JAX and PyTorch."""
    import torch

    pt_intermediates: dict[str, np.ndarray] = {}
    hooks: list[Any] = []

    def _make_hook(name: str):
        def _hook(_module: Any, _inputs: Any, output: Any) -> None:
            tensor = output[0] if isinstance(output, tuple) else output
            pt_intermediates[name] = _pt_to_np_f32(tensor)

        return _hook

    hooks.append(pt_model.model.embed_tokens.register_forward_hook(_make_hook("embed_tokens")))
    for i, layer in enumerate(pt_model.model.layers):
        hooks.append(
            layer.input_layernorm.register_forward_hook(_make_hook(f"layer_{i}.input_layernorm"))
        )
        hooks.append(
            layer.self_attn.register_forward_hook(_make_hook(f"layer_{i}.self_attn"))
        )
        hooks.append(
            layer.post_attention_layernorm.register_forward_hook(
                _make_hook(f"layer_{i}.post_attention_layernorm")
            )
        )
        hooks.append(layer.mlp.register_forward_hook(_make_hook(f"layer_{i}.mlp")))
        hooks.append(layer.register_forward_hook(_make_hook(f"layer_{i}.output")))
    hooks.append(pt_model.model.norm.register_forward_hook(_make_hook("final_norm")))

    try:
        pt_model.eval()
        with torch.no_grad():
            pt_in = torch.as_tensor(input_ids, dtype=torch.long)
            pt_out = pt_model(pt_in)
            pt_logits = _pt_to_np_f32(pt_out.logits)
            pt_intermediates["logits"] = pt_logits
    finally:
        for h in hooks:
            h.remove()

    jax_in = jnp.asarray(input_ids, dtype=jnp.int32)
    jax_logits_arr, jax_intermediates = jax_model.forward_with_intermediates(jax_in)
    jax_logits = np.asarray(jax_logits_arr.astype(jnp.float32))

    layer_max_diffs: dict[str, float] = {}
    for key, jax_val in jax_intermediates.items():
        if key in pt_intermediates:
            j_np = np.asarray(jax_val.astype(jnp.float32))
            p_np = pt_intermediates[key]
            layer_max_diffs[key] = float(np.max(np.abs(j_np - p_np)))

    return _compute_metrics(
        jax_logits, pt_logits, atol=atol, layer_max_diffs=layer_max_diffs
    )


def check_peft_parity(
    jax_model: CausalLM,
    pt_base_model: Any,
    adapter_dir: str | Path,
    input_ids: np.ndarray,
    *,
    atol: float = 1e-4,
) -> ParityReport:
    """Load an exported tensora adapter into Hugging Face `PeftModel` and verify logit parity vs JAX."""
    import torch
    from peft import PeftModel
    from tensora import disable_torch_tpu

    disable_torch_tpu()

    # Wrap the PyTorch base model with HF PeftModel loading our exported adapter
    peft_model = PeftModel.from_pretrained(pt_base_model, str(adapter_dir))
    peft_model.eval()

    return check_logit_parity(jax_model, peft_model, input_ids, atol=atol)


def build_hf_reference_model(config: ModelConfig, torch_dtype: Any = None) -> Any:
    """Instantiate an unpretrained Hugging Face PyTorch model matching `config`."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

    from tensora import disable_torch_tpu

    disable_torch_tpu()

    if torch_dtype is None:
        torch_dtype = torch.float32

    if config.model_type == "qwen2":
        hf_cfg = Qwen2Config(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            num_hidden_layers=config.num_hidden_layers,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            rms_norm_eps=config.rms_norm_eps,
            rope_theta=config.rope_theta,
            max_position_embeddings=config.max_position_embeddings,
            tie_word_embeddings=config.tie_word_embeddings,
            attn_implementation="eager",
        )
        model = Qwen2ForCausalLM(hf_cfg).to(dtype=torch_dtype)
    elif config.model_type == "llama":
        hf_cfg = LlamaConfig(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            num_hidden_layers=config.num_hidden_layers,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            rms_norm_eps=config.rms_norm_eps,
            rope_theta=config.rope_theta,
            max_position_embeddings=config.max_position_embeddings,
            tie_word_embeddings=config.tie_word_embeddings,
            attention_bias=config.qkv_bias,
            mlp_bias=config.mlp_bias,
            rope_scaling=config.rope_scaling,
            attn_implementation="eager",
        )
        model = LlamaForCausalLM(hf_cfg).to(dtype=torch_dtype)
    else:
        raise ValueError(f"Unsupported model_type for HF reference: '{config.model_type}'")

    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify logit & layer-by-layer parity between tensora JAX and Hugging Face PyTorch."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="tiny-qwen2",
        help="HF repo ID / local path, or preset name (e.g. 'tiny-qwen2', 'tiny-llama', 'Qwen/Qwen2.5-0.5B').",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["float32", "bfloat16"],
        default="float32",
        help="Computation and parameter dtype for parity check.",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=None,
        help="Max absolute difference tolerance (defaults to 1e-4 for float32, 5e-2 for bfloat16).",
    )
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM

    jax_dtype = jnp.float32 if args.dtype == "float32" else jnp.bfloat16
    pt_dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    atol = args.atol if args.atol is not None else (1e-4 if args.dtype == "float32" else 5e-2)

    preset_key = args.model.lower()
    if preset_key in ("tiny-qwen2", "tiny-llama"):
        cfg = MODEL_PRESETS[preset_key]
        torch.manual_seed(42)
        pt_model = build_hf_reference_model(cfg, torch_dtype=pt_dtype)
        jax_model = CausalLM(cfg, dtype=jax_dtype, param_dtype=jax_dtype, rngs=nnx.Rngs(0))
        load_from_pytorch_model(jax_model, pt_model)
    else:
        pt_model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=pt_dtype,
            attn_implementation="eager",
        )
        jax_model = load_hf_weights(
            args.model,
            dtype=jax_dtype,
            param_dtype=jax_dtype,
        )
        cfg = jax_model.config

    rng = np.random.default_rng(123)
    input_ids = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32)

    report = check_layerwise_parity(jax_model, pt_model, input_ids, atol=atol)
    print(report.format_summary())
    if not report.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

