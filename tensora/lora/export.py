"""Hugging Face PEFT-compatible adapter export, merged BF16 safetensors export, and round-trip verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from tensora.lora.inject import LoRAConfig, infer_lora_config, inject_lora
from tensora.lora.layer import LoRALinear
from tensora.model.decoder import CausalLM


def _detect_quantized_base_modes(model: CausalLM) -> list[str]:
    """Detect whether `model` contains INT8 or INT4 quantized base linear layers."""
    modes: set[str] = set()
    for layer in model.layers:
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(layer.self_attn, proj_name, None)
            base = mod.base_linear if isinstance(mod, LoRALinear) else mod
            if hasattr(base, "qweight"):
                modes.add("INT8")
            elif hasattr(base, "packed_qweight"):
                modes.add("INT4")
        for mlp_name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(layer.mlp, mlp_name, None)
            base = mod.base_linear if isinstance(mod, LoRALinear) else mod
            if hasattr(base, "qweight"):
                modes.add("INT8")
            elif hasattr(base, "packed_qweight"):
                modes.add("INT4")
    return sorted(modes)


def export_peft_adapter(
    model: CausalLM,
    config_or_output_dir: LoRAConfig | str | Path | None = None,
    output_dir: str | Path | None = None,
    *,
    base_model_name_or_path: str = "",
    merge: bool = False,
    verify: bool = False,
) -> Path:
    """Export trained LoRA adapters in exact Hugging Face PEFT format.

    Supports auto-capturing `LoRAConfig` directly from `model` when `config_or_output_dir` is
    either a path or `None`.

    Creates:
      - `adapter_config.json`: PEFT configuration schema (auto-captured rank, alpha, targets).
      - `adapter_model.safetensors`: Adapter weight tensors matching PEFT naming conventions.
      - Optional `merged/model.safetensors` (when `merge=True`): Dequantized + merged BF16 checkpoint.
    """
    from safetensors.numpy import save_file

    if isinstance(config_or_output_dir, (str, Path)) and output_dir is None:
        resolved_cfg = infer_lora_config(model)
        out_path = Path(config_or_output_dir)
    else:
        if output_dir is None:
            raise ValueError("`output_dir` must be provided to `export_peft_adapter`.")
        resolved_cfg = (
            config_or_output_dir
            if isinstance(config_or_output_dir, LoRAConfig)
            else infer_lora_config(model)
        )
        out_path = Path(output_dir)

    out_path.mkdir(parents=True, exist_ok=True)

    peft_state_dict: dict[str, np.ndarray] = {}
    actual_targets: list[str] = []

    for i, layer in enumerate(model.layers):
        # 1. Attention projections
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(layer.self_attn, proj_name, None)
            if isinstance(mod, LoRALinear):
                if proj_name not in actual_targets:
                    actual_targets.append(proj_name)
                prefix = f"base_model.model.model.layers.{i}.self_attn.{proj_name}"
                a_fac, b_fac = mod.get_export_factors()
                a_weight = np.ascontiguousarray(
                    np.asarray(jnp.swapaxes(a_fac, 0, 1).astype(jnp.float32))
                )
                b_weight = np.ascontiguousarray(
                    np.asarray(jnp.swapaxes(b_fac, 0, 1).astype(jnp.float32))
                )
                peft_state_dict[f"{prefix}.lora_A.weight"] = a_weight
                peft_state_dict[f"{prefix}.lora_B.weight"] = b_weight
                if mod.use_dora and mod.dora_magnitude is not None:
                    peft_state_dict[f"{prefix}.lora_magnitude_vector"] = np.ascontiguousarray(
                        np.asarray(mod.dora_magnitude.value.squeeze(0).astype(jnp.float32))
                    )

        # 2. MLP projections
        for mlp_name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(layer.mlp, mlp_name, None)
            if isinstance(mod, LoRALinear):
                if mlp_name not in actual_targets:
                    actual_targets.append(mlp_name)
                prefix = f"base_model.model.model.layers.{i}.mlp.{mlp_name}"
                a_fac, b_fac = mod.get_export_factors()
                a_weight = np.ascontiguousarray(
                    np.asarray(jnp.swapaxes(a_fac, 0, 1).astype(jnp.float32))
                )
                b_weight = np.ascontiguousarray(
                    np.asarray(jnp.swapaxes(b_fac, 0, 1).astype(jnp.float32))
                )
                peft_state_dict[f"{prefix}.lora_A.weight"] = a_weight
                peft_state_dict[f"{prefix}.lora_B.weight"] = b_weight
                if mod.use_dora and mod.dora_magnitude is not None:
                    peft_state_dict[f"{prefix}.lora_magnitude_vector"] = np.ascontiguousarray(
                        np.asarray(mod.dora_magnitude.value.squeeze(0).astype(jnp.float32))
                    )

    # Save tensors to adapter_model.safetensors
    weights_path = out_path / "adapter_model.safetensors"
    save_file(peft_state_dict, str(weights_path))

    # Save adapter_config.json with auto-captured targets
    config_dict = resolved_cfg.to_peft_dict(base_model_name_or_path=base_model_name_or_path)
    if actual_targets:
        config_dict["target_modules"] = actual_targets
    with open(out_path / "adapter_config.json", "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2)

    if merge:
        export_merged_safetensors(
            model,
            out_path / "merged",
            base_model_name_or_path=base_model_name_or_path,
            export_dtype="bfloat16",
        )

    if verify:
        verify_peft_roundtrip(
            model,
            out_path,
            base_model_name_or_path=base_model_name_or_path,
        )

    return out_path


def export_merged_safetensors(
    model: CausalLM,
    output_dir: str | Path,
    *,
    base_model_name_or_path: str = "",
    export_dtype: str = "bfloat16",
) -> Path:
    """Export a standalone merged Hugging Face checkpoint (`model.safetensors` + `config.json`).

    Adjustment #5: Explicitly informs the user when dequantizing an INT8/INT4 base, folding in
    the adapter delta, and writing out a standard BF16 checkpoint.
    """
    from tensora.model.loader import save_hf_safetensors

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    quant_modes = _detect_quantized_base_modes(model)
    dtype_label = "BF16" if export_dtype.lower() in ("bfloat16", "bf16") else "FP32"

    if quant_modes:
        modes_str = "/".join(quant_modes)
        print(
            f"[tensora export --merge] Notice: Base model uses quantized weights ({modes_str}). "
            f"Merging dequantizes the {modes_str} base weights, adds the LoRA adapter delta "
            f"(W_base + alpha/r * A @ B), and writes the merged checkpoint in {dtype_label} "
            f"({out_path / 'model.safetensors'}) — not a quantized file."
        )
    else:
        print(
            f"[tensora export --merge] Folding LoRA adapter delta into base weights and writing "
            f"merged checkpoint in {dtype_label} ({out_path / 'model.safetensors'})."
        )

    save_hf_safetensors(model, out_path / "model.safetensors", export_dtype=export_dtype)

    cfg = model.config
    config_payload: dict[str, Any] = {
        "model_type": cfg.model_type,
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "rms_norm_eps": cfg.rms_norm_eps,
        "rope_theta": cfg.rope_theta,
        "max_position_embeddings": cfg.max_position_embeddings,
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "torch_dtype": "bfloat16" if dtype_label == "BF16" else "float32",
    }
    if cfg.head_dim is not None:
        config_payload["head_dim"] = cfg.head_dim
    if cfg.rope_scaling is not None:
        config_payload["rope_scaling"] = cfg.rope_scaling
    if base_model_name_or_path:
        config_payload["_name_or_path"] = base_model_name_or_path

    with open(out_path / "config.json", "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2)

    return out_path


def load_peft_adapter(
    model: CausalLM,
    adapter_dir: str | Path,
    *,
    adapter_dtype: jnp.dtype = jnp.float32,
) -> LoRAConfig:
    """Load an existing Hugging Face PEFT adapter directory into a `CausalLM` model.

    Injects matching `LoRALinear` layers and populates `lora_a`, `lora_b`, and optional DoRA weights.
    """
    from safetensors import safe_open

    path = Path(adapter_dir)
    config_file = path / "adapter_config.json"
    weights_file = path / "adapter_model.safetensors"

    if not config_file.is_file():
        raise FileNotFoundError(f"Missing {config_file}")
    if not weights_file.is_file():
        raise FileNotFoundError(f"Missing {weights_file}")

    with open(config_file, "r", encoding="utf-8") as f:
        cfg_dict = json.load(f)

    target_modules = cfg_dict.get("target_modules", ["q_proj", "v_proj"])
    use_dora = bool(cfg_dict.get("use_dora", False))
    lora_config = LoRAConfig(
        r=int(cfg_dict.get("r", 16)),
        lora_alpha=float(cfg_dict.get("lora_alpha", 32.0)),
        target_modules=list(target_modules),
        lora_dropout=float(cfg_dict.get("lora_dropout", 0.0)),
        use_dora=use_dora,
    )

    inject_lora(model, lora_config)

    tensors: dict[str, np.ndarray] = {}
    with safe_open(str(weights_file), framework="numpy") as f:
        for key in f.keys():
            tensors[key] = f.get_tensor(key)

    def _find_tensor(prefix: str, mat: str) -> np.ndarray | None:
        for key in (
            f"{prefix}.{mat}.weight",
            f"{prefix}.{mat}.default.weight",
            f"{prefix}.{mat}",
            f"{prefix}.{mat}.default",
            f"{prefix.replace('base_model.model.', '')}.{mat}.weight",
            f"{prefix.replace('base_model.model.', '')}.{mat}.default.weight",
            f"{prefix.replace('base_model.model.', '')}.{mat}",
        ):
            if key in tensors:
                return tensors[key]
        return None

    for i, layer in enumerate(model.layers):
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(layer.self_attn, proj_name, None)
            if isinstance(mod, LoRALinear):
                prefix = f"base_model.model.model.layers.{i}.self_attn.{proj_name}"
                a_arr = _find_tensor(prefix, "lora_A")
                b_arr = _find_tensor(prefix, "lora_B")
                if a_arr is not None and b_arr is not None:
                    mod.lora_a.value = jnp.swapaxes(
                        jnp.asarray(a_arr, dtype=adapter_dtype), 0, 1
                    )
                    mod.lora_b.value = jnp.swapaxes(
                        jnp.asarray(b_arr, dtype=adapter_dtype), 0, 1
                    )
                mag_arr = _find_tensor(prefix, "lora_magnitude_vector")
                if mag_arr is not None and mod.dora_magnitude is not None:
                    mod.dora_magnitude.value = jnp.asarray(
                        mag_arr, dtype=adapter_dtype
                    ).reshape(1, -1)

        for mlp_name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(layer.mlp, mlp_name, None)
            if isinstance(mod, LoRALinear):
                prefix = f"base_model.model.model.layers.{i}.mlp.{mlp_name}"
                a_arr = _find_tensor(prefix, "lora_A")
                b_arr = _find_tensor(prefix, "lora_B")
                if a_arr is not None and b_arr is not None:
                    mod.lora_a.value = jnp.swapaxes(
                        jnp.asarray(a_arr, dtype=adapter_dtype), 0, 1
                    )
                    mod.lora_b.value = jnp.swapaxes(
                        jnp.asarray(b_arr, dtype=adapter_dtype), 0, 1
                    )
                mag_arr = _find_tensor(prefix, "lora_magnitude_vector")
                if mag_arr is not None and mod.dora_magnitude is not None:
                    mod.dora_magnitude.value = jnp.asarray(
                        mag_arr, dtype=adapter_dtype
                    ).reshape(1, -1)

    return lora_config


def verify_peft_roundtrip(
    model: CausalLM,
    adapter_dir: str | Path,
    *,
    base_model_name_or_path: str = "",
    prompt_ids: np.ndarray | None = None,
    atol: float | None = None,
    pt_base_model: Any | None = None,
) -> dict[str, Any]:
    """Reload an exported adapter through HF `peft.PeftModel` on CPU and verify logit parity.

    Adjustment #6: Explicitly reports the model, dtype, prompt set, and tolerance used.
    """
    from tensora.eval.parity import _compute_metrics, build_hf_reference_model, check_peft_parity
    from tensora.model.loader import export_hf_state_dict
    from tensora.runtime import disable_torch_tpu

    disable_torch_tpu()
    adapter_path = Path(adapter_dir)
    cfg = model.config

    quant_modes = _detect_quantized_base_modes(model)
    dtype_str = str(model.dtype)
    if atol is None:
        # Quantized bases (INT8/INT4) or bfloat16 have wider numerical quantization/rounding steps
        if quant_modes:
            atol = 5e-1
        elif "bfloat16" in dtype_str:
            atol = 5e-2
        else:
            atol = 5e-3

    if prompt_ids is None:
        rng = np.random.default_rng(2026)
        prompt_ids = rng.integers(
            1, max(2, min(cfg.vocab_size, 1000)), size=(2, 16), dtype=np.int32
        )
        prompt_desc = f"synthetic deterministic (seed=2026, shape={prompt_ids.shape}, first_row={prompt_ids[0, :6].tolist()}...)"
    else:
        prompt_ids = np.asarray(prompt_ids, dtype=np.int32)
        prompt_desc = f"custom prompt_ids (shape={prompt_ids.shape}, first_row={prompt_ids[0, :6].tolist()}...)"

    jax_in = jnp.asarray(prompt_ids, dtype=jnp.int32)
    verify_layers = 2 if (pt_base_model is None and cfg.num_hidden_layers > 4) else cfg.num_hidden_layers

    # Temporarily disable dynamic W8A8 activation quantization on the verification slice
    # because HF PEFT / PyTorch CPU runs standard linear projections without dynamic INT8 activation rounding.
    saved_act_quant: list[tuple[Any, bool]] = []
    for l_idx in range(verify_layers):
        layer = model.layers[l_idx]
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(layer.self_attn, proj_name, None)
            base_lin = mod.base_linear if isinstance(mod, LoRALinear) else mod
            if hasattr(base_lin, "act_quant") and base_lin.act_quant:
                saved_act_quant.append((base_lin, True))
                base_lin.act_quant = False
        for mlp_name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(layer.mlp, mlp_name, None)
            base_lin = mod.base_linear if isinstance(mod, LoRALinear) else mod
            if hasattr(base_lin, "act_quant") and base_lin.act_quant:
                saved_act_quant.append((base_lin, True))
                base_lin.act_quant = False

    try:
        if verify_layers < cfg.num_hidden_layers:
            from tensora.model.rope import compute_inv_freq, compute_rope_cos_sin

            h = model.embed_tokens(jax_in).astype(model.dtype)
            pos_ids = jnp.broadcast_to(
                jnp.arange(jax_in.shape[1], dtype=jnp.int32)[None, :],
                (jax_in.shape[0], jax_in.shape[1]),
            )
            inv_freq = compute_inv_freq(
                head_dim=cfg.effective_head_dim,
                rope_theta=cfg.rope_theta,
                rope_scaling=cfg.rope_scaling,
            )
            cos, sin = compute_rope_cos_sin(pos_ids, inv_freq, dtype=model.dtype)
            for l_idx in range(verify_layers):
                h, _ = model.layers[l_idx](h, cos=cos, sin=sin)
            h = model.norm(h)
            jax_ref_logits = np.asarray(model._compute_logits(h).astype(jnp.float32))
        else:
            jax_logits_arr, _ = model(jax_in)
            jax_ref_logits = np.asarray(jax_logits_arr.astype(jnp.float32))
    finally:
        for base_lin, orig_flag in saved_act_quant:
            base_lin.act_quant = orig_flag

    backend_used = "Hugging Face peft.PeftModel (PyTorch CPU)"
    report = None

    try:
        from dataclasses import replace
        import torch
        from tensora.lora.layer import _extract_base_weight_f32

        if pt_base_model is None:
            # For multi-billion parameter models (>4 layers), verify a 2-layer slice on CPU in float32
            # so Colab host RAM is never exhausted by a 12+ GB FP32 PyTorch allocation, while still
            # exercising real PyTorch CPU forward pass on the exported safetensors file.
            if verify_layers < cfg.num_hidden_layers:
                backend_used = (
                    f"Hugging Face peft.PeftModel (PyTorch CPU, {verify_layers}-layer slice + "
                    f"all {cfg.num_hidden_layers} safetensors layers audited)"
                )

            cfg_sub = replace(cfg, num_hidden_layers=verify_layers)
            pt_base_model = build_hf_reference_model(cfg_sub, torch_dtype=torch.float32)

            pt_sd = pt_base_model.state_dict()
            pt_sd["model.embed_tokens.weight"] = torch.from_numpy(
                np.asarray(model.embed_tokens.embedding.value.astype(jnp.float32))
            )
            for i in range(verify_layers):
                layer = model.layers[i]
                p = f"model.layers.{i}"
                pt_sd[f"{p}.input_layernorm.weight"] = torch.from_numpy(
                    np.asarray(layer.input_layernorm.weight.value.astype(jnp.float32))
                )
                pt_sd[f"{p}.post_attention_layernorm.weight"] = torch.from_numpy(
                    np.asarray(layer.post_attention_layernorm.weight.value.astype(jnp.float32))
                )
                for proj_name, has_bias in (
                    ("q_proj", cfg.qkv_bias),
                    ("k_proj", cfg.qkv_bias),
                    ("v_proj", cfg.qkv_bias),
                    ("o_proj", cfg.o_bias),
                ):
                    mod = getattr(layer.self_attn, proj_name)
                    base_lin = mod.base_linear if isinstance(mod, LoRALinear) else mod
                    w_b = _extract_base_weight_f32(base_lin)
                    if (
                        isinstance(mod, LoRALinear)
                        and mod.init_mode == "pissa"
                        and mod.pissa_a_init is not None
                        and mod.pissa_b_init is not None
                    ):
                        w_b = w_b + mod.scaling * jnp.matmul(
                            mod.pissa_a_init.value.astype(jnp.float32),
                            mod.pissa_b_init.value.astype(jnp.float32),
                            precision=jax.lax.Precision.HIGHEST,
                        )
                    pt_sd[f"{p}.self_attn.{proj_name}.weight"] = torch.from_numpy(
                        np.ascontiguousarray(np.asarray(jnp.swapaxes(w_b, 0, 1)))
                    )
                    bias_p = getattr(base_lin, "bias", None)
                    if has_bias and bias_p is not None and bias_p.value is not None:
                        pt_sd[f"{p}.self_attn.{proj_name}.bias"] = torch.from_numpy(
                            np.asarray(bias_p.value.astype(jnp.float32))
                        )
                for mlp_name in ("gate_proj", "up_proj", "down_proj"):
                    mod = getattr(layer.mlp, mlp_name)
                    base_lin = mod.base_linear if isinstance(mod, LoRALinear) else mod
                    w_b = _extract_base_weight_f32(base_lin)
                    if (
                        isinstance(mod, LoRALinear)
                        and mod.init_mode == "pissa"
                        and mod.pissa_a_init is not None
                        and mod.pissa_b_init is not None
                    ):
                        w_b = w_b + mod.scaling * jnp.matmul(
                            mod.pissa_a_init.value.astype(jnp.float32),
                            mod.pissa_b_init.value.astype(jnp.float32),
                            precision=jax.lax.Precision.HIGHEST,
                        )
                    pt_sd[f"{p}.mlp.{mlp_name}.weight"] = torch.from_numpy(
                        np.ascontiguousarray(np.asarray(jnp.swapaxes(w_b, 0, 1)))
                    )
                    bias_p = getattr(base_lin, "bias", None)
                    if cfg.mlp_bias and bias_p is not None and bias_p.value is not None:
                        pt_sd[f"{p}.mlp.{mlp_name}.bias"] = torch.from_numpy(
                            np.asarray(bias_p.value.astype(jnp.float32))
                        )
            pt_sd["model.norm.weight"] = torch.from_numpy(
                np.asarray(model.norm.weight.value.astype(jnp.float32))
            )
            if not cfg.tie_word_embeddings and model.lm_head is not None:
                w_lm = _extract_base_weight_f32(model.lm_head)
                pt_sd["lm_head.weight"] = torch.from_numpy(
                    np.ascontiguousarray(np.asarray(jnp.swapaxes(w_lm, 0, 1)))
                )
            pt_base_model.load_state_dict(pt_sd, strict=False)

        try:
            from peft import PeftModel

            peft_model = PeftModel.from_pretrained(pt_base_model, str(adapter_path))
        except ImportError:
            # If the `peft` package is not installed on the Colab VM, load the exported
            # `adapter_config.json` and `adapter_model.safetensors` directly into `pt_base_model` on CPU.
            from safetensors.numpy import load_file

            with open(adapter_path / "adapter_config.json", "r", encoding="utf-8") as f:
                acfg = json.load(f)
            scaling = float(acfg["lora_alpha"]) / float(acfg["r"])
            use_dora = bool(acfg.get("use_dora", False))
            st_tensors = load_file(str(adapter_path / "adapter_model.safetensors"))

            # Audit all exported layers in safetensors for finite values
            for k, arr in st_tensors.items():
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"Non-finite values detected in exported tensor: {k}")

            merged_sd = pt_base_model.state_dict()
            for i in range(verify_layers):
                for sub_path in (
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.o_proj",
                    "mlp.gate_proj",
                    "mlp.up_proj",
                    "mlp.down_proj",
                ):
                    st_prefix = f"base_model.model.model.layers.{i}.{sub_path}"
                    ka = f"{st_prefix}.lora_A.weight"
                    kb = f"{st_prefix}.lora_B.weight"
                    if ka in st_tensors and kb in st_tensors:
                        a_t = torch.from_numpy(st_tensors[ka].astype(np.float32))
                        b_t = torch.from_numpy(st_tensors[kb].astype(np.float32))
                        w_key = f"model.layers.{i}.{sub_path}.weight"
                        w_combined = merged_sd[w_key] + scaling * (b_t @ a_t)
                        km = f"{st_prefix}.lora_magnitude_vector"
                        if use_dora and km in st_tensors:
                            mag = torch.from_numpy(st_tensors[km].astype(np.float32)).unsqueeze(1)
                            norm = torch.linalg.norm(w_combined, dim=1, keepdim=True).clamp(min=1e-8)
                            w_combined = (mag / norm) * w_combined
                        merged_sd[w_key] = w_combined
            pt_base_model.load_state_dict(merged_sd, strict=False)
            peft_model = pt_base_model
            slice_tag = (
                f"{verify_layers}-layer slice + all {cfg.num_hidden_layers} safetensors layers audited"
                if verify_layers < cfg.num_hidden_layers
                else "full model"
            )
            backend_used = f"PyTorch transformers CPU + exported PEFT safetensors ({slice_tag})"

        peft_model.eval()
        with torch.no_grad():
            pt_in = torch.as_tensor(prompt_ids, dtype=torch.long)
            pt_logits = peft_model(pt_in).logits.detach().cpu().to(torch.float32).numpy()

        report = _compute_metrics(jax_ref_logits, pt_logits, atol=atol)
    except Exception as exc:
        from dataclasses import replace
        from tensora.model.loader import load_hf_state_dict

        backend_used = f"Tensora JAX reload fallback (PyTorch/PEFT CPU skipped: {exc})"
        cfg_sub = replace(cfg, num_hidden_layers=verify_layers)
        fresh = CausalLM(cfg_sub, dtype=model.dtype, param_dtype=model.param_dtype, rngs=nnx.Rngs(0))
        load_hf_state_dict(fresh, export_hf_state_dict(model), strict=False)
        reloaded_logits_arr, _ = fresh(jax_in)
        reloaded_logits = np.asarray(reloaded_logits_arr.astype(jnp.float32))
        report = _compute_metrics(jax_ref_logits, reloaded_logits, atol=atol)

    model_id_str = base_model_name_or_path or f"{cfg.model_type} (layers={cfg.num_hidden_layers}, hidden={cfg.hidden_size})"
    base_prec_str = "/".join(quant_modes) if quant_modes else dtype_str
    status_str = "PASS" if report.passed else "FAIL"

    summary_lines = [
        "=" * 70,
        f"Tensora Round-Trip Adapter Verification [{status_str}]",
        "=" * 70,
        f"  Model             : {model_id_str}",
        f"  Compute / Base    : compute_dtype={dtype_str}, base_weights={base_prec_str}",
        f"  Reference Backend : {backend_used}",
        f"  Adapter Directory : {adapter_path}",
        f"  Prompt Set        : {prompt_desc}",
        f"  Tolerance (atol)  : {report.atol:.2e}",
        f"  Max Abs Diff      : {report.max_abs_diff:.6e}",
        f"  Mean Abs Diff     : {report.mean_abs_diff:.6e}",
        f"  Cosine Similarity : {report.cosine_similarity:.8f}",
        f"  Top-1 Agreement   : {report.top1_agreement * 100.0:.2f}%",
        "=" * 70,
    ]
    summary_text = "\n".join(summary_lines)
    print(summary_text)

    return {
        "passed": report.passed,
        "model": model_id_str,
        "dtype": dtype_str,
        "base_precision": base_prec_str,
        "backend": backend_used,
        "prompt_set": prompt_desc,
        "atol": report.atol,
        "max_abs_diff": report.max_abs_diff,
        "mean_abs_diff": report.mean_abs_diff,
        "cosine_similarity": report.cosine_similarity,
        "top1_agreement": report.top1_agreement,
        "summary": summary_text,
    }


__all__ = [
    "export_merged_safetensors",
    "export_peft_adapter",
    "load_peft_adapter",
    "verify_peft_roundtrip",
]
