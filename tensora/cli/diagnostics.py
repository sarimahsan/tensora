"""Environment diagnostics (`tensora doctor`), preflight memory/mesh planner (`tensora plan`), and MFU/cost observability."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

from tensora.lora.inject import ALL_LINEAR_MODULES
from tensora.model.config import ModelConfig
from tensora.runtime import (
    _tpu_holders,
    apply_jax_compat_shims,
    configure_compilation_cache,
    disable_torch_tpu,
)

# Dated Cloud TPU hardware and pricing table (Adjustment #3 & #4: never hardcode prices silently)
TPU_PRICING_LAST_CHECKED = "2026-11-01"
TPU_PRICING_SOURCE = "Google Cloud TPU public list pricing (us-central1 / us-east1, USD/chip-hour)"

TPU_CHIP_SPECS: dict[str, dict[str, Any]] = {
    "v5e": {
        "display_name": "Cloud TPU v5e (v5 lite)",
        "hbm_gb": 16.0,
        "bf16_tflops": 197.0,
        "int8_tops": 393.0,
        "mxu_tile": 128,
        "usd_per_chip_hr_ondemand": 1.20,
        "usd_per_chip_hr_spot": 0.36,
    },
    "v6e": {
        "display_name": "Cloud TPU v6e (Trillium)",
        "hbm_gb": 32.0,
        "bf16_tflops": 918.0,
        "int8_tops": 1836.0,
        "mxu_tile": 256,
        "usd_per_chip_hr_ondemand": 2.70,
        "usd_per_chip_hr_spot": 0.81,
    },
    "v5p": {
        "display_name": "Cloud TPU v5p",
        "hbm_gb": 95.0,
        "bf16_tflops": 459.0,
        "int8_tops": 459.0,
        "mxu_tile": 128,
        "usd_per_chip_hr_ondemand": 4.20,
        "usd_per_chip_hr_spot": 1.26,
    },
}


def detect_chip_generation(device_kind: str) -> str:
    """Map a JAX `device.device_kind` string to a known TPU generation key ('v5e', 'v6e', 'v5p', or 'other')."""
    kind = device_kind.lower()
    if "v6e" in kind or "trillium" in kind:
        return "v6e"
    if "v5p" in kind:
        return "v5p"
    if "v5" in kind or "v5 lite" in kind or "v5e" in kind:
        return "v5e"
    return "other"


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def run_doctor(cache_dir: str | Path | None = None) -> dict[str, Any]:
    """Run environment, dependency, disk, cache, and TPU lock diagnostics (`tensora doctor`)."""
    disable_torch_tpu()
    apply_jax_compat_shims()

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info >= (3, 10)

    packages = {
        "jax": _pkg_version("jax"),
        "jaxlib": _pkg_version("jaxlib"),
        "libtpu-nightly": _pkg_version("libtpu-nightly"),
        "libtpu": _pkg_version("libtpu"),
        "flax": _pkg_version("flax"),
        "optax": _pkg_version("optax"),
        "safetensors": _pkg_version("safetensors"),
        "transformers": _pkg_version("transformers"),
        "peft": _pkg_version("peft"),
    }

    stale_holders = sorted(_tpu_holders(include_parent=False))
    cache_info = configure_compilation_cache(cache_dir=cache_dir)

    devices_info: list[str] = []
    device_kind = "CPU"
    chip_gen = "other"
    backend_error: str | None = None
    try:
        import jax

        devs = list(jax.devices())
        devices_info = [f"{d.platform}:{d.id} ({ getattr(d, 'device_kind', d.platform) })" for d in devs]
        if devs:
            device_kind = str(getattr(devs[0], "device_kind", devs[0].platform))
            chip_gen = detect_chip_generation(device_kind)
    except Exception as exc:
        backend_error = str(exc)

    def _free_gb(path_str: str) -> float | None:
        p = Path(path_str)
        if not p.exists():
            return None
        try:
            return shutil.disk_usage(p).free / (1024.0**3)
        except OSError:
            return None

    tmpdir = os.environ.get("TMPDIR", "/tmp")
    disk_free = {
        "root_gb": _free_gb("/"),
        "tmpdir_path": tmpdir,
        "tmpdir_gb": _free_gb(tmpdir),
        "dev_shm_gb": _free_gb("/dev/shm"),
    }

    warnings_list: list[str] = []
    if not py_ok:
        warnings_list.append(f"Python {py_ver} is below minimum 3.10.")
    if stale_holders:
        warnings_list.append(
            f"Stale process PID(s) {stale_holders} hold TPU device locks. Pass `--kill-stale` to clear."
        )
    if backend_error:
        warnings_list.append(f"JAX device init error: {backend_error}")
    if not cache_info["persistent_across_vms"]:
        warnings_list.append(
            f"Compilation cache ({cache_info['cache_dir']}) is on ephemeral local storage and will reset "
            "when a Colab/Kaggle VM disconnects. Mount Google Drive or set TENSORA_CACHE_DIR=gs://..."
        )
    if disk_free["root_gb"] is not None and disk_free["root_gb"] < 15.0:
        warnings_list.append(
            f"Low boot disk space ({disk_free['root_gb']:.1f} GB free). Tensora memory-maps safetensors "
            "directly without double-staging, but set HF_HOME=/dev/shm if downloads fail."
        )

    return {
        "python_version": py_ver,
        "platform": platform.platform(),
        "packages": packages,
        "torch_autoload_disabled": os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") == "0",
        "stale_tpu_holders": stale_holders,
        "devices": devices_info,
        "num_devices": len(devices_info),
        "device_kind": device_kind,
        "chip_generation": chip_gen,
        "compilation_cache": cache_info,
        "disk_free": disk_free,
        "warnings": warnings_list,
        "healthy": (py_ok and backend_error is None and not stale_holders),
    }


def format_doctor_report(info: dict[str, Any]) -> str:
    """Format the output of `run_doctor` for CLI display."""
    status = "HEALTHY" if info["healthy"] else "ACTION NEEDED"
    cache = info["compilation_cache"]
    disk = info["disk_free"]

    lines = [
        "=" * 70,
        f"Tensora Environment Doctor [{status}]",
        "=" * 70,
        f"  Python / OS          : {info['python_version']} ({info['platform']})",
        f"  JAX / jaxlib         : {info['packages']['jax']} / {info['packages']['jaxlib']}",
        f"  Flax / Optax         : {info['packages']['flax']} / {info['packages']['optax']}",
        f"  libtpu / safetensors : {info['packages']['libtpu']} (nightly: {info['packages']['libtpu-nightly']}) / {info['packages']['safetensors']}",
        f"  Transformers / PEFT  : {info['packages']['transformers']} / {info['packages']['peft']}",
        f"  torch_tpu Blocked    : {info['torch_autoload_disabled']} (TORCH_DEVICE_BACKEND_AUTOLOAD=0)",
        f"  Active Devices ({info['num_devices']})   : {', '.join(info['devices']) if info['devices'] else 'None'}",
        f"  Stale TPU Holders    : {info['stale_tpu_holders'] if info['stale_tpu_holders'] else 'None (clean)'}",
        f"  Compilation Cache    : {cache['cache_dir']} (source: {cache['source']}, persistent: {cache['persistent_across_vms']}, entries: {cache['entries_before']})",
    ]

    root_str = f"{disk['root_gb']:.1f} GB" if disk["root_gb"] is not None else "N/A"
    tmp_str = f"{disk['tmpdir_gb']:.1f} GB" if disk["tmpdir_gb"] is not None else "N/A"
    shm_str = f"{disk['dev_shm_gb']:.1f} GB" if disk["dev_shm_gb"] is not None else "N/A"
    lines.append(
        f"  Free Disk Space      : root={root_str} | TMPDIR({disk['tmpdir_path']})={tmp_str} | /dev/shm={shm_str}"
    )

    if info["warnings"]:
        lines.append("\n  --- Diagnostics & Advisories ---")
        for w in info["warnings"]:
            lines.append(f"  [!] {w}")
    else:
        lines.append("\n  [OK] All runtime, cache, and device checks passed.")

    lines.append("=" * 70)
    return "\n".join(lines)


def estimate_plan(
    model_id_or_config: str | Path | ModelConfig,
    *,
    precision: str = "int8",
    seq_len: int = 512,
    batch_size: int = 1,
    lora_r: int = 16,
    target_modules: Sequence[str] = ALL_LINEAR_MODULES,
    init_mode: str = "standard",
    use_dora: bool = False,
    act_quant: bool = False,
    gradient_checkpointing: bool | None = None,
    num_devices: int | None = None,
    device_kind: str | None = None,
    chip_hbm_gb: float | None = None,
) -> dict[str, Any]:
    """Estimate per-chip HBM breakdown, mesh validity, and KV-head alignment before compiling.

    Calibrated against measured Cloud TPU v5e runs (e.g. Qwen/Qwen2.5-3B INT8 base = 3241.93 MB).
    """
    cfg = (
        model_id_or_config
        if isinstance(model_id_or_config, ModelConfig)
        else ModelConfig.from_hf_config(model_id_or_config)
    )
    model_name = (
        cfg.model_type
        if isinstance(model_id_or_config, ModelConfig)
        else str(model_id_or_config)
    )

    if num_devices is None or device_kind is None:
        try:
            disable_torch_tpu()
            apply_jax_compat_shims()
            import jax

            devs = list(jax.devices())
            if num_devices is None:
                num_devices = max(1, len(devs))
            if device_kind is None and devs:
                device_kind = str(getattr(devs[0], "device_kind", devs[0].platform))
        except Exception:
            num_devices = num_devices or 1
            device_kind = device_kind or "TPU v5 lite"

    num_devices = max(1, int(num_devices))
    device_kind = device_kind or "TPU v5 lite"
    chip_gen = detect_chip_generation(device_kind)
    spec = TPU_CHIP_SPECS.get(chip_gen, TPU_CHIP_SPECS["v5e"])
    avail_hbm_gb = float(chip_hbm_gb if chip_hbm_gb is not None else spec["hbm_gb"])
    avail_hbm_mb = avail_hbm_gb * 1024.0
    mxu_tile = int(spec["mxu_tile"])

    # 1. Parameter counts
    h = cfg.hidden_size
    inter = cfg.intermediate_size
    n_layers = cfg.num_hidden_layers
    n_heads = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    head_dim = cfg.effective_head_dim
    q_dim = n_heads * head_dim
    kv_dim = n_kv * head_dim
    vocab = cfg.vocab_size

    embed_params = vocab * h
    lm_head_params = 0 if cfg.tie_word_embeddings else (h * vocab)
    qk_norm_params = (2 * n_layers * head_dim) if getattr(cfg, "qk_norm", False) else 0
    norm_params = (2 * n_layers + 1) * h + qk_norm_params
    bias_params_per_layer = (
        ((q_dim + 2 * kv_dim) if cfg.qkv_bias else 0)
        + (h if cfg.o_bias else 0)
        + ((2 * inter + h) if cfg.mlp_bias else 0)
    )
    non_linear_bf16_params = embed_params + norm_params + n_layers * bias_params_per_layer

    proj_shapes: dict[str, tuple[int, int]] = {
        "q_proj": (h, q_dim),
        "k_proj": (h, kv_dim),
        "v_proj": (h, kv_dim),
        "o_proj": (q_dim, h),
        "gate_proj": (h, inter),
        "up_proj": (h, inter),
        "down_proj": (inter, h),
    }
    linear_params_per_layer = sum(in_f * out_f for in_f, out_f in proj_shapes.values())
    total_linear_params = n_layers * linear_params_per_layer
    total_base_params = non_linear_bf16_params + total_linear_params + lm_head_params

    # 2. Base weight memory (MB)
    # Note: loader.py quantizes untied lm_head in INT8 mode, while leaving it BF16 otherwise.
    prec = precision.lower()
    bf16_non_linear_mb = (non_linear_bf16_params * 2.0) / (1024.0**2)
    if prec == "int8":
        # 1 byte per weight + 2 bytes per output channel scale (+ 2 bytes per input channel if SmoothQuant W8A8)
        scales_per_layer = sum(out_f + (in_f if act_quant else 0) for in_f, out_f in proj_shapes.values())
        lm_head_scales = vocab if not cfg.tie_word_embeddings else 0
        linear_mb = (
            (total_linear_params + lm_head_params) * 1.0
            + (n_layers * scales_per_layer + lm_head_scales) * 2.0
        ) / (1024.0**2)
    elif prec == "int4":
        # 0.5 bytes per weight + 2 bytes per 64-element group scale (lm_head remains BF16)
        linear_mb = (
            total_linear_params * 0.5
            + (total_linear_params / 64.0) * 2.0
            + lm_head_params * 2.0
        ) / (1024.0**2)
    else:
        linear_mb = ((total_linear_params + lm_head_params) * 2.0) / (1024.0**2)

    base_weights_mb = bf16_non_linear_mb + linear_mb
    unquantized_bf16_mb = (total_base_params * 2.0) / (1024.0**2)

    # 3. LoRA trainable parameters & AdamW optimizer state (FP32)
    lora_params_per_layer = 0
    dora_params_per_layer = 0
    for name in target_modules:
        if name in proj_shapes:
            in_f, out_f = proj_shapes[name]
            lora_params_per_layer += lora_r * (in_f + out_f)
            if use_dora:
                dora_params_per_layer += out_f

    trainable_lora_params = n_layers * (lora_params_per_layer + dora_params_per_layer)
    frozen_pissa_params = (n_layers * lora_params_per_layer) if init_mode == "pissa" else 0
    lora_weights_mb = ((trainable_lora_params + frozen_pissa_params) * 4.0) / (1024.0**2)
    optimizer_state_mb = (trainable_lora_params * 8.0) / (1024.0**2)  # AdamW m and v in FP32

    # 4. Mesh derivation & FSDP weight sharding
    if num_devices == 1:
        mesh_axes = ("data",)
        mesh_shape = (1,)
        fsdp_shards = 1
    else:
        # Prefer FSDP sharding of frozen base weights when model >= 3 GB
        fsdp_shards = num_devices if base_weights_mb >= 2048.0 else 1
        data_shards = num_devices // fsdp_shards
        mesh_axes = ("data", "fsdp")
        mesh_shape = (data_shards, fsdp_shards)

    per_chip_base_mb = base_weights_mb / float(fsdp_shards)
    per_chip_lora_And_opt_mb = lora_weights_mb + optimizer_state_mb

    # 5. Activations & Chunked Cross-Entropy savings
    tokens_per_batch = batch_size * seq_len
    # Per-layer retained forward activations (hidden + QKV + SwiGLU gate/up intermediates in BF16)
    bytes_per_token_per_layer = (4 * h + 2 * kv_dim + 3 * inter) * 2.0
    act_no_remat_mb = (n_layers * tokens_per_batch * bytes_per_token_per_layer) / (1024.0**2)
    # With nnx.remat, only layer-boundary checkpoint + single active layer backward workspace is kept
    act_with_remat_mb = (
        (n_layers * tokens_per_batch * h * 2.0) + (2.5 * tokens_per_batch * bytes_per_token_per_layer)
    ) / (1024.0**2)

    should_remat = (
        gradient_checkpointing
        if gradient_checkpointing is not None
        else ((per_chip_base_mb + act_no_remat_mb) >= (avail_hbm_mb * 0.70) or base_weights_mb >= 4096.0)
    )
    active_activations_mb = act_with_remat_mb if should_remat else act_no_remat_mb

    # Dense FP32 logits + log_probs (2 * batch * seq_len * vocab * 4 bytes) vs Chunked CE (128-token scan chunk)
    dense_logits_mb = (2.0 * tokens_per_batch * vocab * 4.0) / (1024.0**2)
    chunk_tokens = min(tokens_per_batch, 128)
    chunked_logits_mb = (chunk_tokens * vocab * 4.0) / (1024.0**2)
    chunked_ce_savings_mb = max(0.0, dense_logits_mb - chunked_logits_mb)

    # XLA compilation & runtime buffer overhead (~450 MB on TPU v5e/v6e)
    xla_buffer_overhead_mb = 450.0
    estimated_peak_mb = (
        per_chip_base_mb
        + per_chip_lora_And_opt_mb
        + active_activations_mb
        + chunked_logits_mb
        + xla_buffer_overhead_mb
    )
    headroom_mb = avail_hbm_mb - estimated_peak_mb

    # 6. Checks & advisories
    advisories: list[str] = []
    if chip_gen == "other" and chip_hbm_gb is None:
        advisories.append(
            f"Unrecognized device_kind '{device_kind}'; estimating against reference TPU v5e (16.0 GB) budget. "
            "Pass `--device-kind` or `--chip-hbm-gb` for an exact target."
        )
    if n_kv % fsdp_shards != 0 and fsdp_shards > n_kv:
        advisories.append(
            f"num_key_value_heads ({n_kv}) is smaller than FSDP shard count ({fsdp_shards}); "
            f"cap tensor/KV sharding at {n_kv} and use data parallelism for remaining axes."
        )
    if h % mxu_tile != 0 or inter % mxu_tile != 0:
        advisories.append(
            f"hidden_size ({h}) or intermediate_size ({inter}) is not a multiple of TPU {chip_gen} "
            f"MXU tile size ({mxu_tile})."
        )
    if lora_r < mxu_tile:
        advisories.append(
            f"LoRA rank r={lora_r} is smaller than MXU systolic tile ({mxu_tile}x{mxu_tile}); "
            f"adapter matmuls are memory-bound, so base weight precision ({prec.upper()}) dominates step time."
        )

    if estimated_peak_mb > avail_hbm_mb:
        status = "FAIL (OOM_RISK)"
        if prec == "bf16":
            advisories.append("Switch `--precision int8` (cuts base weight HBM by ~50%).")
        if not should_remat:
            advisories.append("Enable `--gradient_checkpointing` (`nnx.remat`) to cut activation HBM.")
        if seq_len > 512:
            advisories.append(f"Reduce `--seq_len` (currently {seq_len}) or shard across more chips.")
    elif estimated_peak_mb > avail_hbm_mb * 0.85:
        status = "WARN (TIGHT_HBM)"
        if not should_remat:
            advisories.append("Consider `--gradient_checkpointing` for safer HBM headroom.")
    else:
        status = "PASS (FITS_COMFORTABLY)"

    return {
        "status": status,
        "model_name": model_name,
        "precision": prec,
        "act_quant": act_quant,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "lora_r": lora_r,
        "target_modules": list(target_modules),
        "num_devices": num_devices,
        "device_kind": device_kind,
        "chip_generation": chip_gen,
        "mesh_axes": mesh_axes,
        "mesh_shape": mesh_shape,
        "total_base_params": total_base_params,
        "trainable_lora_params": trainable_lora_params,
        "unquantized_bf16_mb": unquantized_bf16_mb,
        "base_weights_mb": base_weights_mb,
        "per_chip_base_mb": per_chip_base_mb,
        "lora_weights_mb": lora_weights_mb,
        "optimizer_state_mb": optimizer_state_mb,
        "act_no_remat_mb": act_no_remat_mb,
        "act_with_remat_mb": act_with_remat_mb,
        "gradient_checkpointing_recommended": should_remat,
        "chunked_ce_savings_mb": chunked_ce_savings_mb,
        "estimated_peak_mb": estimated_peak_mb,
        "available_hbm_mb": avail_hbm_mb,
        "headroom_mb": headroom_mb,
        "advisories": advisories,
    }


def format_plan_report(plan: dict[str, Any]) -> str:
    """Format the output of `estimate_plan` for `tensora plan` CLI display."""
    remat_str = "ENABLED" if plan["gradient_checkpointing_recommended"] else "DISABLED"
    lines = [
        "=" * 70,
        f"Tensora Preflight Plan [{plan['status']}]",
        "=" * 70,
        f"  Model                : {plan['model_name']} ({plan['total_base_params']:,} base params)",
        f"  Target Hardware      : {plan['num_devices']}x {plan['device_kind']} ({plan['available_hbm_mb']/1024.0:.1f} GB HBM/chip)",
        f"  Auto-Derived Mesh    : axes={plan['mesh_axes']}, shape={plan['mesh_shape']}",
        f"  Precision & Sequence : {plan['precision'].upper()}{'+W8A8' if plan['act_quant'] else ''}, batch_size={plan['batch_size']}, seq_len={plan['seq_len']}",
        f"  LoRA Configuration   : r={plan['lora_r']}, targets={plan['target_modules']} ({plan['trainable_lora_params']:,} trainable params)",
        "  --- Per-Chip HBM Estimate (Calibrated) ---",
        f"    Frozen Base Weights  : {plan['per_chip_base_mb']:8.1f} MB  (unquantized BF16: {plan['unquantized_bf16_mb']:.1f} MB)",
        f"    LoRA Params (FP32)   : {plan['lora_weights_mb']:8.1f} MB",
        f"    AdamW State (FP32)   : {plan['optimizer_state_mb']:8.1f} MB",
        f"    Activations          : {plan['act_with_remat_mb'] if plan['gradient_checkpointing_recommended'] else plan['act_no_remat_mb']:8.1f} MB  (remat {remat_str}; no-remat={plan['act_no_remat_mb']:.1f} MB, remat={plan['act_with_remat_mb']:.1f} MB)",
        f"    Chunked-CE Saved     : -{plan['chunked_ce_savings_mb']:7.1f} MB  (avoided full [B, S, V] FP32 logit tensor)",
        f"    Estimated Peak HBM   : {plan['estimated_peak_mb']:8.1f} MB / {plan['available_hbm_mb']:.0f} MB ({plan['estimated_peak_mb']/plan['available_hbm_mb']*100.0:.1f}% of chip HBM, headroom: {plan['headroom_mb']:.0f} MB)",
    ]
    if plan["advisories"]:
        lines.append("  --- Preflight Advisories ---")
        for adv in plan["advisories"]:
            lines.append(f"    * {adv}")
    lines.append("=" * 70)
    return "\n".join(lines)


def compute_mfu_and_cost(
    *,
    cfg: ModelConfig,
    tokens_per_sec_per_chip: float,
    total_wall_time_s: float,
    total_tokens_processed: int,
    num_chips: int = 1,
    device_kind: str = "TPU v5 lite",
    precision: str = "int8",
    act_quant: bool = False,
    trainable_lora_params: int = 0,
    gradient_checkpointing: bool = False,
) -> dict[str, Any]:
    """Compute Model FLOPs Utilization (MFU) and estimated Cloud TPU cost.

    Adjustment #3: Uses the INT8 peak (393 TOPS on v5e, 1836 TOPS on v6e) when W8A8 is active,
    and the BF16 peak (197 TFLOPs on v5e, 918 TFLOPs on v6e) for BF16 / W8A16 / INT4-dequant runs.
    Adjustment #4: Uses dated pricing table (`TPU_PRICING_LAST_CHECKED`) and reports the date.
    """
    chip_gen = detect_chip_generation(device_kind)
    spec = TPU_CHIP_SPECS.get(chip_gen, TPU_CHIP_SPECS["v5e"])

    uses_int8_mxu = precision.lower() == "int8" and act_quant
    numeric_path = "INT8xINT8 W8A8 MXU" if uses_int8_mxu else f"BF16 MXU ({precision.upper()} weights)"
    peak_tflops = float(spec["int8_tops"] if uses_int8_mxu else spec["bf16_tflops"])
    peak_unit = "INT8 TOPS" if uses_int8_mxu else "BF16 TFLOPs"

    # Non-embedding parameter count
    h = cfg.hidden_size
    inter = cfg.intermediate_size
    n_layers = cfg.num_hidden_layers
    q_dim = cfg.num_attention_heads * cfg.effective_head_dim
    kv_dim = cfg.num_key_value_heads * cfg.effective_head_dim
    non_emb_base_params = n_layers * (h * q_dim + 2 * h * kv_dim + q_dim * h + 3 * h * inter)

    # In LoRA fine-tuning, frozen base weights execute forward (2N) + activation backward dx (2N) = 4N ops/token
    # (plus +2N forward recompute if gradient checkpointing is active), while LoRA adapters execute 6 * N_lora.
    fwd_bwd_mult = 6.0 if gradient_checkpointing else 4.0
    flops_per_token = (fwd_bwd_mult * non_emb_base_params) + (6.0 * trainable_lora_params)
    achieved_tflops = (tokens_per_sec_per_chip * flops_per_token) / 1e12
    mfu_percent = (achieved_tflops / peak_tflops) * 100.0 if peak_tflops > 0 else 0.0

    chip_hours = (total_wall_time_s / 3600.0) * max(1, num_chips)
    rate_ondemand = float(spec["usd_per_chip_hr_ondemand"])
    rate_spot = float(spec["usd_per_chip_hr_spot"])
    run_cost_ondemand = chip_hours * rate_ondemand
    run_cost_spot = chip_hours * rate_spot

    # Steady-state cost per 1M training tokens
    hours_per_1m_tokens = (1_000_000.0 / max(tokens_per_sec_per_chip * max(1, num_chips), 1e-6)) / 3600.0
    cost_per_1m_ondemand = hours_per_1m_tokens * max(1, num_chips) * rate_ondemand
    cost_per_1m_spot = hours_per_1m_tokens * max(1, num_chips) * rate_spot

    return {
        "chip_generation": chip_gen,
        "display_name": spec["display_name"],
        "numeric_path": numeric_path,
        "peak_tflops": peak_tflops,
        "peak_unit": peak_unit,
        "achieved_tflops_per_chip": achieved_tflops,
        "mfu_percent": mfu_percent,
        "run_cost_ondemand_usd": run_cost_ondemand,
        "run_cost_spot_usd": run_cost_spot,
        "cost_per_1m_tokens_ondemand_usd": cost_per_1m_ondemand,
        "cost_per_1m_tokens_spot_usd": cost_per_1m_spot,
        "rate_ondemand_usd_hr": rate_ondemand,
        "rate_spot_usd_hr": rate_spot,
        "pricing_last_checked": TPU_PRICING_LAST_CHECKED,
        "pricing_source": TPU_PRICING_SOURCE,
    }


__all__ = [
    "TPU_CHIP_SPECS",
    "TPU_PRICING_LAST_CHECKED",
    "TPU_PRICING_SOURCE",
    "compute_mfu_and_cost",
    "detect_chip_generation",
    "estimate_plan",
    "format_doctor_report",
    "format_plan_report",
    "run_doctor",
]

