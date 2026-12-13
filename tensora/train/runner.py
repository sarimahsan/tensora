"""End-to-end LoRA/QLoRA fine-tuning runner for Cloud TPU and CPU/GPU."""

from __future__ import annotations

import contextlib
import gc
import time
from pathlib import Path
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from tensora.cli.diagnostics import compute_mfu_and_cost, estimate_plan, format_plan_report
from tensora.data.dataset import load_finetune_dataset, tokenize_pairs
from tensora.data.packer import create_packed_batches, format_loss_mask_preview
from tensora.eval.generation import evaluate_generation
from tensora.lora.export import export_peft_adapter
from tensora.lora.inject import ALL_LINEAR_MODULES, LoRAConfig, count_lora_parameters, inject_lora
from tensora.model.loader import load_hf_weights
from tensora.parallel.mesh import create_device_mesh
from tensora.parallel.sharding import replicate_packed_batch, shard_model_params
from tensora.parallel.trainer import ParallelTrainer
from tensora.quant.int4 import quantize_lora_model_int4
from tensora.quant.int8 import calibrate_smoothquant, quantize_lora_model_int8
from tensora.quant.metrics import format_memory_report, measure_model_memory
from tensora.runtime import (
    apply_jax_compat_shims,
    check_compilation_cache_status,
    configure_compilation_cache,
    disable_torch_tpu,
    init_devices,
)
from tensora.train.checkpoint import (
    _resolve_checkpoint_dir,
    load_trainer_checkpoint,
    save_trainer_checkpoint,
)
from tensora.train.trainer import DEFAULT_DECODE_BUCKETS, Trainer, TrainingConfig


def run_scaling_experiment(
    model_id: str = "Qwen/Qwen2.5-3B",
    dataset: str = "alpaca",
    precision: str = "int8",
    num_steps: int = 50,
    dataset_samples: int = 300,
    seq_len: int = 512,
    batch_size: int | None = None,
    grad_accum_steps: int = 1,
    strategy: str = "auto",
    learning_rate: float | None = None,
    lora_r: int = 16,
    lora_alpha: float = 32.0,
    target_modules: Sequence[str] | None = None,
    init_mode: str = "standard",
    use_dora: bool = False,
    lora_plus_ratio: float = 1.0,
    act_quant: bool = False,
    act_quant_skip_modules: Sequence[str] = (),
    no_smoothquant: bool = False,
    quant_type: str = "nf4",
    eval_samples: int = 5,
    eval_task: str = "auto",
    skip_eval: bool = False,
    gradient_checkpointing: bool | None = None,
    kill_stale: bool = False,
    reexec_on_kill: bool = False,
    cache_dir: str | None = None,
    export_dir: str = "saved_adapters/tensora_adapter",
    merge_export: bool = False,
    verify_export: bool = False,
    save_ckpt_dir: str | None = None,
    resume_from: str | None = None,
) -> None:
    """Execute end-to-end scaling fine-tuning run on TPU with enforced compile-once contract."""
    disable_torch_tpu()
    apply_jax_compat_shims()

    t_run_start = time.perf_counter()
    cache_info = configure_compilation_cache(cache_dir=cache_dir)
    devices = init_devices(
        kill_stale=kill_stale,
        reexec_on_kill=reexec_on_kill,
        cache_dir=cache_info["cache_dir"],
    )
    from transformers import AutoTokenizer

    resolved_targets = list(target_modules) if target_modules else list(ALL_LINEAR_MODULES)

    if learning_rate is None:
        if init_mode == "pissa":
            actual_lr = 5e-5
        elif len(resolved_targets) >= 5 and dataset.lower() not in ("sql", "b-mc2/sql-create-context"):
            actual_lr = 1e-4
        else:
            actual_lr = 3e-4
    else:
        actual_lr = learning_rate

    mode_tags = [precision.upper()]
    if act_quant and precision.lower() == "int8":
        w8a8_tag = "W8A8-MXU"
        if not no_smoothquant:
            w8a8_tag += "+SmoothQuant"
        if act_quant_skip_modules:
            w8a8_tag += f"(skip:{','.join(act_quant_skip_modules)})"
        mode_tags.append(w8a8_tag)
    elif precision.lower() == "int4":
        mode_tags.append(f"{quant_type.upper()}-DEQUANT" if quant_type == "int4" else "NF4-DEQUANT")
    if init_mode == "pissa":
        mode_tags.append("PiSSA-SVD")
    if use_dora:
        mode_tags.append("DoRA")
    if lora_plus_ratio > 1.0:
        mode_tags.append(f"LoRA+({lora_plus_ratio:g}x)")
    mode_tags.append(f"LR:{actual_lr:.1e}")

    device_kind = str(getattr(devices[0], "device_kind", devices[0].platform))
    num_devices = len(devices)
    effective_batch_size = num_devices if batch_size is None else int(batch_size)
    if effective_batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {effective_batch_size}")
    if num_devices > 1 and (effective_batch_size % num_devices != 0):
        raise ValueError(
            f"batch_size={effective_batch_size} must be divisible by num_devices={num_devices} "
            f"(e.g. {num_devices}, {num_devices * 2})."
        )
    eff_grad_accum = max(1, int(grad_accum_steps))
    step_tokens_preview = effective_batch_size * seq_len * eff_grad_accum

    print("=" * 70)
    print("Tensora: Large Model Scaling & Fine-Tuning Benchmark")
    print("=" * 70)
    print(f"Target Model   : {model_id}")
    print(f"Dataset        : {dataset}")
    print(f"Precision Mode : {' + '.join(mode_tags)}")
    print(f"Hardware       : {num_devices} device(s) - {device_kind}")
    print(f"Cache Dir      : {cache_info['cache_dir']} (persistent={cache_info['persistent_across_vms']})")
    print(
        f"Batch & Seq    : batch={effective_batch_size} ({effective_batch_size // num_devices}/chip) "
        f"x seq_len={seq_len} (grad_accum={eff_grad_accum}, {step_tokens_preview:,} tok/step)"
    )
    print(f"Total Steps    : {num_steps}")
    print("=" * 70)

    # 1. Load weights (stage on host CPU RAM for multi-chip runs so 7B BF16 / 14B FSDP
    # never OOMs chip 0 before sharding across the mesh)
    stage_ctx: Any = contextlib.nullcontext()
    if num_devices > 1:
        try:
            cpu_devs = jax.devices("cpu")
            if cpu_devs:
                stage_ctx = jax.default_device(cpu_devs[0])
        except RuntimeError:
            pass

    print(f"\n1. Downloading and loading {model_id} (mode: {precision.upper()})...")
    t0 = time.perf_counter()
    with stage_ctx:
        model = load_hf_weights(
            model_id,
            dtype=jnp.bfloat16,
            param_dtype=jnp.bfloat16,
            precision=precision,
        )
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
    load_time = time.perf_counter() - t0
    print(f"Model loaded in {load_time:.1f}s.")

    # Preflight plan check against loaded config
    plan = estimate_plan(
        model.config,
        precision=precision,
        seq_len=seq_len,
        batch_size=effective_batch_size,
        lora_r=lora_r,
        target_modules=resolved_targets,
        init_mode=init_mode,
        use_dora=use_dora,
        act_quant=act_quant,
        gradient_checkpointing=gradient_checkpointing,
        num_devices=num_devices,
        device_kind=device_kind,
    )
    print("\n" + format_plan_report(plan))

    mem_initial = measure_model_memory(model)
    print("\nInitial Measured Footprint:")
    print(format_memory_report(mem_initial))

    # 2. Inject LoRA / PiSSA / DoRA
    print(
        f"\n2. Injecting adapters (r={lora_r}, alpha={lora_alpha}, "
        f"targets={resolved_targets}, init_mode={init_mode}, use_dora={use_dora})..."
    )
    lora_cfg = LoRAConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=resolved_targets,
        init_mode=init_mode,
        use_dora=use_dora,
    )
    with stage_ctx:
        inject_lora(model, lora_cfg)
    lora_counts = count_lora_parameters(model)
    trainable_p = int(lora_counts.get("trainable", lora_counts.get("trainable_params", 0)))
    percent_p = float(lora_counts.get("percent_trainable", lora_counts.get("trainable_percent", 0.0)))
    print(f"Trainable Adapter Parameters: {trainable_p:,} ({percent_p:.3f}%)")

    should_remat = (
        gradient_checkpointing
        if gradient_checkpointing is not None
        else bool(plan["gradient_checkpointing_recommended"])
    )
    if should_remat:
        model.gradient_checkpointing_enable()
        print("Gradient Checkpointing (nnx.remat): ENABLED (recomputes layer activations during backprop)")
    else:
        print("Gradient Checkpointing: DISABLED (full activation retention)")

    # 3. Prepare Dataset & Print Loss-Mask Preview
    print(f"\n3. Loading dataset '{dataset}' ({dataset_samples} samples)...")
    all_pairs = load_finetune_dataset(dataset, max_samples=dataset_samples + max(eval_samples, 20))
    train_pairs = all_pairs[:dataset_samples]
    eval_pairs = all_pairs[dataset_samples:]

    tokenized_train = tokenize_pairs(train_pairs, tokenizer)
    packed_batches = create_packed_batches(
        tokenized_train, max_seq_len=seq_len, batch_size=effective_batch_size
    )
    print(
        f"Constructed {len(packed_batches)} training packed batches of shape "
        f"({effective_batch_size}, {seq_len})."
    )
    print("\n" + format_loss_mask_preview(packed_batches, tokenizer, max_samples=2))

    tokenized_eval = tokenize_pairs(eval_pairs, tokenizer)
    eval_packed_batches = (
        create_packed_batches(tokenized_eval, max_seq_len=seq_len, batch_size=1)
        if tokenized_eval
        else []
    )

    # Resolve multi-chip mesh & strategy early so quantization/SmoothQuant can shard cleanly
    mesh = create_device_mesh(axis_names=("data",)) if num_devices > 1 else None
    if num_devices > 1:
        if strategy == "auto":
            chip_hbm_mb = float(plan.get("chip_hbm_gb", 16.0)) * 1024.0
            est_peak_mb = float(plan.get("estimated_peak_hbm_mb", 0.0))
            resolved_strategy = (
                "fsdp"
                if (precision.lower() == "bf16" or est_peak_mb > chip_hbm_mb * 0.55)
                else "replicated"
            )
        else:
            resolved_strategy = strategy
    else:
        resolved_strategy = "single"

    # 4. Apply Quantization if requested
    if precision.lower() == "int8":
        w_mode = "W8A8 Dynamic INT8xINT8 MXU" if act_quant else "W8A16 INT8"
        skip_msg = f" (skipping {act_quant_skip_modules})" if act_quant_skip_modules else ""
        print(f"\n4. {w_mode} Quantized Base Projections (50% memory cut){skip_msg}...")
        with stage_ctx:
            quantized = quantize_lora_model_int8(
                model,
                quantize_all_linear=True,
                compute_dtype=jnp.bfloat16,
                act_quant=act_quant,
                act_quant_skip_modules=act_quant_skip_modules,
            )
        num_linear_mods = len(quantized) if quantized else (len(model.layers) * 7)
        print(f"All {num_linear_mods} base linear projection modules active in {w_mode} precision!")

        if mesh is not None and (resolved_strategy != "replicated" or (act_quant and not no_smoothquant)):
            with mesh:
                shard_model_params(model, mesh, strategy=resolved_strategy, axis_name="data")

        if act_quant and not no_smoothquant:
            print(
                "\n  [SmoothQuant] Calibrating channel smoothing scales on dataset to suppress activation outliers..."
            )
            cal_batches = [
                jax.tree_util.tree_map(lambda x: x[:1], b)
                for b in packed_batches[: min(4, len(packed_batches))]
            ]
            if mesh is not None:
                cal_batches = [replicate_packed_batch(b, mesh) for b in cal_batches]
                with mesh:
                    cal_stats = calibrate_smoothquant(model, cal_batches, alpha=0.5)
            else:
                cal_stats = calibrate_smoothquant(model, cal_batches, alpha=0.5)
            if cal_stats:
                avg_sup = float(np.mean(list(cal_stats.values())))
                print(
                    f"  [SmoothQuant] Calibrated {len(cal_stats)} modules (mean outlier suppression: {avg_sup:.1f}x)!"
                )

        mem_quant = measure_model_memory(model)
        print(format_memory_report(mem_quant))
    elif precision.lower() == "int4":
        q4_label = (
            "Blocked Uniform INT4 (packed uint8 + fused dequant)"
            if quant_type.lower() == "int4"
            else "INT4 NF4 (packed uint8 + fused dequant)"
        )
        print(f"\n4. Quantizing base linear projections to {q4_label} (75% memory cut)...")
        with stage_ctx:
            quantized = quantize_lora_model_int4(
                model,
                group_size=64,
                quant_type=quant_type,
                quantize_all_linear=True,
                compute_dtype=jnp.bfloat16,
            )
        print(f"Quantized {len(quantized)} linear projection modules to {q4_label} group-wise!")
        mem_quant = measure_model_memory(model)
        print(format_memory_report(mem_quant))
    else:
        print("\n4. Running in pure unquantized BF16 LoRA mode.")

    gc.collect()

    # 5. Initialize Trainer (single-chip Trainer or multi-chip ParallelTrainer)
    total_opt_steps = num_steps
    if resume_from:
        import json as _json

        meta_path = _resolve_checkpoint_dir(resume_from) / "tensora_metadata.json"
        if meta_path.is_file():
            with open(meta_path, "r", encoding="utf-8") as _f:
                total_opt_steps += int(_json.load(_f).get("step", 0))

    train_cfg = TrainingConfig(
        learning_rate=actual_lr,
        warmup_steps=max(2, int(total_opt_steps * 0.1)),
        total_steps=total_opt_steps,
        weight_decay=0.01,
        grad_accum_steps=eff_grad_accum,
        lora_plus_ratio=lora_plus_ratio,
    )
    if num_devices > 1 and seq_len <= 512:
        # At seq_len <= 512 (1/chip), dense GQA attention is only ~8 MB and avoids 36 nested
        # FlashAttention lax.scan loops inside XLA multi-chip compilation.
        model.flash_attention_disable()

    if mesh is not None:
        print(
            f"\n[Parallel] Activating {num_devices}-chip ParallelTrainer "
            f"(mesh=({num_devices},) 'data', strategy={resolved_strategy.upper()})."
        )
        trainer: Trainer = ParallelTrainer(
            model,
            mesh,
            train_cfg,
            strategy=resolved_strategy,
            data_axis="data",
            decode_buckets=DEFAULT_DECODE_BUCKETS,
        )
    else:
        trainer = Trainer(model, train_cfg, decode_buckets=DEFAULT_DECODE_BUCKETS)

    if resume_from:
        _, resumed_step = load_trainer_checkpoint(trainer, resume_from)
        if isinstance(trainer, ParallelTrainer):
            trainer.sync_sharding()
        print(f"\n[Checkpoint] Resumed LoRA + Optax state from {resume_from} at step {resumed_step}.")

    # 6. Pre-Fine-Tuning Evaluation (Validation Loss + Perplexity + Bucketed Generation)
    pre_metrics: dict[str, Any] = {}
    if not skip_eval and (eval_samples > 0 or eval_packed_batches):
        print("\n5. Running Pre-Fine-Tuning Baseline Evaluation...")
        gc.collect()
        if eval_packed_batches:
            val_stats = trainer.evaluate(eval_packed_batches[: min(4, len(eval_packed_batches))])
            print(
                f"  Held-Out Validation Loss: {val_stats['val_loss']:.4f} | Perplexity: {val_stats['perplexity']:.2f}"
            )
            pre_metrics.update(val_stats)
        if eval_samples > 0 and eval_pairs:
            gen_stats = evaluate_generation(
                model,
                tokenizer,
                eval_pairs[:eval_samples],
                eval_task=eval_task,
                trainer=trainer,
            )
            pre_metrics.update(gen_stats)
    else:
        print("\n5. Skipping Pre-Fine-Tuning Baseline (--skip_eval).")

    # 7. Fine-Tuning Loop
    print(
        f"\n6. Starting Live Training on Cloud TPU ({num_steps} steps, grad_accum={eff_grad_accum}, LR: {actual_lr:.2e})...\n"
        f"   [Note] Step 1 includes XLA compilation (cached in {cache_info['cache_dir']})."
    )
    step_times = []
    losses = []
    tokens_processed = 0
    step_tokens = effective_batch_size * seq_len * eff_grad_accum
    start_step = trainer.step_count
    batch_cursor = start_step * eff_grad_accum

    for rel_step in range(1, num_steps + 1):
        step = start_step + rel_step
        if eff_grad_accum <= 1:
            batch = packed_batches[batch_cursor % len(packed_batches)]
            batch_cursor += 1
            t_step = time.perf_counter()
            loss = trainer.train_step(batch)
            step_dur = time.perf_counter() - t_step
            tokens_processed += int(jnp.sum(batch.loss_mask))
        else:
            microbatches = [
                packed_batches[(batch_cursor + m) % len(packed_batches)]
                for m in range(eff_grad_accum)
            ]
            batch_cursor += eff_grad_accum
            t_step = time.perf_counter()
            loss = trainer.train_accum_step(microbatches)
            step_dur = time.perf_counter() - t_step
            tokens_processed += sum(int(jnp.sum(mb.loss_mask)) for mb in microbatches)

        step_times.append(step_dur)
        losses.append(loss)

        if rel_step == 1 or rel_step % max(1, num_steps // 10) == 0 or rel_step == num_steps:
            m = trainer.get_metrics()
            tok_s = step_tokens / step_dur if rel_step > 1 else 0.0
            print(
                f"Step {step:3d}/{total_opt_steps} | Loss: {loss:.4f} | "
                f"Steady Step: {step_dur*1000:.1f}ms ({tok_s:.1f} tok/s) | "
                f"LR: {m['current_learning_rate']:.2e}"
            )

    steady_times = step_times[1:] if len(step_times) > 1 else step_times
    avg_steady_ms = (sum(steady_times) / len(steady_times)) * 1000.0
    avg_total_tok_s = step_tokens / (avg_steady_ms / 1000.0)
    avg_tok_s = avg_total_tok_s / float(num_devices)
    total_wall_time_s = time.perf_counter() - t_run_start

    # 8. Post-Fine-Tuning Evaluation
    post_val_metrics: dict[str, Any] = {}
    if not skip_eval and (eval_samples > 0 or eval_packed_batches):
        print("\n7. Running Post-Fine-Tuning Evaluation...")
        if eval_packed_batches:
            post_val = trainer.evaluate(eval_packed_batches[: min(4, len(eval_packed_batches))])
            post_val_metrics.update(post_val)
            pre_l_str = f"{pre_metrics['val_loss']:.4f}" if "val_loss" in pre_metrics else "N/A"
            pre_p_str = f"{pre_metrics['perplexity']:.2f}" if "perplexity" in pre_metrics else "N/A"
            print(f"  Held-Out Validation Loss: {pre_l_str} -> {post_val['val_loss']:.4f}")
            print(f"  Held-Out Perplexity     : {pre_p_str} -> {post_val['perplexity']:.2f}")

        if eval_samples > 0 and eval_pairs:
            post_gen = evaluate_generation(
                model,
                tokenizer,
                eval_pairs[:eval_samples],
                eval_task=eval_task,
                trainer=trainer,
            )
            pre_acc = pre_metrics.get("syntax_acc", 0.0)
            post_acc = post_gen.get("syntax_acc", 0.0)
            task_name = "SQL Syntax" if post_gen.get("task") == "sql" else "Generation Quality"
            print(f"\nTask Quality Improvement: {pre_acc:.1f}% -> {post_acc:.1f}% ({task_name})!")
    else:
        print("\n7. Skipping Post-Fine-Tuning Evaluation (--skip_eval).")

    # 9. Compile-Once Contract Verification, MFU, and Cost Report
    cache_status = check_compilation_cache_status(cache_info, first_step_time_s=step_times[0])
    perf_cost = compute_mfu_and_cost(
        cfg=model.config,
        tokens_per_sec_per_chip=avg_tok_s,
        total_wall_time_s=total_wall_time_s,
        total_tokens_processed=num_steps * step_tokens,
        num_chips=len(devices),
        device_kind=device_kind,
        precision=precision,
        act_quant=act_quant,
        trainable_lora_params=trainable_p,
        gradient_checkpointing=should_remat,
    )

    win_k = min(3, len(losses))
    init_loss_avg = sum(losses[:win_k]) / win_k
    final_loss_avg = sum(losses[-win_k:]) / win_k

    print("\n" + "=" * 70)
    print("TRAINING, MFU & COST SUMMARY")
    print("=" * 70)
    print(f"Model ID              : {model_id}")
    print(f"Dataset               : {dataset}")
    print(f"Numeric Path          : {perf_cost['numeric_path']}")
    print(
        f"Train Loss (3-step)   : {init_loss_avg:.4f} -> {final_loss_avg:.4f} (step 1->end: {losses[0]:.4f} -> {losses[-1]:.4f})"
    )
    if "val_loss" in pre_metrics and "val_loss" in post_val_metrics:
        print(
            f"Held-Out Val Loss     : {pre_metrics['val_loss']:.4f} -> {post_val_metrics['val_loss']:.4f} "
            f"(PPL: {pre_metrics['perplexity']:.2f} -> {post_val_metrics['perplexity']:.2f})"
        )
    print(f"Compile Latency (1st) : {step_times[0]:.2f}s ({cache_status['status']})")
    print(f"Avg Steady Step Time  : {avg_steady_ms:.1f} ms")
    if num_devices > 1:
        print(
            f"Steady Throughput     : {avg_total_tok_s:.1f} tok/s total "
            f"({avg_tok_s:.1f} tok/s/chip x {num_devices} chips, strategy={resolved_strategy.upper()})"
        )
    else:
        print(f"Steady Throughput     : {avg_tok_s:.1f} tokens/sec/chip")
    print(
        f"Hardware MFU          : {perf_cost['mfu_percent']:.2f}% "
        f"({perf_cost['achieved_tflops_per_chip']:.1f} / {perf_cost['peak_tflops']:.0f} {perf_cost['peak_unit']} on {perf_cost['display_name']})"
    )
    print(
        f"Est. Run Cost         : ${perf_cost['run_cost_ondemand_usd']:.4f} on-demand (${perf_cost['run_cost_spot_usd']:.4f} spot) "
        f"@ ${perf_cost['rate_ondemand_usd_hr']:.2f}/chip-hr"
    )
    print(
        f"Cost per 1M Tokens    : ${perf_cost['cost_per_1m_tokens_ondemand_usd']:.4f} on-demand (${perf_cost['cost_per_1m_tokens_spot_usd']:.4f} spot) "
        f"[rates last checked: {perf_cost['pricing_last_checked']}]"
    )
    print("=" * 70)
    print("\n" + trainer.format_compile_report(cache_status))
    trainer.verify_compile_contract(strict=True)

    # 10. Export Adapter (+ optional --merge and --verify)
    if hasattr(trainer, "_sync_pmap_to_model"):
        trainer._sync_pmap_to_model()
    out_dir = Path(export_dir)
    print(f"\n8. Exporting PEFT Adapter to {out_dir}...")
    export_peft_adapter(
        model,
        lora_cfg,
        out_dir,
        base_model_name_or_path=model_id,
        merge=merge_export,
        verify=verify_export,
    )
    if hasattr(tokenizer, "save_pretrained"):
        try:
            if hasattr(tokenizer, "init_kwargs") and isinstance(tokenizer.init_kwargs, dict):
                tokenizer.init_kwargs.pop("local_files_only", None)
            tokenizer.save_pretrained(str(out_dir))
        except Exception as exc:
            print(f"  [Warning] Could not save tokenizer to {out_dir}: {exc}")

    # Write Hugging Face Hub-compatible PEFT Model Card (README.md)
    val_summary = (
        f"{pre_metrics['val_loss']:.4f} -> {post_val_metrics['val_loss']:.4f} "
        f"(PPL {pre_metrics['perplexity']:.2f} -> {post_val_metrics['perplexity']:.2f})"
        if ("val_loss" in pre_metrics and "val_loss" in post_val_metrics)
        else "N/A"
    )
    card_lines = [
        "---",
        f"base_model: {model_id}",
        "library_name: peft",
        "tags:",
        "- tensora",
        "- lora",
        "- tpu",
        "- jax",
        "---",
        "",
        f"# Tensora LoRA Adapter for `{model_id}`",
        "",
        "Fine-tuned with [Tensora](https://github.com/sarimahsan/tensora) (compile-once JAX/Flax NNX LoRA/QLoRA engine for Cloud TPU).",
        "",
        "## Training Summary",
        "",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| **Base Model** | `{model_id}` |",
        f"| **Dataset** | `{dataset}` |",
        f"| **Precision / Mode** | `{' + '.join(mode_tags)}` |",
        f"| **Hardware** | `{num_devices}x {device_kind}` (`strategy={resolved_strategy}`) |",
        f"| **LoRA Config** | `r={lora_r}`, `alpha={lora_alpha}`, `init={init_mode}`, `dora={use_dora}`, `targets={resolved_targets}` |",
        f"| **Steps & Batch** | `{num_steps}` steps, `batch={effective_batch_size} x seq_len={seq_len} x grad_accum={eff_grad_accum}` |",
        f"| **Held-Out Val Loss** | {val_summary} |",
        f"| **Throughput / MFU** | `{avg_tok_s:.1f} tok/s/chip` (`{perf_cost['mfu_percent']:.2f}%` MFU) |",
        "",
        "## Usage (PyTorch / Hugging Face PEFT)",
        "",
        "```python",
        "from transformers import AutoModelForCausalLM, AutoTokenizer",
        "from peft import PeftModel",
        "",
        f'base = AutoModelForCausalLM.from_pretrained("{model_id}", torch_dtype="auto", device_map="auto")',
        f'tokenizer = AutoTokenizer.from_pretrained("{out_dir.as_posix()}")',
        f'model = PeftModel.from_pretrained(base, "{out_dir.as_posix()}")',
        "```",
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(card_lines), encoding="utf-8")
    print(f"Saved tokenizer + Hugging Face model card ({out_dir / 'README.md'}).")
    if save_ckpt_dir:
        ckpt_path = save_trainer_checkpoint(
            trainer,
            lora_cfg,
            save_ckpt_dir,
            base_model_name_or_path=model_id,
        )
        print(f"Resumable checkpoint (LoRA + Optax state) saved to {ckpt_path}.")
    print("Adapter export complete!")


__all__ = ["run_scaling_experiment"]

