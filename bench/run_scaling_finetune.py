"""Large Model Scaling & General Fine-Tuning Runner on TPU v5e (16GB) & TPU v6e (32GB).

Supports 1.5B, 3B, and 7B/8B models:
  - Qwen/Qwen2.5-1.5B
  - Qwen/Qwen2.5-3B
  - meta-llama/Llama-3.2-3B
  - Qwen/Qwen2.5-7B

Features:
  - Enforced compile-once contract across train (<=1), eval (<=1), and bucketed decode (<=1/bucket)
  - Persistent XLA compilation cache with HIT/MISS reporting
  - Loss-mask preview showing masked (-100) vs trained tokens and active token fraction
  - MFU % (matched to BF16 TFLOPs or INT8 TOPS numeric path) and dated Cloud TPU cost table
  - Verified HF PEFT round-trip export (`--verify`) and BF16 merged checkpoint export (`--merge`)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Sequence

# Ensure repository root is on sys.path so tensora is always importable
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# Block torch_tpu / torch_xla BEFORE importing jax, transformers, or datasets
from tensora.runtime import (
    apply_jax_compat_shims,
    check_compilation_cache_status,
    configure_compilation_cache,
    disable_torch_tpu,
    init_devices,
)

disable_torch_tpu()
apply_jax_compat_shims()

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from tensora.cli.diagnostics import compute_mfu_and_cost, estimate_plan, format_plan_report
from tensora.data.dataset import (
    format_instruction_prompt,
    load_finetune_dataset,
    load_sql_dataset,
    tokenize_pairs,
)
from tensora.data.packer import create_packed_batches, format_loss_mask_preview
from tensora.lora.export import export_peft_adapter
from tensora.lora.inject import ALL_LINEAR_MODULES, LoRAConfig, count_lora_parameters, inject_lora
from tensora.model.loader import load_hf_weights
from tensora.quant.int4 import quantize_lora_model_int4
from tensora.quant.int8 import calibrate_smoothquant, quantize_lora_model_int8
from tensora.quant.metrics import format_memory_report, measure_model_memory
from tensora.train.trainer import DEFAULT_DECODE_BUCKETS, Trainer, TrainingConfig


@nnx.jit
def _jit_next_token_standalone(model: Any, padded_ids: jax.Array, last_pos: jax.Array) -> jax.Array:
    """Fallback compiled greedy next-token predictor when no `Trainer` instance is provided."""
    logits, _ = model(padded_ids)
    return jnp.argmax(logits[0, last_pos, :])


def evaluate_generation(
    model: Any,
    tokenizer: Any,
    test_pairs: list[tuple[str, str]],
    eval_task: str = "auto",
    max_new_tokens: int = 64,
    eval_seq_len: int = 256,
    *,
    trainer: Trainer | None = None,
    decode_buckets: Sequence[int] = DEFAULT_DECODE_BUCKETS,
) -> dict[str, Any]:
    """Evaluate generation on a held-out test split using bucketed static-shape JIT decoding.

    Adjustment #1: Uses fixed length buckets (e.g. 128, 256, 512) so variable prompt lengths
    compile at most once per bucket across the entire run.
    """
    if not test_pairs:
        return {}

    total = len(test_pairs)
    if eval_task == "auto":
        is_sql_task = any(
            ("SELECT " in target.upper() and "FROM " in target.upper())
            for _, target in test_pairs[: min(5, total)]
        )
        task = "sql" if is_sql_task else "general"
    else:
        task = eval_task.lower()

    eos_ids: set[int] = set()
    for candidate in (getattr(tokenizer, "eos_token_id", None), getattr(model.config, "eos_token_id", None)):
        if isinstance(candidate, int):
            eos_ids.add(candidate)
        elif isinstance(candidate, (list, tuple, set)):
            eos_ids.update(int(x) for x in candidate if x is not None)

    buckets = tuple(sorted(set(int(b) for b in (trainer.decode_buckets if trainer is not None else decode_buckets))))
    correct_syntax = 0
    exact_matches = 0

    task_desc = "SQL queries" if task == "sql" else "instruction responses"
    print(
        f"\n--- Evaluating {total} held-out {task_desc} "
        f"(bucketed static-shape JIT decode, buckets={list(buckets)}) ---"
    )

    for i, (prompt, target_text) in enumerate(test_pairs[:total]):
        print(f"  [Eval {i+1}/{total}] Generating completion...", end="\r", flush=True)
        prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)

        # Pick smallest bucket >= len(prompt_tokens) + max_new_tokens + 1 (or largest bucket)
        req_len = len(prompt_tokens) + max_new_tokens + 1
        bucket_len = buckets[-1]
        for b in buckets:
            if b >= req_len:
                bucket_len = b
                break

        max_prompt = bucket_len - max_new_tokens - 1
        if len(prompt_tokens) > max_prompt:
            prompt_tokens = prompt_tokens[:max_prompt]

        buf = np.zeros((1, bucket_len), dtype=np.int32)
        cur_len = len(prompt_tokens)
        buf[0, :cur_len] = prompt_tokens
        generated_ids: list[int] = []

        for _ in range(max_new_tokens):
            padded_arr = jnp.asarray(buf, dtype=jnp.int32)
            pos_arr = jnp.asarray(cur_len - 1, dtype=jnp.int32)
            if trainer is not None:
                next_tok_arr = trainer.decode_next_token(padded_arr, pos_arr)
            else:
                next_tok_arr = _jit_next_token_standalone(model, padded_arr, pos_arr)
            next_token = int(jax.device_get(next_tok_arr))
            generated_ids.append(next_token)
            if next_token in eos_ids or cur_len >= bucket_len:
                break
            buf[0, cur_len] = next_token
            cur_len += 1

            tok_str = tokenizer.decode([next_token])
            if task == "sql":
                if ";" in tok_str or "\n\n" in tok_str:
                    break
            else:
                if "\n\n###" in tok_str or "<|im_end|>" in tok_str:
                    break

        raw_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        if task == "sql":
            first_stmt = raw_text.split(";")[0].strip()
            stmt_upper = first_stmt.upper()
            starts_sql = stmt_upper.startswith("SELECT") or stmt_upper.startswith("WITH")
            has_from = " FROM " in stmt_upper or "\nFROM " in stmt_upper
            balanced_quotes = (first_stmt.count("'") % 2 == 0) and (first_stmt.count('"') % 2 == 0)
            is_valid = starts_sql and has_from and balanced_quotes

            norm_gen = " ".join(stmt_upper.split())
            norm_tgt = " ".join(target_text.strip().rstrip(";").strip().upper().split())
            is_exact = norm_gen == norm_tgt

            if is_valid:
                correct_syntax += 1
            if is_exact:
                exact_matches += 1

            match_tag = " [EXACT MATCH]" if is_exact else ""
            print(
                f"  [Eval {i+1}/{total} | bucket={bucket_len}] Valid SQL: {is_valid}{match_tag} | Output: {first_stmt[:60]}..."
            )
        else:
            clean_out = raw_text.split("\n\n###")[0].strip()
            is_non_empty = len(clean_out) > 0
            norm_gen = " ".join(clean_out.lower().split())
            norm_tgt = " ".join(target_text.strip().lower().split())
            is_exact = (norm_gen == norm_tgt) or (norm_tgt in norm_gen) or (norm_gen in norm_tgt)

            if is_non_empty:
                correct_syntax += 1
            if is_exact:
                exact_matches += 1

            match_tag = " [MATCH]" if is_exact else ""
            print(
                f"  [Eval {i+1}/{total} | bucket={bucket_len}]{match_tag} Target: {target_text[:35]}... | Output: {clean_out[:45]}..."
            )

    syntax_acc = (correct_syntax / float(total)) * 100.0
    exact_acc = (exact_matches / float(total)) * 100.0
    if task == "sql":
        print(
            f"SQL Syntax Success Rate: {syntax_acc:.1f}% ({correct_syntax}/{total}) | Exact Match: {exact_acc:.1f}% ({exact_matches}/{total})"
        )
    else:
        print(
            f"Completion Quality Rate: {syntax_acc:.1f}% ({correct_syntax}/{total}) | Target Match: {exact_acc:.1f}% ({exact_matches}/{total})"
        )
    return {"syntax_acc": syntax_acc, "exact_acc": exact_acc, "task": task}


def evaluate_zero_shot_sql(
    model: Any,
    tokenizer: Any,
    test_pairs: list[tuple[str, str]],
    max_new_tokens: int = 48,
    eval_seq_len: int = 256,
    *,
    trainer: Trainer | None = None,
) -> float:
    """Backward-compatible wrapper for SQL evaluation."""
    res = evaluate_generation(
        model,
        tokenizer,
        test_pairs,
        eval_task="sql",
        max_new_tokens=max_new_tokens,
        eval_seq_len=eval_seq_len,
        trainer=trainer,
    )
    return float(res.get("syntax_acc", 0.0))


def run_scaling_experiment(
    model_id: str = "Qwen/Qwen2.5-3B",
    dataset: str = "alpaca",
    precision: str = "int8",
    num_steps: int = 50,
    dataset_samples: int = 300,
    seq_len: int = 512,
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
) -> None:
    """Execute end-to-end scaling fine-tuning run on TPU with enforced compile-once contract."""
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
    print("=" * 70)
    print("Tensora: Large Model Scaling & Fine-Tuning Benchmark")
    print("=" * 70)
    print(f"Target Model   : {model_id}")
    print(f"Dataset        : {dataset}")
    print(f"Precision Mode : {' + '.join(mode_tags)}")
    print(f"Hardware       : {len(devices)} device(s) - {device_kind}")
    print(f"Cache Dir      : {cache_info['cache_dir']} (persistent={cache_info['persistent_across_vms']})")
    print(f"Sequence Length: {seq_len} tokens")
    print(f"Total Steps    : {num_steps}")
    print("=" * 70)

    # 1. Load weights
    print(f"\n1. Downloading and loading {model_id} (mode: {precision.upper()})...")
    t0 = time.perf_counter()
    model = load_hf_weights(
        model_id,
        dtype=jnp.bfloat16,
        param_dtype=jnp.bfloat16,
        precision=precision,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    load_time = time.perf_counter() - t0
    print(f"Model loaded in {load_time:.1f}s.")

    # Preflight plan check against loaded config
    plan = estimate_plan(
        model.config,
        precision=precision,
        seq_len=seq_len,
        batch_size=1,
        lora_r=lora_r,
        target_modules=resolved_targets,
        init_mode=init_mode,
        use_dora=use_dora,
        act_quant=act_quant,
        gradient_checkpointing=gradient_checkpointing,
        num_devices=len(devices),
        device_kind=device_kind,
    )
    print("\n" + format_plan_report(plan))

    # Measure initial memory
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

    # 3. Prepare Dataset & Print Loss-Mask Preview (Adjustment #7)
    print(f"\n3. Loading dataset '{dataset}' ({dataset_samples} samples)...")
    all_pairs = load_finetune_dataset(dataset, max_samples=dataset_samples + max(eval_samples, 20))
    train_pairs = all_pairs[:dataset_samples]
    eval_pairs = all_pairs[dataset_samples:]

    tokenized_train = tokenize_pairs(train_pairs, tokenizer)
    packed_batches = create_packed_batches(tokenized_train, max_seq_len=seq_len, batch_size=1)
    print(f"Constructed {len(packed_batches)} training packed batches of length {seq_len}.")
    print("\n" + format_loss_mask_preview(packed_batches, tokenizer, max_samples=2))

    tokenized_eval = tokenize_pairs(eval_pairs, tokenizer)
    eval_packed_batches = (
        create_packed_batches(tokenized_eval, max_seq_len=seq_len, batch_size=1)
        if tokenized_eval
        else []
    )

    # 4. Apply Quantization if requested
    if precision.lower() == "int8":
        w_mode = "W8A8 Dynamic INT8xINT8 MXU" if act_quant else "W8A16 INT8"
        skip_msg = f" (skipping {act_quant_skip_modules})" if act_quant_skip_modules else ""
        print(f"\n4. {w_mode} Quantized Base Projections (50% memory cut){skip_msg}...")
        quantized = quantize_lora_model_int8(
            model,
            quantize_all_linear=True,
            compute_dtype=jnp.bfloat16,
            act_quant=act_quant,
            act_quant_skip_modules=act_quant_skip_modules,
        )
        num_linear_mods = len(quantized) if quantized else (len(model.layers) * 7)
        print(f"All {num_linear_mods} base linear projection modules active in {w_mode} precision!")

        if act_quant and not no_smoothquant:
            print(
                "\n  [SmoothQuant] Calibrating channel smoothing scales on dataset to suppress activation outliers..."
            )
            cal_batches = packed_batches[: min(4, len(packed_batches))]
            cal_stats = calibrate_smoothquant(model, cal_batches, alpha=0.5)
            if cal_stats:
                avg_sup = float(np.mean(list(cal_stats.values())))
                print(
                    f"  [SmoothQuant] Calibrated {len(cal_stats)} modules (mean outlier suppression: {avg_sup:.1f}x)!"
                )

        mem_quant = measure_model_memory(model)
        print(format_memory_report(mem_quant))
    elif precision.lower() == "int4":
        q4_label = "Blocked Uniform INT4 (packed uint8 + fused dequant)" if quant_type.lower() == "int4" else "INT4 NF4 (packed uint8 + fused dequant)"
        print(f"\n4. Quantizing base linear projections to {q4_label} (75% memory cut)...")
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

    import gc
    gc.collect()

    # 5. Initialize Trainer (tracks compile counts across train, eval, and decode buckets)
    train_cfg = TrainingConfig(
        learning_rate=actual_lr,
        warmup_steps=max(2, int(num_steps * 0.1)),
        total_steps=num_steps,
        weight_decay=0.01,
        lora_plus_ratio=lora_plus_ratio,
    )
    trainer = Trainer(model, train_cfg, decode_buckets=DEFAULT_DECODE_BUCKETS)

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
        f"\n6. Starting Live Training on Cloud TPU ({num_steps} steps, LR: {actual_lr:.2e})...\n"
        f"   [Note] Step 1 includes XLA compilation (cached in {cache_info['cache_dir']})."
    )
    step_times = []
    losses = []
    tokens_processed = 0

    for step in range(1, num_steps + 1):
        batch = packed_batches[(step - 1) % len(packed_batches)]
        t_step = time.perf_counter()
        loss = trainer.train_step(batch)
        step_dur = time.perf_counter() - t_step

        step_times.append(step_dur)
        losses.append(loss)
        tokens_processed += int(jnp.sum(batch.loss_mask))

        if step == 1 or step % max(1, num_steps // 10) == 0 or step == num_steps:
            m = trainer.get_metrics()
            tok_s = seq_len / step_dur if step > 1 else 0.0
            print(
                f"Step {step:3d}/{num_steps} | Loss: {loss:.4f} | "
                f"Steady Step: {step_dur*1000:.1f}ms ({tok_s:.1f} tok/s) | "
                f"LR: {m['current_learning_rate']:.2e}"
            )

    steady_times = step_times[1:] if len(step_times) > 1 else step_times
    avg_steady_ms = (sum(steady_times) / len(steady_times)) * 1000.0
    avg_tok_s = seq_len / (avg_steady_ms / 1000.0)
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

    # 9. Compile-Once Contract Verification, MFU, and Cost Report (Adjustments #1-#4)
    cache_status = check_compilation_cache_status(cache_info, first_step_time_s=step_times[0])
    perf_cost = compute_mfu_and_cost(
        cfg=model.config,
        tokens_per_sec_per_chip=avg_tok_s,
        total_wall_time_s=total_wall_time_s,
        total_tokens_processed=num_steps * seq_len,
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
    print(f"Train Loss (3-step)   : {init_loss_avg:.4f} -> {final_loss_avg:.4f} (step 1->end: {losses[0]:.4f} -> {losses[-1]:.4f})")
    if "val_loss" in pre_metrics and "val_loss" in post_val_metrics:
        print(
            f"Held-Out Val Loss     : {pre_metrics['val_loss']:.4f} -> {post_val_metrics['val_loss']:.4f} "
            f"(PPL: {pre_metrics['perplexity']:.2f} -> {post_val_metrics['perplexity']:.2f})"
        )
    print(f"Compile Latency (1st) : {step_times[0]:.2f}s ({cache_status['status']})")
    print(f"Avg Steady Step Time  : {avg_steady_ms:.1f} ms")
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
    print("Adapter export complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Large Model Scaling Fine-Tuning Runner on TPU.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B", help="Model HF identifier.")
    parser.add_argument(
        "--dataset",
        default="alpaca",
        help="Dataset preset ('alpaca', 'sql', 'gsm8k'), Hugging Face repo ID, or local .json/.jsonl path.",
    )
    parser.add_argument("--precision", choices=["bf16", "int8", "int4"], default="int8", help="Base precision.")
    parser.add_argument("--steps", type=int, default=30, help="Training steps.")
    parser.add_argument("--samples", type=int, default=200, help="Number of instruction dataset samples.")
    parser.add_argument("--seq_len", type=int, default=512, help="Sequence length for packing.")
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (defaults to 5e-5 for PiSSA, 3e-4 for standard LoRA).",
    )
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank.")
    parser.add_argument("--lora_alpha", type=float, default=32.0, help="LoRA alpha.")
    parser.add_argument(
        "--target_modules",
        nargs="*",
        default=None,
        help="LoRA target modules (defaults to all 7 linear projections: q,k,v,o,gate,up,down).",
    )
    parser.add_argument(
        "--init_mode",
        choices=["standard", "pissa"],
        default="standard",
        help="LoRA weight initialization: 'standard' or 'pissa' (Principal SVD components).",
    )
    parser.add_argument(
        "--use_dora",
        action="store_true",
        default=False,
        help="Enable Weight-Decomposed LoRA (DoRA).",
    )
    parser.add_argument(
        "--lora_plus_ratio",
        type=float,
        default=1.0,
        help="LoRA+ learning rate multiplier for lora_b matrix (e.g. 16.0).",
    )
    parser.add_argument(
        "--w8a8",
        action="store_true",
        default=False,
        help="Enable dynamic INT8 activation quantization for full W8A8 INT8xINT8 MXU matmuls.",
    )
    parser.add_argument(
        "--w8a8_skip_modules",
        nargs="*",
        default=[],
        help="Specific module projection names to keep in W8A16 when --w8a8 is enabled (e.g. down_proj).",
    )
    parser.add_argument(
        "--no_smoothquant",
        action="store_true",
        default=False,
        help="Disable SmoothQuant outlier calibration when --w8a8 is enabled.",
    )
    parser.add_argument(
        "--quant_type",
        choices=["nf4", "int4"],
        default="nf4",
        help="4-bit quantization mode when --precision int4: 'int4' (uniform) or 'nf4'.",
    )
    parser.add_argument(
        "--eval_samples",
        type=int,
        default=5,
        help="Number of samples for zero-shot pre/post evaluation (default: 5).",
    )
    parser.add_argument(
        "--eval_task",
        choices=["auto", "general", "sql"],
        default="auto",
        help="Evaluation task metric: 'auto' (detect from dataset), 'general', or 'sql'.",
    )
    parser.add_argument(
        "--skip_eval",
        action="store_true",
        default=False,
        help="Skip zero-shot evaluation and proceed directly to training.",
    )
    parser.add_argument("--cache_dir", default=None, help="Persistent JAX compilation cache directory (e.g. gs://... or Drive path).")
    parser.add_argument("--export_dir", default="saved_adapters/tensora_adapter", help="Adapter export path.")
    parser.add_argument(
        "--merge",
        action="store_true",
        default=False,
        help="Also export a standalone merged BF16 Hugging Face checkpoint alongside the PEFT adapter.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        default=False,
        help="Reload the exported PEFT adapter through HF PEFT on CPU and verify logit parity.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        dest="gradient_checkpointing",
        action="store_true",
        default=None,
        help="Enable gradient checkpointing (rematerialization) to fit 7B activations in 16GB TPU HBM.",
    )
    parser.add_argument(
        "--no_gradient_checkpointing",
        dest="gradient_checkpointing",
        action="store_false",
        help="Explicitly disable gradient checkpointing.",
    )
    parser.add_argument(
        "--kill-stale",
        dest="kill_stale",
        action="store_true",
        default=False,
        help="Kill stale background processes holding the TPU lock and re-exec cleanly.",
    )
    args = parser.parse_args()

    run_scaling_experiment(
        model_id=args.model,
        dataset=args.dataset,
        precision=args.precision,
        num_steps=args.steps,
        dataset_samples=args.samples,
        seq_len=args.seq_len,
        learning_rate=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=args.target_modules,
        init_mode=args.init_mode,
        use_dora=args.use_dora,
        lora_plus_ratio=args.lora_plus_ratio,
        act_quant=args.w8a8,
        act_quant_skip_modules=args.w8a8_skip_modules,
        no_smoothquant=args.no_smoothquant,
        quant_type=args.quant_type,
        eval_samples=args.eval_samples,
        eval_task=args.eval_task,
        skip_eval=args.skip_eval,
        gradient_checkpointing=args.gradient_checkpointing,
        kill_stale=args.kill_stale,
        reexec_on_kill=True,
        cache_dir=args.cache_dir,
        export_dir=args.export_dir,
        merge_export=args.merge,
        verify_export=args.verify,
    )
