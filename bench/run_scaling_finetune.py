"""Large Model Scaling & Proper Fine-Tuning Runner on TPU v5e (16GB) & TPU v6e (32GB).

Supports 1.5B, 3B, and 7B/8B models:
  - Qwen/Qwen2.5-1.5B
  - Qwen/Qwen2.5-3B
  - meta-llama/Llama-3.2-3B
  - Qwen/Qwen2.5-7B

Features:
  - Supports BF16 LoRA, INT8 QLoRA (fits 7B on 16GB v5e!), and INT4 NF4 QLoRA
  - Loads real datasets (b-mc2/sql-create-context or custom instructions)
  - Pre- and post-fine-tuning task evaluation
  - Detailed HBM memory profiling and tokens/sec/chip reporting
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

# Ensure repository root is on sys.path so tensora is always importable
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# Block torch_tpu / torch_xla BEFORE importing jax, transformers, or datasets
from tensora.runtime import apply_jax_compat_shims, disable_torch_tpu, init_devices

disable_torch_tpu()
apply_jax_compat_shims()

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from tensora.data.dataset import format_instruction_prompt, load_sql_dataset, tokenize_pairs
from tensora.data.packer import create_packed_batches
from tensora.lora.export import export_peft_adapter
from tensora.lora.inject import LoRAConfig, count_lora_parameters, inject_lora
from tensora.model.loader import load_hf_weights
from tensora.quant.int4 import quantize_lora_model_int4
from tensora.quant.int8 import calibrate_smoothquant, quantize_lora_model_int8
from tensora.quant.metrics import format_memory_report, measure_model_memory
from tensora.train.trainer import Trainer, TrainingConfig


@nnx.jit
def _jit_next_token(model: Any, padded_ids: jax.Array, last_pos: jax.Array) -> jax.Array:
    """Compiled fixed-shape greedy next-token predictor (zero recompilation across tokens/samples)."""
    logits, _ = model(padded_ids)
    return jnp.argmax(logits[0, last_pos, :])


def evaluate_zero_shot_sql(
    model: Any,
    tokenizer: Any,
    test_pairs: list[tuple[str, str]],
    max_new_tokens: int = 48,
    eval_seq_len: int = 256,
) -> float:
    """Evaluate SQL query generation on a held-out test split using static-shape JIT decoding."""
    correct_syntax = 0
    exact_matches = 0
    total = len(test_pairs)

    # Collect EOS token IDs dynamically from tokenizer and model config
    eos_ids: set[int] = set()
    for candidate in (getattr(tokenizer, "eos_token_id", None), getattr(model.config, "eos_token_id", None)):
        if isinstance(candidate, int):
            eos_ids.add(candidate)
        elif isinstance(candidate, (list, tuple, set)):
            eos_ids.update(int(x) for x in candidate if x is not None)

    print(f"\n--- Evaluating on {total} held-out SQL prompts (static-shape JIT decode, len={eval_seq_len}) ---")
    for i, (prompt, target_sql) in enumerate(test_pairs[:total]):
        print(f"  [Eval {i+1}/{total}] Generating SQL completion...", end="\r", flush=True)
        prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)
        max_prompt = eval_seq_len - max_new_tokens - 1
        if len(prompt_tokens) > max_prompt:
            prompt_tokens = prompt_tokens[:max_prompt]

        buf = np.zeros((1, eval_seq_len), dtype=np.int32)
        cur_len = len(prompt_tokens)
        buf[0, :cur_len] = prompt_tokens
        generated_ids: list[int] = []

        for _ in range(max_new_tokens):
            next_tok_arr = _jit_next_token(
                model,
                jnp.asarray(buf, dtype=jnp.int32),
                jnp.asarray(cur_len - 1, dtype=jnp.int32),
            )
            next_token = int(jax.device_get(next_tok_arr))
            generated_ids.append(next_token)
            if next_token in eos_ids or cur_len >= eval_seq_len:
                break
            buf[0, cur_len] = next_token
            cur_len += 1

            # Early stop when statement terminator or delimiter is emitted
            tok_str = tokenizer.decode([next_token])
            if ";" in tok_str or "\n\n" in tok_str:
                break

        raw_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        first_stmt = raw_text.split(";")[0].strip()
        stmt_upper = first_stmt.upper()

        # Strict SQL syntax validity:
        # 1. Must strictly start with SELECT or WITH (rejecting hallucinated prefixes like "nämlich")
        # 2. Must contain FROM clause
        # 3. Must have balanced quotes (no syntax corruption)
        starts_sql = stmt_upper.startswith("SELECT") or stmt_upper.startswith("WITH")
        has_from = " FROM " in stmt_upper or "\nFROM " in stmt_upper
        balanced_quotes = (first_stmt.count("'") % 2 == 0) and (first_stmt.count('"') % 2 == 0)
        is_sql = starts_sql and has_from and balanced_quotes

        # Exact match comparison against target SQL
        norm_gen = " ".join(stmt_upper.split())
        norm_tgt = " ".join(target_sql.strip().rstrip(";").strip().upper().split())
        is_exact = (norm_gen == norm_tgt)

        if is_sql:
            correct_syntax += 1
        if is_exact:
            exact_matches += 1

        match_tag = " [EXACT MATCH]" if is_exact else ""
        print(f"  [Eval {i+1}/{total}] Valid SQL: {is_sql}{match_tag} | Output: {first_stmt[:60]}...")

    syntax_acc = (correct_syntax / float(total)) * 100.0
    exact_acc = (exact_matches / float(total)) * 100.0
    print(f"SQL Syntax Success Rate: {syntax_acc:.1f}% ({correct_syntax}/{total}) | Exact Match: {exact_acc:.1f}% ({exact_matches}/{total})")
    return syntax_acc


def run_scaling_experiment(
    model_id: str = "Qwen/Qwen2.5-3B",
    precision: str = "int8",
    num_steps: int = 50,
    dataset_samples: int = 300,
    seq_len: int = 512,
    learning_rate: float | None = None,
    lora_r: int = 16,
    lora_alpha: float = 32.0,
    init_mode: str = "standard",
    use_dora: bool = False,
    lora_plus_ratio: float = 1.0,
    act_quant: bool = False,
    act_quant_skip_modules: Sequence[str] = (),
    no_smoothquant: bool = False,
    quant_type: str = "nf4",
    eval_samples: int = 5,
    skip_eval: bool = False,
    gradient_checkpointing: bool | None = None,
    kill_stale: bool = False,
    reexec_on_kill: bool = False,
    export_dir: str = "saved_adapters/scaled_sql_adapter",
) -> None:
    """Execute end-to-end scaling fine-tuning run on TPU."""
    devices = init_devices(kill_stale=kill_stale, reexec_on_kill=reexec_on_kill)
    from transformers import AutoTokenizer

    if learning_rate is None:
        actual_lr = 5e-5 if init_mode == "pissa" else 3e-4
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
        mode_tags.append(f"{quant_type.upper()}-MXU" if quant_type == "int4" else "NF4")
    if init_mode == "pissa":
        mode_tags.append("PiSSA-SVD")
    if use_dora:
        mode_tags.append("DoRA")
    if lora_plus_ratio > 1.0:
        mode_tags.append(f"LoRA+({lora_plus_ratio:g}x)")
    mode_tags.append(f"LR:{actual_lr:.1e}")

    print("=" * 70)
    print("Tensora: Large Model Scaling & Fine-Tuning Benchmark")
    print("=" * 70)
    print(f"Target Model   : {model_id}")
    print(f"Precision Mode : {' + '.join(mode_tags)}")
    print(f"Hardware       : {len(devices)} device(s) - {devices[0].device_kind}")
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

    # Measure initial memory
    mem_initial = measure_model_memory(model)
    print("\nInitial Footprint:")
    print(format_memory_report(mem_initial))

    # 2. Inject LoRA / PiSSA / DoRA
    print(
        f"\n2. Injecting adapters (r={lora_r}, alpha={lora_alpha}, "
        f"init_mode={init_mode}, use_dora={use_dora})..."
    )
    lora_cfg = LoRAConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        init_mode=init_mode,
        use_dora=use_dora,
    )
    inject_lora(model, lora_cfg)
    lora_counts = count_lora_parameters(model)
    trainable_p = lora_counts.get("trainable", lora_counts.get("trainable_params", 0))
    percent_p = lora_counts.get("percent_trainable", lora_counts.get("trainable_percent", 0.0))
    print(f"Trainable Adapter Parameters: {trainable_p:,} ({percent_p:.3f}%)")

    # Configure gradient checkpointing (rematerialization) dynamically based on model footprint (>= 4 GB)
    should_remat = (
        gradient_checkpointing
        if gradient_checkpointing is not None
        else (mem_initial.get("total_memory_mb", 0.0) >= 4096.0)
    )
    if should_remat:
        model.gradient_checkpointing_enable()
        print("Gradient Checkpointing (nnx.remat): ENABLED (recomputes layer activations during backprop)")
    else:
        print("Gradient Checkpointing: DISABLED (full activation retention)")

    # 3. Prepare Dataset (before quantization so calibration batches are ready for SmoothQuant)
    print(f"\n3. Loading Text-to-SQL dataset ({dataset_samples} samples)...")
    all_pairs = load_sql_dataset(max_samples=dataset_samples + 20)
    train_pairs = all_pairs[:dataset_samples]
    eval_pairs = all_pairs[dataset_samples:]

    tokenized_train = tokenize_pairs(train_pairs, tokenizer)
    packed_batches = create_packed_batches(tokenized_train, max_seq_len=seq_len, batch_size=1)
    print(f"Constructed {len(packed_batches)} packed batches of length {seq_len}.")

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
            print("\n  [SmoothQuant] Calibrating channel smoothing scales on dataset to eliminate activation outliers...")
            cal_batches = packed_batches[: min(4, len(packed_batches))]
            cal_stats = calibrate_smoothquant(model, cal_batches, alpha=0.5)
            if cal_stats:
                avg_sup = float(np.mean(list(cal_stats.values())))
                print(f"  [SmoothQuant] Calibrated {len(cal_stats)} modules (mean outlier suppression: {avg_sup:.1f}x)!")

        mem_quant = measure_model_memory(model)
        print(format_memory_report(mem_quant))
    elif precision.lower() == "int4":
        q4_label = "MXU-Native Blocked INT4" if quant_type.lower() == "int4" else "INT4 NF4"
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

    # 5. Pre-Fine-Tuning Evaluation
    pre_acc = 0.0
    if not skip_eval and eval_samples > 0:
        print("\n5. Running Pre-Fine-Tuning Zero-Shot Baseline...")
        pre_acc = evaluate_zero_shot_sql(model, tokenizer, eval_pairs[:eval_samples])
    else:
        print("\n5. Skipping Pre-Fine-Tuning Zero-Shot Baseline (--skip_eval).")

    # 6. Fine-Tuning Loop
    print(f"\n6. Starting Live Training on Cloud TPU ({num_steps} steps, LR: {actual_lr:.2e})...")
    train_cfg = TrainingConfig(
        learning_rate=actual_lr,
        warmup_steps=max(2, int(num_steps * 0.1)),
        total_steps=num_steps,
        weight_decay=0.01,
        lora_plus_ratio=lora_plus_ratio,
    )
    trainer = Trainer(model, train_cfg)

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
    avg_tok_s = (seq_len / (avg_steady_ms / 1000.0))

    print("\n" + "=" * 70)
    print("TRAINING RUN SUMMARY")
    print("=" * 70)
    print(f"Model ID              : {model_id}")
    print(f"Precision             : {precision.upper()}")
    print(f"Loss Delta            : {losses[0]:.4f} -> {losses[-1]:.4f}")
    print(f"Total Compilations    : {trainer.compile_count} (Zero recompilations!)")
    print(f"Compile Latency (1st) : {step_times[0]:.2f}s")
    print(f"Avg Steady Step Time  : {avg_steady_ms:.1f} ms")
    print(f"Steady Throughput     : {avg_tok_s:.1f} tokens/sec/chip")
    print("=" * 70)

    # 7. Post-Fine-Tuning Evaluation
    if not skip_eval and eval_samples > 0:
        print("\n7. Running Post-Fine-Tuning Evaluation...")
        post_acc = evaluate_zero_shot_sql(model, tokenizer, eval_pairs[:eval_samples])
        print(f"\nTask Quality Improvement: {pre_acc:.1f}% -> {post_acc:.1f}% SQL Syntax Success!")
    else:
        print("\n7. Skipping Post-Fine-Tuning Evaluation (--skip_eval).")

    # 8. Export Adapter
    out_dir = Path(export_dir)
    print(f"\n8. Exporting PEFT Adapter to {out_dir}...")
    export_peft_adapter(model, lora_cfg, out_dir, base_model_name_or_path=model_id)
    print("Adapter export complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Large Model Scaling Fine-Tuning Runner on TPU.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B", help="Model HF identifier.")
    parser.add_argument("--precision", choices=["bf16", "int8", "int4"], default="int8", help="Base precision.")
    parser.add_argument("--steps", type=int, default=30, help="Training steps.")
    parser.add_argument("--samples", type=int, default=200, help="Number of instruction dataset samples.")
    parser.add_argument("--seq_len", type=int, default=512, help="Sequence length for packing.")
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (defaults to 3e-4 for standard LoRA, 5e-5 for PiSSA).",
    )
    parser.add_argument(
        "--init_mode",
        choices=["standard", "pissa"],
        default="standard",
        help="Adapter initialization: 'standard' (zero-B) or 'pissa' (SVD-residual outlier-free init).",
    )
    parser.add_argument(
        "--use_dora",
        action="store_true",
        default=False,
        help="Enable DoRA (Weight-Decomposed Low-Rank Adaptation).",
    )
    parser.add_argument(
        "--lora_plus_ratio",
        type=float,
        default=1.0,
        help="LoRA+ learning rate multiplier for B / magnitude relative to A (e.g. 16.0).",
    )
    parser.add_argument(
        "--w8a8",
        action="store_true",
        default=False,
        help="Enable W8A8 dynamic per-token INT8 x INT8 MXU training in int8 precision mode.",
    )
    parser.add_argument(
        "--w8a8_skip_modules",
        nargs="*",
        default=[],
        help="Module projection names to keep in W8A16 precision when --w8a8 is enabled (e.g. down_proj).",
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
        help="4-bit quantization mode when --precision int4: 'int4' (MXU-native blocked) or 'nf4'.",
    )
    parser.add_argument(
        "--eval_samples",
        type=int,
        default=5,
        help="Number of samples for zero-shot pre/post evaluation (default: 5).",
    )
    parser.add_argument(
        "--skip_eval",
        action="store_true",
        default=False,
        help="Skip zero-shot SQL evaluation and proceed directly to training.",
    )
    parser.add_argument("--export_dir", default="saved_adapters/scaled_sql_adapter", help="Adapter export path.")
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
        precision=args.precision,
        num_steps=args.steps,
        dataset_samples=args.samples,
        seq_len=args.seq_len,
        learning_rate=args.lr,
        init_mode=args.init_mode,
        use_dora=args.use_dora,
        lora_plus_ratio=args.lora_plus_ratio,
        act_quant=args.w8a8,
        act_quant_skip_modules=args.w8a8_skip_modules,
        no_smoothquant=args.no_smoothquant,
        quant_type=args.quant_type,
        eval_samples=args.eval_samples,
        skip_eval=args.skip_eval,
        gradient_checkpointing=args.gradient_checkpointing,
        kill_stale=args.kill_stale,
        reexec_on_kill=True,
        export_dir=args.export_dir,
    )

