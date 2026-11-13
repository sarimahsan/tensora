"""Thin CLI wrapper for `tensora.train.runner.run_scaling_experiment`.

Allows direct invocation via `python bench/run_scaling_finetune.py ...` while keeping
all core training and evaluation logic inside the installable `tensora` package.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure repository root is on sys.path when invoked as a script from repo checkout
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tensora.runtime import apply_jax_compat_shims, disable_torch_tpu

disable_torch_tpu()
apply_jax_compat_shims()

from tensora.eval.generation import evaluate_generation, evaluate_zero_shot_sql  # noqa: E402,F401
from tensora.train.runner import run_scaling_experiment  # noqa: E402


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
    parser.add_argument(
        "--cache_dir",
        default=None,
        help="Persistent JAX compilation cache directory (e.g. gs://... or Drive path).",
    )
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
