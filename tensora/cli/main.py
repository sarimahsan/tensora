"""Unified command-line interface (`tensora`): `doctor`, `plan`, `train`, `eval`, and `export`."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Sequence

from tensora.runtime import apply_jax_compat_shims, disable_torch_tpu, init_devices

disable_torch_tpu()
apply_jax_compat_shims()


def _load_yaml_config(path: str | Path) -> dict[str, Any]:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def _cmd_doctor(args: argparse.Namespace) -> int:
    from tensora.cli.diagnostics import format_doctor_report, run_doctor

    if args.kill_stale:
        init_devices(kill_stale=True, reexec_on_kill=True, cache_dir=args.cache_dir)
    info = run_doctor(cache_dir=args.cache_dir)
    print(format_doctor_report(info))
    return 0 if info["healthy"] else 1


def _cmd_plan(args: argparse.Namespace) -> int:
    from tensora.cli.diagnostics import estimate_plan, format_plan_report
    from tensora.lora.inject import ALL_LINEAR_MODULES

    targets = args.target_modules if args.target_modules else list(ALL_LINEAR_MODULES)
    plan = estimate_plan(
        args.model,
        precision=args.precision,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        lora_r=args.lora_r,
        target_modules=targets,
        init_mode=args.init_mode,
        use_dora=args.use_dora,
        act_quant=args.w8a8,
        gradient_checkpointing=args.gradient_checkpointing,
        num_devices=args.num_devices,
        device_kind=args.device_kind,
        chip_hbm_gb=args.chip_hbm_gb,
    )
    print(format_plan_report(plan))
    return 1 if plan["status"].startswith("FAIL") else 0


def _cmd_train(args: argparse.Namespace) -> int:
    from tensora.train.runner import run_scaling_experiment

    cfg_overrides: dict[str, Any] = {}
    if args.config:
        cfg_overrides = _load_yaml_config(args.config)

    def _pick(key: str, cli_val: Any, default_val: Any) -> Any:
        if cli_val != default_val:
            return cli_val
        return cfg_overrides.get(key, cli_val)

    run_scaling_experiment(
        model_id=_pick("model", args.model, "Qwen/Qwen2.5-3B"),
        dataset=_pick("dataset", args.dataset, "alpaca"),
        precision=_pick("precision", args.precision, "int8"),
        num_steps=_pick("steps", args.steps, 30),
        dataset_samples=_pick("samples", args.samples, 200),
        seq_len=_pick("seq_len", args.seq_len, 512),
        batch_size=_pick("batch_size", args.batch_size, None),
        grad_accum_steps=_pick("grad_accum_steps", args.grad_accum_steps, 1),
        strategy=_pick("strategy", args.strategy, "auto"),
        learning_rate=_pick("lr", args.lr, None),
        lora_r=_pick("lora_r", args.lora_r, 16),
        lora_alpha=_pick("lora_alpha", args.lora_alpha, 32.0),
        target_modules=_pick("target_modules", args.target_modules, None),
        init_mode=_pick("init_mode", args.init_mode, "standard"),
        use_dora=_pick("use_dora", args.use_dora, False),
        lora_plus_ratio=_pick("lora_plus_ratio", args.lora_plus_ratio, 1.0),
        act_quant=_pick("w8a8", args.w8a8, False),
        act_quant_skip_modules=_pick("w8a8_skip_modules", args.w8a8_skip_modules, []),
        no_smoothquant=_pick("no_smoothquant", args.no_smoothquant, False),
        quant_type=_pick("quant_type", args.quant_type, "nf4"),
        eval_samples=_pick("eval_samples", args.eval_samples, 5),
        eval_task=_pick("eval_task", args.eval_task, "auto"),
        skip_eval=_pick("skip_eval", args.skip_eval, False),
        gradient_checkpointing=_pick("gradient_checkpointing", args.gradient_checkpointing, None),
        kill_stale=args.kill_stale,
        reexec_on_kill=True,
        cache_dir=_pick("cache_dir", args.cache_dir, None),
        export_dir=_pick("export_dir", args.export_dir, "saved_adapters/tensora_adapter"),
        merge_export=_pick("merge", args.merge, False),
        verify_export=_pick("verify", args.verify, False),
        save_ckpt_dir=_pick("save_ckpt_dir", args.save_ckpt_dir, None),
        resume_from=_pick("resume_from", args.resume_from, None),
    )
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    import jax.numpy as jnp
    from transformers import AutoTokenizer

    from tensora.eval.generation import evaluate_generation
    from tensora.data.dataset import load_finetune_dataset, tokenize_pairs
    from tensora.data.packer import create_packed_batches
    from tensora.lora.export import load_peft_adapter
    from tensora.model.loader import load_hf_weights
    from tensora.train.trainer import DEFAULT_DECODE_BUCKETS, Trainer, TrainingConfig

    init_devices(kill_stale=args.kill_stale, reexec_on_kill=True)
    model = load_hf_weights(
        args.model,
        dtype=jnp.bfloat16,
        param_dtype=jnp.bfloat16,
        precision=args.precision,
    )
    if args.adapter:
        load_peft_adapter(model, args.adapter)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    pairs = load_finetune_dataset(args.dataset, max_samples=max(args.eval_samples, 20))
    tokenized = tokenize_pairs(pairs, tokenizer)
    batches = create_packed_batches(tokenized, max_seq_len=args.seq_len, batch_size=1)

    trainer = Trainer(model, TrainingConfig(total_steps=1), decode_buckets=DEFAULT_DECODE_BUCKETS)
    if batches:
        val_stats = trainer.evaluate(batches[: min(4, len(batches))])
        print(
            f"Held-Out Validation Loss: {val_stats['val_loss']:.4f} | Perplexity: {val_stats['perplexity']:.2f}"
        )
    if args.eval_samples > 0:
        evaluate_generation(
            model,
            tokenizer,
            pairs[: args.eval_samples],
            eval_task=args.eval_task,
            trainer=trainer,
        )
    print("\n" + trainer.format_compile_report())
    trainer.verify_compile_contract(strict=True)
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    import jax.numpy as jnp

    from tensora.lora.export import (
        export_merged_safetensors,
        load_peft_adapter,
        verify_peft_roundtrip,
    )
    from tensora.model.config import MODEL_PRESETS
    from tensora.model.decoder import CausalLM
    from tensora.model.loader import load_hf_weights
    from flax import nnx

    init_devices(kill_stale=args.kill_stale, reexec_on_kill=True)
    preset_key = str(args.model).lower()
    if preset_key in MODEL_PRESETS:
        cfg = MODEL_PRESETS[preset_key]
        model = CausalLM(cfg, dtype=jnp.float32, param_dtype=jnp.float32, rngs=nnx.Rngs(0))
    else:
        model = load_hf_weights(
            args.model,
            dtype=jnp.bfloat16,
            param_dtype=jnp.bfloat16,
            precision=args.precision,
        )

    load_peft_adapter(model, args.adapter)

    if args.merge:
        out_dir = Path(args.output_dir) if args.output_dir else (Path(args.adapter) / "merged")
        export_merged_safetensors(
            model,
            out_dir,
            base_model_name_or_path=args.model,
            export_dtype=args.dtype,
        )

    if args.verify or not args.merge:
        res = verify_peft_roundtrip(
            model,
            args.adapter,
            base_model_name_or_path=args.model,
        )
        if not res["passed"]:
            return 1

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tensora",
        description="Tensora: Memory-efficient, compile-once LoRA/QLoRA fine-tuning CLI for Cloud TPU.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. tensora doctor
    p_doc = sub.add_parser("doctor", help="Check Python, JAX/libtpu, TPU locks, disk space, and compilation cache.")
    p_doc.add_argument("--cache-dir", dest="cache_dir", default=None, help="Compilation cache directory.")
    p_doc.add_argument("--kill-stale", dest="kill_stale", action="store_true", help="Kill stale TPU lock holders.")
    p_doc.set_defaults(func=_cmd_doctor)

    # 2. tensora plan
    p_plan = sub.add_parser("plan", help="Estimate per-chip HBM breakdown, derive mesh, and check sharding before compiling.")
    p_plan.add_argument("--model", default="Qwen/Qwen2.5-3B", help="HF model ID, path, or preset ('tiny-qwen2').")
    p_plan.add_argument("--precision", choices=["bf16", "int8", "int4"], default="int8", help="Base weight precision.")
    p_plan.add_argument("--seq-len", dest="seq_len", type=int, default=512, help="Packed sequence length.")
    p_plan.add_argument("--batch-size", dest="batch_size", type=int, default=1, help="Per-step batch size.")
    p_plan.add_argument("--lora-r", dest="lora_r", type=int, default=16, help="LoRA rank.")
    p_plan.add_argument("--target-modules", dest="target_modules", nargs="*", default=None, help="LoRA target modules.")
    p_plan.add_argument("--init-mode", dest="init_mode", choices=["standard", "pissa"], default="standard")
    p_plan.add_argument("--use-dora", dest="use_dora", action="store_true")
    p_plan.add_argument("--w8a8", action="store_true", help="Enable W8A8 dynamic INT8 activation quantization.")
    p_plan.add_argument("--gradient-checkpointing", dest="gradient_checkpointing", action="store_true", default=None)
    p_plan.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    p_plan.add_argument("--num-devices", dest="num_devices", type=int, default=None, help="Simulate device count.")
    p_plan.add_argument("--device-kind", dest="device_kind", default=None, help="Simulate chip kind (e.g. 'TPU v5 lite', 'TPU v6e').")
    p_plan.add_argument("--chip-hbm-gb", dest="chip_hbm_gb", type=float, default=None, help="Override chip HBM capacity in GB.")
    p_plan.set_defaults(func=_cmd_plan)

    # 3. tensora train
    p_train = sub.add_parser("train", help="Run compile-once LoRA/QLoRA fine-tuning on TPU.")
    p_train.add_argument("--config", default=None, help="Optional YAML configuration file.")
    p_train.add_argument("--model", default="Qwen/Qwen2.5-3B", help="Model HF identifier.")
    p_train.add_argument("--dataset", default="alpaca", help="Dataset preset ('alpaca', 'sql', 'gsm8k'), HF repo, or .jsonl path.")
    p_train.add_argument("--precision", choices=["bf16", "int8", "int4"], default="int8")
    p_train.add_argument("--steps", type=int, default=30)
    p_train.add_argument("--samples", type=int, default=200)
    p_train.add_argument("--seq-len", "--seq_len", dest="seq_len", type=int, default=512)
    p_train.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=None, help="Global per-step batch size (defaults to num_devices, e.g. 8 on TPU v5e-8).")
    p_train.add_argument("--grad-accum-steps", "--grad_accum_steps", dest="grad_accum_steps", type=int, default=1, help="Number of microbatches per optimizer step via lax.scan.")
    p_train.add_argument("--strategy", choices=["auto", "replicated", "fsdp"], default="auto", help="Multi-chip parallelism strategy when >1 TPU chip is available.")
    p_train.add_argument("--lr", type=float, default=None)
    p_train.add_argument("--lora-r", "--lora_r", dest="lora_r", type=int, default=16)
    p_train.add_argument("--lora-alpha", "--lora_alpha", dest="lora_alpha", type=float, default=32.0)
    p_train.add_argument("--target-modules", "--target_modules", dest="target_modules", nargs="*", default=None)
    p_train.add_argument("--init-mode", "--init_mode", dest="init_mode", choices=["standard", "pissa"], default="standard")
    p_train.add_argument("--use-dora", "--use_dora", dest="use_dora", action="store_true")
    p_train.add_argument("--lora-plus-ratio", "--lora_plus_ratio", dest="lora_plus_ratio", type=float, default=1.0)
    p_train.add_argument("--w8a8", action="store_true")
    p_train.add_argument("--w8a8-skip-modules", "--w8a8_skip_modules", dest="w8a8_skip_modules", nargs="*", default=[])
    p_train.add_argument("--no-smoothquant", "--no_smoothquant", dest="no_smoothquant", action="store_true")
    p_train.add_argument("--quant-type", "--quant_type", dest="quant_type", choices=["nf4", "int4"], default="nf4")
    p_train.add_argument("--eval-samples", "--eval_samples", dest="eval_samples", type=int, default=5)
    p_train.add_argument("--eval-task", "--eval_task", dest="eval_task", choices=["auto", "general", "sql"], default="auto")
    p_train.add_argument("--skip-eval", "--skip_eval", dest="skip_eval", action="store_true")
    p_train.add_argument("--cache-dir", "--cache_dir", dest="cache_dir", default=None)
    p_train.add_argument("--export-dir", "--export_dir", dest="export_dir", default="saved_adapters/tensora_adapter")
    p_train.add_argument("--save-ckpt-dir", "--save_ckpt_dir", dest="save_ckpt_dir", default=None, help="Directory to save resumable LoRA + Optax checkpoint.")
    p_train.add_argument("--resume-from", "--resume_from", dest="resume_from", default=None, help="Checkpoint step directory to resume LoRA + Optax state from.")
    p_train.add_argument("--merge", action="store_true", help="Also export merged BF16 model.safetensors.")
    p_train.add_argument("--verify", action="store_true", help="Verify exported adapter via HF PEFT CPU round-trip.")
    p_train.add_argument("--gradient-checkpointing", "--gradient_checkpointing", dest="gradient_checkpointing", action="store_true", default=None)
    p_train.add_argument("--no-gradient-checkpointing", "--no_gradient_checkpointing", dest="gradient_checkpointing", action="store_false")
    p_train.add_argument("--kill-stale", dest="kill_stale", action="store_true")
    p_train.set_defaults(func=_cmd_train)

    # 4. tensora eval
    p_eval = sub.add_parser("eval", help="Evaluate validation perplexity and bucketed generation.")
    p_eval.add_argument("--model", default="Qwen/Qwen2.5-3B", help="Base model ID or path.")
    p_eval.add_argument("--adapter", default=None, help="Optional PEFT adapter directory.")
    p_eval.add_argument("--dataset", default="alpaca", help="Dataset preset or path.")
    p_eval.add_argument("--precision", choices=["bf16", "int8", "int4"], default="int8")
    p_eval.add_argument("--seq-len", dest="seq_len", type=int, default=512)
    p_eval.add_argument("--eval-samples", dest="eval_samples", type=int, default=5)
    p_eval.add_argument("--eval-task", dest="eval_task", choices=["auto", "general", "sql"], default="auto")
    p_eval.add_argument("--kill-stale", dest="kill_stale", action="store_true")
    p_eval.set_defaults(func=_cmd_eval)

    # 5. tensora export
    p_exp = sub.add_parser("export", help="Verify an exported PEFT adapter (`--verify`) or merge into BF16 (`--merge`).")
    p_exp.add_argument("--model", required=True, help="Base model HF ID, directory, or preset ('tiny-qwen2').")
    p_exp.add_argument("--adapter", "--adapter-dir", dest="adapter", required=True, help="Path to exported PEFT adapter directory.")
    p_exp.add_argument("--output-dir", dest="output_dir", default=None, help="Output directory for `--merge`.")
    p_exp.add_argument("--precision", choices=["bf16", "int8", "int4"], default="bf16")
    p_exp.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16", help="Merged checkpoint dtype.")
    p_exp.add_argument("--merge", action="store_true", help="Dequantize base, add adapter delta, and write BF16 model.safetensors.")
    p_exp.add_argument("--verify", action="store_true", help="Reload adapter via HF PEFT on CPU and verify logit parity.")
    p_exp.add_argument("--kill-stale", dest="kill_stale", action="store_true")
    p_exp.set_defaults(func=_cmd_export)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

