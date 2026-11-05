# tputune

**A memory-efficient, recompile-free LoRA/QLoRA fine-tuning engine for TPU, with GPU-compatible adapter export.**

> A JAX-native LoRA/QLoRA trainer for TPU that avoids recompilation, fits larger models in less HBM, and exports adapters in standard PEFT format so they run on GPU inference stacks.

See [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) for the full project roadmap, architecture decisions, and evaluation plan.

## Repository Layout

```text
tputune/
  model/          # Decoder, RoPE, attention, weight loader
  lora/           # LoRA modules, injection, merge, PEFT export/import
  quant/          # INT8/INT4 quantization, dequant matmul, Pallas kernels
  data/           # Tokenization, templating, packing, batching
  train/          # Train step, optimizer, schedules, remat, checkpointing
  parallel/       # Mesh and sharding utilities
  eval/           # Task evals, generation, parity tests
  cli/            # tputune command-line interface
configs/          # Per-chip and per-model YAML configurations
notebooks/        # Colab/Kaggle runnable notebooks
tests/            # Unit, parity, and compile-count tests
bench/            # Baseline runners, profiling, plotting scripts
docs/             # Project plan, literature survey, and design docs
results/          # Raw benchmark logs and baseline outputs
```

