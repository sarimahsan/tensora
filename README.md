# tensora

**A memory-efficient, recompile-free LoRA/QLoRA fine-tuning engine for TPU, with GPU-compatible adapter export.**

> A JAX-native LoRA/QLoRA trainer for TPU that avoids recompilation, fits larger models in less HBM, and exports adapters in standard PEFT format so they run on GPU inference stacks.

See [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) for the full project roadmap, architecture decisions, and evaluation plan.

## Repository Layout

```text
tensora/
  runtime.py      # TPU device initialization, stale-lock detection, torch_tpu blocker
  model/          # Decoder, RoPE, attention, weight loader
  lora/           # LoRA modules, injection, merge, PEFT export/import
  quant/          # INT8/INT4 quantization, dequant matmul, Pallas kernels
  data/           # Tokenization, templating, packing, batching
  train/          # Train step, optimizer, schedules, remat, checkpointing
  parallel/       # Mesh and sharding utilities
  eval/           # Task evals, generation, parity tests
  cli/            # tensora command-line interface
configs/          # Per-chip and per-model YAML configurations
notebooks/        # Colab/Kaggle runnable notebooks
tests/            # Unit, parity, and compile-count tests
bench/            # Baseline runners, profiling, plotting scripts
docs/             # Project plan, literature survey, and design docs
results/          # Raw benchmark logs and baseline outputs
```

## Troubleshooting: `ABORTED: The TPU is already in use by process with pid ...`

On Google Cloud TPU (Colab, Kaggle, and Cloud TPU VMs), `libtpu.so` enforces an exclusive single-process hardware lock on `/dev/accel0` (TPU v4) or `/dev/vfio/0` (TPU v5e / v6e). Only one OS process can bind to the TPU at a time.

Common causes of `TPU is already in use`:
1. **Spawning `!python` from inside an active notebook**: If a Jupyter/Colab notebook cell already imported `jax` or `torch`, the notebook's `ipykernel` process holds `/dev/vfio/0`. Any `!python` child subprocess will fail to acquire the lock.
2. **Colab's `torch_tpu` autoloader**: Importing `torch` (or `transformers`, which imports `torch`) on a Colab TPU runtime triggers the `torch_tpu` PJRT plugin to grab `libtpu.so` before JAX initializes.
3. **Stale background processes**: A previous interrupted command left a lingering worker holding `/dev/vfio/0`.

### How `tensora` Prevents and Resolves This

- **Lazy Backend Init & `torch_tpu` Blocker**: Simply importing `tensora` never imports `jax` or `torch`, and pre-emptively blocks `torch_tpu` / `torch_xla` from stealing `libtpu.so`. Always import `tensora` (or call `tensora.init_devices()`) *before* importing `transformers` or `torch`.
- **Safe Device Initialization (`tensora.init_devices`)**:
  ```python
  from tensora import init_devices, TPUBusyError

  # Raises a detailed TPUBusyError listing holder PIDs and process names,
  # or pass kill_stale=True to terminate stale non-kernel holders:
  devices = init_devices(kill_stale=False)
  ```
- **CLI `--kill-stale` Auto Re-Exec**:
  When running CLI scripts from a terminal, pass `--kill-stale` to automatically terminate stale background TPU holders (excluding your current process, parent shell, and live `ipykernel` sessions) and `os.execv` into a fresh process:
  ```bash
  python bench/run_scaling_finetune.py --model Qwen/Qwen2.5-7B --precision int8 --steps 30 --kill-stale
  ```
- **In-Notebook Execution**:
  If you are inside a Colab/Kaggle notebook where the kernel already owns the TPU, either **Restart session** (`Runtime -> Restart session`) before running `!python`, or call `run_scaling_experiment(...)` directly in Python inside the notebook cell.


