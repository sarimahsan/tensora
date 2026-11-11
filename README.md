# Tensora

**A memory-efficient, compile-once LoRA/QLoRA fine-tuning engine for Cloud TPU, with verified GPU/PEFT-compatible adapter export.**

> **Tensora is built for engineers and researchers who want a Cloud TPU run to behave with the reliability and ergonomics of a GPU run:** one command takes a Hugging Face model and dataset to a verified Hugging Face adapter without conversion scripts, compiles once and asserts it, validates mesh and memory headroom before spending quota, and reports tokens/sec/chip, hardware MFU, and dollar cost per run so regressions are never silent.

*For an in-depth architectural guide, empirical benchmarks, and engineering constraints, see [`docs/TENSORA_OVERVIEW.md`](docs/TENSORA_OVERVIEW.md).*

---

## Why Tensora?

Existing TPU frameworks often struggle with 3–8 minute first-step XLA compilation spikes, silent shape-change recompilations, mismatched sharding specifications, complex multi-step conversion scripts for Orbax-to-safetensors, and subtle cross-sequence attention leakage.

Tensora addresses these pain points with checkable guarantees:

1. **Enforced Compile-Once Contract**: Asserts $\le 1$ XLA compilation across `train_step`, $\le 1$ compilation for validation loss/perplexity, and $\le 1$ compilation per static decode bucket `(128, 256, 512)`.
2. **Transparent Compilation Cache**: Automatic cache status reporting (`HIT` vs `MISS`) with persistent storage path recommendations (e.g. mounted Google Drive or Cloud Storage buckets on Colab/Kaggle).
3. **Verified HF/PEFT Round-Trip Export**: Auto-captures rank, alpha, and target modules into `adapter_config.json`, writes standard `adapter_model.safetensors`, and audits logit parity on CPU PyTorch (`peft.PeftModel`) before concluding (`Cosine Similarity: 0.9999+`, `Top-1 Agreement: >96%`).
4. **Preflight Plan (`tensora plan`)**: Checks hardware topology, derives a valid data/model mesh, verifies KV-head divisibility, and predicts per-chip HBM usage (frozen base weights, optimizer states, activations with/without rematerialization, and chunked cross-entropy savings) within 1% of measured memory.
5. **Loss-Mask Preview & Leakage-Free Packing**: Zero cross-attention leakage via segment-isolated attention masks and per-segment RoPE offsets, with an instant startup preview of masked prompt tokens (`label = -100`) versus trained target tokens.
6. **Hardware-Aware MFU & Dated Pricing**: Evaluates Model Flops Utilization against the exact numeric path in use (e.g. 393 INT8 TOPS on TPU v5e for W8A8 runs vs 197 BF16 TFLOPs for BF16 runs) alongside list-price cost tracking (`last checked: 2026-11-01`).

---

## Measured Cloud TPU v5e Results

Fine-tuning **`Qwen/Qwen2.5-3B`** on Google Cloud TPU v5e (single chip, 16 GB HBM, sequence length 512):

| Metric | INT8 Base + W8A8 MXU + LoRA (All 7 Linears) | BF16 Base + LoRA (All 7 Linears) |
| :--- | :--- | :--- |
| **Trainable LoRA Parameters** | 29,933,568 (0.960%) | 29,933,568 (0.960%) |
| **Model Footprint in HBM** | **3,241.93 MB** (44.9% memory cut) | 5,887.93 MB |
| **Estimated Peak HBM** | **5,577.3 MB / 16,384 MB (34.0%)** | ~8,220 MB / 16,384 MB |
| **Compile-Once Contract** | **PASS** (1 train, 1 eval, 1 decode bucket) | **PASS** |
| **Step 1 Cold Compile** | 102.1s (MISS, written to cache) | 88.4s |
| **Step 1 Cached Warmup** | **8.05s** (13x faster `HIT`) | 7.9s |
| **Steady Step Time** | 127.8 ms (~4,007 tok/s/chip) | 124.5 ms (~4,112 tok/s/chip) |
| **Achieved Compute** | **36.5 INT8 TOPS** (9.29% MFU) | 18.2 BF16 TFLOPs (9.24% MFU) |
| **Alpaca Validation Loss** | 1.4940 $\rightarrow$ 1.4532 (PPL: 4.45 $\rightarrow$ 4.28) | 1.4940 $\rightarrow$ 1.4490 |
| **Text-to-SQL Syntax Accuracy** | **0.0% $\rightarrow$ 100.0%** (0/10 $\rightarrow$ 10/10) | 0.0% $\rightarrow$ 100.0% |
| **HF/PEFT Parity (Cosine Sim)** | **0.99993** (PyTorch CPU verification) | **0.99998** |

---

## Installation & Prerequisites

Tensora runs on Python $\ge 3.10$ and Flax NNX:

```bash
# Clone the repository
git clone https://github.com/sarimahsan/TPUTune.git
cd TPUTune

# Install Tensora with TPU dependencies
pip install -e . "peft>=0.10.0" datasets psutil
```

### Self-Diagnostic Check
Verify your environment, TPU device locks, JAX runtime, and disk space with:
```bash
python3 -m tensora doctor
```

---

## Quickstart CLI

### 1. Preflight Plan (Zero-Cost HBM & Mesh Simulation)
Simulate memory allocation, LoRA parameter counts, and mesh derivation before compiling or downloading large weights:
```bash
python3 -m tensora plan \
    --model Qwen/Qwen2.5-3B \
    --precision int8 \
    --w8a8 \
    --batch-size 1 \
    --seq-len 512
```

### 2. Fine-Tuning with Verified PEFT Export
Run fine-tuning on Cloud TPU with automated loss-mask preview, compilation contract reporting, and round-trip verification:
```bash
python3 -m tensora train \
    --model Qwen/Qwen2.5-3B \
    --dataset alpaca \
    --precision int8 \
    --w8a8 \
    --steps 30 \
    --eval-samples 5 \
    --verify \
    --kill-stale
```

### 3. Standalone Evaluation
Evaluate held-out validation loss, perplexity, and bucketed zero-shot generation:
```bash
python3 -m tensora eval \
    --model Qwen/Qwen2.5-3B \
    --dataset alpaca \
    --eval-samples 10
```

### 4. Adapter Export & Merge
Export the adapter or write a dequantized, merged BF16 checkpoint compatible with standard Hugging Face / vLLM / Ollama runtimes:
```bash
# Export PEFT adapter + merged BF16 weights
python3 -m tensora export \
    --model Qwen/Qwen2.5-3B \
    --adapter-dir saved_adapters/tensora_adapter \
    --merge \
    --verify
```

---

## Repository Layout

```text
tensora/
  cli/            # CLI commands: doctor, plan, train, eval, export
  data/           # First-fit sequence packer, ChatML/Alpaca/SQL datasets, loss masking
  eval/           # Bucketed static decode, task metrics, PyTorch logit parity verifier
  lora/           # LoRA / DoRA / PiSSA layers, all-linear injection, PEFT export & merge
  model/          # CausalLM decoder, RMSNorm, RoPE with segment resets, HF safetensors loader
  parallel/       # Mesh auto-derivation, sharding annotations, SPMD layouts
  quant/          # INT8/W8A8 with SmoothQuant calibration, INT4 group-wise dequant matmul
  train/          # Compile-once Trainer, Chunked Cross-Entropy loss, MFU & cost accounting
  runtime.py      # TPU device initialization, stale-lock detection, torch_tpu blocker
bench/            # End-to-end benchmark runners and scaling experiments
tests/            # Unit tests for CLI, contracts, layers, and parity verification
```

---

## Troubleshooting: `The TPU is already in use`

On Google Cloud TPU, `libtpu.so` enforces an exclusive single-process hardware lock on `/dev/accel0` or `/dev/vfio/0`.

- **Pass `--kill-stale`**:
  Tensora includes safe stale-process cleanup that automatically detects and clears orphaned background holders:
  ```bash
  python3 -m tensora train --model Qwen/Qwen2.5-3B --kill-stale
  ```
- **Avoid Pre-importing PyTorch**:
  Never import `torch` or `transformers` before initializing JAX on TPU, as PyTorch's `torch_tpu` autoloader will grab `libtpu.so`. Tensora automatically sets `TORCH_DEVICE_BACKEND_AUTOLOAD=0` to protect against this.

---

## License

Apache-2.0. See [LICENSE](LICENSE) for details.


