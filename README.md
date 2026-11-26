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

## Measured Cloud TPU v5e Results (v1.0.0)

All runs below were measured on a **single Google Cloud TPU v5e-1 chip (16 GB HBM)** with sequence length `512`, LoRA rank `r=16` on all 7 linear projections, and **`[PASS]`** on the Compile-Once Contract (`1/1` train, `1/1` eval). Full `68/68` unit & integration tests also pass on **8-chip Cloud TPU v5e-8**.

### 1. Scaling Across Models (`3B` → `4B Qwen3` → `7B` in 16 GB HBM)

| Model | Precision / Mode | Grad Accum (`tok/step`) | Model Footprint | Steady Throughput | Hardware MFU | Cost / 1M Tokens (On-Demand / Spot) | Validation / Task Result |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen/Qwen2.5-3B`** | BF16 + LoRA | 1 (512) | 5,887.9 MB | ~4,112 tok/s/chip | 9.24% (18.2 BF16 TFLOPs) | — | Alpaca val `1.4940 → 1.4490`; SQL `0% → 100%` |
| **`Qwen/Qwen2.5-3B`** | INT8 + W8A8 MXU | 1 (512) | **3,241.9 MB** (-44.9%) | ~4,007 tok/s/chip | 9.29% (36.5 INT8 TOPS) | — | Alpaca val `1.4940 → 1.4532`; SQL `0% → 100%`; PEFT cosine `0.99993` |
| **`Qwen/Qwen3-4B`** *(qk_norm)* | INT8 + W8A8 + SmoothQuant | 1 (512) | **4,337.2 MB** (-44.0%) | 2,660.6 tok/s/chip | 14.89% (58.5 / 393 INT8 TOPS) | \$0.1253 / \$0.0376 | Alpaca val **`1.8908 → 1.4853`** (PPL `6.62 → 4.42`) |
| **`Qwen/Qwen2.5-7B`** | INT8 + W8A8 + SmoothQuant | 1 (512) | **7,942.0 MB** (-45.6%) | 2,714–2,757 tok/s/chip | 27.21%–27.64% (106.9–108.6 TOPS) | \$0.1209 / \$0.0363 | 50-step Alpaca train loss (3-step) `0.8554 → 0.6857` |
| **`Qwen/Qwen2.5-7B`** | INT8 + W8A8 + SmoothQuant | **4 (2,048)** | **7,942.0 MB** (-45.6%) | **3,346.6 tok/s/chip** | **33.55% (131.8 / 393 INT8 TOPS)** | **\$0.0996 / \$0.0299** | SQL val **`0.4719 → 0.1809 → 0.1383`** (PPL `1.60 → 1.15`, exact step-5 resume) |

### 2. SmoothQuant Ablation (`Qwen/Qwen2.5-7B`, SQL, `grad_accum=4`, TPU v5e-1)

| Variant | Step-0 Val Loss (PPL) | Step-5 Val Loss (PPL) | Avg Steady Throughput | Hardware MFU | Compile-Once |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **INT8 + W8A8 (No SmoothQuant)** | 0.4968 (1.64) | 0.1558 (1.17) | 3,118.0 tok/s/chip | 31.25% | **PASS** (`1/1`) |
| **INT8 + W8A8 + SmoothQuant (`3.4×` outlier cut)** | **0.4719 (1.60)** | 0.1809 → **0.1383** *(step 10)* | **3,336.8–3,346.6 tok/s/chip** | **33.45%–33.55%** | **PASS** (`1/1`) |

---

## Supported Models & Current Limitations

- **Supported Architectures:** Pre-norm GQA + RoPE + SwiGLU dense decoders parsed dynamically from HF `config.json` — **Llama 2/3/3.1/3.2**, **Qwen2/2.5**, **Qwen3** (`qk_norm` + explicit `head_dim`), and **Mistral**.
- **Current v1 Limitations:**
  - **Dense decoders & SFT only in v1** (Gemma 2/3, MoE, and zero-extra-HBM DPO/SimPO/GRPO are scheduled for v2; see [`docs/TENSORA_EXPANSION_ROADMAP.md`](docs/TENSORA_EXPANSION_ROADMAP.md)).
  - **INT4 / NF4** provides weight compression with fused dequant to BF16 (not native INT4 systolic compute); **INT8 W8A8** executes natively on the TPU INT8 MXU.
  - **Attention kernel** uses portable XLA `lax.scan` tiling (`O(S)` memory across CPU & TPU); custom Pallas TPU Splash Attention for `2K–4K+` context lengths is planned for v2.
  - **Multi-chip** supports single-host 1D `"data"` mesh (`--strategy replicated|fsdp`) and passes all `68/68` tests on 8-chip TPU v5e-8; multi-host pod scaling (`v5e-16+`) is planned for v2.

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

### 2. Fine-Tuning with Grad Accumulation, Resumable Checkpoints & Verified PEFT Export
Run fine-tuning on Cloud TPU with automated loss-mask preview, `lax.scan` microbatch gradient accumulation, resumable optimizer checkpoints, compilation contract reporting, and round-trip verification:
```bash
python3 -m tensora train \
    --model Qwen/Qwen2.5-7B \
    --dataset sql \
    --precision int8 \
    --w8a8 \
    --grad-accum-steps 4 \
    --steps 10 \
    --eval-samples 0 \
    --save-ckpt-dir checkpoints/qwen7b \
    --verify \
    --kill-stale

# Resume deterministically from the latest saved step (restores LoRA + AdamW state)
python3 -m tensora train \
    --model Qwen/Qwen2.5-7B \
    --dataset sql \
    --precision int8 \
    --w8a8 \
    --grad-accum-steps 4 \
    --steps 10 \
    --resume-from checkpoints/qwen7b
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


