<p align="center">
  <img src="assets/tensora_banner.jpg" alt="Tensora - Compile-Once LoRA/QLoRA Engine for Cloud TPU" width="100%"/>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+"/></a>
  <a href="https://github.com/jax-ml/jax"><img src="https://img.shields.io/badge/JAX%20%2F%20Flax%20NNX-Cloud%20TPU-0284C7" alt="JAX / Flax NNX"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-22C55E" alt="Apache-2.0 License"/></a>
  <img src="https://img.shields.io/badge/tests-68%2F68%20passing%20on%20TPU%20v5e--8-16A34A" alt="68/68 Tests Passing"/>
</p>

<p align="center">
  <a href="https://sarimahsan.github.io/tensora/documentation/"><strong>Documentation</strong></a> &middot;
  <a href="#measured-cloud-tpu-v5e-results-v100"><strong>Benchmarks</strong></a> &middot;
  <a href="#architecture-overview"><strong>Architecture</strong></a> &middot;
  <a href="CHANGELOG.md"><strong>Changelog</strong></a> &middot;
  <a href="docs/TENSORA_EXPANSION_ROADMAP.md"><strong>Roadmap</strong></a>
</p>

# Tensora

**A memory-efficient, compile-once LoRA/QLoRA fine-tuning engine for Cloud TPU, with verified GPU/PEFT-compatible adapter export.**

> **Tensora is built for engineers and researchers who want a Cloud TPU run to behave with the reliability and ergonomics of a GPU run:** one command takes a Hugging Face model and dataset to a verified Hugging Face adapter without conversion scripts, compiles once and asserts it, validates mesh and memory headroom before spending quota, and reports tokens/sec/chip, hardware MFU, and dollar cost per run so regressions are never silent.

*For an in-depth architectural guide, empirical benchmarks, and engineering constraints, see [`docs/TENSORA_OVERVIEW.md`](docs/TENSORA_OVERVIEW.md).*

---

## Architecture Overview

```mermaid
flowchart LR
    A["Hugging Face Hub<br/>(Llama / Qwen2.5 / Qwen3)"] --> B["Lazy Streaming Loader<br/>(1 tensor at a time)"]
    B --> C["Quantized Base<br/>INT8 W8A8+SQ / NF4 / BF16"]
    C --> D["PEFT Injection<br/>LoRA / PiSSA / DoRA / LoRA+"]
    D --> E["Compile-Once Trainer<br/>nnx.split + lax.scan + Chunked CE"]
    E --> F["Verified HF PEFT Export<br/>adapter_model.safetensors + Tokenizer + Card"]
    F --> G["GPU / vLLM / PyTorch<br/>(0.9999+ Cosine Audit)"]
```

---

## How Tensora Compares to Google Tunix & MaxText

**Tunix** is a modular JAX post-training framework (SFT, DPO, GRPO, distillation) and **MaxText** is a pod-scale pretraining stack — both are broader and more mature than Tensora. **Tensora** aims to complement them the way **Unsloth** complements TRL on GPUs: a narrow, turnkey **1-to-8 chip Cloud TPU LoRA/QLoRA engine** with checkable systems contracts out of the box. The table below reflects what each tool provides *by default*; much of it can be built on top of Tunix or MaxText with extra wiring.

| Capability | **Tensora** | Google Tunix + Qwix | MaxText |
| :--- | :--- | :--- | :--- |
| **Primary Focus** | Turnkey 1–8 chip Cloud TPU LoRA/QLoRA CLI | Modular JAX post-training framework (SFT/DPO/GRPO) | Pod-scale pretraining (64–1024+ chips) |
| **Training Methods** | SFT (LoRA / QLoRA / PiSSA / DoRA / LoRA+) | **SFT, DPO, GRPO, distillation** | **Full pretraining & fine-tuning** |
| **Scale** | 1–8 chips, single host | Multi-host | **Pod scale (64–1024+ chips)** |
| **HF Model → HF PEFT Adapter** | **1 command**, no conversion scripts (`safetensors` + tokenizer + card) | User-assembled export pipeline | Orbax checkpoints + conversion scripts |
| **Compile-Once Contract** | **Built-in assertion** (`<=1` train, eval, decode bucket) | Not built in by default | Not built in by default |
| **Preflight HBM/Mesh Estimate** | **`tensora plan` + `tensora doctor`** before download | Not built in by default | Not built in by default |
| **Cross-Framework Parity Audit** | **Automated PyTorch `peft.PeftModel` logit check (`--verify`)** | Not built in by default | Not built in by default |
| **Loss-Mask Preview** | **Startup preview** of `-100` masked vs trained tokens | Not built in by default | Not built in by default |

---

## Why Tensora?

Existing TPU frameworks often struggle with 3–8 minute first-step XLA compilation spikes, silent shape-change recompilations, mismatched sharding specifications, complex multi-step conversion scripts for Orbax-to-safetensors, and subtle cross-sequence attention leakage.

Tensora addresses these pain points with checkable guarantees:

1. **Enforced Compile-Once Contract**: Asserts $\le 1$ XLA compilation across `train_step`, $\le 1$ compilation for validation loss/perplexity, and $\le 1$ compilation per static decode bucket `(128, 256, 512)`.
2. **Transparent Compilation Cache**: Automatic cache status reporting (`HIT` vs `MISS`) with persistent storage path recommendations (e.g. mounted Google Drive or Cloud Storage buckets on Colab/Kaggle).
3. **Verified HF/PEFT Round-Trip Export**: Auto-captures rank, alpha, and target modules into `adapter_config.json`, writes standard `adapter_model.safetensors`, and audits logit parity on CPU PyTorch (`peft.PeftModel`) before concluding (`Cosine Similarity: 0.9999+`, `Top-1 Agreement: >96%`).
4. **Preflight Plan (`tensora plan`)**: Checks hardware topology, derives a valid data/model mesh, verifies KV-head divisibility, and predicts per-chip HBM usage (frozen base weights, optimizer states, activations with/without rematerialization, and chunked cross-entropy savings) before any weights are downloaded.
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

### 2. PEFT & Quantization Algorithm Matrix (`Qwen/Qwen2.5-3B`, SQL, TPU v5e-1)

| Algorithm / Precision | Model Footprint | Steady Throughput | Held-Out SQL Val Loss (PPL) | Notes / Audit |
| :--- | :--- | :--- | :--- | :--- |
| **INT4 NF4 QLoRA** | **2,113.8 MB (-64.9%)** | 28.8 tok/s/chip *(VPU LUT)* | `0.6729 → 0.0853` (`1.96 → 1.09`) | BF16 reload eval: `5/5` Exact SQL; proves INT8 MXU is ~139× faster than NF4 codebook gather on TPU v5e |
| **PiSSA + DoRA + LoRA+ (`16×`) + INT8 W8A8 + SQ** | **3,361.7 MB (-43.5%)** | ~3,300 tok/s typ. (`2,490` avg) | **`0.5060 → 0.0281` (`1.66 → 1.03`)** | Fastest convergence in 10 steps; PEFT cosine sim `0.999855` |

### 3. SmoothQuant Ablation (`Qwen/Qwen2.5-7B`, SQL, `grad_accum=4`, TPU v5e-1)

| Variant | Step-0 Val Loss (PPL) | Step-5 Val Loss (PPL) | Avg Steady Throughput | Hardware MFU | Compile-Once |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **INT8 + W8A8 (No SmoothQuant)** | 0.4968 (1.64) | 0.1558 (1.17) | 3,118.0 tok/s/chip | 31.25% | **PASS** (`1/1`) |
| **INT8 + W8A8 + SmoothQuant (`3.4×` outlier cut)** | **0.4719 (1.60)** | 0.1809 → **0.1383** *(step 10)* | **3,336.8–3,346.6 tok/s/chip** | **33.45%–33.55%** | **PASS** (`1/1`) |

### 4. Multi-Chip Distributed Training (8× Cloud TPU v5e-8, 128 GB Total HBM)

Using `ParallelTrainer` (`jax.lax.scan` over decoder layers, `batch=8 × seq_len=512 = 4,096 tok/step`, `sql` / `alpaca` datasets):

| Model | Strategy & Precision | Base Weights / Chip | Steady Throughput (Total / Peak) | Hardware MFU | Held-Out SQL Val Loss (PPL) | Compile-Once |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen/Qwen2.5-7B`** | **8-Chip FSDP** (`BF16`) | **1,815.7 MB** *(fits 16 GB/chip!)* | **7,557.4 tok/s** (`7,793` peak) | **18.89% BF16** (`37.2 TFLOPs`) | **`0.4108 → 0.0790` (`1.51 → 1.08`)** | **PASS** (`1/1`) |
| **`Qwen/Qwen2.5-7B`** | **8-Chip FSDP** (`INT8 W8A8`) | **973.5 MB** (-46.4%) | **7,346.9 tok/s** (`8,038` peak) | 9.21% INT8 (`36.2 TOPS`) | **`0.4375 → 0.0814` (`1.55 → 1.08`)** | **PASS** (`1/1`) |
| **`Qwen/Qwen2.5-3B`** | **8-Chip FSDP** (`INT8 W8A8`) | **405.4 MB** | **10,940.5 tok/s** (`12,449` peak) | 5.86% INT8 (`23.0 TOPS`) | — *(throughput run only)* | **PASS** (`1/1`) |
| **`Qwen/Qwen2.5-3B`** | **8-Chip `pmap` DP** (`INT8 W8A8`) | 3,356.1 MB | `36,664.7 tok/s` **peak step only** (`111.7 ms/step`; steady-state average to be published) | — | **`0.5342 → 0.1996` (`1.71 → 1.22`)** | Fixed (`PmapSharding`) |

> **Key Finding:** On 8-chip TPU v5e-8 FSDP, **INT8 W8A8 matches unquantized BF16 convergence (`PPL 1.08` vs `1.08`, Val Loss `0.0814` vs `0.0790`)** while cutting per-chip base weight HBM nearly in half (`973 MB` vs `1,816 MB`). `pmap` Data Parallelism reached a **`36,600+ tok/s` peak step** on `Qwen2.5-3B` across 8 chips (steady-state numbers will follow in a later release).

---

## Supported Models & Current Limitations

- **Supported Architectures:** Pre-norm GQA + RoPE + SwiGLU dense decoders parsed dynamically from HF `config.json` — **Llama 2/3/3.1/3.2**, **Qwen2/2.5**, **Qwen3** (`qk_norm` + explicit `head_dim`), and **Mistral**.
- **Current v1 Limitations:**
  - **Dense decoders & SFT only in v1** (Gemma 2/3, MoE, and zero-extra-HBM DPO/SimPO/GRPO are scheduled for v2; see [`docs/TENSORA_EXPANSION_ROADMAP.md`](docs/TENSORA_EXPANSION_ROADMAP.md)).
  - **INT4 / NF4** provides weight compression with fused dequant to BF16 (not native INT4 systolic compute); **INT8 W8A8** executes natively on the TPU INT8 MXU.
  - **Attention kernel** uses portable XLA `lax.scan` tiling (`O(S)` memory across CPU & TPU); custom Pallas TPU Splash Attention for `2K–4K+` context lengths is planned for v2.
  - **Multi-chip** supports single-host 1D `"data"` mesh (`--strategy replicated|fsdp`) and passes all `68/68` tests on 8-chip TPU v5e-8; multi-host pod scaling (`v5e-16+`) is planned for v2.

---

## Documentation & Resources

All installation steps, CLI subcommands (`doctor`, `plan`, `train`, `eval`, `export`), Python API examples, and Cloud TPU troubleshooting guides live in the documentation:

| Resource | Description |
| :--- | :--- |
| **[Interactive Documentation Site](https://sarimahsan.github.io/tensora/documentation/)** | Full vLLM/PyTorch-style docs portal (Quickstart, Quantization, PEFT, Multi-Chip FSDP/DP, CLI & Python API Reference, Benchmarks). |
| **[Technical Overview & Architecture](docs/TENSORA_OVERVIEW.md)** | Deep dive into memory accounting, compile-once instrumentation, and TPU MXU quantization design. |
| **[v2 Expansion Roadmap](docs/TENSORA_EXPANSION_ROADMAP.md)** | Planned v2 tracks: Zero-Extra-HBM DPO/SimPO/GRPO, Pallas Splash Attention, Gemma 2/3 & MoE. |
| **[Changelog](CHANGELOG.md)** | Release notes for `v1.0.0`. |

---

## Repository Structure

| Path | Responsibility |
| :--- | :--- |
| `tensora/model/` | Dynamic HF `config.json` & lazy streaming `safetensors` loader, Llama/Qwen2.5/Qwen3 decoder, `jax.lax.scan` layer scanning, Flash GQA, KV-cached decode |
| `tensora/quant/` | Native INT8 W8A8 MXU + SmoothQuant calibration, INT4/NF4 group-wise weight compression, HBM reporting |
| `tensora/lora/` | LoRA, PiSSA, DoRA, LoRA+ adapters, HF PEFT + tokenizer + model card export, BF16 merge & PyTorch parity verifier |
| `tensora/train/` | Compile-once `Trainer` (`nnx.split` + `donate_argnums`), `lax.scan` grad accumulation, Chunked Cross-Entropy, resumable Optax checkpoints |
| `tensora/parallel/` | Multi-chip `ParallelTrainer` (`pmap` Data Parallelism & GSPMD FSDP), INT8/BF16 sharding, mesh derivation |
| `tensora/data/` | Leakage-free first-fit sequence packing, startup loss-mask preview, `alpaca` / `sql` / `gsm8k` / JSONL loaders |
| `tensora/cli/` | `doctor`, `plan`, `train`, `eval`, `export` entrypoints, hardware-aware MFU & dated \$/1M-token cost telemetry |
| `tests/` | 68 unit & integration tests verified passing on 8-chip Cloud TPU v5e-8 |

---

## Author & License

Created and maintained by **[Sarim Ahsan](https://github.com/sarimahsan)**.  
Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) for details.



