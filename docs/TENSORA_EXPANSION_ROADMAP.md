# Tensora — v2 Expansion Features & Technical Roadmap

**Project:** Tensora (`TPUTune`)  
**Target Hardware:** Google Cloud TPU (`v5e` / `v6e`)  
**Updated:** 2026-11-21

---

## 1. Executive Summary & v1 Baseline

**Tensora** is a memory-efficient, **compile-once** LoRA/QLoRA fine-tuning engine written in JAX and Flax NNX for Google Cloud TPUs, featuring verified Hugging Face PEFT adapter export. The v1 single-chip engine is validated end-to-end on Cloud TPU v5e-1 (16 GB HBM) across `Qwen2.5-3B`, `Qwen3-4B`, and `Qwen2.5-7B` with 67 unit/integration tests, strict compile-once enforcement, INT8 W8A8 MXU + SmoothQuant, chunked cross-entropy loss, `lax.scan` gradient accumulation, and resumable optimizer checkpoints.

| Model (TPU v5e-1, 16 GB) | Precision / Mode | Footprint | Steady Throughput | Hardware MFU | Result |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen/Qwen2.5-3B** | BF16 + LoRA | 5,887.9 MB | ~4,112 tok/s/chip | 9.24% BF16 | SQL: 0% -> 100%; PASS |
| **Qwen/Qwen2.5-3B** | INT8 + W8A8 MXU | 3,241.9 MB | ~4,007 tok/s/chip | 9.29% INT8 | SQL: 0% -> 100%; PASS |
| **Qwen/Qwen3-4B** | INT8 + W8A8 + SmoothQuant | 4,337.2 MB | 2,660.6 tok/s/chip | 14.89% INT8 | Val 1.8908 -> 1.4853 (PPL 4.42) |
| **Qwen/Qwen2.5-7B** | INT8 + W8A8 + SmoothQuant | 7,942.0 MB | 2,714–2,757 tok/s/chip | 27.2%–27.6% INT8 | \$0.1209/1M tok; PASS |

This document outlines the six highest-ROI expansion features to elevate Tensora from a single-chip SFT engine into a full-featured, multi-chip Cloud TPU post-training library.

---

## 2. Expansion 1: Zero-Extra-HBM Post-Training Alignment (DPO / SimPO / GRPO)

Adding preference optimization transforms Tensora from a supervised fine-tuning (SFT) tool into a complete post-training stack (SFT + Alignment) on Cloud TPUs.

- **Zero-Extra-HBM Architecture Fit:** Because `LoRALinear` stores frozen INT8 base weights separately from trainable `lora_a` / `lora_b` adapters, DPO reference-model log-probabilities can be computed by bypassing the LoRA branch with **0 MB of additional model HBM**.
- **Reference-Free SimPO:** Supports Simple Preference Optimization (length-normalized margin objective) with even lower compute overhead when no reference forward pass is desired.
- **GRPO for Reasoning Tasks:** Group Relative Policy Optimization over verifiable reward tasks (e.g., GSM8K math and Text-to-SQL execution accuracy) using Tensora's static-shape bucketed KV-cache decoder.
- **Deliverables:** `PreferenceBatch` packer (chosen/rejected pairs with segment isolation), `DPOTrainer` / `SimPOTrainer` enforcing the compile-once contract, CLI `--objective sft|dpo|simpo`, and unit/parity tests.

---

## 3. Expansion 2: Multi-Chip Pod FSDP Scaling (`ParallelTrainer`)

Scaling beyond a single chip unlocks 14B, 32B, and 70B+ parameter models on Cloud TPU `v5e-4`, `v5e-8`, and `v6e-4`/`v6e-8` pods.

- **Frozen/Trainable Split under FSDP:** Port the `nnx.split(model, LoRAParam, ...)` + `donate_argnums=(0, 2)` pattern from single-chip `Trainer` into [`tensora/parallel/trainer.py`](../tensora/parallel/trainer.py) so multi-GB sharded base weights are never copied across XLA boundaries.
- **Sharded Microbatch Accumulation:** Wire `lax.scan` gradient accumulation (`--grad-accum-steps`) cleanly with JAX `NamedSharding` so effective batch sizes scale linearly without activation HBM spikes.
- **Pod Scaling Benchmarks:** Validate 14B and 32B INT8+W8A8 / BF16 runs on 4-chip and 8-chip TPU slices and publish scaling efficiency (tokens/sec/chip retention and communication overhead).

---

## 4. Expansion 3: Custom Pallas TPU Splash / Flash Attention & INT8 Kernel Tuning

Tensora's current `flash_gqa_attention` uses portable XLA `lax.scan` tiling (`O(S)` memory), which works cleanly across CPU and TPU but leaves MXU/DMA overlap on the table for long-context training (`seq_len >= 2048`).

- **Optional Pallas Backend:** Integrate JAX Pallas TPU Splash/Flash Attention (`use_pallas_attention=True`) for aligned sequence lengths on TPU backends, with automatic fallback to portable tiled scan on CPU or unaligned lengths.
- **Segment-Isolated Packing Support:** Preserve strict zero cross-sequence attention leakage via segment-ID masking inside the Pallas kernel.
- **TPU v6e (Trillium) Tuning:** Tune block sizes and W8A8 sub-tile layouts for TPU v6e's 256×256 MXU tiles and 32 GB HBM bandwidth.

---

## 5. Expansion 4: TPU v6e-1 & SmoothQuant Scientific Convergence Ablations

Proving downstream convergence parity across precisions and TPU generations converts systems benchmarks into rigorous scientific evidence.

- **Precision & SmoothQuant Matrix:** Run controlled ablations on `Qwen/Qwen2.5-7B` (32 GB TPU v6e-1, `--grad-accum-steps 4`) comparing `BF16` vs `INT8 W8A16` vs `INT8 W8A8 (no SmoothQuant)` vs `INT8 W8A8 (+ SmoothQuant)`.
- **Cross-Chip Comparison:** Compare `Qwen/Qwen2.5-3B` and `Qwen/Qwen2.5-7B` across TPU v5e-1 vs TPU v6e-1 on tokens/sec/chip, MFU, \$/1M tokens, held-out perplexity, and SQL/GSM8K accuracy.
- **Documentation Updates:** Publish complete, reproducible tables in [`README.md`](../README.md) and [`docs/TENSORA_OVERVIEW.md`](TENSORA_OVERVIEW.md).

---

## 6. Expansion 5: Broader Model Families (Gemma 2/3 & Mixture-of-Experts)

Tensora currently supports Llama, Qwen2/2.5, and Qwen3 dense architectures. Expanding model coverage increases applicability across modern open-weights ecosystems.

- **Gemma 2 & Gemma 3 Support:** Add attention/final logit softcapping, alternating sliding-window and global attention layers, and GeGLU MLP blocks with direct Hugging Face `safetensors` round-trip.
- **Mixture-of-Experts (`Qwen3-MoE` / `Mixtral`):** Implement top-k sparse routing, TPU-friendly grouped/batched expert matmuls with static capacity shapes (preserving compile-once), and per-expert LoRA adapters.

---

## 7. Expansion 6: Developer Experience, Packaging & CI

Polish repository ergonomics so external engineers and researchers can adopt Tensora in minutes.

- **Starter Config Presets:** Add tested YAML recipes in `configs/` (e.g., `v5e_1_qwen25_7b_int8.yaml`, `v6e_1_qwen25_7b_bf16.yaml`, `v5e_1_qwen3_4b_int8.yaml`).
- **Automated CI:** Add CPU-only `pytest` workflow in `.github/workflows/` to enforce unit test parity, PEFT export schema, and compile-once invariants on every pull request.
- **PyPI Release:** Package and publish `tensora` on PyPI with optional extras (`pip install tensora[tpu,peft]`).

---

## 8. Priority & Effort Matrix

| Priority | Expansion Track | Impact | Effort | Target Hardware |
| :--- | :--- | :--- | :--- | :--- |
| **P1 (Immediate)** | v6e-1 & SmoothQuant Ablations + Docs | High (Proof) | Low | TPU v6e-1 (32 GB) |
| **P2 (High ROI)** | Zero-Extra-HBM DPO / SimPO Alignment | Very High | Medium | TPU v5e-1 / v6e-1 |
| **P3 (High ROI)** | Multi-Chip FSDP `ParallelTrainer` | Very High | Medium | TPU v5e-4/8, v6e-4 |
| **P4 (Perf)** | Pallas TPU Splash/Flash Attention | High (2K+ seq) | Medium-High | TPU v5e / v6e |
| **P5 (Breadth)** | Gemma 2/3 & MoE Model Families | Medium-High | Medium-High | TPU v5e / v6e |
| **P6 (Polish)** | YAML Presets, GitHub CI & PyPI | Medium | Low | CPU CI / All |
