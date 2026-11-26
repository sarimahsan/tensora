# Tensora — What We Are Building & Where We Are

**Last updated:** 2026-11-25  
**Version:** `v1.0.0` (Ready to tag)  
**Repository:** `TPUTune` (`tensora`)  
**Target Hardware:** Google Cloud TPU (`v5e` / `v6e`, single-chip and multi-chip)

---

## 1. What We Are Building

**Tensora** is a memory-efficient, **compile-once** LoRA/QLoRA fine-tuning engine written in **JAX + Flax NNX** for Cloud TPUs, with **verified Hugging Face / PEFT adapter export**.

The core goal is to make a Cloud TPU fine-tuning run behave with the reliability and ergonomics of a single-GPU run—without 5-minute silent recompilations, mystery OOMs, Orbax-to-Safetensors conversion scripts, or cross-sequence attention leakage.

### Core System Components

1. **Model Engine (`tensora/model/`)**
   - Supports **Llama**, **Qwen2**, and **Qwen3** (including Qwen3 `qk_norm` RMSNorm on Q/K before RoPE and explicit `head_dim`) in [`config.py`](../tensora/model/config.py), [`attention.py`](../tensora/model/attention.py), [`norm.py`](../tensora/model/norm.py), and [`decoder.py`](../tensora/model/decoder.py).
   - Direct Hugging Face `safetensors` loading and exporting via [`loader.py`](../tensora/model/loader.py).
   - Static-shape KV-cached bucketed decoding (`128`, `256`, `512`) so evaluation generation does not recompile per prompt length.

2. **Memory & Quantization Stack**
   - **INT8 + W8A8 Dynamic MXU + SmoothQuant**: Quantizes frozen base projections to `int8` and runs dynamic `INT8 x INT8` matmuls on the TPU MXU, with dataset-calibrated SmoothQuant channel scaling to suppress activation outliers (~44–45% HBM footprint cut).
   - **INT4 / NF4 Weight Compression**: Compresses base weights to 4-bit (`nf4` / `int4`) with blocked/dequantized forward & backward parity (weight compression, not native INT4 systolic compute).
   - **Chunked Cross-Entropy Loss**: Computes cross-entropy in vocabulary chunks (`use_chunked_loss=True`), avoiding materializing the full `[B, S, V]` FP32 logits tensor in HBM.
   - **Gradient Checkpointing (`nnx.remat`)**: Recomputes per-layer activations during backpropagation to keep activation HBM flat.

3. **PEFT / LoRA Adaptation & Verified Export (`tensora/lora/`)**
   - Supports **Standard LoRA**, **PiSSA** (SVD-initialized residual base + rank-`r` `2r x 2r` SVD projection back to unmodified HF base weights on export), **DoRA** (weight-decomposed magnitude/direction adaptation), and **LoRA+** (`lora_plus_ratio` differential learning rates).
   - One-step export to standard Hugging Face PEFT format (`adapter_config.json` + `adapter_model.safetensors`) with optional merge-and-export and CPU PyTorch `peft.PeftModel` cross-framework logit parity verification ([`export.py`](../tensora/lora/export.py)).

4. **Compile-Once Trainer, Packing & Checkpointing (`tensora/train/`, `tensora/data/`)**
   - **Frozen/Trainable State Split**: [`Trainer`](../tensora/train/trainer.py) splits `model` via `nnx.split(model, LoRAParam, ...)` and uses `donate_argnums=(0, 2)` so multi-GB frozen base weights are never copied or returned across XLA JIT boundaries—enabling 7B INT8 fine-tuning on a single 16 GB TPU v5e chip.
   - **Enforced Compile-Once Contract**: Tracks and asserts `<= 1` XLA compilation for `train_step`, `<= 1` for `eval_step`, and `<= 1` per decode bucket.
   - **`lax.scan` Gradient Accumulation**: `--grad-accum-steps` accumulates microbatch gradients sequentially inside a single JIT-compiled `lax.scan`, keeping peak activation HBM equal to 1 microbatch.
   - **Resumable Checkpointing**: [`checkpoint.py`](../tensora/train/checkpoint.py) saves/restores PEFT weights, `step_count`, and Optax `opt_state` (`optimizer_state.safetensors`) for exact mid-run resume.
   - **Leakage-Free Sequence Packing**: [`packer.py`](../tensora/data/packer.py) builds `PackedBatch(input_ids, labels, segment_ids, loss_mask)` with segment-isolated attention masks and per-segment RoPE offsets, plus a startup **Loss-Mask Preview** showing exactly which prompt tokens are masked (`-100`) vs trained. Supports `alpaca`, `sql`, `gsm8k`, and local JSON/JSONL datasets ([`dataset.py`](../tensora/data/dataset.py)).

5. **CLI, Preflight Planning & Diagnostics (`tensora/cli/`)**
   - `python3 -m tensora doctor`: Checks JAX/libtpu versions, stale TPU holder PIDs, `TORCH_DEVICE_BACKEND_AUTOLOAD=0`, disk space, and compilation cache persistence.
   - `python3 -m tensora plan`: Zero-cost preflight simulation of hardware topology, data/model mesh, KV-head divisibility, and per-chip HBM breakdown before spending TPU quota ([`diagnostics.py`](../tensora/cli/diagnostics.py)).
   - `python3 -m tensora train` / `eval`: End-to-end training, evaluation, hardware-aware MFU (e.g., 393 INT8 TOPS vs 197 BF16 TFLOPs on v5e), and dated cost-per-1M-tokens reporting ([`main.py`](../tensora/cli/main.py), [`runner.py`](../tensora/train/runner.py)).

---

## 2. Where We Are Right Now

### Engineering & Fixes Completed
- **7B on 16 GB v5e-1 Unlocked**: Fixed the 7B INT8 OOM by splitting frozen state from `LoRAParam` in `Trainer`.
- **Weak Spots Fixed**:
  - Added **Qwen3** `qk_norm` + `head_dim` support across config, attention, HF loader/exporter, and preflight HBM estimates.
  - Added **`lax.scan` gradient accumulation** (`--grad-accum-steps`) and **resumable optimizer-state checkpointing** (`--save-ckpt-dir`, `--resume-from`).
  - Fixed `PackedBatch` NamedTuple dispatch bug in `Trainer.train_step`, aligned TPU BF16 MXU chunked-vs-dense loss tolerance in `test_packing_equivalence.py`, and fixed PiSSA `pissa_a_init`/`pissa_b_init` buffer aliasing under XLA `donate_argnums` in [`layer.py`](../tensora/lora/layer.py).

### Measured Live Cloud TPU v5e-1 (16 GB HBM) Results
| Model | Precision / Mode | Seq Len | Footprint (HBM) | Steady Step / Throughput | Hardware MFU | Val Loss / Quality |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen/Qwen2.5-3B** | BF16 + LoRA | 512 | 5,887.93 MB | 124.5 ms (~4,112 tok/s/chip) | 9.24% (18.2 BF16 TFLOPs) | Alpaca val: 1.4940 -> 1.4490; SQL: 0% -> 100% |
| **Qwen/Qwen2.5-3B** | INT8 + W8A8-MXU + LoRA | 512 | 3,241.93 MB | 127.8 ms (~4,007 tok/s/chip) | 9.29% (36.5 INT8 TOPS) | Alpaca val: 1.4940 -> 1.4532; SQL: 0% -> 100% |
| **Qwen/Qwen3-4B** | INT8 + W8A8-MXU + SmoothQuant | 512 | 4,337.19 MB | 192.4 ms avg (2,660.6 tok/s/chip) | 14.89% (58.5 / 393 INT8 TOPS) | Alpaca val: **1.8908 -> 1.4853** (PPL 6.62 -> 4.42) |
| **Qwen/Qwen2.5-7B** | INT8 + W8A8-MXU + SmoothQuant (`grad_accum=1`) | 512 | 7,941.99 MB | 185.7–188.7 ms (2,714–2,757 tok/s/chip) | 27.21%–27.64% (106.9–108.6 / 393 INT8 TOPS) | 50-step Alpaca train loss: 0.8554 -> 0.6857; \$0.1209–\$0.1228 / 1M tok |
| **Qwen/Qwen2.5-7B** | INT8 + W8A8-MXU + SmoothQuant (`grad_accum=4`) | 2,048 eff. | 7,941.99 MB | 612.0–613.8 ms (**3,336.8–3,346.6 tok/s/chip**) | **33.45%–33.55%** (131.4–131.8 / 393 INT8 TOPS) | SQL val: **0.4719 -> 0.1809 -> 0.1383** (PPL 1.60 -> 1.15, exact step-5 resume); **\$0.0996 / 1M tok** (\$0.0299 spot) |
| **Qwen/Qwen2.5-7B** | INT8 + W8A8-MXU No-SmoothQuant (`grad_accum=4`) | 2,048 eff. | 7,939.83 MB | 656.8 ms avg (3,118.0 tok/s/chip) | 31.25% (122.8 / 393 INT8 TOPS) | SQL val: 0.4968 -> 0.1558 (PPL 1.64 -> 1.17); \$0.1069 / 1M tok |

All live runs above passed the **Compile-Once Contract (`[PASS]`)**, and **`68/68` pytest tests PASSED** on real **8-chip Cloud TPU v5e-8**.

---

## 3. Release Status & v2 Roadmap

- **`v1.0.0` Ready:** All v1 engineering goals, tests (`68/68`), single-chip scaling benchmarks (`3B` → `4B Qwen3` → `7B` at `33.55%` INT8 MFU and `< $0.10 / 1M` tokens), SmoothQuant ablation, and exact checkpoint resume are verified and documented in [`README.md`](../README.md).
- **`v2.x` Expansion Tracks** (detailed in [`docs/TENSORA_EXPANSION_ROADMAP.md`](TENSORA_EXPANSION_ROADMAP.md) & [`docs/HIGH_ROI_ROADMAP.md`](HIGH_ROI_ROADMAP.md)): Zero-extra-HBM DPO/SimPO/GRPO alignment, TPU v6e-1 & multi-chip pod benchmarks, Pallas TPU Splash Attention, and Gemma 2/3 + MoE support.

