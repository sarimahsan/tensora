# Tensora High-ROI Engineering Roadmap

This document tracks the core engineering gaps resolved and the highest-ROI milestones to elevate **Tensora** from a validated TPU fine-tuning engine to a broad, benchmark-backed open-source TPU library.

---

## 1. Weak Spots Resolved

1. **Frozen/Trainable XLA State Separation (`tensora/train/trainer.py`)**
   - Split `model` via `nnx.split(model, LoRAParam, ...)` into trainable `lora_state` and read-only `frozen_state`, with `donate_argnums=(0, 2)` on `lora_params` and `opt_state`.
   - Eliminates full-model parameter output allocation under `@nnx.jit`, enabling **Qwen2.5-7B (7.6B params)** in **INT8 W8A8 MXU + SmoothQuant** to train cleanly inside **16 GB TPU v5e-1** HBM (`7.94 GB` footprint, **2,714–2,757 tok/s/chip**, **27.2–27.6% INT8 MFU**).

2. **Microbatch Gradient Accumulation via `jax.lax.scan` (`tensora/train/trainer.py`, `tensora/train/runner.py`, `tensora/cli/main.py`)**
   - Wired `grad_accum_steps > 1` (`--grad-accum-steps`) using `jax.lax.scan` over stacked microbatches.
   - Enables large effective batch sizes on memory-constrained single chips (`16 GB` v5e-1) with single-microbatch peak activation HBM and a strict `1/1` compile count, smoothing `batch_size=1` gradient noise.

3. **Qwen3 Architecture Support (`tensora/model/norm.py`, `tensora/model/config.py`, `tensora/model/attention.py`, `tensora/model/loader.py`)**
   - Added per-head QK-RMSNorm (`q_norm` / `k_norm`) and explicit `head_dim` support across model config parsing, attention forward/KV-decode, `safetensors` loading/export, and `tensora plan`.
   - Expands support beyond Llama / Qwen2.5 to the full **Qwen3** dense lineup (`Qwen3-0.6B` through `Qwen3-14B`).

4. **Full Resumable Checkpoints (`tensora/train/checkpoint.py`, `tensora/train/runner.py`, `tensora/cli/main.py`)**
   - Added `save_trainer_checkpoint` / `load_trainer_checkpoint` (`--save-ckpt-dir`, `--resume-from`) persisting both PEFT LoRA weights and AdamW `opt_state` (`optimizer_state.safetensors` + `step_count`) so preempted Cloud TPU Spot VM runs resume deterministically.

---

## 2. Highest-ROI Next Additions (Priority Order)

### Priority 1: Live TPU v6e-1 & SmoothQuant Quality Ablation (Immediate)
- **Why**: Tensora already proves throughput and memory (`27.6%` MFU on v5e-1); proving **downstream convergence parity** across precisions turns systems benchmarks into scientific evidence.
- **Experiments** (on 32 GB TPU v6e-1 + `--dataset sql` / `--dataset gsm8k` + `--grad-accum-steps 4`):
  1. `Qwen/Qwen2.5-7B` BF16 vs INT8 W8A16 vs INT8 W8A8 (no SmoothQuant) vs INT8 W8A8 (+ SmoothQuant).
  2. Cross-chip comparison: `Qwen/Qwen2.5-3B` and `Qwen/Qwen2.5-7B` on TPU v5e-1 vs TPU v6e-1.
- **Deliverable**: Publish full comparison tables (tok/s, MFU, \$/1M tokens, pre/post val loss, SQL/math accuracy) in `README.md` and `docs/TENSORA_OVERVIEW.md`.

### Priority 2: Custom Pallas Splash Attention & Sub-Tile INT8 Kernel Tuning
- **Why**: Current `flash_gqa_attention` uses portable XLA `lax.scan` tiling (`O(S)` memory), which avoids HBM blowups but leaves TPU MXU vector/DMA overlap on the table at `seq_len >= 2048`.
- **Addition**: Add an optional JAX Pallas TPU Flash/Splash Attention backend (`use_pallas_attention=True` when running on `tpu` backend with aligned shapes, falling back cleanly to portable tiled scan on CPU/unaligned lengths).

### Priority 3: Post-Training Alignment Objectives (DPO / SimPO / GRPO)
- **Why**: Supporting both SFT and preference optimization (especially reference-free **SimPO** or LoRA-disable **DPO** where the frozen quantized base model *is* the reference model with zero extra HBM!) differentiates Tensora from standard LoRA scripts.
- **Architecture Fit**: Because frozen base weights are stored once in INT8 and `LoRALinear` cleanly separates `base_linear` from `lora_a`/`lora_b`, DPO reference logits can be computed on the exact same quantized base weights with **0 MB** extra model memory!

### Priority 4: Multi-Chip Pod FSDP Validation (`v5e-4` / `v5e-8` / `v6e-4`)
- **Why**: `ParallelTrainer` (`tensora/parallel/trainer.py`) and `shard_model_params` pass simulated multi-device CPU tests, but real-world pod scaling numbers are missing.
- **Addition**: Align `ParallelTrainer` with the same frozen/trainable state split (`donate_argnums`) used in `Trainer`, benchmark 14B/32B scaling across 4–8 chips, and report scaling efficiency (tokens/sec/chip retention).

### Priority 5: Broader Model Families & Packaging Polish
- **Model Families**: Gemma 2 / Gemma 3 (logit softcapping + alternating sliding-window/global attention) and Mixture-of-Experts routing (`Qwen3-MoE` / `Mixtral`).
- **Developer Experience**: Starter YAML presets in `configs/` and CPU-only unit test CI in `.github/workflows/` once live benchmarks are locked in.

