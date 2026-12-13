# Changelog

All notable changes to **Tensora** are documented in this file.

## [1.0.0] — 2026-12-05

### Added
- **Model Engine (`tensora/model/`)**: Dynamic Hugging Face `config.json` & lazy streaming `safetensors` loader supporting **Llama 2/3/3.1/3.2**, **Qwen2/2.5**, **Qwen3** (`qk_norm` + explicit `head_dim`), and **Mistral** dense decoders, with segment-isolated Flash GQA attention, `jax.lax.scan` layer scanning for multi-chip compilation, and static-shape KV-cached bucketed decoding (`128`, `256`, `512`).
- **Quantization & Memory Stack (`tensora/quant/`, `tensora/train/`)**:
  - Native **INT8 + W8A8 Dynamic MXU** quantization with dataset-calibrated **SmoothQuant** outlier suppression (`3.3×–4.5×` outlier cut).
  - **INT4 / NF4** group-wise weight compression with fused dequantization (`64.9%` HBM reduction).
  - **Chunked Cross-Entropy Loss** (`use_chunked_loss=True`) avoiding full `[B, S, V]` FP32 logit allocation, plus `nnx.remat` gradient checkpointing.
- **PEFT & Verified Export (`tensora/lora/`)**:
  - **Standard LoRA**, **PiSSA** (SVD-initialized residual + `2r → r` export projection), **DoRA**, and **LoRA+** differential learning rates.
  - One-step export to Hugging Face PEFT format (`adapter_config.json`, `adapter_model.safetensors`, tokenizer files, and auto-generated HF `README.md` model card), optional `--merge` to BF16 `model.safetensors`, and automated PyTorch CPU `peft.PeftModel` logit parity verification (`--verify`).
- **Compile-Once Trainer & Checkpointing (`tensora/train/`)**:
  - Frozen/trainable state split (`nnx.split(model, LoRAParam, ...)` + `donate_argnums=(0, 2)`) enabling `Qwen/Qwen2.5-7B` INT8 fine-tuning on a single 16 GB TPU v5e-1 at **`33.55%` INT8 MFU (`3,346.6 tok/s/chip`, `$0.0996 / 1M` tokens)**.
  - **`lax.scan` microbatch gradient accumulation** (`--grad-accum-steps`) with single-microbatch peak activation HBM and strict `1/1` compile count.
  - **Resumable checkpoints** (`--save-ckpt-dir`, `--resume-from` with automatic latest `step_*` resolution) persisting LoRA weights and full Optax AdamW state.
- **Multi-Chip Parallelism (`tensora/parallel/`)**:
  - 1D `"data"` mesh `ParallelTrainer` supporting `jax.pmap` Data Parallelism (`--strategy replicated`, up to **`36,664.7 tok/s` peak** on `Qwen2.5-3B` across 8× TPU v5e-8) and GSPMD FSDP (`--strategy fsdp`, BF16 & INT8 `qweight`), with `jax.lax.scan` layer scanning, per-layer activation sharding constraints, explicit `out_shardings`, and `jax.set_mesh(mesh)`.
  - Verified live on **8-chip Cloud TPU v5e-8**: `Qwen2.5-7B` BF16 FSDP (`7,557 tok/s`, `18.89%` BF16 MFU, SQL val `0.4108 -> 0.0790`, `PPL 1.08`, `[PASS]`) and `Qwen2.5-7B` INT8 W8A8 FSDP (`7,347 tok/s`, `973 MB/chip`, SQL val `0.4375 -> 0.0814`, `PPL 1.08`, `[PASS]`).
  - All `68/68` unit & integration tests verified passing on real 8-chip Cloud TPU v5e-8.
- **CLI, Guardrails & Documentation (`tensora/cli/`, `documentation/`)**:
  - `tensora doctor`, `tensora plan` (zero-cost per-chip HBM & mesh preflight), `tensora train`, `tensora eval`, and `tensora export`, plus startup **Loss-Mask Preview** and hardware-aware MFU & dated \$/1M-token cost reporting.
  - Self-contained responsive documentation website (`documentation/`), 3D brand assets (`assets/`), and Apache-2.0 `LICENSE`.
