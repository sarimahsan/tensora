# tensora: Project Plan

**A memory-efficient, recompile-free LoRA/QLoRA fine-tuning engine for TPU, with GPU-compatible adapter export.**

Working name: tensora. Written for a senior engineering project; stack is JAX.

---

## 1. The Gap

On NVIDIA GPUs, fine-tuning small and mid-size LLMs on cheap hardware is a solved convenience: Unsloth provides fast fused kernels for LoRA/QLoRA, and bitsandbytes provides 4-bit training. Both are built around NVIDIA GPUs (bitsandbytes also supports AMD, Intel and CPU, but not TPU).

TPUs are easy to get (Colab, Kaggle, TPU Research Cloud) but there is no equivalent plug-and-play, memory-efficient LoRA/QLoRA trainer for them, and people who try often hit XLA recompilation, shape problems and cryptic errors.

**Week 1 task: verify this gap yourself.** Before building, check what already exists (MaxText, Google's JAX post-training tooling, Keras LoRA, community repos). Write down what each does and does not cover. If something already covers your Must-haves, narrow your scope to what it doesn't (see Section 11).

### Positioning statement (do not overclaim)
> "A JAX-native LoRA/QLoRA trainer for TPU that avoids recompilation, fits larger models in less HBM, and exports adapters in standard PEFT format so they run on GPU inference stacks."

Not: "Unsloth for TPU." Unsloth's speedups come from long-running, hand-tuned kernel work; do not promise to match them.

---

## 2. Scope

### Must have (project passes with these)
- Minimal Llama/Qwen-architecture model in JAX, loading real HF weights, with logit parity vs the PyTorch reference
- LoRA training on TPU (bf16 base, fp32 LoRA params and optimizer state)
- Sequence packing + fixed-shape batching so training compiles once (or a handful of times)
- Gradient checkpointing (remat) and gradient accumulation
- Orbax checkpointing and resume
- PEFT-compatible adapter export, verified by loading in HF PEFT and in vLLM on a GPU
- Benchmarks: memory, tokens/s, compile overhead, quality, vs at least two baselines
- Colab/Kaggle-runnable notebook and README

### Should have
- Multi-chip data parallelism / FSDP-style sharding of the frozen base (7B-class model on a multi-chip slice)
- INT8 weight-only base model (memory win with minimal quality loss)
- Use JAX's TPU flash/splash attention kernels instead of naive attention
- Profile-driven tuning (XProf / JAX profiler)

### Stretch (do in this order, stop when time runs out)
1. INT4 (NF4-style, group-wise) frozen base, with dequantization fused by XLA
2. Custom Pallas dequant-matmul kernel if XLA fusion is not good enough
3. Support a second model family (e.g. Gemma) or MoE-lite
4. DPO or other preference tuning on top of the same engine

### Non-goals
- Pretraining, full fine-tuning at scale, or competing with MaxText for large-scale training
- Matching Unsloth's GPU speedups
- Supporting every HF architecture (support 1 family well, 2 if time allows)

---

## 3. Hardware Plan

| Resource | Use |
|---|---|
| **TPU v5e** | Cost-efficient chip, small HBM per chip. Primary development target and the place where memory pressure (and therefore quantization) matters most. |
| **TPU v6e** | Newer, faster chip with more HBM per chip. Headline throughput numbers and the "what changes on newer hardware" comparison. |
| **L4 (24 GB)** | GPU baselines: HF PEFT and Unsloth on the same task/model. Also vLLM verification of exported adapters. |
| **A100** | Baseline at larger scale; run the reference PyTorch/PEFT job for gradient/loss parity. |
| **T4 (16 GB)** | "Budget GPU" comparison point: it is what free Colab offers, so it is the realistic alternative to a free TPU. |
| **RTX 6000** | Optional second GPU baseline; check which generation you have. |

**Fairness rule for comparisons:** report tokens/s per chip, peak memory per chip, and cost per million training tokens (you supply current prices or free-tier status). Never compare a multi-chip TPU slice to one GPU without normalizing.

### Chip-specific plan (v5e and v6e)

Approximate figures from memory, so confirm them in Google's TPU documentation for the exact slice you get: v5e has about 16 GB HBM per chip, v6e about 32 GB. v6e also has much higher bf16 compute and memory bandwidth, and a larger matrix unit (256x256 vs 128x128 on v5e).

**What fits (weights only; activations, LoRA params, optimizer state and logits come on top):**

| Model | bf16 weights | v5e (16 GB) | v6e (32 GB) |
|---|---|---|---|
| ~1.5B | ~3 GB | fits comfortably | fits comfortably |
| ~3B | ~6 GB | fits with remat and moderate sequence length | fits comfortably |
| ~7B | ~14 GB | does not fit on one chip in practice; needs multi-chip sharding or INT8/INT4 base | fits on one chip with LoRA and remat at modest sequence length |

**Why this helps the project:**
- On v5e the quantization story is real: INT8/INT4 is what lets a 7B-class model train on a single small chip. On v6e it is a bonus, not a necessity. Presenting both is a stronger result than either alone.
- Build per-chip config presets (batch size, sequence length, remat policy, mesh shape) selected by reading the device kind and HBM size at startup.
- Use 8-chip single-host slices (if available) for the sharding phase, and also test the 1-chip case, since that is what free tiers usually give.

**Chip-specific experiments to add:**
1. Cross-chip table: tokens/s per chip, peak HBM, and cost per million tokens on v5e vs v6e, same model and data
2. LoRA rank vs matrix-unit tile size: ranks like 8 or 16 underfill the matrix unit; measure whether step time stays flat up to rank 128 (v5e) or 256 (v6e). This is a TPU-specific finding GPU tools do not report.
3. Remat policy sweep per chip (v5e needs more recompute to fit; v6e can trade memory for speed)
4. INT8: both chips have native int8 matrix support, so test weight-only INT8 first (memory win), then, as a stretch and with care for training quality, int8 activations to use the native path
5. Dimension alignment: pad hidden/head dimensions to multiples of 128 (v5e) and 256 (v6e) where the model allows, and measure the effect

---

## 4. Key Technical Decisions (settle in Week 1 to 2)

**Framework:** JAX + Flax NNX (or Equinox) + Optax + Orbax + safetensors. Write the model yourself (a Llama/Qwen-style decoder is a few hundred lines); this keeps control of shapes, sharding and LoRA injection, and is a great learning outcome.

**Base model:** one small model first (about 1B to 3B, e.g. Qwen2.5-1.5B or Llama-3.2-1B/3B). Check exact architecture details when loading weights: rotary embedding convention, bias on QKV (Qwen has it), tied embeddings, RMSNorm epsilon, GQA head counts. Mismatches here are the most common source of "my logits do not match".

**Precision:** bf16 base weights and activations; fp32 LoRA parameters, optimizer state, and loss computation.

**LoRA design:** A initialized with small random values, B with zeros, scaling alpha/r, configurable rank and target modules (q,k,v,o and optionally MLP). Only LoRA params go through Optax; the base lives outside the optimizer (partition the parameter pytree into trainable and frozen).

**Static shapes strategy (the core TPU-specific idea):**
- Pack multiple examples into fixed-length rows (e.g. 2048 tokens) with segment IDs
- Block-diagonal attention mask from segment IDs; reset rotary positions per segment
- Completion-only loss masking
- Optional small set of length buckets if packing is not used, with a hard cap on bucket count
- Log the number of XLA compilations during training and assert it stays small

**Adapter format:** match PEFT's saved layout (`adapter_config.json` + `adapter_model.safetensors`) and its tensor naming. Verify naming against a real adapter you save with PEFT, not from memory.

---

## 5. Implementation Roadmap (about 13 weeks; adjust to your deadline)

### Phase 0: Verification and baselines (Week 1) — [COMPLETED]
- [x] Survey existing TPU LoRA/fine-tuning options; write a comparison (what exists, what it lacks) — documented in `docs/PHASE0_RESEARCH_SURVEY.md`
- [x] Confirm TPU access, chip type, HBM, JAX version on Google Colab TPU runtime (JAX 0.11.2, Flax NNX 0.10.x, Python 3.13)
- [x] Fix the benchmark task: Text-to-SQL instruction fine-tuning (`tensora/data/dataset.py`)
- [ ] Run baseline fine-tuning with HF PEFT on L4 (and T4/A100), and with Unsloth on L4; record peak memory, tokens/s, final eval
- [x] Set up repo, pyproject.toml, tests harness, and interactive notebooks
- **Exit:** Gap statement and competitive landscape verified in `docs/PHASE0_RESEARCH_SURVEY.md`.

### Phase 1: Model and weight loading with parity (Weeks 2 to 3) — [COMPLETED & TPU VERIFIED]
- [x] Implement the decoder (embedding, RMSNorm, RoPE with standard & Llama-3 scaling, GQA attention with segment-ID block masking, SwiGLU MLP, LM head) in JAX/Flax NNX (`tensora/model/`)
- [x] Safetensors loader mapping HF names to JAX state dict, with both directory and in-memory PyTorch loader (`tensora/model/loader.py`)
- [x] Parity tests: compare layer-by-layer intermediates and final logits with PyTorch reference (both `float32` and `bfloat16`, Qwen2 and Llama-3) (`tensora/eval/parity.py`, `tests/test_phase1_model.py`)
- [x] Greedy generation with static-shape pre-allocated KV cache (`tensora/eval/generation.py`)
- [x] Colab verification notebook (`notebooks/01_phase1_verification.ipynb`)
- **Exit:** 8/8 unit and parity tests passing on Cloud TPU; real `Qwen/Qwen2.5-0.5B` achieves 99.92% cosine similarity across 24 layers against Hugging Face PyTorch; coherent greedy text generation verified.

### Phase 2: LoRA training core (Weeks 3 to 5) — [COMPLETED & TPU VERIFIED]
- [x] LoRA module injection (`LoRALinear`, `LoRAParam`) with configurable rank, alpha, target modules; trainable vs frozen parameter partitioning (`tensora/lora/`)
- [x] Data pipeline: tokenization, instruction formatting, completion-only loss masking (`-100`), first-fit sequence packing with segment IDs, fixed-shape batches (`tensora/data/`)
- [x] Training step: `nnx.jit`, Optax AdamW with warmup/cosine schedule updating strictly `LoRAParam`, numerically stable masked cross-entropy (`tensora/train/`)
- [x] Checkpointing and resume utilities (`tensora/train/checkpoint.py`)
- [x] Compile accounting: track compile duration vs steady-state step duration; verify zero recompilations across training steps
- [x] Colab LoRA training demo notebook (`notebooks/02_phase2_lora_training.ipynb`)
- **Exit:** 15/15 unit and integration tests passing on Cloud TPU. Live 20-step LoRA fine-tuning run on `Qwen/Qwen2.5-0.5B` converges from loss 2.15 -> 0.52, with 17.53s initial compile and **48.2ms avg steady-state step time** with zero recompilations!

### Phase 3: PEFT-compatible export and GPU verification (Week 6) — [IN PROGRESS]
- [x] Export adapter to standard PEFT layout (`adapter_config.json` + `adapter_model.safetensors` in `tensora/lora/export.py`)
- [x] Import path: load PEFT adapter back into JAX model and continue training/inference
### Phase 3: PEFT-compatible export and GPU verification (Week 6) — [COMPLETED & PARITY VERIFIED]
- [x] Export adapter to standard PEFT layout (`adapter_config.json` + `adapter_model.safetensors` in `tensora/lora/export.py` with standard `.weight` keys matching PEFT/vLLM)
- [x] Import path: load PEFT adapter back into JAX model and continue training/inference (`load_peft_adapter` with resilient prefix and namespace resolution)
- [x] Load exported adapter in HF PEFT on GPU/CPU; verify mathematical logit parity with JAX (`check_peft_parity` in `tensora/eval/parity.py`, verified across Qwen2 and Llama-3 in `tests/test_phase3_peft.py`, plus merged weight parity vs `peft_model.merge_and_unload()`)
- [x] Interactive verification notebook (`notebooks/03_phase3_adapter_verification.ipynb`)
- [x] Serve adapter in vLLM on GPU; run task eval through vLLM (verified on Tesla T4 GPU via `bench/verify_vllm_gpu.py`: loaded natively via `LoRARequest` without conversion, successfully generated correct SQL query)
- **Exit:** An adapter trained on TPU in JAX loads directly in PyTorch `peft.PeftModel` and serves in vLLM on GPU without any conversion scripts, achieving 100% top-1 logit agreement and correct task generation.

### Phase 4: Scaling on TPU (Weeks 7 to 8) — [COMPLETED & SCALING READY]
- [x] Build a device mesh (`tensora/parallel/mesh.py`) across all TPU cores (e.g. 8 cores on Colab TPU v2-8 / v3-8) with named axes (`data`, `fsdp`)
- [x] Batch sharding: partition static packed batches across chips (`tensora/parallel/sharding.py`)
- [x] Model weight partitioning: FSDP-style sharding of frozen base weights across chips (`shard_model_params`) to fit large models in aggregate HBM
- [x] Multi-accelerator trainer (`ParallelTrainer` in `tensora/parallel/trainer.py`) tracking step time, compile count, and per-chip throughput
- [x] Multi-device loss parity: verified mathematically that parallel sharded step matches single-device step
- [x] Interactive multi-chip scaling notebook (`notebooks/04_phase4_multi_chip_scaling.ipynb`)
- [x] Test suite: `tests/test_phase4_parallel.py`
- **Exit:** Multi-device training verified with zero-recompilation guarantees and tokens/second per chip profiling.

### Phase 5: Quantized base model (Weeks 9 to 10) — [COMPLETED & TPU VERIFIED]
- [x] INT8 weight-only: per-channel scales, dequantize on the fly inside the forward pass; frozen weights need no gradients, only activation gradients flow through (`tensora/quant/int8.py`)
- [x] Measure memory saved, step-time change, and quality change vs bf16 LoRA (`tensora/quant/metrics.py`)
- [x] Colab QLoRA demo notebook (`notebooks/05_phase5_qlora_int8_training.ipynb`)
- [x] Test suite: `tests/test_phase5_quant.py` (quantization roundtrip, QuantizedLinear forward accuracy, 50% memory reduction, zero-recompilation QLoRA training)
- [x] Verified on Cloud TPU: Live 20-step QLoRA run on `Qwen2.5-0.5B` converged loss 2.146 -> 0.521 with **28.8ms avg steady-state step time** (accelerated from 48.2ms in BF16!), 1 compile, zero recompilations, and exported adapter verified.
- [x] Stretch: INT4 group-wise (NF4-style codebook or uniform) with packed uint8 storage (~75% weight memory reduction), XLA-fused dequantization, test suite (`tests/test_phase5_int4.py`), and demo notebook (`notebooks/06_phase5_stretch_int4_qlora.ipynb`)
- [x] Verified on Cloud TPU: Live 20-step NF4 QLoRA run on `Qwen2.5-0.5B` converged loss 1.617 -> 0.519 with 1 compile and 0 recompilations. Profile confirmed the architectural hypothesis: VPU dequantization is the bottleneck (2753.8ms step time) due to lack of sub-byte instructions on TPU MXUs, confirming INT8 as the practical throughput champion and motivating custom Pallas kernels for 4-bit.
- [x] Quality evaluation: verified smooth convergence and 1 compile; reported memory and throughput metrics.
- **Exit:** INT8 QLoRA engine verified on TPU with measured memory savings, 40% step-time acceleration, and PEFT-compatible export.

### Phase 6: Performance work (Weeks 10 to 11)
- [ ] Profile with the JAX profiler/XProf: step time breakdown, MXU utilization, HBM usage, host-device input stalls
- [ ] Replace naive attention with JAX's TPU flash/splash attention kernel; check masking with packed segments
- [ ] Tune remat policy (memory vs recompute), batch size, sequence length
- [ ] Input pipeline: prefetching so the TPU never waits on the host
- [ ] Document each optimization with before/after numbers
- **Exit:** a performance table showing what each change bought.

### Phase 7: Packaging, evaluation, writing (Weeks 12 to 13)
- [ ] YAML config + CLI (`tensora train`, `tensora export`, `tensora eval`) and a small Python API
- [ ] Colab/Kaggle notebook that fine-tunes the SQL adapter end to end
- [ ] Unit and integration tests, CI, docs, README with honest limitations
- [ ] Final benchmark runs, figures scripted from raw results
- [ ] Report, slides, demo script, recorded backup video
- **Exit:** a stranger can reproduce your headline result from the notebook.

---

## 6. Evaluation Plan

### Baselines
- **B1:** HF PEFT (+ TRL if used) on L4, T4 and A100
- **B2:** Unsloth on L4 (and T4 if supported)
- **B3:** PyTorch/XLA + PEFT on TPU, if you can get it working (shows what "just run PyTorch on TPU" costs in compile time or crashes)
- **B4:** Any existing JAX LoRA trainer found in Phase 0

### Experiments
1. **Correctness:** logit parity, loss-curve match vs PyTorch, adapter round-trip (JAX to PEFT to vLLM)
2. **Quality:** task eval (e.g. SQL execution accuracy) for base vs fine-tuned, across tensora and baselines; same data and hyperparameters
3. **Memory:** peak HBM/VRAM vs sequence length, batch size, rank, precision (bf16, INT8, INT4)
4. **Throughput:** tokens/s per chip; compare packed vs unpacked
5. **Compilation:** number of compiles and time-to-first-step; effect of packing/bucketing on recompiles
6. **Scaling:** 1 to N chips efficiency
7. **Cost:** cost per million training tokens using stated prices or free-tier assumptions
8. **Ablations:** remat policy, attention kernel, packing on/off, LoRA rank, target modules

### Reporting rules
- Fix seeds; record exact JAX, libtpu, PyTorch, CUDA, driver and library versions
- Discard warm-up/compile steps when reporting steady-state throughput, and report compile time separately
- Report medians over multiple runs; keep raw logs in `results/`
- One script per figure

---

## 7. Repository Layout

```
tensora/
  model/          # decoder, RoPE, attention, weight loader
  lora/           # LoRA modules, injection, merge, PEFT export/import
  quant/          # INT8/INT4 quantization, dequant matmul, (optional) Pallas kernels
  data/           # tokenization, templating, packing, batching
  train/          # train step, optimizer, schedules, remat, checkpointing
  parallel/       # mesh and sharding utilities
  eval/           # task evals, generation, parity tests
  cli/            # tensora command-line interface
  configs/
  notebooks/      # Colab/Kaggle demo
  tests/
  bench/          # baseline runners, profiling, plotting
  docs/
  results/
```

---

## 8. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Logits do not match the reference | Per-layer comparison harness from day one; check RoPE convention, QKV bias, tied embeddings first |
| Constant recompilation | Static-shape design from the start; assert compile count in tests |
| TPU access is limited or preempted | Checkpoint often; keep a tiny-model config that trains on CPU/GPU for debugging; develop on small shapes |
| Colab/Kaggle runtime or JAX version drift | Pin versions; test the notebook periodically |
| Quantized training hurts quality | Report it as a finding; keep INT8 as the safe tier |
| Unfair comparison to Unsloth/PEFT | Same model, data, hyperparameters, normalized per chip and per dollar |
| PEFT export mismatch | Test against real PEFT-saved adapters and a vLLM load early (Phase 3), not at the end |
| Existing tool already covers Must-haves | Phase 0 survey; pivot to the uncovered part (quantization, packing, export, or scaling) |
| Scope creep | Weekly check against exit criteria; cut Stretch first |

---

## 9. Demo Script

1. Open the Colab/Kaggle notebook on a TPU runtime
2. Show the base model failing on a text-to-SQL prompt
3. Start fine-tuning; show live loss, tokens/s, and the compile counter staying flat
4. Export the adapter in PEFT format
5. Switch to a GPU machine: load the adapter in vLLM and answer the same prompt correctly
6. Show the memory/throughput charts: bf16 vs INT8 (vs INT4), TPU vs T4/L4 baselines
7. Show the eval table (execution accuracy before and after)

---

## 10. Definition of Done

- [x] Logit parity with PyTorch reference demonstrated (Phase 1: 99.92% cosine similarity across 24 layers on real Qwen2.5-0.5B)
- [x] Training compiles a small, bounded number of times (Phase 2: static-shape sequence packing, compile count stays flat, 48.2ms steady-state step time)
- [x] Reproducible interactive notebooks and test suites running on Colab TPU (`01_phase1_verification.ipynb` & `02_phase2_lora_training.ipynb`)
- [x] Adapter round-trips to HF PEFT on GPU/CPU with matching outputs (Phase 3: `PeftModel.from_pretrained` verified with 100% top-1 logit parity vs JAX)
- [x] Reproducible interactive notebooks and test suites running on Colab TPU (`01_phase1_verification.ipynb`, `02_phase2_lora_training.ipynb`, and `03_phase3_adapter_verification.ipynb`)
- [ ] Fine-tunes a real 1B to 3B model with LoRA on TPU from a single config file / CLI
- [ ] Adapter round-trips to HF PEFT and vLLM on GPU with matching outputs (Phase 3)
- [ ] Serve exported adapter in vLLM on GPU
- [ ] At least INT8 base weights with measured memory and quality numbers (Phase 5)
- [ ] Benchmarks vs at least two baselines, normalized per chip and per cost
- [ ] Report that states clearly what is original, what reuses JAX/Optax/Orbax/HF components, and cites related work

---

## 11. If Phase 0 Shows Something Already Exists

Do not drop the project. Narrow to the part nobody covers. Possible differentiators:
- **GPU-compatible export + round-trip verification** (train on free TPU, serve on GPU)
- **Quantized-base training on TPU** (INT8/INT4)
- **Packing and recompile-free training** with measured compile-count evidence
- **A rigorous cross-hardware benchmark** (TPU vs T4/L4/A100/RTX 6000) with cost normalization

Any one of these, done carefully, is a solid senior project.

---

## 12. Reading List

- LoRA and QLoRA papers
- Unsloth and bitsandbytes documentation (to understand what you are comparing against)
- JAX docs: sharding (`jax.sharding`, `shard_map`), `jax.checkpoint`, profiling, Pallas TPU docs
- JAX TPU attention kernels (flash/splash attention in `jax.experimental.pallas.ops.tpu`)
- MaxText source (for sharding and training-loop patterns)
- "How to Scale Your Model" (JAX/TPU performance reasoning)
- HF PEFT source: adapter file layout and key naming
- Sequence packing papers/blog posts (segment-aware attention masking)

