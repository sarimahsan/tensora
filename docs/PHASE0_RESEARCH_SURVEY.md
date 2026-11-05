# Phase 0 Research Survey: Landscape of TPU Fine-Tuning & Quantization

**Project:** tensora  
**Date:** November 2026  
**Goal:** Verify the claimed gap in the ecosystem, evaluate existing tools (Google-native, PyTorch/XLA, Keras, research frameworks), and crystallize tensora's precise positioning.

---

## 1. Executive Summary

On NVIDIA GPUs, memory-efficient fine-tuning on accessible consumer hardware is a solved convenience: **Unsloth** provides fused CUDA/Triton kernels for fast LoRA/QLoRA, and **bitsandbytes** enables 4-bit (NF4) and 8-bit quantized base model training.

On Google TPUs (v5e, v6e, and legacy v2/v3/v4), access is cheap or free via Google Colab, Kaggle, and TPU Research Cloud (TRC). However, **there is currently no turnkey, lightweight, recompile-free LoRA/QLoRA engine for single-chip / small-slice TPU fine-tuning that exports directly to standard GPU inference stacks (HF PEFT / vLLM).**

Developers attempting LoRA/QLoRA on TPUs today face four severe friction points:
1. **PyTorch/XLA Recompilation & Fragmentation:** PyTorch/XLA with HF `peft` triggers continuous graph recompilations on variable-length sequence batches, resulting in hours of compile overhead and out-of-memory (OOM) failures.
2. **The `bitsandbytes` CUDA Wall:** `bitsandbytes` relies on native CUDA C++ kernels and does not run on TPU. QLoRA (4-bit base model training) via standard Hugging Face pipelines is completely broken on TPUs.
3. **Heavy Enterprise Tooling (MaxText / Tunix):** Google's official solutions target distributed pod-scale training with complex configurations (GCS buckets, TPU VM clusters). They are not designed for simple, self-contained single-chip fine-tuning notebooks or rapid local hacking.
4. **Adapter Ecosystem Disconnect:** Existing JAX/Keras frameworks serialize adapters into framework-specific formats (Orbax checkpoints, `.keras` presets). Exporting an adapter from a TPU and immediately loading it into `vLLM` or Hugging Face `PeftModel` on an NVIDIA GPU requires non-trivial manual tensor re-keying and configuration translation.

---

## 2. Deep Dive: What Exists Today

### A. PyTorch/XLA + Hugging Face PEFT / Accelerate
* **What it is:** The official bridge allowing PyTorch models to run on TPUs via OpenXLA lowering.
* **What it does well:** Supports familiar PyTorch syntax, integrates with standard Hugging Face `Trainer` and `peft`.
* **Where it fails on TPU:**
  * **Dynamic Shape Recompilation Hell:** Standard NLP data collators produce varying batch sequence lengths. Because XLA compiles a static graph per tensor shape, every unique sequence length triggers a multi-minute XLA re-trace and re-compile. Training loops frequently appear to freeze.
  * **Lack of 4-bit/8-bit QLoRA:** `bitsandbytes` is CUDA-only. Setting `load_in_4bit=True` or `load_in_8bit=True` on a TPU raises runtime device errors.
  * **Memory Inefficiency:** PyTorch/XLA's lazy tensor execution graph and intermediate buffer allocations introduce significant memory overhead, making it difficult to fit even a 3B parameter model on a 16 GB TPU v5e chip.

### B. Google MaxText (Cloud TPU Reference Implementation)
* **What it is:** Google Cloud’s official, open-source LLM engine written in JAX/Flax for large-scale training and inference on massive TPU pods (v4, v5e, v5p, v6e).
* **What it does well:** State-of-the-art Model Flops Utilization (MFU) on large distributed clusters; rock-solid SPMD sharding patterns (`jax.sharding`). In mid-2026, MaxText expanded to support LoRA on single-host TPUs.
* **Where it fails for this use case:**
  * **Massive Configuration & Infrastructure Overhead:** Still tightly coupled to Google Cloud infrastructure patterns: requires GCS buckets for artifacts, complex YAML files, and multi-layered configurations.
  * **Not Built for Hacker-Friendly / Colab Workflows:** High setup barrier for students or researchers who want a self-contained, one-click Colab/Kaggle notebook without cloud bucket provisioning.
  * **Checkpoints & Serialization:** Primarily saves in distributed Orbax checkpoint formats. Converting to a standalone 50 MB standard Hugging Face PEFT adapter for immediate GPU serving requires non-trivial custom parsing scripts.

### C. Google Tunix + Qwix
* **What it is:** Google’s recent JAX-native post-training library (`tunix`) and non-intrusive quantization toolkit (`qwix`).
* **What it does well:** Focuses on post-training (SFT, DPO, RL with PPO/GRPO). Qwix intercepts `jax.lax.dot_general` dynamically to provide Quantization-Aware Training (QAT) and Quantized Training (QT/QLoRA) on JAX models. Recent Gemma cookbooks demonstrate that Tunix can export merged LoRA weights to SafeTensors format.
* **Where it fails for this use case:**
  * **Ecosystem Specialization (Gemma-Centric):** Tunix is heavily optimized for Google's Gemma architectures. Adapting it to arbitrary Hugging Face models (like Qwen2.5 with its asymmetric QKV biases, tied embeddings, and custom RoPE frequencies, or Llama 3.2) requires non-trivial framework modifications.
  * **Dynamic Interception vs. Predictability:** Qwix operates by monkey-patching or intercepting math ops during tracing, which can create opaque compilation errors on non-standard architectures.
  * **Not a Direct Turnkey Adapter Exporter:** Tunix focuses on full merged weights or LiteRT/TPU serving rather than a lightweight, drop-in PEFT adapter directory (`adapter_model.safetensors` + `adapter_config.json`) ready for immediate zero-config GPU vLLM serving.

### D. KerasHub (formerly KerasNLP / Keras 3 with JAX backend)
* **What it is:** High-level multi-backend API allowing model training on JAX, PyTorch, or TensorFlow.
* **What it does well:** Simple API (`model.backbone.enable_lora(rank=8)`), accessible to beginners, runs on TPU via JAX backend.
* **Where it fails for this use case:**
  * **Closed Ecosystem Checkpointing:** Serializes to `.keras` or Keras preset directories. Does not export `adapter_model.safetensors` and `adapter_config.json` without custom conversion scripts.
  * **No True QLoRA on TPU:** Quantization in Keras is primarily post-training (PTQ) or int8; it lacks group-wise 4-bit (NF4) quantized base training with fp32 LoRA adapters.
  * **Pad-heavy batching:** Relies heavily on padding tokens rather than true packed multi-sequence rows with block-diagonal attention masking and RoPE position resets, wasting TPU compute cycles.

### E. Levanter (Stanford CRFM)
* **What it is:** A research-grade JAX/Equinox library based on the Haliax named-tensor framework, focusing on reproducible foundation model pre-training.
* **What it does well:** Has clean LoRA support for LLaMA, reproducible training, and some HF checkpoint export callbacks.
* **Where it fails for this use case:**
  * **Named-Tensor Abstraction Overhead:** Built entirely on Haliax; models must be written in Haliax syntax rather than standard JAX/Flax.
  * **No Quantized Base (QLoRA):** Levanter lacks weight-only INT8 or group-wise INT4 base model quantization for single-chip memory reduction.
  * **Cluster Focus:** Geared toward multi-node Slurm/cloud TPU clusters rather than lightweight, interactive single-chip fine-tuning.

### F. Unsloth & bitsandbytes (The GPU References)
* **Why they cannot be used on TPU:**
  * Unsloth's performance comes from hand-written OpenAI Triton and CUDA C++ kernels targeting NVIDIA streaming multiprocessors (SMs).
  * bitsandbytes is implemented with CUDA C++ compilation targets. It has partial experimental support for ROCm and CPU, but **zero support for TPU/XLA**.

---

## 3. Comprehensive Feature Comparison Matrix

| Feature / Capability | PyTorch/XLA + PEFT | MaxText (Google) | Tunix + Qwix | KerasHub (Keras 3) | Levanter (Stanford) | **tensora (Target)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Primary Backend** | PyTorch / XLA | JAX / Flax Linen | JAX / Flax NNX | Keras 3 (JAX) | JAX / Haliax / Equinox | **JAX (Flax NNX / pure JAX)** |
| **Colab / Kaggle 1-Chip Usability** | ⚠️ Slow / OOM-prone | ❌ Complex / Pod-centric | ⚠️ Moderate | ✅ Good | ⚠️ Complex setup | **✅ First-class target** |
| **XLA Recompilation Avoidance** | ❌ Dynamic shapes recompile | ✅ Static shapes | ⚠️ Requires care | ⚠️ Uses heavy padding | ✅ Static shapes | **✅ Fixed packing + Segment IDs** |
| **Sequence Packing (Zero Waste)** | ❌ Difficult with HF collator | ✅ Supported | ⚠️ Partial | ❌ Standard padding | ⚠️ Pre-packed datasets | **✅ Segment-aware RoPE + Block Mask** |
| **Base Model Quantization (QLoRA)** | ❌ No `bitsandbytes` on TPU | ❌ bf16 only | ✅ via Qwix | ❌ Limited | ❌ bf16/fp8 pretrain focus | **✅ Weight-only INT8 & INT4** |
| **HF PEFT Export (`.safetensors`)** | ✅ Native (when it works) | ❌ Orbax format only | ⚠️ Custom conversion | ❌ `.keras` format only | ⚠️ Callback scripts | **✅ 1-Click native PEFT export** |
| **GPU vLLM Interoperability** | ✅ Direct | ❌ Manual export needed | ⚠️ Manual export needed | ❌ Manual export needed | ⚠️ Manual export needed | **✅ Verified round-trip verified** |
| **TPU MXU Tile Alignment Tuning** | ❌ Opaque | ✅ Optimized for pods | ⚠️ Automatic | ❌ Abstracted away | ⚠️ Abstracted away | **✅ Explicit 128 / 256 tile profiling** |
| **Architectures Out of Box** | Any HF model | Llama, Gemma, Mistral | Gemma (primary) | Gemma, Llama, Mistral | Llama | **Qwen2.5 / Llama 3.2** |

---

## 4. Where the White Space Lies (The Validated Gap)

The survey reveals that while large-scale JAX frameworks (MaxText) and experimental research stacks (Tunix, Levanter) exist, **no solution bridges the gap between accessible TPU hardware and mainstream GPU production deployment:**

1. **The "Colab TPU to GPU vLLM" Pipeline:**
   Users want to take advantage of cheap or free TPU compute on Colab/Kaggle to train an adapter, download a clean 50 MB `adapter_model.safetensors` + `adapter_config.json`, and immediately load it into a GPU-powered vLLM server or Hugging Face endpoint. Today, this requires stitching together custom translation scripts.
2. **Recompile-Free Packed Sequences for LoRA:**
   PyTorch/XLA fails catastrophically here due to dynamic sequence lengths. Existing JAX tools either pad with dummy tokens (wasting up to 40-60% of compute) or require complex offline dataset preprocessing. A data pipeline that packs variable examples into fixed-size rows (e.g., 2048 tokens) with segment-ID-based block-diagonal attention and per-segment RoPE resets compiles **exactly once** and runs at full MXU efficiency.
3. **Sub-Byte Quantization on TPU Without CUDA (The Memory Savior):**
   Because `bitsandbytes` does not exist on TPU, running a 7B or 8B model on a single 16 GB TPU v5e has been practically impossible without multi-chip sharding. Implementing an INT8 weight-only (and stretch INT4) dequantization path directly in JAX makes 7B-class fine-tuning feasible on a single cheap chip.
4. **TPU Hardware-Specific Characterization:**
   No existing tool provides empirical data on **LoRA rank vs. TPU Matrix Multiply Unit (MXU) tile sizes** (128x128 on v5e vs. 256x256 on v6e). Demonstrating whether rank 8, 16, 64, or 128 underfills the systolic array and how step time changes is a high-value hardware insight.

---

## 5. tensora Strategic Positioning & The Four Core Pillars

To avoid overclaiming or duplicating Google’s work:

* **What tensora is NOT:**
  * It is not "Unsloth for TPU" (Unsloth relies on proprietary/custom hand-tuned Triton GPU kernels).
  * It is not a competitor to MaxText for multi-thousand-node distributed pretraining.
* **What tensora IS:**
  * **"A lean, recompile-free JAX LoRA/QLoRA engine for single and multi-chip TPUs that fits larger models in constrained HBM and exports production-ready PEFT adapters directly compatible with GPU inference stacks."**

### The Four Core Pillars:

1. **Bulletproof "Colab TPU to GPU vLLM" Interoperability:**
   A first-class, verified export pathway (`tensora export`) that produces standard Hugging Face PEFT format (`adapter_model.safetensors` + `adapter_config.json`). Adapters trained on TPU load seamlessly into GPU vLLM and Hugging Face `PeftModel` with zero manual tensor re-keying or conversion scripts.
2. **INT8 Weight-Only as the "Memory Savior":**
   Given the 16 GB HBM limitation on single-chip TPU v5e, an INT8 weight-only frozen base model is the core enabler that allows 7B-class models to fit and train on one chip. INT8 is prioritized over experimental INT4 to deliver guaranteed memory savings and honest quality reporting.
3. **Architecture-Agnostic Flexibility with Strict Parity:**
   Unlike Tunix (which is heavily Gemma-centric), tensora natively targets popular community architectures (**Qwen2.5** and **Llama 3.2**), handling complex architectural details (Qwen's QKV biases, tied embeddings, custom RoPE frequencies) with verifiable logit parity against PyTorch reference implementations.
4. **Empirical TPU Hardware Characterization:**
   Benchmarking the systolic array behavior of TPUs: evaluating how LoRA ranks ($r = 8, 16, 32, 64, 128, 256$) map onto physical MXU tile dimensions (128×128 on v5e, 256×256 on v6e), providing novel systems insights that GPU-centric tools cannot capture.

---

## 6. Key Takeaways & Recommendations for Phase 1

1. **Architecture Target:** Focus on **Qwen2.5 (0.5B / 1.5B / 3B / 7B)** and **Llama-3.2 (1B / 3B)**. Qwen2.5 is currently the strongest open-weights small model family, but its architecture features (QKV bias, RMSNorm epsilon, tied embeddings on small variants) require strict parity testing against PyTorch.
2. **Framework Choice:** Use **JAX + Flax NNX** (or clean Equinox/pure JAX PyTree). Flax NNX aligns with modern JAX best practices (mutable state, object-oriented module syntax, clean PyTree registration) and makes weight extraction and LoRA injection simple.
3. **Data Pipeline Priority:** Implement the **packed sequence collator with segment IDs** early. Proving that compile count equals 1 during an entire training run is our primary reliability proof against PyTorch/XLA.
4. **Export Test Early:** Implement the PEFT serialization layout in Phase 3 as specified, and test round-trip loading in PyTorch `peft` and `vLLM` to guarantee ecosystem compatibility.

