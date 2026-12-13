window.TENSORA_DOCS = [
  {
    group: "Getting Started",
    pages: [
      {
        id: "overview",
        title: "Overview",
        lead: "A memory-efficient, compile-once LoRA/QLoRA fine-tuning engine for Google Cloud TPU, with verified GPU/PEFT-compatible adapter export.",
        html: `
          <img class="hero-banner" src="assets/tensora_banner.jpg" alt="Tensora Banner" />
          <div class="stat-grid">
            <div class="stat-card"><div class="stat-value">33.55%</div><div class="stat-label">INT8 MFU on 7B (16 GB v5e-1)</div></div>
            <div class="stat-card"><div class="stat-value">3,347 tok/s</div><div class="stat-label">7B Steady Throughput / Chip</div></div>
            <div class="stat-card"><div class="stat-value">$0.0996</div><div class="stat-label">Per 1M Tokens ($0.0299 Spot)</div></div>
            <div class="stat-card"><div class="stat-value">68 / 68</div><div class="stat-label">Tests Passing on 8-Chip v5e-8</div></div>
          </div>

          <h2 id="why-tensora">Why Tensora?</h2>
          <p>Cloud TPU fine-tuning often fails silently: 5-minute XLA recompilations on shape changes, opaque Orbax-to-safetensors conversions, cross-sequence packing leakage, and surprise HBM OOMs. Tensora makes a Cloud TPU run behave with the ergonomics of a single-GPU Unsloth run—backed by hard, checkable contracts:</p>
          <div class="card-grid">
            <div class="feature-card"><h4>Compile-Once Contract</h4><p>Hard-asserts <code>&lt;= 1</code> XLA compile for train, eval, and each static decode bucket (<code>128</code>, <code>256</code>, <code>512</code>).</p></div>
            <div class="feature-card"><h4>Verified HF/PEFT Export</h4><p>One command exports <code>adapter_model.safetensors</code>, tokenizer, and model card—audited on CPU PyTorch <code>peft.PeftModel</code> (<code>0.9999+</code> cosine).</p></div>
            <div class="feature-card"><h4>INT8 W8A8 + SmoothQuant</h4><p>Native TPU INT8 MXU compute with dataset-calibrated outlier suppression—fits 7B in <code>7.94 GB</code> on a single 16 GB v5e chip.</p></div>
            <div class="feature-card"><h4>Preflight Guardrails</h4><p><code>tensora doctor</code> and <code>tensora plan</code> verify TPU locks, mesh topology, and per-chip HBM headroom before downloading weights.</p></div>
          </div>

          <h2 id="supported-models">Supported Model Families</h2>
          <p>Tensora dynamically parses Hugging Face <code>config.json</code> via <code>ModelConfig.from_hf_dict</code> and supports pre-norm GQA + RoPE + SwiGLU dense decoders:</p>
          <ul>
            <li><strong>Qwen2 / Qwen2.5</strong> (<code>0.5B</code> – <code>32B</code>, Coder, Instruct) — live-verified on TPU v5e (<code>3B</code>, <code>7B</code>)</li>
            <li><strong>Qwen3 (Dense)</strong> (<code>0.6B</code> – <code>32B</code>, full <code>qk_norm</code> + explicit <code>head_dim</code>) — live-verified on TPU v5e (<code>4B</code>)</li>
            <li><strong>Llama 2 / 3 / 3.1 / 3.2</strong> &amp; <strong>Mistral (Dense)</strong> (including DeepSeek-R1-Distill dense checkpoints)</li>
          </ul>
          <div class="callout note">
            <div class="callout-title">Note on v1 Scope</div>
            Gemma 2/3 (logit softcapping + sliding-window attention), Mixture-of-Experts (<code>Qwen3-MoE</code> / <code>Mixtral</code>), and zero-extra-HBM DPO/SimPO/GRPO are planned for <code>v2.x</code>.
          </div>
        `
      },
      {
        id: "installation",
        title: "Installation & Environment Doctor",
        lead: "Install Tensora on Cloud TPU VMs, Google Colab TPU, or Kaggle TPU and verify your runtime before spending quota.",
        html: `
          <h2 id="prerequisites">Prerequisites</h2>
          <ul>
            <li>Python <code>&gt;= 3.10</code> (tested on Python 3.12 and 3.13)</li>
            <li>Google Cloud TPU (<code>v5e-1</code>, <code>v5e-8</code>, <code>v6e-1</code>) or CPU for unit tests</li>
            <li>JAX <code>&gt;= 0.4.30</code>, Flax NNX <code>0.10.x</code>, Optax, Safetensors, Transformers, PEFT</li>
          </ul>

          <h2 id="install-pypi">Install via PyPI</h2>
          <div class="code-wrap"><div class="code-header"><span>bash</span><button class="copy-btn">Copy</button></div><pre><code># Colab / Kaggle TPU (JAX TPU runtime already preinstalled)
pip install tensora-tpu

# Fresh Cloud TPU VM (also installs jax[tpu])
pip install "tensora-tpu[tpu]"</code></pre></div>

          <h2 id="install-from-source">Install from Source</h2>
          <div class="code-wrap"><div class="code-header"><span>bash</span><button class="copy-btn">Copy</button></div><pre><code>git clone https://github.com/sarimahsan/tensora.git
cd tensora
pip install -e .</code></pre></div>

          <h2 id="run-doctor">Run Environment Doctor</h2>
          <p>Always run <code>tensora doctor</code> first to verify active TPU chips, <code>libtpu</code> lock status, compilation cache persistence, free disk space, and that PyTorch's <code>torch_tpu</code> autoloader is blocked:</p>
          <div class="code-wrap"><div class="code-header"><span>bash</span><button class="copy-btn">Copy</button></div><pre><code>python3 -m tensora doctor</code></pre></div>

          <div class="callout warn">
            <div class="callout-title">Troubleshooting: The TPU is already in use</div>
            On Cloud TPU, <code>libtpu.so</code> holds an exclusive lock on <code>/dev/vfio/0</code> or <code>/dev/accel0</code>. Never import <code>torch</code> before initializing JAX. Tensora automatically sets <code>TORCH_DEVICE_BACKEND_AUTOLOAD=0</code> and provides <code>--kill-stale</code> to safely clear orphaned background holders without killing your notebook kernel.
          </div>
        `
      },
      {
        id: "quickstart",
        title: "Quickstart (Colab & Kaggle)",
        lead: "Go from a Hugging Face model ID to a verified, GPU/vLLM-compatible PEFT adapter in under 5 minutes.",
        html: `
          <h2 id="step-1-plan">1. Simulate Memory &amp; Mesh (Zero Cost)</h2>
          <p>Check per-chip HBM headroom before downloading multi-GB weights:</p>
          <div class="code-wrap"><div class="code-header"><span>bash</span><button class="copy-btn">Copy</button></div><pre><code>python3 -m tensora plan \
  --model Qwen/Qwen2.5-7B \
  --precision int8 --w8a8 \
  --batch-size 1 --seq-len 512</code></pre></div>

          <h2 id="step-2-train">2. Fine-Tune 7B on a Single 16 GB TPU v5e-1</h2>
          <p>Uses native INT8 W8A8 MXU + SmoothQuant, <code>lax.scan</code> gradient accumulation (<code>4 x 512 = 2,048 tok/step</code>), resumable optimizer checkpointing, and verified PEFT export:</p>
          <div class="code-wrap"><div class="code-header"><span>bash</span><button class="copy-btn">Copy</button></div><pre><code>python3 -u -m tensora train \
  --model Qwen/Qwen2.5-7B \
  --dataset sql \
  --precision int8 --w8a8 \
  --grad-accum-steps 4 \
  --steps 10 --seq-len 512 --lr 5e-5 \
  --eval-samples 0 \
  --save-ckpt-dir checkpoints/qwen7b \
  --verify --kill-stale</code></pre></div>

          <h2 id="step-3-resume">3. Resume Deterministically</h2>
          <p>Passing the parent checkpoint folder automatically resolves the latest <code>step_*</code> directory and restores both LoRA weights and Optax AdamW momentum/variance states:</p>
          <div class="code-wrap"><div class="code-header"><span>bash</span><button class="copy-btn">Copy</button></div><pre><code>python3 -u -m tensora train \
  --model Qwen/Qwen2.5-7B \
  --dataset sql \
  --precision int8 --w8a8 \
  --grad-accum-steps 4 \
  --steps 10 --seq-len 512 --lr 5e-5 \
  --resume-from checkpoints/qwen7b</code></pre></div>

          <h2 id="step-4-serve">4. Load Exported Adapter on GPU / PyTorch / vLLM</h2>
          <p>Tensora automatically writes <code>adapter_config.json</code>, <code>adapter_model.safetensors</code>, tokenizer files, and a Hugging Face <code>README.md</code> model card:</p>
          <div class="code-wrap"><div class="code-header"><span>python</span><button class="copy-btn">Copy</button></div><pre><code>from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B", torch_dtype="auto", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained("saved_adapters/tensora_adapter")
model = PeftModel.from_pretrained(base, "saved_adapters/tensora_adapter")</code></pre></div>
        `
      }
    ]
  },
  {
    group: "Core Guides",
    pages: [
      {
        id: "compile-once",
        title: "Preflight Plan & Compile-Once Contract",
        lead: "How Tensora eliminates silent XLA recompilations and predicts per-chip HBM within ~1% before training begins.",
        html: `
          <h2 id="compile-contract">The Compile-Once Contract</h2>
          <p>In JAX on Cloud TPU, a single accidental shape change (e.g., variable prompt length or unbucketed decode) triggers a 90–140 second XLA recompilation. Tensora instruments every JIT boundary and enforces strict compile counts via <code>trainer.verify_compile_contract(strict=True)</code>:</p>
          <ul>
            <li><strong>Train phase:</strong> <code>&lt;= 1</code> XLA compile across all optimizer steps (including <code>lax.scan</code> gradient accumulation).</li>
            <li><strong>Eval phase:</strong> <code>&lt;= 1</code> XLA compile for held-out validation loss and perplexity.</li>
            <li><strong>Decode phase:</strong> <code>&lt;= 1</code> XLA compile per configured static bucket (<code>[128, 256, 512]</code>).</li>
          </ul>

          <h2 id="state-split">Frozen / Trainable State Separation</h2>
          <p>To fit 7B+ models inside a single 16 GB TPU v5e chip, <code>Trainer</code> splits <code>self.model</code> via <code>nnx.split(self.model, LoRAParam, ...)</code> and compiles with <code>@partial(jax.jit, donate_argnums=(0, 2))</code>:</p>
          <ul>
            <li>Multi-GB frozen base weights are passed as read-only inputs and are <strong>never copied or returned</strong> across the XLA boundary.</li>
            <li>Trainable <code>LoRAParam</code> tensors and Optax <code>opt_state</code> are donated in-place.</li>
          </ul>

          <h2 id="compilation-cache">Persistent Compilation Cache</h2>
          <p>Point <code>--cache-dir</code> (or <code>TENSORA_CACHE_DIR</code>) to Google Drive or Cloud Storage (<code>gs://...</code>) to turn 102s cold compiles into <strong>8.05s cache HITs</strong> (13x speedup).</p>
        `
      },
      {
        id: "quantization",
        title: "Quantization (INT8 W8A8, SmoothQuant & NF4)",
        lead: "Native TPU INT8 systolic compute with SmoothQuant outlier suppression, plus 4-bit NF4/INT4 weight compression.",
        html: `
          <h2 id="int8-w8a8">INT8 W8A8 Dynamic MXU + SmoothQuant (Recommended)</h2>
          <p>Cloud TPU v5e delivers <strong>393 INT8 TOPS</strong> (2x its 197 BF16 TFLOPs). Enabling <code>--precision int8 --w8a8</code> quantizes all 7 linear projections per layer to <code>int8</code> and dynamically quantizes activations to <code>int8</code> for native <code>INT8 x INT8</code> MXU matmuls—cutting model footprint by <strong>~45–46%</strong>.</p>
          <p>By default, Tensora calibrates per-channel <strong>SmoothQuant</strong> smoothing scales (<code>alpha=0.5</code>) on 4 dataset batches, suppressing activation outliers by <code>3.3x–4.5x</code> and improving Step-0 W8A8 validation loss before training begins. Pass <code>--no-smoothquant</code> to disable calibration for ablations.</p>

          <h2 id="int4-nf4">INT4 / NF4 Weight Compression</h2>
          <p>Pass <code>--precision int4 --quant-type nf4</code> (or <code>int4</code>) to compress base weights by <strong>~64.9%</strong> (<code>Qwen2.5-3B</code> shrinks to <code>2,113.8 MB</code>).</p>
          <div class="callout warn">
            <div class="callout-title">TPU Hardware Reality Check</div>
            INT4/NF4 is <strong>weight compression with fused dequant to BF16</strong>, not native INT4 systolic compute. On TPU v5e, NF4's 16-entry VPU codebook gather runs at <code>28.8 tok/s</code> vs <strong>INT8 W8A8 MXU's <code>4,007 tok/s</code> (~139x faster)</strong>. Use INT8 W8A8 as your default on TPU; reserve NF4 for extreme HBM limits.
          </div>

          <h2 id="lazy-loader">Lazy Streaming Safetensors Loader</h2>
          <p><code>load_hf_weights</code> streams <strong>1 tensor at a time</strong> via <code>_LazySafetensorsMapping</code> and quantizes INT8 weights with multi-threaded CPU operations, loading <code>Qwen2.5-3B</code> in <strong>18s</strong> and <code>Qwen2.5-7B</code> in <strong>37s</strong> with minimal host RAM.</p>
        `
      },
      {
        id: "peft",
        title: "PEFT Methods (LoRA, PiSSA, DoRA, LoRA+)",
        lead: "Combine modern low-rank adaptation methods with verified Hugging Face PEFT export.",
        html: `
          <h2 id="methods">Supported Adaptation Algorithms</h2>
          <div class="table-wrap"><table>
            <thead><tr><th>Method</th><th>CLI Flag</th><th>Key Mechanism</th></tr></thead>
            <tbody>
              <tr><td><strong>Standard LoRA</strong></td><td>Default (<code>--lora-r 16 --lora-alpha 32</code>)</td><td>Injects trainable FP32 low-rank <code>A, B</code> adapters on all 7 linear projections.</td></tr>
              <tr><td><strong>PiSSA</strong></td><td><code>--init-mode pissa</code></td><td>Initializes <code>A_0, B_0</code> from top-<code>r</code> SVD components of <code>W_0</code> and trains on residual <code>W_res</code>; compresses <code>2r -&gt; r</code> via SVD on export so adapters load into unmodified HF base weights.</td></tr>
              <tr><td><strong>DoRA</strong></td><td><code>--use-dora</code></td><td>Weight-decomposed magnitude/direction adaptation with detached column-norm gradient flow (ICML 2024 Sec. 3.3) to avoid dense FP32 backward weight materialization.</td></tr>
              <tr><td><strong>LoRA+</strong></td><td><code>--lora-plus-ratio 16.0</code></td><td>Applies a higher learning rate multiplier to <code>lora_b</code> relative to <code>lora_a</code> via Optax <code>multi_transform</code>.</td></tr>
            </tbody>
          </table></div>

          <h2 id="combined-example">Combined Example (Fastest Convergence)</h2>
          <p>On <code>Qwen/Qwen2.5-3B</code> (SQL, TPU v5e-1), combining PiSSA + DoRA + LoRA+ (16x) dropped held-out validation loss from <code>0.5060 -&gt; 0.0281</code> (PPL <code>1.66 -&gt; 1.03</code>) in just 10 steps:</p>
          <div class="code-wrap"><div class="code-header"><span>bash</span><button class="copy-btn">Copy</button></div><pre><code>python3 -u -m tensora train \
  --model Qwen/Qwen2.5-3B --dataset sql \
  --precision int8 --w8a8 \
  --init-mode pissa --use-dora --lora-plus-ratio 16.0 \
  --steps 10 --lr 5e-5 --eval-samples 0 --verify</code></pre></div>
        `
      },
      {
        id: "packing-checkpointing",
        title: "Sequence Packing, Grad Accum & Checkpointing",
        lead: "Zero-leakage packing, startup loss-mask inspection, O(1)-memory microbatch accumulation, and spot-safe resume.",
        html: `
          <h2 id="sequence-packing">Leakage-Free Sequence Packing</h2>
          <p><code>create_packed_batches</code> packs multiple examples into fixed-shape <code>PackedBatch(input_ids, labels, segment_ids, loss_mask)</code> buffers (achieving up to <code>90.1%</code> packing efficiency on SQL). Both attention masks and RoPE position IDs reset strictly per <code>segment_id</code>, preventing any cross-example attention leakage.</p>
          <p>At startup, Tensora prints a <strong>Loss-Mask Preview</strong> displaying exact <code>-100</code> masked prompt tokens vs trained target tokens so silent prompt-masking bugs are caught before step 1.</p>

          <h2 id="grad-accum"><code>lax.scan</code> Microbatch Gradient Accumulation</h2>
          <p>Pass <code>--grad-accum-steps K</code> to accumulate gradients across <code>K</code> microbatches inside a single JIT-compiled <code>jax.lax.scan</code>:</p>
          <ul>
            <li>Keeps peak activation HBM equal to a <strong>single microbatch</strong>.</li>
            <li>Preserves the strict <code>1 / 1</code> compile-once count.</li>
            <li>Amortizes AdamW updates: on <code>Qwen2.5-7B</code> (TPU v5e-1), <code>grad_accum=4</code> boosted MFU from <code>27.6%</code> to <strong><code>33.55%</code></strong> (<code>3,346.6 tok/s/chip</code>).</li>
          </ul>

          <h2 id="checkpointing">Resumable Checkpoints (Spot TPU Safe)</h2>
          <p><code>--save-ckpt-dir &lt;dir&gt;</code> writes <code>step_N/</code> containing PEFT weights, <code>optimizer_state.safetensors</code> (full Optax AdamW state), and <code>tensora_metadata.json</code>. Passing <code>--resume-from &lt;dir&gt;</code> automatically selects the latest <code>step_*</code> folder and resumes with exact validation-loss continuity.</p>
        `
      },
      {
        id: "multi-chip",
        title: "Multi-Chip TPU (ParallelTrainer DP & FSDP)",
        lead: "Scale across single-host multi-chip slices (TPU v5e-8 / v6e-8) with automatic Data Parallelism and FSDP.",
        html: `
          <h2 id="auto-parallel">Automatic Multi-Chip Activation</h2>
          <p>When more than 1 TPU chip is detected, <code>tensora train</code> automatically instantiates <code>ParallelTrainer</code> over a 1D <code>"data"</code> mesh, defaults <code>--batch-size</code> to <code>num_devices</code> (e.g. <code>8</code> on TPU v5e-8), and stages weights in host CPU RAM before streaming directly into sharded TPU memory (preventing chip-0 OOM during loading).</p>
          <ul>
            <li><code>--strategy replicated</code>: Data Parallelism—replicates weights across all chips and shards batches along <code>P("data", None)</code>.</li>
            <li><code>--strategy fsdp</code>: Fully Sharded Data Parallelism—shards 2D BF16 <code>kernel</code> and INT8 <code>qweight</code> matrices across <code>P("data", None)</code>, cutting per-chip base weight HBM by <code>8x</code>.</li>
            <li><code>--strategy auto</code>: Selects FSDP for BF16 or high-HBM configs and DP when weights fit comfortably per chip.</li>
          </ul>

          <h2 id="spmd-pins">SPMD Sharding Guarantees</h2>
          <ul>
            <li>Per-layer <code>jax.lax.with_sharding_constraint(hidden_states, P("data", None, None))</code> pins activation sharding at every decoder layer boundary.</li>
            <li>Explicit <code>out_shardings=(P(), P(), P())</code> on <code>_parallel_train_step</code> and <code>_parallel_train_accum_step</code>.</li>
            <li><code>replicate_packed_batch</code> replicates <code>batch_size=1</code> eval and decode inputs cleanly under FSDP.</li>
          </ul>
          <div class="callout tip">
            <div class="callout-title">Verified on 8-Chip Hardware</div>
            All <strong>68/68</strong> unit and integration tests (including <code>test_fsdp_int8_qwen3_sharding_and_grad_accum_eval_contract</code>) pass on real 8-chip Google Cloud TPU v5e-8.
          </div>
        `
      }
    ]
  },
  {
    group: "CLI & API Reference",
    pages: [
      {
        id: "cli-reference",
        title: "CLI Reference",
        lead: "Complete reference for tensora doctor, plan, train, eval, and export subcommands.",
        html: `
          <h2 id="subcommands">Subcommands</h2>
          <div class="table-wrap"><table>
            <thead><tr><th>Command</th><th>Purpose</th></tr></thead>
            <tbody>
              <tr><td><code>python3 -m tensora doctor</code></td><td>Checks Python, JAX/libtpu, active TPU devices, stale locks, disk space, and cache persistence.</td></tr>
              <tr><td><code>python3 -m tensora plan</code></td><td>Zero-cost simulation of per-chip HBM breakdown, mesh shape, KV-head divisibility, and remat advice.</td></tr>
              <tr><td><code>python3 -m tensora train</code></td><td>End-to-end compile-once fine-tuning, eval, MFU/cost reporting, PEFT + tokenizer + card export, and checkpointing.</td></tr>
              <tr><td><code>python3 -m tensora eval</code></td><td>Standalone held-out validation loss, perplexity, and bucketed static-shape generation (with optional <code>--adapter</code>).</td></tr>
              <tr><td><code>python3 -m tensora export</code></td><td>Verifies an exported PEFT adapter on CPU PyTorch (<code>--verify</code>) or merges into BF16 <code>model.safetensors</code> (<code>--merge</code>).</td></tr>
            </tbody>
          </table></div>

          <h2 id="train-flags">Key <code>tensora train</code> Flags</h2>
          <div class="table-wrap"><table>
            <thead><tr><th>Flag</th><th>Default</th><th>Description</th></tr></thead>
            <tbody>
              <tr><td><code>--model</code></td><td><code>Qwen/Qwen2.5-3B</code></td><td>HF repo ID or local snapshot directory.</td></tr>
              <tr><td><code>--dataset</code></td><td><code>alpaca</code></td><td>Preset (<code>alpaca</code>, <code>sql</code>, <code>gsm8k</code>), HF dataset, or local <code>.json/.jsonl</code>.</td></tr>
              <tr><td><code>--precision</code></td><td><code>int8</code></td><td>Base weight precision: <code>bf16</code>, <code>int8</code>, or <code>int4</code>.</td></tr>
              <tr><td><code>--w8a8</code> / <code>--no-smoothquant</code></td><td><code>False</code></td><td>Enable native INT8xINT8 MXU compute; optionally skip SmoothQuant calibration.</td></tr>
              <tr><td><code>--batch-size</code> / <code>--grad-accum-steps</code></td><td><code>num_devices</code> / <code>1</code></td><td>Global per-step batch size and <code>lax.scan</code> microbatch accumulation count.</td></tr>
              <tr><td><code>--strategy</code></td><td><code>auto</code></td><td>Multi-chip sharding strategy: <code>auto</code>, <code>replicated</code>, or <code>fsdp</code>.</td></tr>
              <tr><td><code>--init-mode</code> / <code>--use-dora</code> / <code>--lora-plus-ratio</code></td><td><code>standard</code> / <code>False</code> / <code>1.0</code></td><td>Enable PiSSA SVD init, DoRA magnitude decomposition, and LoRA+ LR scaling.</td></tr>
              <tr><td><code>--save-ckpt-dir</code> / <code>--resume-from</code></td><td><code>None</code></td><td>Save/restore full LoRA + Optax AdamW checkpoints.</td></tr>
              <tr><td><code>--merge</code> / <code>--verify</code></td><td><code>False</code></td><td>Export merged BF16 safetensors and/or run PyTorch CPU PEFT logit audit.</td></tr>
            </tbody>
          </table></div>
        `
      },
      {
        id: "python-api",
        title: "Python API",
        lead: "Use Tensora programmatically in JAX/Flax NNX training scripts and notebooks.",
        html: `
          <h2 id="programmatic-train">Minimal Programmatic Training Loop</h2>
          <div class="code-wrap"><div class="code-header"><span>python</span><button class="copy-btn">Copy</button></div><pre><code>import jax.numpy as jnp
from tensora.runtime import apply_jax_compat_shims, disable_torch_tpu, init_devices
from tensora.model.loader import load_hf_weights
from tensora.lora.inject import LoRAConfig, inject_lora
from tensora.lora.export import export_peft_adapter
from tensora.quant.int8 import quantize_lora_model_int8
from tensora.train.trainer import Trainer, TrainingConfig

disable_torch_tpu()
apply_jax_compat_shims()
devices = init_devices()

model = load_hf_weights("Qwen/Qwen2.5-3B", precision="int8", dtype=jnp.bfloat16)
lora_cfg = LoRAConfig(r=16, lora_alpha=32.0, init_mode="pissa", use_dora=True)
inject_lora(model, lora_cfg)
quantize_lora_model_int8(model, quantize_all_linear=True, act_quant=True)

trainer = Trainer(model, TrainingConfig(learning_rate=5e-5, grad_accum_steps=4, total_steps=50))
# loss = trainer.train_accum_step(microbatches)
trainer.verify_compile_contract(strict=True)
export_peft_adapter(model, lora_cfg, "saved_adapters/my_adapter", base_model_name_or_path="Qwen/Qwen2.5-3B")</code></pre></div>

          <h2 id="module-map">Package Modules</h2>
          <ul>
            <li><code>tensora.model</code> — <code>ModelConfig</code>, <code>CausalLM</code>, <code>RMSNorm</code>, <code>load_hf_weights</code>, <code>export_hf_state_dict</code></li>
            <li><code>tensora.lora</code> — <code>LoRAConfig</code>, <code>LoRALinear</code>, <code>LoRAParam</code>, <code>inject_lora</code>, <code>export_peft_adapter</code></li>
            <li><code>tensora.quant</code> — <code>QuantizedLinear</code>, <code>calibrate_smoothquant</code>, <code>quantize_lora_model_int8</code>, <code>quantize_lora_model_int4</code></li>
            <li><code>tensora.train</code> — <code>Trainer</code>, <code>TrainingConfig</code>, <code>compute_chunked_cross_entropy</code>, <code>save_trainer_checkpoint</code>, <code>load_trainer_checkpoint</code></li>
            <li><code>tensora.parallel</code> — <code>create_device_mesh</code>, <code>shard_model_params</code>, <code>shard_packed_batch</code>, <code>ParallelTrainer</code></li>
          </ul>
        `
      }
    ]
  },
  {
    group: "Benchmarks & Positioning",
    pages: [
      {
        id: "benchmarks",
        title: "Measured Cloud TPU v5e Benchmarks",
        lead: "Empirical throughput, HBM footprint, MFU, cost per 1M tokens, and SmoothQuant ablations on real Cloud TPU hardware.",
        html: `
          <h2 id="scaling-table">1. Single-Chip TPU v5e-1 Scaling (16 GB HBM, seq_len=512)</h2>
          <div class="table-wrap"><table>
            <thead><tr><th>Model</th><th>Precision / Mode</th><th>Grad Accum</th><th>Footprint</th><th>Throughput</th><th>Hardware MFU</th><th>Cost / 1M Tok</th><th>Validation Result</th></tr></thead>
            <tbody>
              <tr><td><strong>Qwen2.5-3B</strong></td><td>BF16 + LoRA</td><td>1 (512)</td><td>5,887.9 MB</td><td>~4,112 tok/s</td><td>9.24% BF16</td><td>—</td><td>SQL 0% &rarr; 100%; PEFT cos <code>0.99998</code></td></tr>
              <tr><td><strong>Qwen2.5-3B</strong></td><td>INT8 W8A8 MXU</td><td>1 (512)</td><td>3,241.9 MB (-44.9%)</td><td>~4,007 tok/s</td><td>9.29% INT8</td><td>—</td><td>SQL 0% &rarr; 100%; PEFT cos <code>0.99993</code></td></tr>
              <tr><td><strong>Qwen2.5-3B</strong></td><td>INT4 NF4 QLoRA</td><td>1 (512)</td><td><strong>2,113.8 MB (-64.9%)</strong></td><td>28.8 tok/s *(LUT)*</td><td>0.17% BF16</td><td>$11.56 / $3.47</td><td>SQL val <code>0.6729 &rarr; 0.0853</code>; 5/5 Exact SQL</td></tr>
              <tr><td><strong>Qwen2.5-3B</strong></td><td>PiSSA+DoRA+LoRA+(16x)</td><td>1 (512)</td><td>3,361.7 MB (-43.5%)</td><td>~3,300 tok/s typ.</td><td>7.15% INT8</td><td>$0.1339 / $0.0402</td><td>SQL val <strong><code>0.5060 &rarr; 0.0281</code></strong> (PPL 1.03)</td></tr>
              <tr><td><strong>Qwen3-4B</strong></td><td>INT8 W8A8 + SQ</td><td>1 (512)</td><td>4,337.2 MB (-44.0%)</td><td>2,660.6 tok/s</td><td>14.89% INT8</td><td>$0.1253 / $0.0376</td><td>Alpaca val <code>1.8908 &rarr; 1.4853</code> (PPL 4.42)</td></tr>
              <tr><td><strong>Qwen2.5-7B</strong></td><td>INT8 W8A8 + SQ</td><td>1 (512)</td><td>7,942.0 MB (-45.6%)</td><td>2,757.3 tok/s</td><td>27.64% INT8</td><td>$0.1209 / $0.0363</td><td>50-step train loss <code>0.8554 &rarr; 0.6857</code></td></tr>
              <tr><td><strong>Qwen2.5-7B</strong></td><td>INT8 W8A8 + SQ</td><td><strong>4 (2,048)</strong></td><td>7,942.0 MB (-45.6%)</td><td><strong>3,346.6 tok/s</strong></td><td><strong>33.55% INT8</strong></td><td><strong>$0.0996 / $0.0299</strong></td><td>SQL val <strong><code>0.4719 &rarr; 0.1809 &rarr; 0.1383</code></strong></td></tr>
            </tbody>
          </table></div>

          <h2 id="smoothquant-ablation">2. SmoothQuant Ablation (Qwen2.5-7B, SQL, grad_accum=4)</h2>
          <div class="table-wrap"><table>
            <thead><tr><th>Variant</th><th>Step-0 Val Loss (PPL)</th><th>Post Val Loss (PPL)</th><th>Throughput</th><th>INT8 MFU</th><th>Compile-Once</th></tr></thead>
            <tbody>
              <tr><td>INT8 W8A8 (No SmoothQuant)</td><td>0.4968 (1.64)</td><td>0.1558 (1.17) @ step 5</td><td>3,118.0 tok/s/chip</td><td>31.25%</td><td><span class="badge-pass">PASS (1/1)</span></td></tr>
              <tr><td><strong>INT8 W8A8 + SmoothQuant (3.4x cut)</strong></td><td><strong>0.4719 (1.60)</strong></td><td>0.1809 &rarr; <strong>0.1383</strong> @ step 10</td><td><strong>3,346.6 tok/s/chip</strong></td><td><strong>33.55%</strong></td><td><span class="badge-pass">PASS (1/1)</span></td></tr>
            </tbody>
          </table></div>

          <h2 id="multi-chip-v5e8">3. 8-Chip Distributed Training (Cloud TPU v5e-8, 128 GB Total HBM)</h2>
          <p>Measured with <code>ParallelTrainer</code> (<code>jax.lax.scan</code> over decoder layers, <code>batch=8 x seq_len=512 = 4,096 tok/step</code>). 8-chip FSDP unlocks unquantized <strong>7B BF16</strong> on 16 GB/chip hardware and proves INT8 W8A8 matches BF16 convergence (both <code>PPL 1.08</code>):</p>
          <div class="table-wrap"><table>
            <thead><tr><th>Model</th><th>Strategy &amp; Precision</th><th>Weights / Chip</th><th>Throughput (Avg / Peak)</th><th>Hardware MFU</th><th>SQL Val Loss (PPL)</th><th>Compile-Once</th></tr></thead>
            <tbody>
              <tr><td><strong>Qwen2.5-7B</strong></td><td>8-Chip FSDP (BF16)</td><td>1,815.7 MB</td><td><strong>7,557.4 tok/s</strong> (7,793 peak)</td><td><strong>18.89% BF16</strong></td><td><strong><code>0.4108 &rarr; 0.0790</code> (1.08)</strong></td><td><span class="badge-pass">PASS (1/1)</span></td></tr>
              <tr><td><strong>Qwen2.5-7B</strong></td><td>8-Chip FSDP (INT8 W8A8)</td><td><strong>973.5 MB</strong></td><td><strong>7,346.9 tok/s</strong> (8,038 peak)</td><td>9.21% INT8</td><td><strong><code>0.4375 &rarr; 0.0814</code> (1.08)</strong></td><td><span class="badge-pass">PASS (1/1)</span></td></tr>
              <tr><td><strong>Qwen2.5-3B</strong></td><td>8-Chip FSDP (INT8 W8A8)</td><td>405.4 MB</td><td><strong>10,940.5 tok/s</strong> (12,449 peak)</td><td>5.86% INT8</td><td>Alpaca <code>0.9397 &rarr; 0.9405</code></td><td><span class="badge-pass">PASS (1/1)</span></td></tr>
              <tr><td><strong>Qwen2.5-3B</strong></td><td>8-Chip pmap DP (INT8 W8A8)</td><td>3,356.1 MB</td><td><strong>36,664.7 tok/s</strong> peak (111.7 ms)</td><td>—</td><td><strong><code>0.5342 &rarr; 0.1996</code> (1.22)</strong></td><td><code>PmapSharding</code></td></tr>
            </tbody>
          </table></div>
        `
      },
      {
        id: "comparison-roadmap",
        title: "Comparison vs. Tunix / MaxText & Roadmap",
        lead: "Where Tensora fits in the Cloud TPU ecosystem, current v1 limitations, and v2 expansion tracks.",
        html: `
          <h2 id="vs-tunix">Tensora vs. Google Tunix &amp; MaxText</h2>
          <p><strong>Tunix</strong> is a modular JAX post-training framework (SFT, DPO, GRPO, distillation) and <strong>MaxText</strong> is a pod-scale pretraining engine. <strong>Tensora</strong> plays the role <strong>Unsloth</strong> plays next to TRL on GPUs: a turnkey 1–8 chip Cloud TPU LoRA/QLoRA CLI with built-in systems guardrails.</p>
          <div class="table-wrap"><table>
            <thead><tr><th>Dimension</th><th>Tensora</th><th>Google Tunix + Qwix</th><th>MaxText</th></tr></thead>
            <tbody>
              <tr><td><strong>Target Scale</strong></td><td>1–8 Cloud TPU chips (Colab / Kaggle / v5e / v6e)</td><td>Modular SFT / RL / Pod post-training</td><td>64–1024+ chip pretraining pods</td></tr>
              <tr><td><strong>HF &rarr; Verified PEFT</strong></td><td>1 command (safetensors + tokenizer + card + PyTorch audit)</td><td>Manual pipeline &amp; export wiring</td><td>Orbax + conversion scripts</td></tr>
              <tr><td><strong>Compile-Once Contract</strong></td><td>Built-in hard assertion (<code>&lt;= 1</code>)</td><td>Manual</td><td>Manual</td></tr>
              <tr><td><strong>Preflight HBM &amp; Lock Checks</strong></td><td><code>tensora doctor</code> + <code>tensora plan</code></td><td>—</td><td>—</td></tr>
            </tbody>
          </table></div>

          <h2 id="limitations">Current v1 Limitations</h2>
          <ul>
            <li><strong>Dense decoders &amp; SFT only in v1</strong> (Gemma 2/3, MoE, and DPO/SimPO/GRPO are scheduled for v2).</li>
            <li><strong>INT4 / NF4</strong> is weight compression with BF16 dequant (not native INT4 systolic compute).</li>
            <li><strong>Attention</strong> uses portable XLA <code>lax.scan</code> tiling (<code>O(S)</code> memory); custom Pallas Splash Attention for <code>2K–4K+</code> context is planned for v2.</li>
            <li><strong>Multi-chip</strong> supports single-host 1D <code>"data"</code> mesh (DP &amp; FSDP); multi-host pods (<code>v5e-16+</code>) are planned for v2.</li>
          </ul>

          <h2 id="v2-roadmap">v2 Expansion Roadmap</h2>
          <ol>
            <li><strong>Zero-Extra-HBM DPO / SimPO / GRPO:</strong> Compute DPO reference logits by bypassing the LoRA branch on the frozen INT8 base weights with <strong>0 MB</strong> extra model HBM.</li>
            <li><strong>Live Multi-Chip &amp; TPU v6e-1 Benchmarks:</strong> 8-chip v5e-8 FSDP/DP scaling tables and 32 GB v6e-1 BF16 vs INT8 comparisons.</li>
            <li><strong>Pallas TPU Splash Attention:</strong> Hardware-fused TPU attention kernels for <code>seq_len &gt;= 2048</code>.</li>
            <li><strong>Gemma 2/3 &amp; MoE Support:</strong> Logit softcapping, sliding-window attention, and static-capacity TPU MoE routing.</li>
          </ol>
        `
      }
    ]
  }
];
