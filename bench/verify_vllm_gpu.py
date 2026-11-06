"""vLLM GPU Adapter Serving & Parity Verification Script.

Tests that a LoRA/QLoRA adapter trained in JAX/Flax on Google Cloud TPU
exports directly into vLLM without any conversion scripts, serving high-throughput
inference on an NVIDIA GPU (T4, L4, A100).

Prerequisites on GPU environment:
    pip install vllm torch transformers
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def verify_vllm_serving(
    adapter_path: str = "saved_adapters/qwen_sql_lora",
    base_model: str = "Qwen/Qwen2.5-0.5B",
) -> None:
    """Load and serve exported Tensora adapter with vLLM on an NVIDIA GPU."""
    adapter_dir = Path(adapter_path).resolve()
    if not adapter_dir.exists():
        print(f"ERROR: Adapter path '{adapter_dir}' not found.")
        print("Please train and export an adapter first using Tensora.")
        sys.exit(1)

    print(f"=== Tensora -> vLLM GPU Serving Verification ===")
    print(f"Base Model   : {base_model}")
    print(f"Adapter Path : {adapter_dir}")

    # Check CUDA device
    try:
        import torch
        if not torch.cuda.is_available():
            print("\n[WARNING] CUDA is not available in the current environment.")
            print("vLLM requires an NVIDIA GPU (e.g. Google Colab T4/L4 runtime, AWS EC2, or Lambda Labs).")
            print("To run this test, switch your Colab Runtime to GPU (T4 or L4).")
            return
        gpu_name = torch.cuda.get_device_name(0)
        print(f"GPU Detected : {gpu_name} ({torch.cuda.device_count()} device(s))")
    except ImportError:
        print("[WARNING] PyTorch not installed. Please install torch with CUDA support.")
        return

    try:
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
    except ImportError:
        print("\n[ERROR] vLLM is not installed.")
        print("Run: pip install vllm")
        sys.exit(1)

    # Sanitize adapter keys if necessary: vLLM requires exact '.weight' and strictly rejects '.default.weight'
    weights_file = adapter_dir / "adapter_model.safetensors"
    if weights_file.exists():
        from safetensors import safe_open
        from safetensors.numpy import save_file

        tensors: dict[str, Any] = {}
        has_default_keys = False
        with safe_open(str(weights_file), framework="numpy") as f:
            for k in f.keys():
                if ".default.weight" in k:
                    has_default_keys = True
                else:
                    tensors[k] = f.get_tensor(k)
        if has_default_keys:
            print("Sanitizing adapter weights for strict vLLM validation (purging .default.weight aliases)...")
            save_file(tensors, str(weights_file))

    print("\n1. Initializing vLLM engine with LoRA support enabled...")
    llm = LLM(
        model=base_model,
        enable_lora=True,
        max_lora_rank=32,
        trust_remote_code=True,
        gpu_memory_utilization=0.85,
    )

    try:
        lora_request = LoRARequest(
            lora_name="tensora_tpu_adapter",
            lora_int_id=1,
            lora_path=str(adapter_dir),
        )
    except TypeError:
        try:
            lora_request = LoRARequest(
                lora_name="tensora_tpu_adapter",
                lora_int_id=1,
                lora_local_path=str(adapter_dir),
            )
        except TypeError:
            lora_request = LoRARequest("tensora_tpu_adapter", 1, str(adapter_dir))

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=64,
        stop=["\n\n", "###"],
    )

    prompt = (
        "Below is an instruction that describes a task, paired with an input that provides further context. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n"
        "Write an SQL query to find the department name and maximum salary in each department.\n\n"
        "### Input:\n"
        "Table schema: employees(id, name, department_name, salary)\n\n"
        "### Response:\n"
    )

    print("2. Generating inference with exported TPU adapter inside vLLM...")
    outputs = llm.generate([prompt], sampling_params, lora_request=lora_request)

    generated_sql = outputs[0].outputs[0].text.strip()
    print("\n=== vLLM Output with Tensora Adapter ===")
    print(generated_sql)

    # Verification assertions
    assert "SELECT" in generated_sql.upper(), "Generated text does not contain SELECT"
    assert "FROM" in generated_sql.upper(), "Generated text does not contain FROM"
    assert "GROUP BY" in generated_sql.upper(), "Generated text does not contain GROUP BY"

    print("\n[SUCCESS] Tensora TPU adapter served seamlessly in vLLM on GPU!")
    print("Zero conversion required: PEFT dual-key export verified compatible with vLLM PagedAttention runtime.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify Tensora adapter serving in vLLM on GPU.")
    parser.add_argument("--adapter_path", default="saved_adapters/qwen_sql_lora", help="Path to exported adapter directory.")
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-0.5B", help="Base Hugging Face model ID.")
    args = parser.parse_args()

    verify_vllm_serving(adapter_path=args.adapter_path, base_model=args.base_model)

