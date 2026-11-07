"""Tensora quantization package: INT8 and INT4 (NF4) weight-only QLoRA and memory profiling."""

from tensora.runtime import apply_jax_compat_shims

apply_jax_compat_shims()

from tensora.quant.int4 import (
    NF4_CODEBOOK_VALUES,
    QuantizedLinear4Bit,
    dequantize_weight_int4,
    get_nf4_codebook,
    quantize_lora_model_int4,
    quantize_model_int4,
    quantize_weight_int4,
)
from tensora.quant.int8 import (
    QuantizedLinear,
    dequantize_weight_int8,
    quantize_activation_int8,
    quantize_lora_model_int8,
    quantize_model_int8,
    quantize_weight_int8,
)
from tensora.quant.metrics import format_memory_report, measure_model_memory

__all__ = [
    "NF4_CODEBOOK_VALUES",
    "QuantizedLinear",
    "QuantizedLinear4Bit",
    "dequantize_weight_int4",
    "dequantize_weight_int8",
    "format_memory_report",
    "get_nf4_codebook",
    "measure_model_memory",
    "quantize_activation_int8",
    "quantize_lora_model_int4",
    "quantize_lora_model_int8",
    "quantize_model_int4",
    "quantize_model_int8",
    "quantize_weight_int4",
    "quantize_weight_int8",
]
