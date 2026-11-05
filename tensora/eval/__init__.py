"""Evaluation, generation, and PyTorch parity verification utilities."""

from tensora.eval.generation import generate_greedy, generate_text, init_kv_caches
from tensora.eval.parity import (
    ParityReport,
    build_hf_reference_model,
    check_layerwise_parity,
    check_logit_parity,
    check_peft_parity,
)

__all__ = [
    "ParityReport",
    "build_hf_reference_model",
    "check_layerwise_parity",
    "check_logit_parity",
    "check_peft_parity",
    "generate_greedy",
    "generate_text",
    "init_kv_caches",
]
