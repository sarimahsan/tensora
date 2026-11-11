"""tensora command-line interface package (`doctor`, `plan`, `train`, `eval`, `export`)."""

from tensora.cli.diagnostics import (
    TPU_CHIP_SPECS,
    TPU_PRICING_LAST_CHECKED,
    TPU_PRICING_SOURCE,
    compute_mfu_and_cost,
    detect_chip_generation,
    estimate_plan,
    format_doctor_report,
    format_plan_report,
    run_doctor,
)
from tensora.cli.main import build_parser, main

__all__ = [
    "TPU_CHIP_SPECS",
    "TPU_PRICING_LAST_CHECKED",
    "TPU_PRICING_SOURCE",
    "build_parser",
    "compute_mfu_and_cost",
    "detect_chip_generation",
    "estimate_plan",
    "format_doctor_report",
    "format_plan_report",
    "main",
    "run_doctor",
]
