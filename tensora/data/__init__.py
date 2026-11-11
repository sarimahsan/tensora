"""tensora data package: sequence packing, batching, and dataset templating."""

from tensora.data.dataset import (
    format_chatml_prompt,
    format_example_to_pair,
    format_instruction_prompt,
    get_demo_alpaca_dataset,
    get_demo_sql_dataset,
    load_finetune_dataset,
    load_sql_dataset,
    tokenize_pairs,
)
from tensora.data.packer import (
    PackedBatch,
    TokenizedExample,
    create_packed_batches,
    format_loss_mask_preview,
    inspect_loss_mask,
    pack_examples_into_rows,
)

__all__ = [
    "PackedBatch",
    "TokenizedExample",
    "create_packed_batches",
    "format_chatml_prompt",
    "format_example_to_pair",
    "format_instruction_prompt",
    "format_loss_mask_preview",
    "get_demo_alpaca_dataset",
    "get_demo_sql_dataset",
    "inspect_loss_mask",
    "load_finetune_dataset",
    "load_sql_dataset",
    "pack_examples_into_rows",
    "tokenize_pairs",
]
