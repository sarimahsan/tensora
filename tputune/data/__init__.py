"""tputune data package: sequence packing, batching, and dataset templating."""

from tputune.data.dataset import (
    format_instruction_prompt,
    get_demo_sql_dataset,
    tokenize_pairs,
)
from tputune.data.packer import (
    PackedBatch,
    TokenizedExample,
    create_packed_batches,
    pack_examples_into_rows,
)

__all__ = [
    "PackedBatch",
    "TokenizedExample",
    "create_packed_batches",
    "format_instruction_prompt",
    "get_demo_sql_dataset",
    "pack_examples_into_rows",
    "tokenize_pairs",
]
