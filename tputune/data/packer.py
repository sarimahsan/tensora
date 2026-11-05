"""Sequence packing algorithm for recompile-free, zero-waste TPU training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np


class PackedBatch(NamedTuple):
    """A fixed-shape batch of packed sequences with segment IDs and loss masks (JAX PyTree)."""

    input_ids: jax.Array    # (batch_size, max_seq_len) int32
    labels: jax.Array       # (batch_size, max_seq_len) int32
    segment_ids: jax.Array  # (batch_size, max_seq_len) int32
    loss_mask: jax.Array    # (batch_size, max_seq_len) float32

    @property
    def batch_size(self) -> int:
        return self.input_ids.shape[0]

    @property
    def seq_len(self) -> int:
        return self.input_ids.shape[1]


@dataclass
class TokenizedExample:
    """Single prompt-completion token sequence."""

    prompt_ids: list[int]
    completion_ids: list[int]

    @property
    def total_len(self) -> int:
        return len(self.prompt_ids) + len(self.completion_ids)


def pack_examples_into_rows(
    examples: Sequence[TokenizedExample],
    max_seq_len: int,
    *,
    pad_token_id: int = 0,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Greedily pack variable-length prompt+completion sequences into fixed-length rows.

    Returns:
        List of tuples: (row_inputs, row_labels, row_segments, row_loss_mask),
        each of shape (max_seq_len,).
    """
    rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    # Current working row buffers
    cur_inputs = np.full((max_seq_len,), pad_token_id, dtype=np.int32)
    cur_labels = np.full((max_seq_len,), -100, dtype=np.int32)
    cur_segments = np.zeros((max_seq_len,), dtype=np.int32)
    cur_mask = np.zeros((max_seq_len,), dtype=np.float32)

    cur_pos = 0
    cur_segment_id = 1

    for ex in examples:
        tokens = ex.prompt_ids + ex.completion_ids
        total_len = len(tokens)
        prompt_len = len(ex.prompt_ids)

        if total_len > max_seq_len:
            # Truncate if a single example exceeds max_seq_len
            tokens = tokens[:max_seq_len]
            prompt_len = min(prompt_len, max_seq_len)
            total_len = max_seq_len

        # If example doesn't fit in current row, commit row and start new one
        if cur_pos + total_len > max_seq_len:
            rows.append((cur_inputs, cur_labels, cur_segments, cur_mask))
            cur_inputs = np.full((max_seq_len,), pad_token_id, dtype=np.int32)
            cur_labels = np.full((max_seq_len,), -100, dtype=np.int32)
            cur_segments = np.zeros((max_seq_len,), dtype=np.int32)
            cur_mask = np.zeros((max_seq_len,), dtype=np.float32)
            cur_pos = 0
            cur_segment_id = 1

        # Fill inputs and segment IDs
        end_pos = cur_pos + total_len
        cur_inputs[cur_pos:end_pos] = tokens
        cur_segments[cur_pos:end_pos] = cur_segment_id

        # Compute next-token prediction labels and completion-only loss mask
        # Tokens from cur_pos to (end_pos - 1) predict token at position + 1
        for i in range(total_len - 1):
            idx = cur_pos + i
            target_token = tokens[i + 1]
            if (i + 1) >= prompt_len:
                # Completion token: compute loss
                cur_labels[idx] = target_token
                cur_mask[idx] = 1.0
            else:
                # Prompt token: mask out of loss calculation
                cur_labels[idx] = -100
                cur_mask[idx] = 0.0

        # Boundary token at (end_pos - 1) has no target inside this segment -> label -100
        cur_labels[end_pos - 1] = -100
        cur_mask[end_pos - 1] = 0.0

        cur_pos = end_pos
        cur_segment_id += 1

    # Commit any remaining row
    if cur_pos > 0:
        rows.append((cur_inputs, cur_labels, cur_segments, cur_mask))

    return rows


def create_packed_batches(
    examples: Sequence[TokenizedExample],
    max_seq_len: int,
    batch_size: int,
    *,
    pad_token_id: int = 0,
) -> list[PackedBatch]:
    """Pack examples and group into constant-shape `PackedBatch` objects."""
    rows = pack_examples_into_rows(examples, max_seq_len=max_seq_len, pad_token_id=pad_token_id)
    batches: list[PackedBatch] = []

    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        # Pad final partial batch to ensure static shapes
        while len(chunk) < batch_size:
            dummy_inputs = np.full((max_seq_len,), pad_token_id, dtype=np.int32)
            dummy_labels = np.full((max_seq_len,), -100, dtype=np.int32)
            dummy_segments = np.zeros((max_seq_len,), dtype=np.int32)
            dummy_mask = np.zeros((max_seq_len,), dtype=np.float32)
            chunk.append((dummy_inputs, dummy_labels, dummy_segments, dummy_mask))

        b_inputs = np.stack([r[0] for r in chunk], axis=0)
        b_labels = np.stack([r[1] for r in chunk], axis=0)
        b_segments = np.stack([r[2] for r in chunk], axis=0)
        b_mask = np.stack([r[3] for r in chunk], axis=0)

        batches.append(
            PackedBatch(
                input_ids=jnp.asarray(b_inputs, dtype=jnp.int32),
                labels=jnp.asarray(b_labels, dtype=jnp.int32),
                segment_ids=jnp.asarray(b_segments, dtype=jnp.int32),
                loss_mask=jnp.asarray(b_mask, dtype=jnp.float32),
            )
        )

    return batches

