"""Sequence packing algorithm for recompile-free, zero-waste TPU training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple, Sequence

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


def inspect_loss_mask(packed_batches: Sequence[PackedBatch]) -> dict[str, int | float]:
    """Compute token statistics for completion-only loss masking across packed batches."""
    total_positions = 0
    non_pad_tokens = 0
    trained_tokens = 0

    for batch in packed_batches:
        seg = np.asarray(batch.segment_ids)
        mask = np.asarray(batch.loss_mask)
        total_positions += int(seg.size)
        non_pad_tokens += int(np.sum(seg > 0))
        trained_tokens += int(np.sum(mask > 0.0))

    masked_prompt_tokens = max(0, non_pad_tokens - trained_tokens)
    pad_tokens = max(0, total_positions - non_pad_tokens)
    trained_fraction_non_pad = (
        trained_tokens / float(non_pad_tokens) if non_pad_tokens > 0 else 0.0
    )
    trained_fraction_total = (
        trained_tokens / float(total_positions) if total_positions > 0 else 0.0
    )
    packing_efficiency = (
        non_pad_tokens / float(total_positions) if total_positions > 0 else 0.0
    )

    return {
        "total_positions": total_positions,
        "non_pad_tokens": non_pad_tokens,
        "trained_tokens": trained_tokens,
        "masked_prompt_tokens": masked_prompt_tokens,
        "pad_tokens": pad_tokens,
        "trained_fraction_non_pad": trained_fraction_non_pad,
        "trained_fraction_total": trained_fraction_total,
        "packing_efficiency": packing_efficiency,
    }


def format_loss_mask_preview(
    packed_batches: Sequence[PackedBatch],
    tokenizer: Any | None = None,
    *,
    max_samples: int = 2,
) -> str:
    """Format a human-readable loss-mask preview showing masked (-100) vs trained tokens."""
    stats = inspect_loss_mask(packed_batches)
    trained_pct = stats["trained_fraction_non_pad"] * 100.0
    total_pct = stats["trained_fraction_total"] * 100.0
    pack_eff = stats["packing_efficiency"] * 100.0

    lines = [
        "=== Loss-Mask & Sequence Packing Preview ===",
        (
            f"  Trained Target Tokens : {stats['trained_tokens']:,} / {stats['non_pad_tokens']:,} "
            f"active tokens ({trained_pct:.1f}% of non-pad, {total_pct:.1f}% of total buffer)"
        ),
        (
            f"  Masked Prompt Tokens  : {stats['masked_prompt_tokens']:,} (label = -100) | "
            f"Pad Tokens: {stats['pad_tokens']:,} | Packing Efficiency: {pack_eff:.1f}%"
        ),
    ]

    if stats["trained_tokens"] == 0:
        lines.append(
            "  [WARNING] 0.0% of tokens are trained on (all labels are -100)! "
            "Check your chat template or completion formatting."
        )
    elif stats["trained_fraction_non_pad"] > 0.95:
        lines.append(
            "  [WARNING] >95% of non-pad tokens are trained on! "
            "Prompt tokens may not be masked out of the loss."
        )

    if not packed_batches or max_samples <= 0:
        return "\n".join(lines)

    first_batch = packed_batches[0]
    inputs_np = np.asarray(first_batch.input_ids[0])
    mask_np = np.asarray(first_batch.loss_mask[0])
    seg_np = np.asarray(first_batch.segment_ids[0])

    unique_segs = [int(s) for s in np.unique(seg_np) if s > 0][:max_samples]

    def _decode(toks: list[int]) -> str:
        if not toks:
            return ""
        if tokenizer is not None and hasattr(tokenizer, "decode"):
            text = str(tokenizer.decode(toks, skip_special_tokens=False))
        else:
            text = " ".join(str(t) for t in toks)
        text = text.replace("\n", "\\n")
        return (text[:80] + "...") if len(text) > 83 else text

    for idx, seg_id in enumerate(unique_segs, start=1):
        positions = np.where(seg_np == seg_id)[0]
        if len(positions) == 0:
            continue
        start_pos = int(positions[0])
        end_pos = int(positions[-1]) + 1

        prompt_toks: list[int] = [int(inputs_np[start_pos])]
        target_toks: list[int] = []
        for p in range(start_pos, end_pos - 1):
            next_tok = int(inputs_np[p + 1])
            if mask_np[p] > 0.0:
                target_toks.append(next_tok)
            else:
                prompt_toks.append(next_tok)

        lines.append(
            f"  [Sample {idx} | seg={seg_id}] "
            f"[-100 MASKED ({len(prompt_toks)} tok): \"{_decode(prompt_toks)}\"] "
            f"-> [TRAIN ({len(target_toks)} tok): \"{_decode(target_toks)}\"]"
        )

    return "\n".join(lines)


