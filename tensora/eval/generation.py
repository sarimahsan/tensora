"""Greedy autoregressive generation with static-shape KV caching."""

from __future__ import annotations

from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from tensora.model.attention import LayerKVCache
from tensora.model.config import ModelConfig
from tensora.model.decoder import CausalLM


def init_kv_caches(
    config: ModelConfig,
    batch_size: int,
    max_seq_len: int,
    dtype: jnp.dtype = jnp.bfloat16,
) -> list[LayerKVCache]:
    """Allocate zero-initialized static-shape KV caches for all decoder layers."""
    cache_shape = (
        batch_size,
        max_seq_len,
        config.num_key_value_heads,
        config.effective_head_dim,
    )
    return [
        LayerKVCache(
            k=jnp.zeros(cache_shape, dtype=dtype),
            v=jnp.zeros(cache_shape, dtype=dtype),
        )
        for _ in range(config.num_hidden_layers)
    ]


@nnx.jit
def _decode_one_token(
    model: CausalLM,
    token_ids: jax.Array,
    kv_caches: list[LayerKVCache],
    cache_index: jax.Array,
) -> tuple[jax.Array, list[LayerKVCache]]:
    """JIT-compiled single-token decode step with static KV cache shapes."""
    logits, updated_caches = model(
        token_ids,
        kv_caches=kv_caches,
        cache_index=cache_index,
    )
    next_token = jnp.argmax(logits[:, -1, :], axis=-1, keepdims=True).astype(jnp.int32)
    assert updated_caches is not None
    return next_token, updated_caches


def generate_greedy(
    model: CausalLM,
    input_ids: jax.Array,
    max_new_tokens: int,
    *,
    eos_token_id: int | list[int] | None = None,
    use_cache: bool = True,
) -> jax.Array:
    """Autoregressively generate tokens using greedy argmax decoding.

    Args:
        model: Loaded `CausalLM` instance.
        input_ids: Prompt token IDs of shape (batch, prompt_len).
        max_new_tokens: Number of new tokens to generate.
        eos_token_id: Optional EOS token ID (or list of IDs) to stop early when all batch items finish.
        use_cache: If True, uses static-shape KV cache; if False, recomputes full sequence each step.

    Returns:
        Full sequence of token IDs of shape (batch, prompt_len + generated_len).
    """
    if max_new_tokens <= 0:
        return input_ids

    batch_size, prompt_len = input_ids.shape
    max_seq_len = prompt_len + max_new_tokens

    eos_ids: set[int] = set()
    if isinstance(eos_token_id, int):
        eos_ids.add(eos_token_id)
    elif isinstance(eos_token_id, (list, tuple)):
        eos_ids.update(int(x) for x in eos_token_id)

    if not use_cache:
        tokens = input_ids.astype(jnp.int32)
        finished = np.zeros((batch_size,), dtype=bool)
        for _ in range(max_new_tokens):
            logits, _ = model(tokens)
            next_token = jnp.argmax(logits[:, -1, :], axis=-1, keepdims=True).astype(jnp.int32)
            tokens = jnp.concatenate([tokens, next_token], axis=1)
            if eos_ids:
                next_np = np.asarray(next_token[:, 0])
                for eid in eos_ids:
                    finished |= next_np == eid
                if np.all(finished):
                    break
        return tokens

    # Static-shape KV-cached generation:
    # 1. Prefill prompt into static KV cache at offset 0
    kv_caches = init_kv_caches(
        model.config,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        dtype=model.dtype,
    )
    logits, kv_caches_opt = model(
        input_ids.astype(jnp.int32),
        kv_caches=kv_caches,
        cache_index=jnp.asarray(0, dtype=jnp.int32),
    )
    assert kv_caches_opt is not None
    kv_caches = kv_caches_opt

    next_token = jnp.argmax(logits[:, -1, :], axis=-1, keepdims=True).astype(jnp.int32)
    generated: list[jax.Array] = [input_ids.astype(jnp.int32), next_token]

    finished = np.zeros((batch_size,), dtype=bool)
    if eos_ids:
        next_np = np.asarray(next_token[:, 0])
        for eid in eos_ids:
            finished |= next_np == eid

    # 2. Decode subsequent tokens one by one with static shapes (compiles once)
    for step in range(1, max_new_tokens):
        if eos_ids and np.all(finished):
            break
        cur_pos = jnp.asarray(prompt_len + step - 1, dtype=jnp.int32)
        next_token, kv_caches = _decode_one_token(
            model,
            next_token,
            kv_caches,
            cur_pos,
        )
        generated.append(next_token)
        if eos_ids:
            next_np = np.asarray(next_token[:, 0])
            for eid in eos_ids:
                finished |= next_np == eid

    return jnp.concatenate(generated, axis=1)


def generate_text(
    model: CausalLM,
    tokenizer: Any,
    prompt: str,
    *,
    max_new_tokens: int = 64,
    use_cache: bool = True,
) -> str:
    """Tokenize a text prompt, run greedy generation, and decode the completion."""
    encoded = tokenizer(prompt, return_tensors="np")
    input_ids = jnp.asarray(encoded["input_ids"], dtype=jnp.int32)
    output_ids = generate_greedy(
        model,
        input_ids,
        max_new_tokens=max_new_tokens,
        eos_token_id=model.config.eos_token_id,
        use_cache=use_cache,
    )
    return tokenizer.decode(np.asarray(output_ids[0]), skip_special_tokens=True)


@nnx.jit
def _jit_next_token_standalone(model: Any, padded_ids: jax.Array, last_pos: jax.Array) -> jax.Array:
    """Fallback compiled greedy next-token predictor when no `Trainer` instance is provided."""
    if hasattr(model, "forward_hidden") and hasattr(model, "_compute_logits"):
        hidden = model.forward_hidden(padded_ids)
        h_last = jnp.take(hidden, last_pos, axis=1)
        logits_last = model._compute_logits(h_last[:, None, :])
        return jnp.argmax(logits_last[0, 0, :])
    logits, _ = model(padded_ids)
    return jnp.argmax(logits[0, last_pos, :])


def evaluate_generation(
    model: Any,
    tokenizer: Any,
    test_pairs: list[tuple[str, str]],
    eval_task: str = "auto",
    max_new_tokens: int = 64,
    eval_seq_len: int = 256,
    *,
    trainer: Any | None = None,
    decode_buckets: tuple[int, ...] = (128, 256, 512),
) -> dict[str, Any]:
    """Evaluate generation on a held-out test split using bucketed static-shape JIT decoding.

    Uses fixed length buckets (e.g. 128, 256, 512) so variable prompt lengths compile at
    most once per bucket across the entire run.
    """
    if not test_pairs:
        return {}

    total = len(test_pairs)
    if eval_task == "auto":
        is_sql_task = any(
            ("SELECT " in target.upper() and "FROM " in target.upper())
            for _, target in test_pairs[: min(5, total)]
        )
        task = "sql" if is_sql_task else "general"
    else:
        task = eval_task.lower()

    eos_ids: set[int] = set()
    for candidate in (getattr(tokenizer, "eos_token_id", None), getattr(model.config, "eos_token_id", None)):
        if isinstance(candidate, int):
            eos_ids.add(candidate)
        elif isinstance(candidate, (list, tuple, set)):
            eos_ids.update(int(x) for x in candidate if x is not None)
    eos_str = getattr(tokenizer, "eos_token", None) or ""

    buckets = tuple(sorted(set(int(b) for b in (trainer.decode_buckets if trainer is not None else decode_buckets))))
    correct_syntax = 0
    exact_matches = 0

    task_desc = "SQL queries" if task == "sql" else "instruction responses"
    print(
        f"\n--- Evaluating {total} held-out {task_desc} "
        f"(bucketed static-shape JIT decode, buckets={list(buckets)}) ---"
    )

    for i, (prompt, target_text) in enumerate(test_pairs[:total]):
        print(f"  [Eval {i+1}/{total}] Generating completion...", end="\r", flush=True)
        prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)

        req_len = len(prompt_tokens) + max_new_tokens + 1
        bucket_len = buckets[-1]
        for b in buckets:
            if b >= req_len:
                bucket_len = b
                break

        max_prompt = bucket_len - max_new_tokens - 1
        if len(prompt_tokens) > max_prompt:
            prompt_tokens = prompt_tokens[:max_prompt]

        buf = np.zeros((1, bucket_len), dtype=np.int32)
        cur_len = len(prompt_tokens)
        buf[0, :cur_len] = prompt_tokens
        generated_ids: list[int] = []

        for _ in range(max_new_tokens):
            padded_arr = jnp.asarray(buf, dtype=jnp.int32)
            pos_arr = jnp.asarray(cur_len - 1, dtype=jnp.int32)
            if trainer is not None:
                next_tok_arr = trainer.decode_next_token(padded_arr, pos_arr)
            else:
                next_tok_arr = _jit_next_token_standalone(model, padded_arr, pos_arr)
            next_token = int(jax.device_get(next_tok_arr))
            generated_ids.append(next_token)
            if next_token in eos_ids or cur_len >= bucket_len:
                break
            buf[0, cur_len] = next_token
            cur_len += 1

            tok_str = tokenizer.decode([next_token])
            if task == "sql":
                if ";" in tok_str or "\n\n" in tok_str:
                    break
            else:
                if "\n\n###" in tok_str or (eos_str and eos_str in tok_str):
                    break

        raw_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        if task == "sql":
            first_stmt = raw_text.split(";")[0].strip()
            stmt_upper = first_stmt.upper()
            starts_sql = stmt_upper.startswith("SELECT") or stmt_upper.startswith("WITH")
            has_from = " FROM " in stmt_upper or "\nFROM " in stmt_upper
            balanced_quotes = (first_stmt.count("'") % 2 == 0) and (first_stmt.count('"') % 2 == 0)
            is_valid = starts_sql and has_from and balanced_quotes

            norm_gen = " ".join(stmt_upper.split())
            norm_tgt = " ".join(target_text.strip().rstrip(";").strip().upper().split())
            is_exact = norm_gen == norm_tgt

            if is_valid:
                correct_syntax += 1
            if is_exact:
                exact_matches += 1

            match_tag = " [EXACT MATCH]" if is_exact else ""
            print(
                f"  [Eval {i+1}/{total} | bucket={bucket_len}] Valid SQL: {is_valid}{match_tag} | Output: {first_stmt[:60]}..."
            )
        else:
            clean_out = raw_text.split("\n\n###")[0].strip()
            is_non_empty = len(clean_out) > 0
            norm_gen = " ".join(clean_out.lower().split())
            norm_tgt = " ".join(target_text.strip().lower().split())
            is_exact = (norm_gen == norm_tgt) or (norm_tgt in norm_gen) or (norm_gen in norm_tgt)

            if is_non_empty:
                correct_syntax += 1
            if is_exact:
                exact_matches += 1

            match_tag = " [MATCH]" if is_exact else ""
            print(
                f"  [Eval {i+1}/{total} | bucket={bucket_len}]{match_tag} Target: {target_text[:35]}... | Output: {clean_out[:45]}..."
            )

    syntax_acc = (correct_syntax / float(total)) * 100.0
    exact_acc = (exact_matches / float(total)) * 100.0
    if task == "sql":
        print(
            f"SQL Syntax Success Rate: {syntax_acc:.1f}% ({correct_syntax}/{total}) | Exact Match: {exact_acc:.1f}% ({exact_matches}/{total})"
        )
    else:
        print(
            f"Completion Quality Rate: {syntax_acc:.1f}% ({correct_syntax}/{total}) | Target Match: {exact_acc:.1f}% ({exact_matches}/{total})"
        )
    return {"syntax_acc": syntax_acc, "exact_acc": exact_acc, "task": task}


def evaluate_zero_shot_sql(
    model: Any,
    tokenizer: Any,
    test_pairs: list[tuple[str, str]],
    max_new_tokens: int = 48,
    eval_seq_len: int = 256,
    *,
    trainer: Any | None = None,
) -> float:
    """Backward-compatible wrapper for SQL evaluation."""
    res = evaluate_generation(
        model,
        tokenizer,
        test_pairs,
        eval_task="sql",
        max_new_tokens=max_new_tokens,
        eval_seq_len=eval_seq_len,
        trainer=trainer,
    )
    return float(res.get("syntax_acc", 0.0))

