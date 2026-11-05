"""Greedy autoregressive generation with static-shape KV caching."""

from __future__ import annotations

from typing import Any

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from tputune.model.attention import LayerKVCache
from tputune.model.config import ModelConfig
from tputune.model.decoder import CausalLM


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

