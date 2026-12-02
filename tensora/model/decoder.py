"""Transformer Decoder (RMSNorm, SwiGLU MLP, DecoderLayer, CausalLM) in Flax NNX."""

from __future__ import annotations

from tensora.runtime import apply_jax_compat_shims

apply_jax_compat_shims()

from flax import nnx
import jax
import jax.numpy as jnp

from tensora.model.attention import GroupedQueryAttention, LayerKVCache
from tensora.model.config import ModelConfig
from tensora.model.norm import RMSNorm
from tensora.model.rope import (
    build_segment_position_ids,
    compute_inv_freq,
    compute_rope_cos_sin,
)


class SwiGLUMLP(nnx.Module):
    """Llama / Qwen2.5 SwiGLU Feed-Forward Network."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        empty_init: bool = False,
        rngs: nnx.Rngs,
    ) -> None:
        kernel_init = (
            (lambda rng, shape, dtype: jnp.zeros((1, 1), dtype=dtype))
            if empty_init
            else nnx.initializers.lecun_normal()
        )
        self.gate_proj = nnx.Linear(
            config.hidden_size,
            config.intermediate_size,
            use_bias=config.mlp_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=kernel_init,
            rngs=rngs,
        )
        self.up_proj = nnx.Linear(
            config.hidden_size,
            config.intermediate_size,
            use_bias=config.mlp_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=kernel_init,
            rngs=rngs,
        )
        self.down_proj = nnx.Linear(
            config.intermediate_size,
            config.hidden_size,
            use_bias=config.mlp_bias,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=kernel_init,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        gate = jax.nn.silu(self.gate_proj(x).astype(jnp.float32)).astype(x.dtype)
        up = self.up_proj(x)
        return self.down_proj(gate * up)


class DecoderLayer(nnx.Module):
    """Single pre-norm Transformer decoder block."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        empty_init: bool = False,
        rngs: nnx.Rngs,
    ) -> None:
        self.input_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, param_dtype=param_dtype
        )
        self.self_attn = GroupedQueryAttention(
            config, dtype=dtype, param_dtype=param_dtype, empty_init=empty_init, rngs=rngs
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, param_dtype=param_dtype
        )
        self.mlp = SwiGLUMLP(
            config, dtype=dtype, param_dtype=param_dtype, empty_init=empty_init, rngs=rngs
        )

    def __call__(
        self,
        hidden_states: jax.Array,
        cos: jax.Array,
        sin: jax.Array,
        segment_ids: jax.Array | None = None,
        layer_cache: LayerKVCache | None = None,
        cache_index: jax.Array | int | None = None,
    ) -> tuple[jax.Array, LayerKVCache | None]:
        residual = hidden_states
        normed = self.input_layernorm(hidden_states)
        attn_out, updated_cache = self.self_attn(
            normed,
            cos=cos,
            sin=sin,
            segment_ids=segment_ids,
            layer_cache=layer_cache,
            cache_index=cache_index,
        )
        hidden_states = residual + attn_out

        residual = hidden_states
        normed_post = self.post_attention_layernorm(hidden_states)
        mlp_out = self.mlp(normed_post)
        hidden_states = residual + mlp_out

        return hidden_states, updated_cache


try:
    _remat_layer_decorator = nnx.remat(policy=jax.checkpoint_policies.nothing_saveable)
except TypeError:
    _remat_layer_decorator = nnx.remat


@_remat_layer_decorator
def _remat_layer_forward(
    layer: DecoderLayer,
    hidden_states: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    segment_ids: jax.Array | None,
) -> jax.Array:
    """Rematerialized forward pass through a single DecoderLayer (saves activation memory)."""
    out, _ = layer(hidden_states, cos=cos, sin=sin, segment_ids=segment_ids)
    return out


class CausalLM(nnx.Module):
    """Llama / Qwen2.5 Causal Language Model in JAX / Flax NNX."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        empty_init: bool = False,
        gradient_checkpointing: bool = False,
        rngs: nnx.Rngs | None = None,
    ) -> None:
        if rngs is None:
            rngs = nnx.Rngs(0)
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.gradient_checkpointing = gradient_checkpointing

        embed_init = (
            (lambda rng, shape, dtype: jnp.zeros((1, 1), dtype=dtype))
            if empty_init
            else nnx.initializers.normal(stddev=0.02)
        )
        self.embed_tokens = nnx.Embed(
            num_embeddings=config.vocab_size,
            features=config.hidden_size,
            dtype=dtype,
            param_dtype=param_dtype,
            embedding_init=embed_init,
            rngs=rngs,
        )
        self.layers = [
            DecoderLayer(
                config,
                dtype=dtype,
                param_dtype=param_dtype,
                empty_init=empty_init,
                rngs=rngs,
            )
            for _ in range(config.num_hidden_layers)
        ]
        self.norm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, param_dtype=param_dtype
        )

        if config.tie_word_embeddings:
            self.lm_head = None
        else:
            kernel_init = (
                (lambda rng, shape, dtype: jnp.zeros((1, 1), dtype=dtype))
                if empty_init
                else nnx.initializers.lecun_normal()
            )
            self.lm_head = nnx.Linear(
                config.hidden_size,
                config.vocab_size,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                kernel_init=kernel_init,
                rngs=rngs,
            )

        self._inv_freq = compute_inv_freq(
            head_dim=config.effective_head_dim,
            rope_theta=config.rope_theta,
            rope_scaling=config.rope_scaling,
        )

    def gradient_checkpointing_enable(self) -> None:
        """Enable gradient checkpointing (rematerialization) to reduce activation memory."""
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        """Disable gradient checkpointing."""
        self.gradient_checkpointing = False

    def flash_attention_enable(self, block_size: int = 128) -> None:
        """Enable Tiled Online-Softmax GQA FlashAttention across all decoder layers."""
        for layer in self.layers:
            layer.self_attn.use_flash_attention = True
            layer.self_attn.flash_block_size = block_size

    def flash_attention_disable(self) -> None:
        """Disable FlashAttention and fall back to dense group-broadcast attention."""
        for layer in self.layers:
            layer.self_attn.use_flash_attention = False

    def _resolve_positions(
        self,
        batch_size: int,
        seq_len: int,
        position_ids: jax.Array | None = None,
        segment_ids: jax.Array | None = None,
        cache_index: jax.Array | int | None = None,
    ) -> jax.Array:
        if position_ids is not None:
            return position_ids
        if segment_ids is not None:
            return build_segment_position_ids(segment_ids)
        base_pos = jnp.arange(seq_len, dtype=jnp.int32)[None, :]
        if cache_index is not None:
            base_pos = base_pos + jnp.asarray(cache_index, dtype=jnp.int32)
        return jnp.broadcast_to(base_pos, (batch_size, seq_len))

    def _compute_logits(self, hidden_states: jax.Array) -> jax.Array:
        if self.lm_head is not None:
            return self.lm_head(hidden_states)
        embed_weight = self.embed_tokens.embedding.value.astype(hidden_states.dtype)
        return jnp.matmul(
            hidden_states.astype(jnp.float32),
            embed_weight.T.astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
        ).astype(hidden_states.dtype)

    def __call__(
        self,
        input_ids: jax.Array,
        position_ids: jax.Array | None = None,
        segment_ids: jax.Array | None = None,
        kv_caches: list[LayerKVCache] | None = None,
        cache_index: jax.Array | int | None = None,
    ) -> tuple[jax.Array, list[LayerKVCache] | None]:
        """Forward pass computing vocabulary logits and optional updated KV caches.

        Args:
            input_ids: Token IDs of shape (batch, seq_len).
            position_ids: Optional explicit RoPE positions of shape (batch, seq_len).
            segment_ids: Optional packed segment IDs of shape (batch, seq_len).
            kv_caches: Optional list of LayerKVCache per decoder layer.
            cache_index: Optional write offset into `kv_caches`.

        Returns:
            Tuple of (logits of shape (batch, seq_len, vocab_size), updated_kv_caches).
        """
        batch_size, seq_len = input_ids.shape
        hidden_states = self.embed_tokens(input_ids)

        pos_ids = self._resolve_positions(
            batch_size=batch_size,
            seq_len=seq_len,
            position_ids=position_ids,
            segment_ids=segment_ids,
            cache_index=cache_index,
        )
        cos, sin = compute_rope_cos_sin(pos_ids, self._inv_freq, dtype=hidden_states.dtype)

        new_caches: list[LayerKVCache] | None = [] if kv_caches is not None else None
        use_remat = self.gradient_checkpointing and (kv_caches is None)

        for idx, layer in enumerate(self.layers):
            if use_remat:
                hidden_states = _remat_layer_forward(
                    layer,
                    hidden_states,
                    cos,
                    sin,
                    segment_ids,
                )
            else:
                layer_cache = kv_caches[idx] if kv_caches is not None else None
                hidden_states, updated_cache = layer(
                    hidden_states,
                    cos=cos,
                    sin=sin,
                    segment_ids=segment_ids,
                    layer_cache=layer_cache,
                    cache_index=cache_index,
                )
                if new_caches is not None and updated_cache is not None:
                    new_caches.append(updated_cache)

        hidden_states = self.norm(hidden_states)
        logits = self._compute_logits(hidden_states)
        return logits, new_caches

    def forward_hidden(
        self,
        input_ids: jax.Array,
        position_ids: jax.Array | None = None,
        segment_ids: jax.Array | None = None,
    ) -> jax.Array:
        """Forward pass returning post-RMSNorm hidden states (B, S, H) without computing full logits."""
        batch_size, seq_len = input_ids.shape
        hidden_states = self.embed_tokens(input_ids)

        act_sharding = None
        s_mesh = getattr(self, "_sharding_mesh", None)
        s_axis = getattr(self, "_sharding_axis", "data")
        if s_mesh is not None and s_axis in s_mesh.shape:
            axis_size = int(s_mesh.shape[s_axis])
            if axis_size > 1 and (batch_size % axis_size == 0):
                from jax.sharding import NamedSharding, PartitionSpec as P

                act_sharding = NamedSharding(s_mesh, P(s_axis, None, None))
                hidden_states = jax.lax.with_sharding_constraint(hidden_states, act_sharding)

        pos_ids = self._resolve_positions(
            batch_size=batch_size,
            seq_len=seq_len,
            position_ids=position_ids,
            segment_ids=segment_ids,
            cache_index=None,
        )
        cos, sin = compute_rope_cos_sin(pos_ids, self._inv_freq, dtype=hidden_states.dtype)

        if getattr(self, "use_scanned_layers", False) and len(self.layers) >= 2:
            layer_gdef = nnx.graphdef(self.layers[0])
            layer_states = [nnx.state(l) for l in self.layers]
            t0_def = jax.tree_util.tree_structure(layer_states[0])
            if all(jax.tree_util.tree_structure(s) == t0_def for s in layer_states[1:]):
                stacked_state = jax.tree_util.tree_map(
                    lambda *xs: jnp.stack(xs, axis=0), *layer_states
                )

                def _scan_layer(h: jax.Array, l_state: Any) -> tuple[jax.Array, None]:
                    layer_view = nnx.merge(layer_gdef, l_state)
                    h_next, _ = layer_view(h, cos=cos, sin=sin, segment_ids=segment_ids)
                    if act_sharding is not None:
                        h_next = jax.lax.with_sharding_constraint(h_next, act_sharding)
                    return h_next, None

                step_body = (
                    jax.checkpoint(_scan_layer)
                    if self.gradient_checkpointing
                    else _scan_layer
                )
                hidden_states, _ = jax.lax.scan(step_body, hidden_states, stacked_state)
                return self.norm(hidden_states)

        for layer in self.layers:
            if self.gradient_checkpointing:
                hidden_states = _remat_layer_forward(
                    layer,
                    hidden_states,
                    cos,
                    sin,
                    segment_ids,
                )
            else:
                hidden_states, _ = layer(
                    hidden_states,
                    cos=cos,
                    sin=sin,
                    segment_ids=segment_ids,
                )
            if act_sharding is not None:
                hidden_states = jax.lax.with_sharding_constraint(hidden_states, act_sharding)

        return self.norm(hidden_states)

    def forward_with_intermediates(
        self,
        input_ids: jax.Array,
        position_ids: jax.Array | None = None,
        segment_ids: jax.Array | None = None,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        """Forward pass that records per-layer intermediate activations for parity debugging."""
        batch_size, seq_len = input_ids.shape
        intermediates: dict[str, jax.Array] = {}

        hidden_states = self.embed_tokens(input_ids)
        intermediates["embed_tokens"] = hidden_states

        pos_ids = self._resolve_positions(
            batch_size=batch_size,
            seq_len=seq_len,
            position_ids=position_ids,
            segment_ids=segment_ids,
        )
        cos, sin = compute_rope_cos_sin(pos_ids, self._inv_freq, dtype=hidden_states.dtype)

        for idx, layer in enumerate(self.layers):
            residual = hidden_states
            normed = layer.input_layernorm(hidden_states)
            intermediates[f"layer_{idx}.input_layernorm"] = normed

            attn_out, _ = layer.self_attn(normed, cos=cos, sin=sin, segment_ids=segment_ids)
            intermediates[f"layer_{idx}.self_attn"] = attn_out
            hidden_states = residual + attn_out

            residual = hidden_states
            normed_post = layer.post_attention_layernorm(hidden_states)
            intermediates[f"layer_{idx}.post_attention_layernorm"] = normed_post

            mlp_out = layer.mlp(normed_post)
            intermediates[f"layer_{idx}.mlp"] = mlp_out
            hidden_states = residual + mlp_out
            intermediates[f"layer_{idx}.output"] = hidden_states

        hidden_states = self.norm(hidden_states)
        intermediates["final_norm"] = hidden_states
        logits = self._compute_logits(hidden_states)
        intermediates["logits"] = logits
        return logits, intermediates

