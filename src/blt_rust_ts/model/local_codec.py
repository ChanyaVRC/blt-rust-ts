"""Local byte-level Encoder, Local Decoder (strictly causal patch Cross-Attn), and 4-byte MTP head."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from flax import nnx

from blt_rust_ts.bytes import PAD_BYTE, VOCAB_SIZE
from blt_rust_ts.model.config import LocalCodecConfig
from blt_rust_ts.model.layers import (
    NEG_INF,
    RMSNorm,
    SwiGLU,
    apply_rotary_embedding,
    chunked_causal_attention,
    parse_dtype,
    remat_module_call,
    scan_module_layers,
    vmap_init_layers,
)

Array = jax.Array


class LocalTransformerBlock(nnx.Module):
    """Byte-level Transformer block with sliding-window causal attention and SwiGLU."""

    def __init__(self, cfg: LocalCodecConfig, *, rngs: nnx.Rngs):
        dtype = parse_dtype(cfg.dtype)
        param_dtype = parse_dtype(cfg.param_dtype)
        if cfg.d_local % cfg.num_heads != 0:
            raise ValueError(
                f"d_local ({cfg.d_local}) must be divisible by num_heads ({cfg.num_heads})"
            )
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.d_local // cfg.num_heads
        self.window_size = cfg.window_size
        self.rope_base = cfg.rope_base
        self.rope_mode = cfg.rope_mode
        self.rope_scale = cfg.rope_scale
        self.use_remat = cfg.use_remat
        self.attention_impl = cfg.attention_impl

        self.ln1 = RMSNorm(cfg.d_local, eps=cfg.norm_eps, dtype=dtype, param_dtype=param_dtype)
        self.q_proj = nnx.Linear(
            cfg.d_local, cfg.d_local, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.k_proj = nnx.Linear(
            cfg.d_local, cfg.d_local, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.v_proj = nnx.Linear(
            cfg.d_local, cfg.d_local, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.o_proj = nnx.Linear(
            cfg.d_local, cfg.d_local, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.ln2 = RMSNorm(cfg.d_local, eps=cfg.norm_eps, dtype=dtype, param_dtype=param_dtype)
        self.mlp = SwiGLU(
            cfg.d_local, cfg.mlp_dim, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

    def __call__(self, x: Array, positions: Array, valid_mask: Array | None = None) -> Array:
        b, t, d = x.shape
        h = self.ln1(x)
        q = self.q_proj(h).reshape(b, t, self.num_heads, self.head_dim)
        k = self.k_proj(h).reshape(b, t, self.num_heads, self.head_dim)
        v = self.v_proj(h).reshape(b, t, self.num_heads, self.head_dim)
        q = apply_rotary_embedding(
            q, positions, base=self.rope_base, mode=self.rope_mode, rope_scale=self.rope_scale
        )
        k = apply_rotary_embedding(
            k, positions, base=self.rope_base, mode=self.rope_mode, rope_scale=self.rope_scale
        )
        attn = chunked_causal_attention(
            q,
            k,
            v,
            window_size=self.window_size,
            strict_causal=False,
            valid_mask=valid_mask,
            use_remat=self.use_remat,
            attention_impl=self.attention_impl,
            assume_right_padded=True,
        )
        x = x + self.o_proj(attn.reshape(b, t, d))
        x = x + self.mlp(self.ln2(x))
        return x


class PatchCrossAttentionPool(nnx.Module):
    """Fixed-width (`max_patch_len=16`) Patch Cross-Attention pooling for XLA static shapes."""

    def __init__(self, cfg: LocalCodecConfig, *, rngs: nnx.Rngs):
        dtype = parse_dtype(cfg.dtype)
        param_dtype = parse_dtype(cfg.param_dtype)
        self.dtype = dtype
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.d_local // cfg.num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm_q = RMSNorm(cfg.d_local, eps=cfg.norm_eps, dtype=dtype, param_dtype=param_dtype)
        self.norm_kv = RMSNorm(cfg.d_local, eps=cfg.norm_eps, dtype=dtype, param_dtype=param_dtype)
        self.q_proj = nnx.Linear(
            cfg.d_local, cfg.d_local, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.k_proj = nnx.Linear(
            cfg.d_local, cfg.d_local, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.v_proj = nnx.Linear(
            cfg.d_local, cfg.d_local, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.o_proj = nnx.Linear(
            cfg.d_local, cfg.d_local, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.norm_out = RMSNorm(cfg.d_local, eps=cfg.norm_eps, dtype=dtype, param_dtype=param_dtype)
        self.to_global = nnx.Linear(
            cfg.d_local,
            cfg.d_global,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(
        self,
        byte_hidden: Array,
        patch_byte_indices: Array,
        patch_byte_mask: Array,
        patch_mask: Array,
    ) -> Array:
        """Aggregate `[B, L_bytes, d_local]` into `[B, L_patches, d_global]`."""
        b, l_patches, max_plen = patch_byte_indices.shape
        d_local = byte_hidden.shape[-1]

        # Gather fixed-width byte slices for every patch: [B, L_patches, max_patch_len, d_local]
        batch_idx = jnp.arange(b, dtype=jnp.int32)[:, None, None]
        gathered = byte_hidden[batch_idx, patch_byte_indices]  # [B, P, W, d_local]

        mask_f = patch_byte_mask.astype(jnp.float32)[..., None]
        denom = jnp.maximum(jnp.sum(mask_f, axis=2), 1.0)
        p_init = (jnp.sum(gathered.astype(jnp.float32) * mask_f, axis=2) / denom).astype(self.dtype)

        q = self.q_proj(self.norm_q(p_init)).reshape(b, l_patches, self.num_heads, self.head_dim)
        kv_in = self.norm_kv(gathered)
        k = self.k_proj(kv_in).reshape(b, l_patches, max_plen, self.num_heads, self.head_dim)
        v = self.v_proj(kv_in).reshape(b, l_patches, max_plen, self.num_heads, self.head_dim)

        logits = (
            jnp.einsum("bphd,bpwhd->bphw", q, k, preferred_element_type=jnp.float32) * self.scale
        )
        logits = jnp.where(
            patch_byte_mask[:, :, None, :], logits, jnp.asarray(NEG_INF, jnp.float32)
        )
        probs = jax.nn.softmax(logits, axis=-1)
        has_any = jnp.any(patch_byte_mask[:, :, None, :], axis=-1, keepdims=True)
        probs = jnp.where(has_any, probs, jnp.asarray(0.0, jnp.float32))
        pooled = (
            jnp.einsum(
                "bphw,bpwhd->bphd",
                probs.astype(self.dtype),
                v,
                preferred_element_type=jnp.float32,
            )
            .astype(self.dtype)
            .reshape(b, l_patches, d_local)
        )

        patch_local = p_init + self.o_proj(pooled)
        patch_global = self.to_global(self.norm_out(patch_local))
        return jnp.where(patch_mask[:, :, None], patch_global, jnp.asarray(0.0, self.dtype))


class LocalEncoder(nnx.Module):
    """Byte-level Local Encoder: causal sliding-window blocks + Patch Cross-Attention pooling."""

    def __init__(self, cfg: LocalCodecConfig, *, rngs: nnx.Rngs):
        self.cfg = cfg
        if cfg.encoder_layers > 0:
            self.scan_layers: LocalTransformerBlock | None = vmap_init_layers(
                cfg.encoder_layers,
                lambda layer_rngs: LocalTransformerBlock(cfg, rngs=layer_rngs),
                rngs=rngs,
            )
        else:
            self.scan_layers = None
        self.patch_pool = PatchCrossAttentionPool(cfg, rngs=rngs)

    def encode_bytes(self, byte_embeds: Array, byte_ids: Array) -> Array:
        """Run only the causal byte-level encoder layers (returning `byte_hidden`)."""
        b, l_bytes, _ = byte_embeds.shape
        positions = jnp.broadcast_to(jnp.arange(l_bytes, dtype=jnp.int32)[None, :], (b, l_bytes))
        valid_mask = byte_ids != PAD_BYTE

        x = byte_embeds
        if self.scan_layers is not None:
            x = scan_module_layers(
                self.scan_layers,
                x,
                lambda layer, carry: layer(carry, positions, valid_mask=valid_mask),
                use_remat=self.cfg.use_remat,
            )
        return x

    def pool_patches(
        self,
        byte_hidden: Array,
        patch_byte_indices: Array,
        patch_byte_mask: Array,
        patch_mask: Array,
    ) -> Array:
        """Pool byte-level hidden states into patch latents `[B, L_patches, d_global]`."""
        if self.cfg.use_remat:
            return remat_module_call(
                self.patch_pool, byte_hidden, patch_byte_indices, patch_byte_mask, patch_mask
            )
        return self.patch_pool(byte_hidden, patch_byte_indices, patch_byte_mask, patch_mask)

    def __call__(
        self,
        byte_embeds: Array,
        byte_ids: Array,
        patch_byte_indices: Array,
        patch_byte_mask: Array,
        patch_mask: Array,
    ) -> tuple[Array, Array]:
        x = self.encode_bytes(byte_embeds, byte_ids)
        patch_latents = self.pool_patches(x, patch_byte_indices, patch_byte_mask, patch_mask)
        return x, patch_latents


class LocalDecoderBlock(nnx.Module):
    """Local Decoder block: causal Patch Cross-Attention + sliding-window causal byte Self-Attn + SwiGLU."""

    def __init__(self, cfg: LocalCodecConfig, *, rngs: nnx.Rngs):
        dtype = parse_dtype(cfg.dtype)
        param_dtype = parse_dtype(cfg.param_dtype)
        self.dtype = dtype
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.d_local // cfg.num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.window_size = cfg.window_size
        self.rope_base = cfg.rope_base
        self.rope_mode = cfg.rope_mode
        self.rope_scale = cfg.rope_scale
        self.use_remat = cfg.use_remat
        self.attention_impl = cfg.attention_impl

        # Cross-attention from byte stream -> causal completed patch latents
        self.ln_cross_q = RMSNorm(cfg.d_local, eps=cfg.norm_eps, dtype=dtype, param_dtype=param_dtype)
        self.ln_cross_kv = RMSNorm(cfg.d_local, eps=cfg.norm_eps, dtype=dtype, param_dtype=param_dtype)
        self.cross_q = nnx.Linear(
            cfg.d_local, cfg.d_local, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.cross_k = nnx.Linear(
            cfg.d_local, cfg.d_local, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.cross_v = nnx.Linear(
            cfg.d_local, cfg.d_local, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.cross_o = nnx.Linear(
            cfg.d_local, cfg.d_local, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

        # Sliding-window causal self-attention over bytes
        self.ln_self = RMSNorm(cfg.d_local, eps=cfg.norm_eps, dtype=dtype, param_dtype=param_dtype)
        self.q_proj = nnx.Linear(
            cfg.d_local, cfg.d_local, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.k_proj = nnx.Linear(
            cfg.d_local, cfg.d_local, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.v_proj = nnx.Linear(
            cfg.d_local, cfg.d_local, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.o_proj = nnx.Linear(
            cfg.d_local, cfg.d_local, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

        # SwiGLU FFN
        self.ln_mlp = RMSNorm(cfg.d_local, eps=cfg.norm_eps, dtype=dtype, param_dtype=param_dtype)
        self.mlp = SwiGLU(
            cfg.d_local, cfg.mlp_dim, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

    def __call__(
        self,
        x: Array,
        patch_ctx: Array,
        positions: Array,
        valid_mask: Array | None = None,
    ) -> Array:
        """Forward pass.

        Args:
            x: `[B, L_bytes, d_local]`
            patch_ctx: `[B, L_bytes, K_ctx, d_local]` strictly causal completed patch latents.
            positions: `[B, L_bytes]`
            valid_mask: `[B, L_bytes]` boolean mask of non-padding bytes.
        """
        b, t, d = x.shape
        k_ctx = patch_ctx.shape[2]

        # 1. Cross-attention to causal patch context
        cq = self.cross_q(self.ln_cross_q(x)).reshape(b, t, self.num_heads, self.head_dim)
        kv_in = self.ln_cross_kv(patch_ctx)
        ck = self.cross_k(kv_in).reshape(b, t, k_ctx, self.num_heads, self.head_dim)
        cv = self.cross_v(kv_in).reshape(b, t, k_ctx, self.num_heads, self.head_dim)
        c_logits = (
            jnp.einsum("bthd,btkhd->bthk", cq, ck, preferred_element_type=jnp.float32) * self.scale
        )
        c_probs = jax.nn.softmax(c_logits, axis=-1).astype(self.dtype)
        c_out = (
            jnp.einsum(
                "bthk,btkhd->bthd",
                c_probs,
                cv,
                preferred_element_type=jnp.float32,
            )
            .astype(self.dtype)
            .reshape(b, t, d)
        )
        x = x + self.cross_o(c_out)

        # 2. Local causal self-attention over bytes
        h = self.ln_self(x)
        q = self.q_proj(h).reshape(b, t, self.num_heads, self.head_dim)
        k = self.k_proj(h).reshape(b, t, self.num_heads, self.head_dim)
        v = self.v_proj(h).reshape(b, t, self.num_heads, self.head_dim)
        q = apply_rotary_embedding(
            q, positions, base=self.rope_base, mode=self.rope_mode, rope_scale=self.rope_scale
        )
        k = apply_rotary_embedding(
            k, positions, base=self.rope_base, mode=self.rope_mode, rope_scale=self.rope_scale
        )
        attn = chunked_causal_attention(
            q,
            k,
            v,
            window_size=self.window_size,
            strict_causal=False,
            valid_mask=valid_mask,
            use_remat=self.use_remat,
            attention_impl=self.attention_impl,
            assume_right_padded=True,
        )
        x = x + self.o_proj(attn.reshape(b, t, d))

        # 3. FFN
        x = x + self.mlp(self.ln_mlp(x))
        return x


class MultiByteMTPHead(nnx.Module):
    """4-Byte Multi-Token Prediction (MTP) head over vocabulary size 256.

    Produces logits of shape `[B, L_bytes, mtp_horizon, 256]` in float32, where
    horizon 0 is exact next-byte prediction (`t + 1`) and horizons 1..3 predict
    `t + 2, t + 3, t + 4` via lightweight residual projections.
    """

    def __init__(self, cfg: LocalCodecConfig, *, rngs: nnx.Rngs):
        dtype = parse_dtype(cfg.dtype)
        param_dtype = parse_dtype(cfg.param_dtype)
        self.dtype = dtype
        self.mtp_horizon = cfg.mtp_horizon

        self.norm = RMSNorm(cfg.d_local, eps=cfg.norm_eps, dtype=dtype, param_dtype=param_dtype)
        self.extra_projs = nnx.List(
            [
                nnx.Linear(
                    cfg.d_local,
                    cfg.d_local,
                    use_bias=False,
                    dtype=dtype,
                    param_dtype=param_dtype,
                    kernel_init=nnx.initializers.normal(stddev=0.02),
                    rngs=rngs,
                )
                for _ in range(max(0, cfg.mtp_horizon - 1))
            ]
        )
        self.extra_norms = nnx.List(
            [
                RMSNorm(cfg.d_local, eps=cfg.norm_eps, dtype=dtype, param_dtype=param_dtype)
                for _ in range(max(0, cfg.mtp_horizon - 1))
            ]
        )
        self.lm_head = nnx.Linear(
            cfg.d_local,
            VOCAB_SIZE,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=nnx.initializers.normal(stddev=0.02),
            rngs=rngs,
        )

    def logits_h0(self, hidden: Array) -> Array:
        """Compute only Horizon-0 next-byte logits (`[..., 256]`, float32) for inference."""
        return self.lm_head(self.norm(hidden)).astype(jnp.float32)

    def __call__(self, hidden: Array) -> Array:
        h0 = self.norm(hidden)
        logits_list = [self.lm_head(h0).astype(jnp.float32)]
        cur = h0
        for proj, norm in zip(self.extra_projs, self.extra_norms):
            delta = jax.nn.silu(proj(cur).astype(jnp.float32)).astype(self.dtype)
            cur = norm(cur + delta)
            logits_list.append(self.lm_head(cur).astype(jnp.float32))
        return jnp.stack(logits_list, axis=2)  # [B, L_bytes, mtp_horizon, 256]


class LocalDecoder(nnx.Module):
    """Byte-level Local Decoder with strictly causal shifted Patch Cross-Attn + 4B MTP head."""

    def __init__(self, cfg: LocalCodecConfig, *, rngs: nnx.Rngs):
        dtype = parse_dtype(cfg.dtype)
        param_dtype = parse_dtype(cfg.param_dtype)
        self.cfg = cfg
        self.dtype = dtype

        self.from_global = nnx.Linear(
            cfg.d_global,
            cfg.d_local,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        # Two learned prefix patch latents so byte in patch `p` attends strictly to patches `< p`.
        self.bos_patches = nnx.Param(
            nnx.initializers.normal(stddev=0.02)(rngs.params(), (2, cfg.d_local), param_dtype)
        )
        if cfg.decoder_layers > 0:
            self.scan_layers: LocalDecoderBlock | None = vmap_init_layers(
                cfg.decoder_layers,
                lambda layer_rngs: LocalDecoderBlock(cfg, rngs=layer_rngs),
                rngs=rngs,
            )
        else:
            self.scan_layers = None
        self.mtp_head = MultiByteMTPHead(cfg, rngs=rngs)

    def project_global(self, global_latents: Array) -> Array:
        """Project global patch latents `[B, L_patches, d_global]` -> `[B, L_patches, d_local]`."""
        return self.from_global(global_latents)

    def _gather_causal_patch_context_from_proj(
        self,
        proj: Array,
        patch_ids: Array,
    ) -> Array:
        """Gather strictly causal `[p-2, p-1]` projected patch latents for each byte in patch `p`."""
        b, l_patches, _ = proj.shape
        bos = jnp.broadcast_to(
            self.bos_patches[...].astype(self.dtype)[None, :, :], (b, 2, self.cfg.d_local)
        )
        # padded[:, 0] = bos_0, padded[:, 1] = bos_1, padded[:, p + 2] = proj[:, p]
        padded = jnp.concatenate([bos, proj], axis=1)  # [B, L_patches + 2, d_local]

        safe_p = jnp.clip(patch_ids.astype(jnp.int32), 0, l_patches - 1)
        batch_idx = jnp.arange(b, dtype=jnp.int32)[:, None]
        # For patch p: index `p` -> proj[p - 2] (or bos_0/1), index `p + 1` -> proj[p - 1] (or bos_1).
        prev2 = padded[batch_idx, safe_p]  # [B, L_bytes, d_local]
        prev1 = padded[batch_idx, safe_p + 1]  # [B, L_bytes, d_local]
        return jnp.stack([prev2, prev1], axis=2)  # [B, L_bytes, 2, d_local]

    def _gather_causal_patch_context(
        self,
        global_latents: Array,
        patch_ids: Array,
    ) -> Array:
        """Gather strictly causal `[p-2, p-1]` completed patch latents for each byte in patch `p`."""
        return self._gather_causal_patch_context_from_proj(
            self.project_global(global_latents), patch_ids
        )

    def decode_hidden(
        self,
        byte_hidden: Array,
        global_latents: Array | None,
        byte_ids: Array,
        patch_ids: Array,
        *,
        proj_global: Array | None = None,
    ) -> Array:
        """Decode byte-level representations `[B, L_bytes, d_local]` before the MTP head."""
        b, l_bytes, _ = byte_hidden.shape
        positions = jnp.broadcast_to(jnp.arange(l_bytes, dtype=jnp.int32)[None, :], (b, l_bytes))
        valid_mask = byte_ids != PAD_BYTE
        if proj_global is None:
            if global_latents is None:
                raise ValueError("Either global_latents or proj_global must be provided")
            proj_global = self.project_global(global_latents)
        patch_ctx = self._gather_causal_patch_context_from_proj(proj_global, patch_ids)

        x = byte_hidden
        if self.scan_layers is not None:
            x = scan_module_layers(
                self.scan_layers,
                x,
                lambda layer, carry: layer(carry, patch_ctx, positions, valid_mask=valid_mask),
                use_remat=self.cfg.use_remat,
            )
        return x

    def __call__(
        self,
        byte_hidden: Array,
        global_latents: Array,
        byte_ids: Array,
        patch_ids: Array,
    ) -> Array:
        """Decode byte-level representations into 4-byte MTP logits `[B, L_bytes, 4, 256]`."""
        x = self.decode_hidden(byte_hidden, global_latents, byte_ids, patch_ids)
        if self.cfg.use_remat:
            return remat_module_call(self.mtp_head, x)
        return self.mtp_head(x)
