"""Global Latent Trunk: LoomFormer (default, arXiv:2611.30634) & Standard Transformer baseline.

Faithful pure-JAX / Flax NNX implementation of `Caiyun-AI/LoomFormer` (`jax/loomformer/loomformer.py`):
  - Dual-stream state `(x, M)` separating vector control stream `x [B, T, D]` and
    per-token matrix memory content stream `M [B, T, d_k, head_dim]`.
  - `MShift`: gated token-shift mixing `z * M[t-1] + (1 - z) * M[t]` with segment/mask protection.
  - `m_norm`: whole-matrix RMSNorm over `(d_k, head_dim)` in FP32.
  - `MRead`: vertical normalized & gated linear attention with dynamic + static ports.
  - `MWrite`: vertical outer-product write `einsum('btnk,btnd->btkd', km, o)` with RMSNorm key & sigmoid gate.
  - `LoomEmbedWrite`: initializes `M` from input patch embeddings `x`.
  - `LoomMHA`: reads `q_tilde, k_tilde, o_m, v` from `M_tilde`, concatenates RoPE coordinates
    from `x` onto `q_tilde, k_tilde`, runs strictly causal (`s < t`) horizontal attention +
    local bypass `o_m`, projects back to `x`, and writes back to `M`.
  - `LoomLayer`: pre-norm `LoomMHA` + dual-branch FFN (`ffn_x` -> `x`, `ffn_m` -> `M`, omitted on last layer).

Compiles cleanly via XLA on both CPU and TPU v6e without requiring custom Pallas kernels.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from flax import nnx
from jax import lax

from blt_rust_ts.model.config import GlobalTrunkConfig, LoomHyperParams
from blt_rust_ts.model.layers import (
    RMSNorm,
    SwiGLU,
    apply_rotary_embedding,
    chunked_causal_attention,
    parse_dtype,
    remat_module_call,
    rms_norm_unit,
    scan_module_layers,
    vmap_init_layers,
)

Array = jax.Array


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def m_norm(M: Array, eps: float = 1e-6) -> Array:
    """Whole-matrix RMSNorm over `(-2, -1) = (d_k, head_dim)` of `M [B, T, d_k, d]` (Paper Eq. 7)."""
    f = M.astype(jnp.float32)
    return (f * lax.rsqrt(jnp.mean(jnp.square(f), axis=(-2, -1), keepdims=True) + eps)).astype(
        M.dtype
    )


def m_shift_valid_mask(
    batch_seq_shape: tuple[int, int],
    *,
    patch_mask: Array | None = None,
    segment_ids: Array | None = None,
    positions: Array | None = None,
) -> Array:
    """Valid previous-token mask `[B, T]` for `MShift` (excludes `t = 0`, padding, and segment breaks)."""
    b, t = batch_seq_shape
    valid = jnp.broadcast_to(jnp.arange(t)[None, :] > 0, (b, t))
    if patch_mask is not None:
        prev_mask = jnp.concatenate([jnp.zeros((b, 1), dtype=jnp.bool_), patch_mask[:, :-1]], axis=1)
        valid = valid & patch_mask & prev_mask
    if segment_ids is not None:
        prev_seg = jnp.concatenate([segment_ids[:, :1], segment_ids[:, :-1]], axis=1)
        valid = valid & (segment_ids == prev_seg) & (segment_ids != 0)
    if positions is not None:
        prev_pos = jnp.concatenate([positions[:, :1], positions[:, :-1]], axis=1)
        valid = valid & (positions == prev_pos + 1)
    return valid


class MShift(nnx.Module):
    """Token-shift mixing `z * M[t-1] + (1 - z) * M[t]` per slot `k` (LoomFormer Eq. 7)."""

    def __init__(
        self,
        d_model: int,
        lc: LoomHyperParams,
        *,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        rngs: nnx.Rngs,
    ):
        self.d_k = lc.d_k
        self.dtype = dtype
        self.W_sg = nnx.Linear(
            d_model,
            lc.d_k,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=nnx.initializers.zeros,
            rngs=rngs,
        )
        self.b_sg = nnx.Param(jnp.full((lc.d_k,), _logit(lc.m_shift_init), dtype=param_dtype))

    def __call__(
        self,
        M: Array,
        x: Array,
        *,
        patch_mask: Array | None = None,
        segment_ids: Array | None = None,
        positions: Array | None = None,
    ) -> Array:
        M_prev = jnp.concatenate([M[:, :1], M[:, :-1]], axis=1)
        logits = self.W_sg(x).astype(jnp.float32) + self.b_sg[...].astype(jnp.float32)
        z = jax.nn.sigmoid(logits)[..., None]  # [B, T, k, 1]
        mixed = (z * M_prev.astype(jnp.float32) + (1.0 - z) * M.astype(jnp.float32)).astype(
            M.dtype
        )
        valid = m_shift_valid_mask(
            (M.shape[0], M.shape[1]),
            patch_mask=patch_mask,
            segment_ids=segment_ids,
            positions=positions,
        )
        return jnp.where(valid[..., None, None], mixed, M)


class MRead(nnx.Module):
    """Vertical normalized & gated linear-attention read over matrix memory `M` (Paper Eq. 5)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        lc: LoomHyperParams,
        *,
        is_value_arm: bool = False,
        clone_kernel_from: Array | None = None,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        rngs: nnx.Rngs,
    ):
        self.num_heads = num_heads
        self.d_k = lc.d_k
        self.dtype = dtype
        self.read_key_scale = float(lc.read_key_scale)
        self.read_key_eps = float(lc.read_key_eps)
        self.static_read_gate_init = float(lc.static_read_gate_init)

        loom_init = nnx.initializers.normal(stddev=lc.init_std)
        zeros_init = nnx.initializers.zeros

        self.W_r2 = nnx.Linear(
            lc.d_r,
            num_heads * lc.d_k,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=loom_init,
            bias_init=zeros_init,
            rngs=rngs,
        )
        if clone_kernel_from is not None:
            # Explicit copy ensures an unaliased device buffer (required for donate_argnums).
            self.W_r2.kernel[...] = jnp.copy(clone_kernel_from.astype(param_dtype))

        self.W_rg = nnx.Linear(
            d_model,
            num_heads,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=zeros_init,
            rngs=rngs,
        )
        self.b_rg = nnx.Param(
            jnp.full((num_heads,), _logit(float(lc.read_gate_init)), dtype=param_dtype)
        )

        if is_value_arm:
            qbar_val = nnx.initializers.normal(stddev=lc.d_k**-0.5)(
                rngs.params(), (num_heads, lc.d_k), param_dtype
            )
        else:
            qbar_val = jnp.zeros((num_heads, lc.d_k), dtype=param_dtype)
        self.q_bar = nnx.Param(qbar_val)

        stat_bias = math.log(lc.static_read_gate_init / (1.1 - lc.static_read_gate_init))
        self.W_rg_bar = nnx.Linear(
            d_model,
            num_heads,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=zeros_init,
            rngs=rngs,
        )
        self.b_rg_bar = nnx.Param(jnp.full((num_heads,), stat_bias, dtype=param_dtype))

    def __call__(self, M: Array, x: Array, xr: Array, scale: Array) -> Array:
        b, t, _, _ = M.shape
        qm_raw = self.W_r2(xr).reshape(b, t, self.num_heads, self.d_k)
        dyn_logits = self.W_rg(x).astype(jnp.float32) + self.b_rg[...].astype(jnp.float32)
        stat_logits = self.W_rg_bar(x).astype(jnp.float32) + self.b_rg_bar[...].astype(jnp.float32)

        g = jax.nn.sigmoid(dyn_logits)[..., None]  # [B, T, n, 1]
        g_bar = (1.1 / self.static_read_gate_init) * jax.nn.sigmoid(stat_logits)

        qm_dyn = (
            self.read_key_scale
            * g
            * rms_norm_unit(qm_raw, self.read_key_eps).astype(jnp.float32)
        )
        qm_stat = self.q_bar[...].astype(jnp.float32)[None, None, :, :] * g_bar[..., None]
        qm = (qm_dyn + qm_stat).astype(M.dtype)

        # Contraction over matrix slots k: [B, T, n, k] x [B, T, k, d] -> [B, T, n, d]
        u = jnp.einsum("btnk,btkd->btnd", qm, M, preferred_element_type=jnp.float32)
        return (u * scale.astype(jnp.float32)).astype(self.dtype)


class MWrite(nnx.Module):
    """Vertical outer-product write into per-token matrix memory `M` (Paper Eq. 6)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        lc: LoomHyperParams,
        *,
        norm_eps: float,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        rngs: nnx.Rngs,
    ):
        self.num_heads = num_heads
        self.d_k = lc.d_k
        self.dtype = dtype
        self.write_eps = float(lc.write_eps if lc.write_eps is not None else norm_eps)

        loom_init = nnx.initializers.normal(stddev=lc.init_std)
        self.W_w2 = nnx.Linear(
            lc.d_r,
            num_heads * lc.d_k,
            use_bias=True,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=loom_init,
            bias_init=nnx.initializers.zeros,
            rngs=rngs,
        )
        self.W_wg = nnx.Linear(
            d_model,
            num_heads,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=loom_init,
            rngs=rngs,
        )
        self.b_wg = nnx.Param(
            jnp.full((num_heads,), _logit(float(lc.write_gate_init)), dtype=param_dtype)
        )

    def __call__(self, o: Array, x: Array, xw: Array) -> Array:
        b, t, _, _ = o.shape
        km_raw = self.W_w2(xw).reshape(b, t, self.num_heads, self.d_k)
        wg_logits = self.W_wg(x).astype(jnp.float32) + self.b_wg[...].astype(jnp.float32)
        km = (
            rms_norm_unit(km_raw, self.write_eps).astype(jnp.float32)
            * jax.nn.sigmoid(wg_logits)[..., None]
        ).astype(self.dtype)
        dM = jnp.einsum("btnk,btnd->btkd", km, o, preferred_element_type=jnp.float32)
        return dM.astype(self.dtype)


class LoomEmbedWrite(nnx.Module):
    """Initializes matrix memory `M [B, T, d_k, d]` from input embeddings `x [B, T, D]` (Paper Eq. 10)."""

    def __init__(
        self,
        cfg: GlobalTrunkConfig,
        *,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        rngs: nnx.Rngs,
    ):
        lc = cfg.loom
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.head_dim
        self.dtype = dtype
        self.write_eps = float(lc.write_eps if lc.write_eps is not None else cfg.norm_eps)
        self.embed_write_divisor = lc.embed_write_divisor

        loom_init = nnx.initializers.normal(stddev=lc.init_std)
        self.W_e = nnx.Linear(
            cfg.d_model,
            cfg.d_model,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=loom_init,
            rngs=rngs,
        )
        self.W_w1 = nnx.Linear(
            cfg.d_model,
            lc.d_r,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=loom_init,
            rngs=rngs,
        )
        self.m_write = MWrite(
            cfg.d_model,
            cfg.num_heads,
            lc,
            norm_eps=cfg.norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(self, x: Array) -> Array:
        b, t, _ = x.shape
        o = self.W_e(x).reshape(b, t, self.num_heads, self.head_dim)
        if self.embed_write_divisor:
            o = (o.astype(jnp.float32) / float(self.embed_write_divisor)).astype(self.dtype)
        else:
            o = rms_norm_unit(o, self.write_eps)
        xw = jax.nn.gelu(self.W_w1(x).astype(jnp.float32)).astype(self.dtype)
        return self.m_write(o, x, xw)


class LoomMHA(nnx.Module):
    """Loom Multi-Head Attention sub-layer (Paper Section 3.2 Eqs. 5-8)."""

    def __init__(
        self,
        cfg: GlobalTrunkConfig,
        *,
        write_M: bool,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        rngs: nnx.Rngs,
    ):
        lc = cfg.loom
        n = cfg.num_heads
        n_kv = cfg.effective_n_kv_heads
        d = cfg.head_dim
        r_dim = lc.rope_dim
        if r_dim % 2 != 0:
            raise ValueError(f"loom.rope_dim must be even, got {r_dim}")

        self.cfg = cfg
        self.lc = lc
        self.num_heads = n
        self.n_kv_heads = n_kv
        self.head_dim = d
        self.rope_dim = r_dim
        self.write_M = write_M
        self.dtype = dtype
        self.norm_eps = cfg.norm_eps
        self.write_eps = float(lc.write_eps if lc.write_eps is not None else cfg.norm_eps)
        self.attn_scale = 1.0 / math.sqrt(d if lc.qk_scale_dim == "head_dim" else (d + r_dim))

        loom_init = nnx.initializers.normal(stddev=lc.init_std)

        self.m_shift = MShift(
            cfg.d_model, lc, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.W_r1 = nnx.Linear(
            cfg.d_model,
            lc.d_r,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=loom_init,
            rngs=rngs,
        )

        self.read_q = MRead(
            cfg.d_model, n, lc, is_value_arm=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.read_k = MRead(
            cfg.d_model,
            n_kv,
            lc,
            is_value_arm=False,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.read_o = MRead(
            cfg.d_model, n, lc, is_value_arm=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        if lc.clone_vo_init:
            if n_kv == n:
                clone_src: Array | None = self.read_o.W_r2.kernel[...]
            else:
                group_size = n // n_kv
                clone_src = (
                    self.read_o.W_r2.kernel[...]
                    .reshape(lc.d_r, n_kv, group_size, lc.d_k)[:, :, 0, :]
                    .reshape(lc.d_r, n_kv * lc.d_k)
                )
        else:
            clone_src = None
        self.read_v = MRead(
            cfg.d_model,
            n_kv,
            lc,
            is_value_arm=True,
            clone_kernel_from=clone_src,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.c_qk = nnx.Param(jnp.ones((1,), dtype=param_dtype))
        self.c_vo = nnx.Param(jnp.ones((1,), dtype=param_dtype))
        self.resink_logits = (
            nnx.Param(jnp.zeros((n,), dtype=param_dtype)) if cfg.use_resink else None
        )

        self.W_q = nnx.Linear(
            cfg.d_model,
            n * r_dim,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=loom_init,
            rngs=rngs,
        )
        self.W_k = nnx.Linear(
            cfg.d_model,
            n_kv * r_dim,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=loom_init,
            rngs=rngs,
        )
        self.W_o = nnx.Linear(
            cfg.d_model,
            cfg.d_model,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=loom_init,
            rngs=rngs,
        )

        if write_M:
            self.W_w1 = nnx.Linear(
                cfg.d_model,
                lc.d_r,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                kernel_init=loom_init,
                rngs=rngs,
            )
            self.m_write = MWrite(
                cfg.d_model,
                n,
                lc,
                norm_eps=cfg.norm_eps,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        else:
            self.W_w1 = None
            self.m_write = None

    def __call__(
        self,
        x: Array,
        M_in: Array,
        positions: Array,
        *,
        patch_mask: Array | None = None,
        segment_ids: Array | None = None,
    ) -> tuple[Array, Array | None]:
        b, t, d_model = x.shape

        # 1. Vertical reads from token-shifted & whole-matrix normalized M
        M_tilde = m_norm(
            self.m_shift(
                M_in, x, patch_mask=patch_mask, segment_ids=segment_ids, positions=positions
            ),
            self.norm_eps,
        )
        xr = jax.nn.gelu(self.W_r1(x).astype(jnp.float32)).astype(self.dtype)
        c_qk = self.c_qk[...][0]
        c_vo = self.c_vo[...][0]

        q_tilde = self.read_q(M_tilde, x, xr, c_qk)
        k_tilde = self.read_k(M_tilde, x, xr, c_qk)
        o_m = self.read_o(M_tilde, x, xr, c_vo)
        v = self.read_v(M_tilde, x, xr, c_vo)

        # 2. Vector-stream RoPE coordinates concatenated onto M-read Q/K
        qr = apply_rotary_embedding(
            self.W_q(x).reshape(b, t, self.num_heads, self.rope_dim),
            positions,
            base=self.cfg.rope_base,
            mode=self.cfg.rope_mode,
            rope_scale=self.cfg.rope_scale,
        )
        kr = apply_rotary_embedding(
            self.W_k(x).reshape(b, t, self.n_kv_heads, self.rope_dim),
            positions,
            base=self.cfg.rope_base,
            mode=self.cfg.rope_mode,
            rope_scale=self.cfg.rope_scale,
        )
        q = jnp.concatenate([q_tilde, qr], axis=-1)
        k = jnp.concatenate([k_tilde, kr], axis=-1)

        # 3. Strictly causal horizontal attention (s < t) + local bypass o_m
        sink_logits = self.resink_logits[...] if self.resink_logits is not None else None
        horiz = chunked_causal_attention(
            q,
            k,
            v,
            strict_causal=True,
            valid_mask=patch_mask,
            segment_ids=segment_ids,
            scale=self.attn_scale,
            use_remat=self.cfg.effective_use_remat,
            attention_impl=self.cfg.attention_impl,
            sink_logits=sink_logits,
        )
        o = (o_m.astype(jnp.float32) + horiz.astype(jnp.float32)).astype(self.dtype)  # [B, T, n, d]
        dx = self.W_o(o.reshape(b, t, d_model))

        if not self.write_M or self.W_w1 is None or self.m_write is None:
            return dx, None

        xw = jax.nn.gelu(self.W_w1(x).astype(jnp.float32)).astype(self.dtype)
        # Official LoomFormer Eq. 6 / line 511 normalizes attention output `o` before M-write.
        dM_attn = self.m_write(rms_norm_unit(o, self.write_eps), x, xw)
        return dx, dM_attn


class LoomLayer(nnx.Module):
    """Single LoomFormer block updating dual stream `(x, M)` (Paper Eqs. 9, 11)."""

    def __init__(
        self,
        cfg: GlobalTrunkConfig,
        *,
        is_last_layer: bool,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        rngs: nnx.Rngs,
    ):
        lc = cfg.loom
        self.cfg = cfg
        self.write_M = not is_last_layer
        self.dtype = dtype
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.head_dim

        self.ln_1 = RMSNorm(cfg.d_model, eps=cfg.norm_eps, dtype=dtype, param_dtype=param_dtype)
        self.loom_mha = LoomMHA(
            cfg, write_M=self.write_M, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.ln_2 = RMSNorm(cfg.d_model, eps=cfg.norm_eps, dtype=dtype, param_dtype=param_dtype)

        ffn_x_dim = lc.last_ffn_x_dim if is_last_layer else cfg.mlp_dim
        self.ffn_x = SwiGLU(
            cfg.d_model,
            ffn_x_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            init_std=lc.init_std,
            situ_beta1=lc.situ_beta1,
            situ_beta2=lc.situ_beta2,
            rngs=rngs,
        )

        if self.write_M:
            loom_init = nnx.initializers.normal(stddev=lc.init_std)
            self.ffn_m = SwiGLU(
                cfg.d_model,
                lc.ffn_m_dim,
                dtype=dtype,
                param_dtype=param_dtype,
                init_std=lc.init_std,
                rngs=rngs,
            )
            self.ffn_W_w1 = nnx.Linear(
                cfg.d_model,
                lc.d_r,
                use_bias=False,
                dtype=dtype,
                param_dtype=param_dtype,
                kernel_init=loom_init,
                rngs=rngs,
            )
            self.ffn_m_write = MWrite(
                cfg.d_model,
                cfg.num_heads,
                lc,
                norm_eps=cfg.norm_eps,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=rngs,
            )
        else:
            self.ffn_m = None
            self.ffn_W_w1 = None
            self.ffn_m_write = None

    def __call__(
        self,
        x: Array,
        M: Array,
        positions: Array,
        *,
        patch_mask: Array | None = None,
        segment_ids: Array | None = None,
    ) -> tuple[Array, Array]:
        h1 = self.ln_1(x)
        dx, dM_attn = self.loom_mha(
            h1, M, positions, patch_mask=patch_mask, segment_ids=segment_ids
        )
        x_mid = x + dx

        h2 = self.ln_2(x_mid)
        df_x = self.ffn_x(h2)
        x_out = x_mid + df_x

        if (
            self.write_M
            and dM_attn is not None
            and self.ffn_m is not None
            and self.ffn_W_w1 is not None
            and self.ffn_m_write is not None
        ):
            b, t, _ = h2.shape
            o_ffn = self.ffn_m(h2).reshape(b, t, self.num_heads, self.head_dim)
            xw_f = jax.nn.gelu(self.ffn_W_w1(h2).astype(jnp.float32)).astype(self.dtype)
            dM_ffn = self.ffn_m_write(o_ffn, h2, xw_f)
            M = (
                M.astype(jnp.float32) + dM_attn.astype(jnp.float32) + dM_ffn.astype(jnp.float32)
            ).astype(self.dtype)
            if patch_mask is not None:
                M = jnp.where(patch_mask[:, :, None, None], M, jnp.asarray(0.0, self.dtype))

        return x_out, M


class LoomFormerTrunk(nnx.Module):
    """Dual-stream LoomFormer Global Latent Trunk over patch latents `[B, L_patches, d_global]`."""

    def __init__(self, cfg: GlobalTrunkConfig, *, rngs: nnx.Rngs):
        if cfg.num_layers < 1:
            raise ValueError(f"global_trunk.num_layers must be >= 1, got {cfg.num_layers}")
        self.cfg = cfg
        self.dtype = parse_dtype(cfg.dtype)
        self.param_dtype = parse_dtype(cfg.param_dtype)

        self.embed_write = LoomEmbedWrite(
            cfg, dtype=self.dtype, param_dtype=self.param_dtype, rngs=rngs
        )
        num_scan_layers = cfg.num_layers - 1
        if num_scan_layers > 0:
            self.scan_layers: LoomLayer | None = vmap_init_layers(
                num_scan_layers,
                lambda layer_rngs: LoomLayer(
                    cfg,
                    is_last_layer=False,
                    dtype=self.dtype,
                    param_dtype=self.param_dtype,
                    rngs=layer_rngs,
                ),
                rngs=rngs,
            )
        else:
            self.scan_layers = None
        self.last_layer = LoomLayer(
            cfg,
            is_last_layer=True,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            rngs=rngs,
        )
        self.final_norm = RMSNorm(
            cfg.d_model, eps=cfg.norm_eps, dtype=self.dtype, param_dtype=self.param_dtype
        )

    def __call__(
        self,
        x: Array,
        *,
        patch_mask: Array | None = None,
        segment_ids: Array | None = None,
        positions: Array | None = None,
    ) -> Array:
        b, t, _ = x.shape
        x = x.astype(self.dtype)
        if positions is None:
            positions = jnp.broadcast_to(jnp.arange(t, dtype=jnp.int32)[None, :], (b, t))

        remat_global = self.cfg.effective_use_remat
        if remat_global:
            M = remat_module_call(self.embed_write, x)
        else:
            M = self.embed_write(x)
        if patch_mask is not None:
            M = jnp.where(patch_mask[:, :, None, None], M, jnp.asarray(0.0, self.dtype))

        if self.scan_layers is not None:
            x, M = scan_module_layers(
                self.scan_layers,
                (x, M),
                lambda layer, carry: layer(
                    carry[0],
                    carry[1],
                    positions,
                    patch_mask=patch_mask,
                    segment_ids=segment_ids,
                ),
                use_remat=remat_global,
            )

        if remat_global:
            x, M = remat_module_call(
                self.last_layer, x, M, positions, patch_mask=patch_mask, segment_ids=segment_ids
            )
        else:
            x, M = self.last_layer(x, M, positions, patch_mask=patch_mask, segment_ids=segment_ids)

        out = self.final_norm(x)
        if patch_mask is not None:
            out = jnp.where(patch_mask[:, :, None], out, jnp.asarray(0.0, self.dtype))
        return out


class StandardTransformerLayer(nnx.Module):
    """Standard pre-norm causal Transformer layer with RoPE/RiRoPE + SwiGLU."""

    def __init__(
        self,
        cfg: GlobalTrunkConfig,
        *,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        rngs: nnx.Rngs,
    ):
        self.cfg = cfg
        self.num_heads = cfg.num_heads
        self.n_kv_heads = cfg.effective_n_kv_heads
        self.head_dim = cfg.head_dim
        kv_dim = self.n_kv_heads * self.head_dim

        self.ln_1 = RMSNorm(cfg.d_model, eps=cfg.norm_eps, dtype=dtype, param_dtype=param_dtype)
        self.q_proj = nnx.Linear(
            cfg.d_model, cfg.d_model, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.k_proj = nnx.Linear(
            cfg.d_model, kv_dim, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.v_proj = nnx.Linear(
            cfg.d_model, kv_dim, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.o_proj = nnx.Linear(
            cfg.d_model, cfg.d_model, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.resink_logits = (
            nnx.Param(jnp.zeros((self.num_heads,), dtype=param_dtype)) if cfg.use_resink else None
        )
        self.ln_2 = RMSNorm(cfg.d_model, eps=cfg.norm_eps, dtype=dtype, param_dtype=param_dtype)
        self.mlp = SwiGLU(
            cfg.d_model, cfg.mlp_dim, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )

    def __call__(
        self,
        x: Array,
        positions: Array,
        *,
        patch_mask: Array | None = None,
        segment_ids: Array | None = None,
    ) -> Array:
        b, t, d = x.shape
        h = self.ln_1(x)
        q = self.q_proj(h).reshape(b, t, self.num_heads, self.head_dim)
        k = self.k_proj(h).reshape(b, t, self.n_kv_heads, self.head_dim)
        v = self.v_proj(h).reshape(b, t, self.n_kv_heads, self.head_dim)
        q = apply_rotary_embedding(
            q, positions, base=self.cfg.rope_base, mode=self.cfg.rope_mode, rope_scale=self.cfg.rope_scale
        )
        k = apply_rotary_embedding(
            k, positions, base=self.cfg.rope_base, mode=self.cfg.rope_mode, rope_scale=self.cfg.rope_scale
        )
        sink_logits = self.resink_logits[...] if self.resink_logits is not None else None
        attn = chunked_causal_attention(
            q,
            k,
            v,
            strict_causal=False,
            valid_mask=patch_mask,
            segment_ids=segment_ids,
            use_remat=self.cfg.effective_use_remat,
            attention_impl=self.cfg.attention_impl,
            assume_right_padded=True,
            sink_logits=sink_logits,
        )
        x = x + self.o_proj(attn.reshape(b, t, d))
        x = x + self.mlp(self.ln_2(x))
        return x


class StandardTransformerTrunk(nnx.Module):
    """Standard causal Transformer baseline trunk (selectable via `global_trunk.type: standard`)."""

    def __init__(self, cfg: GlobalTrunkConfig, *, rngs: nnx.Rngs):
        if cfg.num_layers < 1:
            raise ValueError(f"global_trunk.num_layers must be >= 1, got {cfg.num_layers}")
        self.cfg = cfg
        self.dtype = parse_dtype(cfg.dtype)
        self.param_dtype = parse_dtype(cfg.param_dtype)
        self.scan_layers = vmap_init_layers(
            cfg.num_layers,
            lambda layer_rngs: StandardTransformerLayer(
                cfg, dtype=self.dtype, param_dtype=self.param_dtype, rngs=layer_rngs
            ),
            rngs=rngs,
        )
        self.final_norm = RMSNorm(
            cfg.d_model, eps=cfg.norm_eps, dtype=self.dtype, param_dtype=self.param_dtype
        )

    def __call__(
        self,
        x: Array,
        *,
        patch_mask: Array | None = None,
        segment_ids: Array | None = None,
        positions: Array | None = None,
    ) -> Array:
        b, t, _ = x.shape
        x = x.astype(self.dtype)
        if positions is None:
            positions = jnp.broadcast_to(jnp.arange(t, dtype=jnp.int32)[None, :], (b, t))
        x = scan_module_layers(
            self.scan_layers,
            x,
            lambda layer, carry: layer(
                carry, positions, patch_mask=patch_mask, segment_ids=segment_ids
            ),
            use_remat=self.cfg.effective_use_remat,
        )
        out = self.final_norm(x)
        if patch_mask is not None:
            out = jnp.where(patch_mask[:, :, None], out, jnp.asarray(0.0, self.dtype))
        return out


def build_global_trunk(cfg: GlobalTrunkConfig, *, rngs: nnx.Rngs) -> nnx.Module:
    """Instantiate the configured Global Latent Trunk (`'loomformer'` or `'standard'`)."""
    if cfg.type == "loomformer":
        return LoomFormerTrunk(cfg, rngs=rngs)
    if cfg.type == "standard":
        return StandardTransformerTrunk(cfg, rngs=rngs)
    raise ValueError(f"Unsupported global_trunk.type: {cfg.type!r}")
