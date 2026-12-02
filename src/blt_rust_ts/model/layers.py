"""Shared Flax NNX building blocks for BLT-RustTS (pure JAX, CPU/TPU XLA compatible)."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx
from jax import lax

Array = jax.Array
NEG_INF: float = -1e9


def remat_module_call(module: nnx.Module, *args: Any, **kwargs: Any) -> Any:
    """Invoke an `nnx.Module` under `jax.checkpoint` (gradient checkpointing).

    Splits parameters into a pure dict and passes all runtime arrays explicitly
    so `jax.checkpoint` works cleanly under `jax.jit` / `jax.value_and_grad`
    without closing over tracers.
    """
    graphdef, params_state, rest_state = nnx.split(module, nnx.Param, ...)
    params_pure = nnx.to_pure_dict(params_state)
    kw_keys = tuple(kwargs.keys())
    kw_vals = tuple(kwargs.values())

    @jax.checkpoint
    def _checkpointed(
        p_pure: Any,
        call_args: tuple[Any, ...],
        call_kw_vals: tuple[Any, ...],
    ) -> Any:
        merged = nnx.merge(graphdef, nnx.State(p_pure), rest_state)
        return merged(*call_args, **dict(zip(kw_keys, call_kw_vals)))

    return _checkpointed(params_pure, args, kw_vals)


def parse_dtype(name: str | jnp.dtype) -> jnp.dtype:
    """Resolve string dtype names ('bf16', 'fp32', etc.) to `jnp.dtype`."""
    if not isinstance(name, str):
        return jnp.dtype(name)
    key = name.strip().lower()
    mapping = {
        "bf16": jnp.bfloat16,
        "bfloat16": jnp.bfloat16,
        "fp32": jnp.float32,
        "float32": jnp.float32,
        "fp16": jnp.float16,
        "float16": jnp.float16,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported dtype name: {name!r}")
    return mapping[key]


def rms_norm_unit(x: Array, eps: float = 1e-6) -> Array:
    """Parameter-free RMSNorm over the last axis with FP32 statistics."""
    xf = x.astype(jnp.float32)
    return (xf * lax.rsqrt(jnp.mean(jnp.square(xf), axis=-1, keepdims=True) + eps)).astype(x.dtype)


def situ_gate(x: Array, beta: float) -> Array:
    """Bounded SiTU gate `beta * tanh(x / beta) * sigmoid(x)` (LoomFormer Appendix D.1)."""
    xf = x.astype(jnp.float32)
    return (beta * jnp.tanh(xf / beta) * jax.nn.sigmoid(xf)).astype(x.dtype)


def situ_up(x: Array, beta: float) -> Array:
    """Bounded SiTU up-branch `beta * tanh(x / beta)` (LoomFormer Appendix D.1)."""
    xf = x.astype(jnp.float32)
    return (beta * jnp.tanh(xf / beta)).astype(x.dtype)


class RMSNorm(nnx.Module):
    """RMSNorm with FP32 statistics and FP32 master scale."""

    def __init__(
        self,
        dim: int,
        *,
        eps: float = 1e-6,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.float32,
    ):
        self.dim = dim
        self.eps = eps
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.scale = nnx.Param(jnp.ones((dim,), dtype=param_dtype))

    def __call__(self, x: Array) -> Array:
        xf = x.astype(jnp.float32)
        normed = xf * lax.rsqrt(jnp.mean(jnp.square(xf), axis=-1, keepdims=True) + self.eps)
        out = normed * self.scale[...].astype(jnp.float32)
        return out.astype(self.dtype)


class SwiGLU(nnx.Module):
    """SwiGLU (or optional bounded SiTU) feed-forward network."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int | None = None,
        *,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.float32,
        init_std: float | None = None,
        situ_beta1: float = 0.0,
        situ_beta2: float = 0.0,
        rngs: nnx.Rngs,
    ):
        out_dim = in_features if out_features is None else out_features
        self.dtype = dtype
        self.situ_beta1 = situ_beta1
        self.situ_beta2 = situ_beta2

        if init_std is not None:
            k_init = nnx.initializers.normal(stddev=init_std)
        else:
            k_init = nnx.initializers.lecun_normal()

        self.gate_proj = nnx.Linear(
            in_features,
            hidden_features,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=k_init,
            rngs=rngs,
        )
        self.up_proj = nnx.Linear(
            in_features,
            hidden_features,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=k_init,
            rngs=rngs,
        )
        self.down_proj = nnx.Linear(
            hidden_features,
            out_dim,
            use_bias=False,
            dtype=dtype,
            param_dtype=param_dtype,
            kernel_init=k_init,
            rngs=rngs,
        )

    def __call__(self, x: Array) -> Array:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        if self.situ_beta1 > 0.0 and self.situ_beta2 > 0.0:
            h = situ_gate(gate, self.situ_beta1) * situ_up(up, self.situ_beta2)
        else:
            h = jax.nn.silu(gate.astype(jnp.float32)).astype(self.dtype) * up
        return self.down_proj(h)


def apply_rotary_embedding(
    x: Array,
    positions: Array,
    *,
    base: float = 10000.0,
    mode: str = "rope",
    rope_scale: float = 1.0,
) -> Array:
    """Apply RoPE or RiRoPE (re-indexed/rescaled RoPE) to `x [B, T, H, D]`.

    Args:
        x: Tensor of shape `[B, T, H, D]` with even `D`.
        positions: Integer/float tensor of shape `[B, T]`.
        base: RoPE base frequency (default 10000.0).
        mode: `"rope"` (standard) or `"rirope"` (length-scaled / relative-index friendly).
        rope_scale: Frequency scaling factor (used by RiRoPE / context extension).
    """
    dim = x.shape[-1]
    if dim % 2 != 0:
        raise ValueError(f"Rotary embedding dimension must be even, got {dim}")
    half = dim // 2
    freq_idx = jnp.arange(half, dtype=jnp.float32) / float(half)
    if mode == "rirope":
        # NTK-aware base rescaling + relative position normalization for 16KB -> 64KB extension.
        eff_base = base * (max(rope_scale, 1.0) ** (dim / max(dim - 2, 2)))
        inv_freq = 1.0 / (eff_base**freq_idx)
        pos = positions.astype(jnp.float32)
    else:
        inv_freq = 1.0 / (base**freq_idx)
        pos = positions.astype(jnp.float32) / max(rope_scale, 1e-6)

    angles = pos[..., None] * inv_freq[None, None, :]  # [B, T, half]
    cos = jnp.cos(angles)[:, :, None, :]  # [B, T, 1, half]
    sin = jnp.sin(angles)[:, :, None, :]  # [B, T, 1, half]

    xf = x.astype(jnp.float32)
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return jnp.concatenate([y1, y2], axis=-1).astype(x.dtype)


def chunked_causal_attention(
    query: Array,
    key: Array,
    value: Array,
    *,
    window_size: int | None = None,
    strict_causal: bool = False,
    valid_mask: Array | None = None,
    segment_ids: Array | None = None,
    scale: float | None = None,
    chunk_size: int = 256,
    use_remat: bool = False,
) -> Array:
    """Pure-JAX chunked causal (or strictly causal) attention for CPU & TPU XLA.

    Args:
        query: `[B, T, H, D_qk]`
        key: `[B, T, H, D_qk]`
        value: `[B, T, H, D_v]`
        window_size: Optional sliding attention window length.
        strict_causal: If True, attend only to `s < t` (row `t = 0` outputs zeros,
            matching LoomFormer Eq. 8). Otherwise attend to `s <= t`.
        valid_mask: Optional boolean mask `[B, T]` marking non-padding positions.
        segment_ids: Optional integer array `[B, T]` preventing cross-segment attention.
        scale: Optional logit scale (defaults to `1 / sqrt(D_qk)`).
        chunk_size: Query chunk size along sequence axis `T`.
        use_remat: If True, wrap each query chunk with `jax.checkpoint` so only
            one chunk's softmax probabilities reside in HBM during backward.
    """
    _, seq_len, _, d_qk = query.shape
    eff_scale = (1.0 / math.sqrt(d_qk)) if scale is None else scale
    q_scaled = (query.astype(jnp.float32) * eff_scale).astype(query.dtype)

    cs = min(chunk_size, seq_len)
    win = seq_len if window_size is None else min(window_size, seq_len)
    outs: list[Array] = []

    for q0 in range(0, seq_len, cs):
        q1 = min(q0 + cs, seq_len)
        s0 = max(0, q0 - win) if win < seq_len else 0
        q_chunk = q_scaled[:, q0:q1]
        k_chunk = key[:, s0:q1]
        v_chunk = value[:, s0:q1]
        vm_chunk = valid_mask[:, s0:q1] if valid_mask is not None else None
        sq_chunk = segment_ids[:, q0:q1] if segment_ids is not None else None
        sk_chunk = segment_ids[:, s0:q1] if segment_ids is not None else None

        def _run_chunk(
            q_c: Array,
            k_c: Array,
            v_c: Array,
            vm_c: Array | None,
            sq_c: Array | None,
            sk_c: Array | None,
            _q0: int = q0,
            _q1: int = q1,
            _s0: int = s0,
        ) -> Array:
            tgt = jnp.arange(_q0, _q1)[:, None]
            src = jnp.arange(_s0, _q1)[None, :]
            if strict_causal:
                valid = (src < tgt)[None, :, :]
            else:
                valid = (src <= tgt)[None, :, :]

            if win < _q1:
                valid = valid & (src > tgt - win)

            if vm_c is not None:
                valid = valid & vm_c[:, None, :]

            if sq_c is not None and sk_c is not None:
                valid = valid & (sq_c[:, :, None] == sk_c[:, None, :])

            logits = jnp.einsum("bqhd,bshd->bhqs", q_c, k_c, preferred_element_type=jnp.float32)
            logits = jnp.where(valid[:, None, :, :], logits, jnp.asarray(NEG_INF, jnp.float32))
            probs = jax.nn.softmax(logits, axis=-1)
            has_valid = jnp.any(valid[:, None, :, :], axis=-1, keepdims=True)
            probs = jnp.where(has_valid, probs, jnp.asarray(0.0, jnp.float32))
            return jnp.einsum("bhqs,bshd->bqhd", probs.astype(value.dtype), v_c)

        chunk_fn = jax.checkpoint(_run_chunk) if use_remat else _run_chunk
        outs.append(chunk_fn(q_chunk, k_chunk, v_chunk, vm_chunk, sq_chunk, sk_chunk))

    return jnp.concatenate(outs, axis=1)
