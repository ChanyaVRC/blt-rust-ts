"""Shared Flax NNX building blocks for BLT-RustTS (pure JAX, CPU/TPU XLA compatible)."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, TypeVar

import jax
import jax.numpy as jnp
from flax import nnx
from jax import lax

Array = jax.Array
NEG_INF: float = -1e9
_M = TypeVar("_M", bound=nnx.Module)
_C = TypeVar("_C")


def vmap_init_layers(
    num_layers: int,
    layer_factory: Callable[[nnx.Rngs], _M],
    *,
    rngs: nnx.Rngs,
) -> _M:
    """Initialize `num_layers` homogeneous `nnx.Module` blocks stacked along axis 0 via `nnx.vmap`.

    Each layer receives an independent split of `rngs.params()`, preserving all
    per-layer initialization invariants (e.g. `clone_vo_init`, `m_shift_init`)
    while enabling single-body `lax.scan` execution and zero-allocation `nnx.eval_shape`.
    """
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    layer_keys = jax.random.split(rngs.params(), num_layers)

    @nnx.vmap(in_axes=0, out_axes=0)
    def _create_layer(key: Array) -> _M:
        return layer_factory(nnx.Rngs(params=key))

    return _create_layer(layer_keys)


def scan_module_layers(
    stacked_layer: nnx.Module,
    init_carry: _C,
    step_fn: Callable[[Any, _C], _C],
    *,
    use_remat: bool = False,
) -> _C:
    """Run a vmap-stacked `nnx.Module` across its leading layer axis using `lax.scan`.

    When `use_remat=True`, wraps the single scan body with `jax.checkpoint` so XLA
    compiles one checkpointed block instead of unrolling every layer in Python.
    """
    graphdef, params_state, rest_state = nnx.split(stacked_layer, nnx.Param, ...)
    params_pure = nnx.to_pure_dict(params_state)

    def _scan_body(carry: _C, layer_params: Any) -> tuple[_C, None]:
        layer = nnx.merge(graphdef, nnx.State(layer_params), rest_state)
        return step_fn(layer, carry), None

    body_fn = jax.checkpoint(_scan_body) if use_remat else _scan_body
    final_carry, _ = lax.scan(body_fn, init_carry, params_pure)
    return final_carry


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
    chunk_size: int = 512,
    use_remat: bool = False,
) -> Array:
    """Pure-JAX fixed-shape `lax.scan` causal (or strictly causal) attention for CPU/GPU/TPU XLA.

    Compiles to a single fixed-shape XLA loop regardless of sequence length,
    avoiding Python-unrolled multi-shape checkpoint subgraphs during compilation.

    Args:
        query: `[B, T, H, D_qk]`
        key: `[B, T, H, D_qk]`
        value: `[B, T, H, D_v]`
        window_size: Optional sliding attention window length (`src > tgt - win`).
        strict_causal: If True, attend only to `s < t` (row `t = 0` outputs zeros,
            matching LoomFormer Eq. 8). Otherwise attend to `s <= t`.
        valid_mask: Optional boolean mask `[B, T]` marking non-padding positions.
        segment_ids: Optional integer array `[B, T]` preventing cross-segment attention.
        scale: Optional logit scale (defaults to `1 / sqrt(D_qk)`).
        chunk_size: Query chunk size along sequence axis `T` (default 512).
        use_remat: If True, wrap the single `lax.scan` body with `jax.checkpoint` so only
            one chunk's softmax probabilities reside in HBM during backward.
    """
    b, seq_len, h, d_qk = query.shape
    d_v = value.shape[-1]
    if seq_len == 0:
        return jnp.zeros((b, 0, h, d_v), dtype=value.dtype)

    eff_scale = (1.0 / math.sqrt(d_qk)) if scale is None else scale
    q_scaled = (query.astype(jnp.float32) * eff_scale).astype(query.dtype)

    cs = min(max(1, int(chunk_size)), seq_len)
    pad_right = (-seq_len) % cs
    t_pad = seq_len + pad_right
    num_chunks = t_pad // cs

    if pad_right > 0:
        q_padded = jnp.pad(q_scaled, ((0, 0), (0, pad_right), (0, 0), (0, 0)))
    else:
        q_padded = q_scaled
    q_chunks = jnp.swapaxes(q_padded.reshape(b, num_chunks, cs, h, d_qk), 0, 1)

    if segment_ids is not None:
        sq_padded = (
            jnp.pad(segment_ids, ((0, 0), (0, pad_right))) if pad_right > 0 else segment_ids
        )
        sq_chunks: Array | None = jnp.swapaxes(sq_padded.reshape(b, num_chunks, cs), 0, 1)
    else:
        sq_chunks = None

    chunk_indices = jnp.arange(num_chunks, dtype=jnp.int32)
    neg_inf = jnp.asarray(NEG_INF, jnp.float32)
    zero_f32 = jnp.asarray(0.0, jnp.float32)

    if window_size is not None and window_size < seq_len:
        win = max(0, int(window_size))
        kv_len = cs + win
        k_padded = jnp.pad(key, ((0, 0), (win, pad_right), (0, 0), (0, 0)))
        v_padded = jnp.pad(value, ((0, 0), (win, pad_right), (0, 0), (0, 0)))
        vm_padded = (
            jnp.pad(valid_mask, ((0, 0), (win, pad_right)), constant_values=False)
            if valid_mask is not None
            else None
        )
        sk_padded = (
            jnp.pad(segment_ids, ((0, 0), (win, pad_right)))
            if segment_ids is not None
            else None
        )

        q_off = jnp.arange(cs, dtype=jnp.int32)[:, None]
        k_off = jnp.arange(kv_len, dtype=jnp.int32)[None, :]
        # With left-padding of `win`, slice at `q0` covers `src = q0 - win + k_off`:
        #   `src < tgt` <-> `k_off - win < q_off`
        #   `src <= tgt` <-> `k_off - win <= q_off`
        #   `src > tgt - win` <-> `k_off > q_off`
        if strict_causal:
            base_mask = (k_off - win < q_off) & (k_off > q_off)
        else:
            base_mask = (k_off - win <= q_off) & (k_off > q_off)

        def _window_scan_body(
            carry: None,
            xs: tuple[Array, Array, Array | None],
        ) -> tuple[None, Array]:
            q_c, chunk_idx, sq_c = xs
            q0 = chunk_idx * cs
            k_c = lax.dynamic_slice_in_dim(k_padded, q0, kv_len, axis=1)
            v_c = lax.dynamic_slice_in_dim(v_padded, q0, kv_len, axis=1)
            vm_c = (
                lax.dynamic_slice_in_dim(vm_padded, q0, kv_len, axis=1)
                if vm_padded is not None
                else None
            )
            sk_c = (
                lax.dynamic_slice_in_dim(sk_padded, q0, kv_len, axis=1)
                if sk_padded is not None
                else None
            )

            src = (q0 - win) + k_off  # [1, cs + win]
            in_bounds = (src >= 0) & (src < seq_len)
            valid = (base_mask & in_bounds)[None, :, :]  # [1, cs, cs + win]

            if vm_c is not None:
                valid = valid & vm_c[:, None, :]
            if sq_c is not None and sk_c is not None:
                valid = valid & (sq_c[:, :, None] == sk_c[:, None, :])

            logits = jnp.einsum("bqhd,bshd->bhqs", q_c, k_c, preferred_element_type=jnp.float32)
            logits = jnp.where(valid[:, None, :, :], logits, neg_inf)
            probs = jax.nn.softmax(logits, axis=-1)
            has_valid = jnp.any(valid[:, None, :, :], axis=-1, keepdims=True)
            probs = jnp.where(has_valid, probs, zero_f32)
            out_c = jnp.einsum("bhqs,bshd->bqhd", probs.astype(value.dtype), v_c)
            return carry, out_c

        body_fn = jax.checkpoint(_window_scan_body) if use_remat else _window_scan_body
        _, out_chunks = lax.scan(body_fn, None, (q_chunks, chunk_indices, sq_chunks))
    else:
        q_off = jnp.arange(cs, dtype=jnp.int32)[:, None]
        src_full = jnp.arange(seq_len, dtype=jnp.int32)[None, :]

        def _full_scan_body(
            carry: None,
            xs: tuple[Array, Array, Array | None],
        ) -> tuple[None, Array]:
            q_c, chunk_idx, sq_c = xs
            tgt = chunk_idx * cs + q_off  # [cs, 1]
            if strict_causal:
                valid = (src_full < tgt)[None, :, :]
            else:
                valid = (src_full <= tgt)[None, :, :]

            if valid_mask is not None:
                valid = valid & valid_mask[:, None, :]
            if sq_c is not None and segment_ids is not None:
                valid = valid & (sq_c[:, :, None] == segment_ids[:, None, :])

            logits = jnp.einsum("bqhd,bshd->bhqs", q_c, key, preferred_element_type=jnp.float32)
            logits = jnp.where(valid[:, None, :, :], logits, neg_inf)
            probs = jax.nn.softmax(logits, axis=-1)
            has_valid = jnp.any(valid[:, None, :, :], axis=-1, keepdims=True)
            probs = jnp.where(has_valid, probs, zero_f32)
            out_c = jnp.einsum("bhqs,bshd->bqhd", probs.astype(value.dtype), value)
            return carry, out_c

        body_fn = jax.checkpoint(_full_scan_body) if use_remat else _full_scan_body
        _, out_chunks = lax.scan(body_fn, None, (q_chunks, chunk_indices, sq_chunks))

    out = jnp.swapaxes(out_chunks, 0, 1).reshape(b, t_pad, h, d_v)
    if pad_right > 0:
        out = out[:, :seq_len]
    return out
