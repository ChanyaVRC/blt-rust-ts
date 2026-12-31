"""Shared Flax NNX building blocks for BLT-RustTS (pure JAX, CPU/TPU XLA compatible)."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from typing import Any, Literal, TypeVar

import jax
import jax.numpy as jnp
from flax import nnx
from jax import lax

Array = jax.Array
NEG_INF: float = -1e9
_M = TypeVar("_M", bound=nnx.Module)
_C = TypeVar("_C")
_T4_DEVICE_RE = re.compile(r"\bt4\b|tesla\s+t4", re.IGNORECASE)


def detect_recommended_dtype(devices: Sequence[Any] | None = None) -> str:
    """Recommend compute dtype for the active accelerator.

    Tesla T4 (Turing / SM75) lacks bf16 Tensor Cores and falls back to FP32 CUDA
    cores for bf16; returning `"fp16"` unlocks 65 TFLOPS FP16 Tensor Cores.
    All other accelerators (TPU v6e, L4, A100, H100, CPU) default to `"bf16"`.
    """
    dev_list = list(jax.devices()) if devices is None else list(devices)
    for dev in dev_list:
        kind = dev if isinstance(dev, str) else str(getattr(dev, "device_kind", dev))
        if _T4_DEVICE_RE.search(kind):
            return "fp16"
    return "bf16"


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
            g_f = gate.astype(jnp.float32)
            u_f = up.astype(jnp.float32)
            h_f = (
                self.situ_beta1
                * jnp.tanh(g_f / self.situ_beta1)
                * jax.nn.sigmoid(g_f)
                * self.situ_beta2
                * jnp.tanh(u_f / self.situ_beta2)
            )
            h = h_f.astype(self.dtype)
        else:
            h = (jax.nn.silu(gate.astype(jnp.float32)) * up.astype(jnp.float32)).astype(self.dtype)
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


_SM80_PLUS_RE = re.compile(
    r"\b(?:a100|a800|a40|a30|a10g?|l4|l40s?|h100|h200|h800|b100|b200|gb200|g4)\b"
    r"|rtx\s*(?:30|40|50)\d*",
    re.IGNORECASE,
)
_PRE_SM80_OR_NON_GPU_RE = re.compile(
    r"\b(?:t4|p100|v100|k80|p40|p4|tpu|cpu)\b",
    re.IGNORECASE,
)


def _device_kind_str(dev: Any) -> str:
    if isinstance(dev, str):
        return dev
    return str(getattr(dev, "device_kind", dev))


def detect_attention_impl(devices: Sequence[Any] | None = None) -> str:
    """Select the safest fast attention implementation for the active accelerator.

    NVIDIA cuDNN fused FlashAttention (`"cudnn"`) requires SM80+ GPUs (Ampere A100,
    Ada L4, Hopper H100, Blackwell B100/G4, RTX 30/40/50). Turing SM75 (Tesla T4),
    TPUs, and CPUs fall back to `"scan"` (which uses cuBLAS FP16 Tensor Cores on T4).
    """
    dev_list = list(jax.devices()) if devices is None else list(devices)
    if not dev_list:
        return "scan"
    for dev in dev_list:
        kind = _device_kind_str(dev)
        if _PRE_SM80_OR_NON_GPU_RE.search(kind):
            return "scan"
        if not _SM80_PLUS_RE.search(kind):
            return "scan"
    return "cudnn"


def _softmax_with_optional_resink(
    logits: Array,
    valid_mask_expanded: Array,
    sink_logits_expanded: Array | None,
) -> Array:
    """Numerically stable FP32 attention probabilities with optional ReSink virtual sink logit."""
    neg_inf = jnp.asarray(NEG_INF, jnp.float32)
    zero_f32 = jnp.asarray(0.0, jnp.float32)
    masked_logits = jnp.where(valid_mask_expanded, logits, neg_inf)

    if sink_logits_expanded is None:
        probs = jax.nn.softmax(masked_logits, axis=-1)
        has_valid = jnp.any(valid_mask_expanded, axis=-1, keepdims=True)
        return jnp.where(has_valid, probs, zero_f32)

    # ReSink: probs_j = exp(l_j) / (exp(s_h) + sum_k exp(l_k)), stable even when all keys are masked.
    max_key = jnp.max(masked_logits, axis=-1, keepdims=True)
    m = jnp.maximum(max_key, sink_logits_expanded)
    exp_logits = jnp.where(valid_mask_expanded, jnp.exp(masked_logits - m), zero_f32)
    exp_sink = jnp.exp(sink_logits_expanded - m)
    denom = jnp.sum(exp_logits, axis=-1, keepdims=True) + exp_sink
    return exp_logits / denom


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
    attention_impl: str = "auto",
    assume_right_padded: bool = False,
    sink_logits: Array | None = None,
) -> Array:
    """Causal (or strictly causal) attention with GQA, optional ReSink, and fixed-shape `lax.scan`.

    Supports both MHA (`H_q == H_kv`) and Grouped-Query Attention (`H_q % H_kv == 0`) without
    materializing full-sequence repeated K/V tensors. Optional `sink_logits` (`[H_q]`) enables
    ReSink attention-sink stabilization by adding a learnable per-head zero-value sink logit
    to the softmax denominator.

    On SM80+ NVIDIA GPUs (A100/L4/H100/etc.), `"auto"` (or explicit `"cudnn"`) dispatches
    standard causal / sliding-window attention to fused `jax.nn.dot_product_attention(..., implementation="cudnn")`
    when all safety preconditions are met, falling back cleanly to the pure-JAX `lax.scan`
    implementation otherwise (including Tesla T4 SM75, TPU, CPU, strict causal, uneven QK/V dims,
    ReSink, or segment-masked inputs).

    Args:
        query: `[B, T, H_q, D_qk]`
        key: `[B, T, H_kv, D_qk]` (`H_q % H_kv == 0`)
        value: `[B, T, H_kv, D_v]`
        window_size: Optional sliding attention window length (`src > tgt - win`).
        strict_causal: If True, attend only to `s < t` (row `t = 0` outputs zeros,
            matching LoomFormer Eq. 8). Otherwise attend to `s <= t`.
        valid_mask: Optional boolean mask `[B, T]` marking non-padding positions.
        segment_ids: Optional integer array `[B, T]` preventing cross-segment attention.
        scale: Optional logit scale (defaults to `1 / sqrt(D_qk)`).
        chunk_size: Query chunk size along sequence axis `T` (default 512).
        use_remat: If True, wrap the single `lax.scan` body with `jax.checkpoint` so only
            one chunk's softmax probabilities reside in HBM during backward.
        attention_impl: One of `"auto"`, `"scan"`, `"cudnn"`, `"xla"`.
        assume_right_padded: If True, `valid_mask` is guaranteed to be contiguous right-padding,
            allowing causal `dot_product_attention` without key masking (valid queries only see
            `s <= t`; padded query outputs are zeroed after attention).
        sink_logits: Optional ReSink per-head learnable sink logits `[H_q]`.
    """
    b, seq_len, h_q, d_qk = query.shape
    h_kv = key.shape[2]
    d_v = value.shape[-1]
    if value.shape[2] != h_kv:
        raise ValueError(f"key heads ({h_kv}) must equal value heads ({value.shape[2]})")
    if h_q % h_kv != 0:
        raise ValueError(f"query heads ({h_q}) must be divisible by kv heads ({h_kv})")
    group_size = h_q // h_kv
    if sink_logits is not None and sink_logits.shape != (h_q,):
        raise ValueError(f"sink_logits must have shape ({h_q},), got {sink_logits.shape}")
    if seq_len == 0:
        return jnp.zeros((b, 0, h_q, d_v), dtype=value.dtype)

    impl = attention_impl.strip().lower()
    if impl not in ("auto", "scan", "cudnn", "xla"):
        raise ValueError(
            f"Unsupported attention_impl: {attention_impl!r}; "
            "expected one of 'auto', 'scan', 'cudnn', 'xla'"
        )
    resolved_impl = detect_attention_impl() if impl == "auto" else impl

    eff_scale = (1.0 / math.sqrt(d_qk)) if scale is None else scale

    can_use_dpa_common = (
        not strict_causal
        and sink_logits is None
        and d_qk == d_v
        and segment_ids is None
        and (valid_mask is None or assume_right_padded)
        and (window_size is None or window_size > 0)
        and query.dtype == key.dtype == value.dtype
    )
    can_use_cudnn = (
        resolved_impl == "cudnn"
        and can_use_dpa_common
        and query.dtype in (jnp.float16, jnp.bfloat16)
        and jax.default_backend() == "gpu"
    )
    can_use_xla = resolved_impl == "xla" and can_use_dpa_common

    if can_use_cudnn or can_use_xla:
        local_win: tuple[int, int] | None = None
        if window_size is not None and window_size < seq_len:
            local_win = (int(window_size) - 1, 0)
        dpa_impl: Literal["cudnn", "xla"] = "cudnn" if can_use_cudnn else "xla"
        out = jax.nn.dot_product_attention(
            query,
            key,
            value,
            scale=eff_scale,
            is_causal=True,
            local_window_size=local_win,
            implementation=dpa_impl,
        )
        if valid_mask is not None:
            out = jnp.where(valid_mask[:, :, None, None], out, jnp.asarray(0.0, out.dtype))
        return out

    q_scaled = (query.astype(jnp.float32) * eff_scale).astype(query.dtype)

    cs = min(max(1, int(chunk_size)), seq_len)
    pad_right = (-seq_len) % cs
    t_pad = seq_len + pad_right
    num_chunks = t_pad // cs

    if pad_right > 0:
        q_padded = jnp.pad(q_scaled, ((0, 0), (0, pad_right), (0, 0), (0, 0)))
    else:
        q_padded = q_scaled
    q_chunks = jnp.swapaxes(q_padded.reshape(b, num_chunks, cs, h_q, d_qk), 0, 1)

    if segment_ids is not None:
        sq_padded = (
            jnp.pad(segment_ids, ((0, 0), (0, pad_right))) if pad_right > 0 else segment_ids
        )
        sq_chunks: Array | None = jnp.swapaxes(sq_padded.reshape(b, num_chunks, cs), 0, 1)
    else:
        sq_chunks = None

    chunk_indices = jnp.arange(num_chunks, dtype=jnp.int32)
    is_gqa = group_size > 1
    if sink_logits is not None:
        sink_f32 = sink_logits.astype(jnp.float32)
        sink_exp: Array | None = (
            sink_f32.reshape(1, h_kv, group_size, 1, 1)
            if is_gqa
            else sink_f32.reshape(1, h_q, 1, 1)
        )
    else:
        sink_exp = None

    def _attend_chunk(q_c: Array, k_c: Array, v_c: Array, valid: Array) -> Array:
        if is_gqa:
            q_g = q_c.reshape(b, cs, h_kv, group_size, d_qk)
            logits = jnp.einsum("bqkgd,bskd->bkgqs", q_g, k_c, preferred_element_type=jnp.float32)
            probs = _softmax_with_optional_resink(logits, valid[:, None, None, :, :], sink_exp)
            out_g = jnp.einsum(
                "bkgqs,bskd->bqkgd",
                probs.astype(value.dtype),
                v_c,
                preferred_element_type=jnp.float32,
            )
            return out_g.reshape(b, cs, h_q, d_v).astype(value.dtype)

        logits = jnp.einsum("bqhd,bshd->bhqs", q_c, k_c, preferred_element_type=jnp.float32)
        probs = _softmax_with_optional_resink(logits, valid[:, None, :, :], sink_exp)
        return jnp.einsum(
            "bhqs,bshd->bqhd",
            probs.astype(value.dtype),
            v_c,
            preferred_element_type=jnp.float32,
        ).astype(value.dtype)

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

            out_c = _attend_chunk(q_c, k_c, v_c, valid)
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

            out_c = _attend_chunk(q_c, key, value, valid)
            return carry, out_c

        body_fn = jax.checkpoint(_full_scan_body) if use_remat else _full_scan_body
        _, out_chunks = lax.scan(body_fn, None, (q_chunks, chunk_indices, sq_chunks))

    out = jnp.swapaxes(out_chunks, 0, 1).reshape(b, t_pad, h_q, d_v)
    if pad_right > 0:
        out = out[:, :seq_len]
    return out
