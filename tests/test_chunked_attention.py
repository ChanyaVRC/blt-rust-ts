"""Strict numerical, gradient, and XLA lowering tests for `chunked_causal_attention`."""

from __future__ import annotations

import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from blt_rust_ts.model.blt import BLTModel
from blt_rust_ts.model.config import load_train_config
from blt_rust_ts.model.layers import NEG_INF, chunked_causal_attention
from blt_rust_ts.optim import build_optimizer
from blt_rust_ts.train import make_train_step

REPO_ROOT = Path(__file__).resolve().parent.parent


def _dense_reference_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    window_size: int | None = None,
    strict_causal: bool = False,
    valid_mask: jax.Array | None = None,
    segment_ids: jax.Array | None = None,
    scale: float | None = None,
) -> jax.Array:
    """Naive O(T^2) dense attention reference implementation."""
    _, seq_len, _, d_qk = query.shape
    eff_scale = (1.0 / np.sqrt(d_qk)) if scale is None else scale
    q_scaled = (query.astype(jnp.float32) * eff_scale).astype(query.dtype)

    tgt = jnp.arange(seq_len, dtype=jnp.int32)[:, None]
    src = jnp.arange(seq_len, dtype=jnp.int32)[None, :]
    if strict_causal:
        valid = (src < tgt)[None, :, :]
    else:
        valid = (src <= tgt)[None, :, :]

    if window_size is not None:
        valid = valid & (src > tgt - window_size)
    if valid_mask is not None:
        valid = valid & valid_mask[:, None, :]
    if segment_ids is not None:
        valid = valid & (segment_ids[:, :, None] == segment_ids[:, None, :])

    logits = jnp.einsum("bqhd,bshd->bhqs", q_scaled, key, preferred_element_type=jnp.float32)
    logits = jnp.where(valid[:, None, :, :], logits, jnp.asarray(NEG_INF, jnp.float32))
    probs = jax.nn.softmax(logits, axis=-1)
    has_valid = jnp.any(valid[:, None, :, :], axis=-1, keepdims=True)
    probs = jnp.where(has_valid, probs, jnp.asarray(0.0, jnp.float32))
    return jnp.einsum("bhqs,bshd->bqhd", probs.astype(value.dtype), value)


@pytest.mark.parametrize("strict_causal", [False, True])
@pytest.mark.parametrize("window_size", [None, 8, 16])
@pytest.mark.parametrize("dims", [(16, 16), (20, 12)])
@pytest.mark.parametrize("mask_mode", ["none", "valid", "segment", "both"])
@pytest.mark.parametrize("use_remat", [False, True])
def test_chunked_causal_attention_matches_dense_forward_and_grads(
    strict_causal: bool,
    window_size: int | None,
    dims: tuple[int, int],
    mask_mode: str,
    use_remat: bool,
) -> None:
    """Verify exact forward & gradient match against dense reference across all combinations."""
    b, seq_len, h = 2, 37, 3  # Non-divisible sequence length T=37 with chunk_size=12
    d_qk, d_v = dims
    chunk_size = 12

    key_rng = jax.random.PRNGKey(42)
    k1, k2, k3, k4 = jax.random.split(key_rng, 4)
    q = jax.random.normal(k1, (b, seq_len, h, d_qk), dtype=jnp.float32)
    k = jax.random.normal(k2, (b, seq_len, h, d_qk), dtype=jnp.float32)
    v = jax.random.normal(k3, (b, seq_len, h, d_v), dtype=jnp.float32)
    grad_weights = jax.random.normal(k4, (b, seq_len, h, d_v), dtype=jnp.float32)

    valid_mask = None
    if mask_mode in ("valid", "both"):
        # Include leading False and trailing padding to exercise empty-row zeroing.
        m0 = np.ones(seq_len, dtype=np.bool_)
        m0[0] = False
        m0[30:] = False
        m1 = np.ones(seq_len, dtype=np.bool_)
        m1[5:9] = False
        m1[25:] = False
        valid_mask = jnp.asarray(np.stack([m0, m1], axis=0))

    segment_ids = None
    if mask_mode in ("segment", "both"):
        s0 = np.array([1] * 11 + [2] * 14 + [3] * (seq_len - 25), dtype=np.int32)
        s1 = np.array([1] * 7 + [2] * 17 + [3] * (seq_len - 24), dtype=np.int32)
        segment_ids = jnp.asarray(np.stack([s0, s1], axis=0))

    scale = 0.25 if d_qk != d_v else None

    def _ref_loss(qq: jax.Array, kk: jax.Array, vv: jax.Array) -> tuple[jax.Array, jax.Array]:
        out = _dense_reference_attention(
            qq,
            kk,
            vv,
            window_size=window_size,
            strict_causal=strict_causal,
            valid_mask=valid_mask,
            segment_ids=segment_ids,
            scale=scale,
        )
        return jnp.sum(out * grad_weights), out

    def _scan_loss(qq: jax.Array, kk: jax.Array, vv: jax.Array) -> tuple[jax.Array, jax.Array]:
        out = chunked_causal_attention(
            qq,
            kk,
            vv,
            window_size=window_size,
            strict_causal=strict_causal,
            valid_mask=valid_mask,
            segment_ids=segment_ids,
            scale=scale,
            chunk_size=chunk_size,
            use_remat=use_remat,
        )
        return jnp.sum(out * grad_weights), out

    (ref_val, ref_out), ref_grads = jax.value_and_grad(
        _ref_loss, argnums=(0, 1, 2), has_aux=True
    )(q, k, v)
    (scan_val, scan_out), scan_grads = jax.value_and_grad(
        _scan_loss, argnums=(0, 1, 2), has_aux=True
    )(q, k, v)

    assert scan_out.shape == (b, seq_len, h, d_v)
    assert bool(jnp.all(jnp.isfinite(scan_out)))
    if strict_causal:
        np.testing.assert_array_equal(np.asarray(scan_out[:, 0]), 0.0)

    np.testing.assert_allclose(float(scan_val), float(ref_val), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(scan_out), np.asarray(ref_out), atol=1e-4, rtol=1e-4)
    for g_scan, g_ref in zip(scan_grads, ref_grads):
        assert bool(jnp.all(jnp.isfinite(g_scan)))
        np.testing.assert_allclose(np.asarray(g_scan), np.asarray(g_ref), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("chunk_size", [8, 64])
@pytest.mark.parametrize("window_size", [0, 1, 37, 64])
def test_chunked_causal_attention_edge_cases(chunk_size: int, window_size: int) -> None:
    """Cover chunk_size < window_size, chunk_size > T, window_size in {0, 1, >=T}, and T=0."""
    b, seq_len, h, d_qk, d_v = 2, 37, 2, 12, 8
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(7), 3)
    q = jax.random.normal(k1, (b, seq_len, h, d_qk), dtype=jnp.float32)
    k = jax.random.normal(k2, (b, seq_len, h, d_qk), dtype=jnp.float32)
    v = jax.random.normal(k3, (b, seq_len, h, d_v), dtype=jnp.float32)

    for strict_causal in (False, True):
        ref = _dense_reference_attention(
            q, k, v, window_size=window_size, strict_causal=strict_causal
        )
        got = chunked_causal_attention(
            q,
            k,
            v,
            window_size=window_size,
            strict_causal=strict_causal,
            chunk_size=chunk_size,
            use_remat=True,
        )
        np.testing.assert_allclose(np.asarray(got), np.asarray(ref), atol=1e-4, rtol=1e-4)

    empty = chunked_causal_attention(
        jnp.zeros((2, 0, 2, 12), dtype=jnp.float32),
        jnp.zeros((2, 0, 2, 12), dtype=jnp.float32),
        jnp.zeros((2, 0, 2, 8), dtype=jnp.float32),
        window_size=window_size,
        chunk_size=chunk_size,
    )
    assert empty.shape == (2, 0, 2, 8)


def test_chunked_causal_attention_compiles_to_single_scan_loop() -> None:
    """Ensure both sliding-window and full-causal modes lower to a single fixed-shape XLA loop."""
    cases = [
        (16384, 8, 64, 64, 512, False),
        (3072, 12, 80, 64, None, True),
    ]
    for seq_len, heads, d_qk, d_v, win, strict in cases:
        q = jax.ShapeDtypeStruct((4, seq_len, heads, d_qk), jnp.bfloat16)
        k = jax.ShapeDtypeStruct((4, seq_len, heads, d_qk), jnp.bfloat16)
        v = jax.ShapeDtypeStruct((4, seq_len, heads, d_v), jnp.bfloat16)
        vm = jax.ShapeDtypeStruct((4, seq_len), jnp.bool_)

        @jax.jit
        def _fwd_bwd(qq, kk, vv, mask):
            def _loss(a, b, c):
                out = chunked_causal_attention(
                    a,
                    b,
                    c,
                    window_size=win,
                    strict_causal=strict,
                    valid_mask=mask,
                    use_remat=True,
                )
                return jnp.sum(out.astype(jnp.float32))

            return jax.value_and_grad(_loss, argnums=(0, 1, 2))(qq, kk, vv)

        hlo = _fwd_bwd.lower(q, k, v, vm).as_text("hlo")
        assert "while(" in hlo
        assert hlo.count(" dot(") <= 12
        assert len(hlo) < 100_000


def test_smoke_150m_train_step_lowering_fast_and_compact() -> None:
    """Verify full `smoke_150m` (`B=4, L_bytes=16384, L_patches=3072`) lowers rapidly on CPU."""
    cfg = load_train_config(REPO_ROOT / "configs" / "smoke_150m.yaml")
    abstract_model = nnx.eval_shape(lambda: BLTModel(cfg.model, rngs=nnx.Rngs(params=cfg.seed)))
    graphdef, params_state, rest_state = nnx.split(abstract_model, nnx.Param, ...)
    params_pure = nnx.to_pure_dict(params_state)
    tx, _ = build_optimizer(params_pure, cfg.optim)
    opt_state = jax.eval_shape(tx.init, params_pure)

    g_steps = cfg.grad_accum_steps
    b = cfg.batch_size
    l_bytes = cfg.packer.seq_len
    l_patches = cfg.packer.max_patches
    w = cfg.packer.max_patch_len
    batch_shape = {
        "byte_ids": jax.ShapeDtypeStruct((g_steps, b, l_bytes), jnp.int32),
        "patch_ids": jax.ShapeDtypeStruct((g_steps, b, l_bytes), jnp.int32),
        "patch_mask": jax.ShapeDtypeStruct((g_steps, b, l_patches), jnp.bool_),
        "patch_byte_indices": jax.ShapeDtypeStruct((g_steps, b, l_patches, w), jnp.int32),
        "patch_byte_mask": jax.ShapeDtypeStruct((g_steps, b, l_patches, w), jnp.bool_),
    }
    train_step = make_train_step(
        graphdef,
        rest_state,
        params_state,
        tx,
        mode=cfg.mode,
        mtp_weights=cfg.model.mtp_weights,
        grad_accum_steps=g_steps,
    )

    t0 = time.perf_counter()
    lowered = train_step.lower(params_pure, opt_state, batch_shape)
    lower_s = time.perf_counter() - t0
    hlo_txt = lowered.as_text("hlo")
    hlo_lines = hlo_txt.count("\n")

    assert lower_s < 15.0, f"smoke_150m train_step.lower() took too long: {lower_s:.2f}s"
    assert len(hlo_txt) < 3_000_000, f"smoke_150m HLO too large: {len(hlo_txt):,} bytes"
    assert hlo_lines < 40_000, f"smoke_150m HLO has too many lines: {hlo_lines:,}"
    assert "input_output_alias" in hlo_txt, "Expected donate_argnums=(0, 1) input_output_alias in HLO"
