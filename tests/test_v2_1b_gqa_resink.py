"""TDD tests for BLT-RustTS v2 1.0B: GQA (4:1), ReSink stabilization, and `configs/v2_1b.yaml`."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from blt_rust_ts.model.blt import BLTModel, count_parameters_eval_shape
from blt_rust_ts.model.config import GlobalTrunkConfig, LoomHyperParams, load_train_config
from blt_rust_ts.model.global_trunk import (
    LoomFormerTrunk,
    StandardTransformerTrunk,
    build_global_trunk,
)
from blt_rust_ts.model.layers import NEG_INF, chunked_causal_attention
from blt_rust_ts.optim import build_optimizer, label_params_for_optimizer
from blt_rust_ts.train import make_train_step

REPO_ROOT = Path(__file__).resolve().parent.parent


def _dense_ref_gqa_resink(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    strict_causal: bool = False,
    window_size: int | None = None,
    valid_mask: jax.Array | None = None,
    segment_ids: jax.Array | None = None,
    scale: float | None = None,
    sink_logits: jax.Array | None = None,
) -> jax.Array:
    """Naive dense O(T^2) reference supporting GQA (via explicit repeat) and ReSink."""
    _, seq_len, h_q, d_qk = query.shape
    h_kv = key.shape[2]
    assert h_q % h_kv == 0
    group_size = h_q // h_kv
    k_rep = jnp.repeat(key, group_size, axis=2)
    v_rep = jnp.repeat(value, group_size, axis=2)

    eff_scale = (1.0 / np.sqrt(d_qk)) if scale is None else scale
    q_scaled = (query.astype(jnp.float32) * eff_scale).astype(query.dtype)

    tgt = jnp.arange(seq_len, dtype=jnp.int32)[:, None]
    src = jnp.arange(seq_len, dtype=jnp.int32)[None, :]
    valid = (src < tgt)[None, :, :] if strict_causal else (src <= tgt)[None, :, :]
    if window_size is not None:
        valid = valid & (src > tgt - window_size)
    if valid_mask is not None:
        valid = valid & valid_mask[:, None, :]
    if segment_ids is not None:
        valid = valid & (segment_ids[:, :, None] == segment_ids[:, None, :])

    logits = jnp.einsum("bqhd,bshd->bhqs", q_scaled, k_rep, preferred_element_type=jnp.float32)
    logits = jnp.where(valid[:, None, :, :], logits, jnp.asarray(NEG_INF, jnp.float32))
    if sink_logits is not None:
        s = sink_logits.astype(jnp.float32)[None, :, None, None]
        s_b = jnp.broadcast_to(s, (logits.shape[0], h_q, seq_len, 1))
        aug = jnp.concatenate([logits, s_b], axis=-1)
        probs = jax.nn.softmax(aug, axis=-1)[..., :-1]
        probs = jnp.where(valid[:, None, :, :], probs, jnp.asarray(0.0, jnp.float32))
    else:
        probs = jax.nn.softmax(logits, axis=-1)
        has_valid = jnp.any(valid[:, None, :, :], axis=-1, keepdims=True)
        probs = jnp.where(has_valid, probs, jnp.asarray(0.0, jnp.float32))
    return jnp.einsum("bhqs,bshd->bqhd", probs.astype(value.dtype), v_rep)


def test_global_trunk_config_gqa_validation_and_defaults() -> None:
    cfg_default = GlobalTrunkConfig(d_model=64, num_heads=8)
    assert cfg_default.n_kv_heads is None
    assert cfg_default.effective_n_kv_heads == 8
    assert cfg_default.use_resink is False

    cfg_gqa = GlobalTrunkConfig(d_model=64, num_heads=8, n_kv_heads=2, use_resink=True)
    assert cfg_gqa.effective_n_kv_heads == 2
    assert cfg_gqa.use_resink is True

    with pytest.raises(ValueError, match="divisible"):
        GlobalTrunkConfig(d_model=64, num_heads=8, n_kv_heads=3)
    with pytest.raises(ValueError, match="n_kv_heads"):
        GlobalTrunkConfig(d_model=64, num_heads=8, n_kv_heads=0)
    with pytest.raises(ValueError, match="n_kv_heads"):
        GlobalTrunkConfig(d_model=64, num_heads=8, n_kv_heads=16)


@pytest.mark.parametrize("strict_causal", [False, True])
@pytest.mark.parametrize("window_size", [None, 8])
@pytest.mark.parametrize("use_sink", [False, True])
@pytest.mark.parametrize("use_remat", [False, True])
def test_chunked_causal_attention_gqa_and_resink_match_dense_forward_and_grads(
    strict_causal: bool,
    window_size: int | None,
    use_sink: bool,
    use_remat: bool,
) -> None:
    b, seq_len, h_q, h_kv, d_qk, d_v = 2, 29, 8, 2, 20, 16
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.PRNGKey(101), 5)
    q = jax.random.normal(k1, (b, seq_len, h_q, d_qk), dtype=jnp.float32)
    k = jax.random.normal(k2, (b, seq_len, h_kv, d_qk), dtype=jnp.float32)
    v = jax.random.normal(k3, (b, seq_len, h_kv, d_v), dtype=jnp.float32)
    grad_w = jax.random.normal(k4, (b, seq_len, h_q, d_v), dtype=jnp.float32)
    sink = jax.random.normal(k5, (h_q,), dtype=jnp.float32) if use_sink else None

    m0 = np.ones(seq_len, dtype=np.bool_)
    m0[24:] = False
    m1 = np.ones(seq_len, dtype=np.bool_)
    m1[20:] = False
    valid_mask = jnp.asarray(np.stack([m0, m1], axis=0))

    def _ref_loss(qq, kk, vv, ss):
        out = _dense_ref_gqa_resink(
            qq,
            kk,
            vv,
            strict_causal=strict_causal,
            window_size=window_size,
            valid_mask=valid_mask,
            sink_logits=ss if use_sink else None,
        )
        return jnp.sum(out * grad_w), out

    def _scan_loss(qq, kk, vv, ss):
        out = chunked_causal_attention(
            qq,
            kk,
            vv,
            strict_causal=strict_causal,
            window_size=window_size,
            valid_mask=valid_mask,
            chunk_size=12,
            use_remat=use_remat,
            sink_logits=ss if use_sink else None,
        )
        return jnp.sum(out * grad_w), out

    dummy_s = sink if sink is not None else jnp.zeros((h_q,), dtype=jnp.float32)
    (ref_val, ref_out), ref_grads = jax.value_and_grad(
        _ref_loss, argnums=(0, 1, 2, 3), has_aux=True
    )(q, k, v, dummy_s)
    (scan_val, scan_out), scan_grads = jax.value_and_grad(
        _scan_loss, argnums=(0, 1, 2, 3), has_aux=True
    )(q, k, v, dummy_s)

    assert scan_out.shape == (b, seq_len, h_q, d_v)
    assert bool(jnp.all(jnp.isfinite(scan_out)))
    np.testing.assert_allclose(float(scan_val), float(ref_val), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(scan_out), np.asarray(ref_out), atol=1e-4, rtol=1e-4)
    for g_s, g_r in zip(scan_grads, ref_grads):
        assert bool(jnp.all(jnp.isfinite(g_s)))
        np.testing.assert_allclose(np.asarray(g_s), np.asarray(g_r), atol=1e-4, rtol=1e-4)


def test_resink_suppresses_output_magnitude_when_sink_logit_is_large() -> None:
    """High ReSink logit absorbs attention mass (quiet attention) without NaNs."""
    b, seq_len, h_q, h_kv, d = 1, 16, 4, 1, 16
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(7), 3)
    q = jax.random.normal(k1, (b, seq_len, h_q, d), dtype=jnp.float32)
    k = jax.random.normal(k2, (b, seq_len, h_kv, d), dtype=jnp.float32)
    v = jax.random.normal(k3, (b, seq_len, h_kv, d), dtype=jnp.float32)

    out_no_sink = chunked_causal_attention(q, k, v, strict_causal=True, sink_logits=None)
    out_high_sink = chunked_causal_attention(
        q, k, v, strict_causal=True, sink_logits=jnp.full((h_q,), 20.0, dtype=jnp.float32)
    )
    out_low_sink = chunked_causal_attention(
        q, k, v, strict_causal=True, sink_logits=jnp.full((h_q,), -30.0, dtype=jnp.float32)
    )
    assert bool(jnp.all(jnp.isfinite(out_high_sink)))
    assert float(jnp.max(jnp.abs(out_high_sink))) < 1e-4
    np.testing.assert_allclose(
        np.asarray(out_low_sink), np.asarray(out_no_sink), atol=1e-4, rtol=1e-4
    )


def _mini_trunk_cfg(
    *,
    trunk_type: str = "loomformer",
    n_kv_heads: int | None = None,
    use_resink: bool = False,
) -> GlobalTrunkConfig:
    return GlobalTrunkConfig(
        type=trunk_type,  # type: ignore[arg-type]
        d_model=64,
        num_layers=3,
        num_heads=8,
        n_kv_heads=n_kv_heads,
        use_resink=use_resink,
        mlp_dim=128,
        rope_mode="rirope",
        dtype="fp32",
        param_dtype="fp32",
        use_remat=True,
        loom=LoomHyperParams(
            d_k=8,
            d_r=32,
            rope_dim=4,
            ffn_m_dim=64,
            last_ffn_x_dim=160,
            clone_vo_init=True,
        ),
    )


@pytest.mark.parametrize("trunk_type", ["loomformer", "standard"])
def test_gqa_4to1_kv_compression_shapes_causality_and_gradients(trunk_type: str) -> None:
    cfg_mha = _mini_trunk_cfg(trunk_type=trunk_type, n_kv_heads=None, use_resink=False)
    cfg_gqa = _mini_trunk_cfg(trunk_type=trunk_type, n_kv_heads=2, use_resink=True)

    trunk_mha = build_global_trunk(cfg_mha, rngs=nnx.Rngs(0))
    trunk_gqa = build_global_trunk(cfg_gqa, rngs=nnx.Rngs(0))

    if trunk_type == "loomformer":
        assert isinstance(trunk_mha, LoomFormerTrunk)
        assert isinstance(trunk_gqa, LoomFormerTrunk)
        assert trunk_mha.scan_layers is not None
        assert trunk_gqa.scan_layers is not None
        # Verify 4:1 KV compression in LoomMHA projections (read_k, read_v, W_k)
        mha_wk = trunk_mha.scan_layers.loom_mha.W_k.kernel[...].shape[-1]
        gqa_wk = trunk_gqa.scan_layers.loom_mha.W_k.kernel[...].shape[-1]
        assert mha_wk == 4 * gqa_wk
        mha_rk = trunk_mha.scan_layers.loom_mha.read_k.W_r2.kernel[...].shape[-1]
        gqa_rk = trunk_gqa.scan_layers.loom_mha.read_k.W_r2.kernel[...].shape[-1]
        assert mha_rk == 4 * gqa_rk
        mha_rv = trunk_mha.scan_layers.loom_mha.read_v.W_r2.kernel[...].shape[-1]
        gqa_rv = trunk_gqa.scan_layers.loom_mha.read_v.W_r2.kernel[...].shape[-1]
        assert mha_rv == 4 * gqa_rv
        assert trunk_mha.scan_layers.loom_mha.resink_logits is None
        assert trunk_gqa.scan_layers.loom_mha.resink_logits is not None
    else:
        assert isinstance(trunk_mha, StandardTransformerTrunk)
        assert isinstance(trunk_gqa, StandardTransformerTrunk)
        assert trunk_mha.scan_layers.k_proj.kernel[...].shape[-1] == (
            4 * trunk_gqa.scan_layers.k_proj.kernel[...].shape[-1]
        )
        assert trunk_mha.scan_layers.v_proj.kernel[...].shape[-1] == (
            4 * trunk_gqa.scan_layers.v_proj.kernel[...].shape[-1]
        )
        assert trunk_mha.scan_layers.resink_logits is None
        assert trunk_gqa.scan_layers.resink_logits is not None

    # Verify optimizer places resink_logits in adamw_no_decay
    params_pure = nnx.to_pure_dict(nnx.state(trunk_gqa, nnx.Param))
    labels = label_params_for_optimizer(params_pure)
    resink_labels = [
        v
        for path, v in jax.tree_util.tree_leaves_with_path(labels)
        if any("resink_logits" in str(k) for k in path)
    ]
    assert len(resink_labels) >= 1
    assert all(lbl == "adamw_no_decay" for lbl in resink_labels)

    # Verify strict causality and finite gradients on GQA + ReSink
    x1 = jax.random.normal(jax.random.PRNGKey(3), (2, 12, 64), dtype=jnp.float32)
    x2 = x1.at[:, 6, :].add(4.0)
    mask = jnp.array([[True] * 10 + [False, False], [True] * 9 + [False] * 3], dtype=jnp.bool_)

    y1 = trunk_gqa(x1, patch_mask=mask)
    y2 = trunk_gqa(x2, patch_mask=mask)
    assert y1.shape == (2, 12, 64)
    assert bool(jnp.all(jnp.isfinite(y1)))
    np.testing.assert_allclose(np.asarray(y1[:, :6]), np.asarray(y2[:, :6]), atol=1e-5, rtol=1e-5)
    assert float(jnp.max(jnp.abs(y1[:, 6:10] - y2[:, 6:10]))) > 1e-4

    gd, ps, rs = nnx.split(trunk_gqa, nnx.Param, ...)
    p_pure = nnx.to_pure_dict(ps)

    def _loss(p, inp):
        y = nnx.merge(gd, nnx.State(p), rs)(inp, patch_mask=mask)
        return jnp.mean(jnp.square(y))

    loss, (gp, gx) = jax.value_and_grad(_loss, argnums=(0, 1))(p_pure, x1)
    assert bool(jnp.isfinite(loss))
    assert bool(jnp.all(jnp.isfinite(gx)))
    for leaf in jax.tree_util.tree_leaves(gp):
        assert bool(jnp.all(jnp.isfinite(leaf)))


def test_resink_long_context_4096_and_8192_eval_shape_and_lowering() -> None:
    """Verify GQA + ReSink LoomFormer lowers cleanly at seq_len=4096 (1024 patches) and 8192 (2048 patches)."""
    cfg = _mini_trunk_cfg(trunk_type="loomformer", n_kv_heads=2, use_resink=True)
    cfg.dtype = "bf16"
    abstract_trunk = nnx.eval_shape(lambda: build_global_trunk(cfg, rngs=nnx.Rngs(0)))
    gd, ps, rs = nnx.split(abstract_trunk, nnx.Param, ...)
    p_pure = nnx.to_pure_dict(ps)

    for num_patches in (1024, 2048):  # corresponds to seq_len=4096 and seq_len=8192
        x_spec = jax.ShapeDtypeStruct((2, num_patches, 64), jnp.bfloat16)
        m_spec = jax.ShapeDtypeStruct((2, num_patches), jnp.bool_)

        @jax.jit
        def _fwd_bwd(p, x, m):
            def _fn(pp, xx):
                y = nnx.merge(gd, nnx.State(pp), rs)(xx, patch_mask=m)
                return jnp.mean(jnp.square(y.astype(jnp.float32)))

            return jax.value_and_grad(_fn)(p, x)

        hlo = _fwd_bwd.lower(p_pure, x_spec, m_spec).as_text("hlo")
        assert "while(" in hlo


def test_v2_1b_yaml_config_params_and_zero_memory_lowering() -> None:
    """Verify `configs/v2_1b.yaml` meets all v2 1.0B architectural specs and lowers cleanly."""
    cfg = load_train_config(REPO_ROOT / "configs" / "v2_1b.yaml")
    assert cfg.name == "v2_1b"
    assert cfg.mode == "blt"
    assert cfg.packer.seq_len == 4096
    assert cfg.packer.max_patches == 1024
    assert cfg.batch_size * cfg.grad_accum_steps == 16
    assert cfg.checkpoint_dir == "gs://blt-rust-ts-kitworks/blt-rust-ts/runs/v2_1b/checkpoints"

    assert cfg.model.hash_embed.d_local == 768
    assert cfg.model.local_codec.d_local == 768
    assert cfg.model.local_codec.encoder_layers == 4
    assert cfg.model.local_codec.decoder_layers == 6
    assert cfg.model.local_codec.window_size == 512
    assert cfg.model.local_codec.mtp_horizon == 4

    gt = cfg.model.global_trunk
    assert gt.type == "loomformer"
    assert gt.num_layers == 28
    assert gt.d_model == 1664
    assert gt.num_heads == 16
    assert gt.n_kv_heads == 4
    assert gt.effective_n_kv_heads == 4
    assert gt.use_resink is True
    assert gt.effective_use_remat is True

    counts = count_parameters_eval_shape(cfg)
    total = counts["total"]
    assert 1_000_000_000 <= total <= 1_050_000_000, (
        f"Expected v2_1b total params in [1.00B, 1.05B], got {total:,} ({counts})"
    )

    # Zero-memory XLA train_step lowering check (B=2 x GA=8, seq_len=4096, max_patches=1024)
    abstract_model = nnx.eval_shape(lambda: BLTModel(cfg.model, rngs=nnx.Rngs(params=cfg.seed)))
    gd, ps, rs = nnx.split(abstract_model, nnx.Param, ...)
    p_pure = nnx.to_pure_dict(ps)
    tx, _ = build_optimizer(p_pure, cfg.optim)
    opt_state = jax.eval_shape(tx.init, p_pure)

    g_steps = cfg.grad_accum_steps
    b = cfg.batch_size
    batch_shape = {
        "byte_ids": jax.ShapeDtypeStruct((g_steps, b, cfg.packer.seq_len), jnp.int32),
        "patch_ids": jax.ShapeDtypeStruct((g_steps, b, cfg.packer.seq_len), jnp.int32),
        "patch_mask": jax.ShapeDtypeStruct((g_steps, b, cfg.packer.max_patches), jnp.bool_),
        "patch_byte_indices": jax.ShapeDtypeStruct(
            (g_steps, b, cfg.packer.max_patches, cfg.packer.max_patch_len), jnp.int32
        ),
        "patch_byte_mask": jax.ShapeDtypeStruct(
            (g_steps, b, cfg.packer.max_patches, cfg.packer.max_patch_len), jnp.bool_
        ),
    }
    train_step = make_train_step(
        gd,
        rs,
        ps,
        tx,
        mode=cfg.mode,
        mtp_weights=cfg.model.mtp_weights,
        grad_accum_steps=g_steps,
    )
    hlo = train_step.lower(p_pure, opt_state, batch_shape).as_text("hlo")
    assert "input_output_alias" in hlo
