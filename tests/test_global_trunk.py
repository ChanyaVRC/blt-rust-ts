"""Tests for Global Latent Trunk (`LoomFormerTrunk` and `StandardTransformerTrunk`)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from blt_rust_ts.model.config import GlobalTrunkConfig, LoomHyperParams
from blt_rust_ts.model.global_trunk import (
    LoomFormerTrunk,
    StandardTransformerTrunk,
    build_global_trunk,
)


def _mini_loom_cfg(rope_mode: str = "rirope") -> GlobalTrunkConfig:
    return GlobalTrunkConfig(
        type="loomformer",
        d_model=64,
        num_layers=3,
        num_heads=4,
        mlp_dim=128,
        rope_mode=rope_mode,  # type: ignore[arg-type]
        dtype="bf16",
        param_dtype="fp32",
        loom=LoomHyperParams(
            d_k=8,
            d_r=32,
            rope_dim=4,
            ffn_m_dim=64,
            last_ffn_x_dim=160,
            clone_vo_init=True,
        ),
    )


def test_loomformer_forward_shapes_and_finite_gradients() -> None:
    cfg = _mini_loom_cfg()
    trunk = build_global_trunk(cfg, rngs=nnx.Rngs(0))
    assert isinstance(trunk, LoomFormerTrunk)

    # Verify vo_clone_init copied read_o.W_r2.kernel into read_v.W_r2.kernel across all layers
    # with distinct per-layer weights and unaliased buffers (required for donate_argnums).
    assert trunk.scan_layers is not None
    scan_mha = trunk.scan_layers.loom_mha
    np.testing.assert_allclose(
        np.asarray(scan_mha.read_o.W_r2.kernel[...]),
        np.asarray(scan_mha.read_v.W_r2.kernel[...]),
    )
    assert not np.allclose(
        np.asarray(scan_mha.read_o.W_r2.kernel[...][0]),
        np.asarray(scan_mha.read_o.W_r2.kernel[...][1]),
    )
    last_mha = trunk.last_layer.loom_mha
    np.testing.assert_allclose(
        np.asarray(last_mha.read_o.W_r2.kernel[...]),
        np.asarray(last_mha.read_v.W_r2.kernel[...]),
    )
    # Last layer omits M-write path (matches official LoomFormer)
    assert trunk.scan_layers.write_M is True
    assert trunk.last_layer.write_M is False

    key = jax.random.PRNGKey(1)
    x = jax.random.normal(key, (2, 12, 64), dtype=jnp.float32).astype(jnp.bfloat16)
    patch_mask = jnp.array(
        [[True] * 10 + [False, False], [True] * 8 + [False] * 4], dtype=jnp.bool_
    )

    graphdef, params_state, rest_state = nnx.split(trunk, nnx.Param, ...)
    params_pure = nnx.to_pure_dict(params_state)

    @jax.jit
    def loss_and_grad(p_pure, inp):
        def fn(p, z):
            m = nnx.merge(graphdef, nnx.State(p), rest_state)
            y = m(z, patch_mask=patch_mask)
            return jnp.mean(jnp.square(y.astype(jnp.float32))), y

        (loss, y), grads = jax.value_and_grad(fn, argnums=(0, 1), has_aux=True)(p_pure, inp)
        return loss, y, grads

    loss, out, (p_grads, x_grad) = loss_and_grad(params_pure, x)
    assert out.shape == (2, 12, 64)
    assert bool(jnp.isfinite(loss))
    assert bool(jnp.all(jnp.isfinite(out)))
    assert bool(jnp.all(jnp.isfinite(x_grad)))
    # Masked patch slots must be zeroed
    assert float(jnp.max(jnp.abs(out[0, 10:]))) == 0.0
    assert float(jnp.max(jnp.abs(out[1, 8:]))) == 0.0

    # Every parameter gradient leaf must be finite
    for leaf in jax.tree_util.tree_leaves(p_grads):
        assert bool(jnp.all(jnp.isfinite(leaf)))


def test_standard_trunk_switch_rope_and_rirope() -> None:
    for rope_mode in ("rope", "rirope"):
        cfg = GlobalTrunkConfig(
            type="standard",
            d_model=64,
            num_layers=2,
            num_heads=4,
            mlp_dim=128,
            rope_mode=rope_mode,  # type: ignore[arg-type]
            rope_scale=2.0 if rope_mode == "rirope" else 1.0,
            dtype="bf16",
            param_dtype="fp32",
        )
        trunk = build_global_trunk(cfg, rngs=nnx.Rngs(7))
        assert isinstance(trunk, StandardTransformerTrunk)

        x = jax.random.normal(jax.random.PRNGKey(2), (2, 10, 64)).astype(jnp.bfloat16)
        patch_mask = jnp.ones((2, 10), dtype=jnp.bool_)

        graphdef, params_state, rest_state = nnx.split(trunk, nnx.Param, ...)
        params_pure = nnx.to_pure_dict(params_state)

        def fn(p):
            m = nnx.merge(graphdef, nnx.State(p), rest_state)
            y = m(x, patch_mask=patch_mask)
            return jnp.mean(jnp.square(y.astype(jnp.float32))), y

        (loss, y), grads = jax.value_and_grad(fn, has_aux=True)(params_pure)
        assert y.shape == (2, 10, 64)
        assert bool(jnp.isfinite(loss))
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads))


def test_global_trunk_remat_matches_no_remat_forward_and_grads() -> None:
    """`use_remat=True` must match `use_remat=False` in both forward output and gradients."""
    x = jax.random.normal(jax.random.PRNGKey(11), (2, 12, 64), dtype=jnp.float32)
    patch_mask = jnp.array(
        [[True] * 10 + [False, False], [True] * 9 + [False] * 3], dtype=jnp.bool_
    )

    for trunk_type in ("loomformer", "standard"):
        cfg_no_remat = _mini_loom_cfg()
        cfg_no_remat.type = trunk_type  # type: ignore[assignment]
        cfg_no_remat.dtype = "fp32"
        cfg_no_remat.use_remat = False

        cfg_remat = _mini_loom_cfg()
        cfg_remat.type = trunk_type  # type: ignore[assignment]
        cfg_remat.dtype = "fp32"
        cfg_remat.use_remat = True

        m_no = build_global_trunk(cfg_no_remat, rngs=nnx.Rngs(42))
        m_re = build_global_trunk(cfg_remat, rngs=nnx.Rngs(42))

        gd_no, ps_no, rs_no = nnx.split(m_no, nnx.Param, ...)
        gd_re, ps_re, rs_re = nnx.split(m_re, nnx.Param, ...)
        p_no = nnx.to_pure_dict(ps_no)
        p_re = nnx.to_pure_dict(ps_re)

        @jax.jit
        def eval_no(p, inp):
            def fn(pp, zz):
                y = nnx.merge(gd_no, nnx.State(pp), rs_no)(zz, patch_mask=patch_mask)
                return jnp.mean(jnp.square(y)), y

            return jax.value_and_grad(fn, argnums=(0, 1), has_aux=True)(p, inp)

        @jax.jit
        def eval_re(p, inp):
            def fn(pp, zz):
                y = nnx.merge(gd_re, nnx.State(pp), rs_re)(zz, patch_mask=patch_mask)
                return jnp.mean(jnp.square(y)), y

            return jax.value_and_grad(fn, argnums=(0, 1), has_aux=True)(p, inp)

        (loss_no, y_no), (gp_no, gx_no) = eval_no(p_no, x)
        (loss_re, y_re), (gp_re, gx_re) = eval_re(p_re, x)

        np.testing.assert_allclose(float(loss_re), float(loss_no), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(y_re), np.asarray(y_no), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(gx_re), np.asarray(gx_no), rtol=1e-5, atol=1e-5)
        for g_re, g_no in zip(jax.tree_util.tree_leaves(gp_re), jax.tree_util.tree_leaves(gp_no)):
            np.testing.assert_allclose(np.asarray(g_re), np.asarray(g_no), rtol=1e-5, atol=1e-5)


def test_global_trunk_scan_strict_causality_and_single_layer_edge_case() -> None:
    """Scanned trunks preserve strict causality, m_shift_init, and single-layer edge case."""
    x1 = jax.random.normal(jax.random.PRNGKey(21), (2, 12, 64), dtype=jnp.float32)
    x2 = x1.at[:, 6, :].add(5.0)
    patch_mask = jnp.ones((2, 12), dtype=jnp.bool_)

    for trunk_type in ("loomformer", "standard"):
        for use_remat in (False, True):
            cfg = _mini_loom_cfg()
            cfg.type = trunk_type  # type: ignore[assignment]
            cfg.dtype = "fp32"
            cfg.use_remat = use_remat
            trunk = build_global_trunk(cfg, rngs=nnx.Rngs(31))

            y1 = trunk(x1, patch_mask=patch_mask)
            y2 = trunk(x2, patch_mask=patch_mask)
            assert bool(jnp.all(jnp.isfinite(y1)))
            assert bool(jnp.all(jnp.isfinite(y2)))
            # Perturbing token 6 must not leak into positions 0..5
            np.testing.assert_allclose(
                np.asarray(y1[:, :6]), np.asarray(y2[:, :6]), rtol=1e-5, atol=1e-5
            )
            # And must affect position >= 6
            assert float(jnp.max(jnp.abs(y1[:, 6:] - y2[:, 6:]))) > 1e-4

    # Verify m_shift_init across all scanned layers (b_sg == logit(0.5) == 0.0)
    cfg_loom = _mini_loom_cfg()
    cfg_loom.loom.m_shift_init = 0.25
    trunk_loom = build_global_trunk(cfg_loom, rngs=nnx.Rngs(5))
    assert isinstance(trunk_loom, LoomFormerTrunk)
    assert trunk_loom.scan_layers is not None
    expected_b_sg = np.log(0.25 / 0.75)
    np.testing.assert_allclose(
        np.asarray(trunk_loom.scan_layers.loom_mha.m_shift.b_sg[...]),
        expected_b_sg,
        rtol=1e-5,
        atol=1e-5,
    )

    # Single-layer LoomFormerTrunk edge case (num_layers=1 -> scan_layers is None)
    cfg_1 = _mini_loom_cfg()
    cfg_1.num_layers = 1
    cfg_1.dtype = "fp32"
    trunk_1 = build_global_trunk(cfg_1, rngs=nnx.Rngs(9))
    assert isinstance(trunk_1, LoomFormerTrunk)
    assert trunk_1.scan_layers is None
    gd, ps, rs = nnx.split(trunk_1, nnx.Param, ...)
    p_pure = nnx.to_pure_dict(ps)
    loss, grads = jax.value_and_grad(
        lambda p: jnp.mean(jnp.square(nnx.merge(gd, nnx.State(p), rs)(x1, patch_mask=patch_mask)))
    )(p_pure)
    assert bool(jnp.isfinite(loss))
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads))
