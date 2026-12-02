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

    # Verify vo_clone_init copied read_o.W_r2.kernel into read_v.W_r2.kernel
    layer0_mha = trunk.layers[0].loom_mha
    np.testing.assert_allclose(
        np.asarray(layer0_mha.read_o.W_r2.kernel[...]),
        np.asarray(layer0_mha.read_v.W_r2.kernel[...]),
    )
    # Last layer omits M-write path (matches official LoomFormer)
    assert trunk.layers[0].write_M is True
    assert trunk.layers[-1].write_M is False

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
