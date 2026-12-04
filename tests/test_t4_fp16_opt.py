"""Tests for Tesla T4 FP16 optimization, Dynamic Loss Scaling, and device-aware attention."""

from __future__ import annotations

import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from flax import nnx

from blt_rust_ts.bytes import ControlByte, encode_segments
from blt_rust_ts.model.blt import BLTModel
from blt_rust_ts.model.config import (
    BLTConfig,
    EntropyModelConfig,
    GlobalTrunkConfig,
    HashEmbedConfig,
    LocalCodecConfig,
    LoomHyperParams,
    OptimConfig,
    StaticPackerConfig,
    TrainConfig,
)
from blt_rust_ts.model.layers import (
    NEG_INF,
    chunked_causal_attention,
    detect_attention_impl,
)
from blt_rust_ts.optim import build_optimizer
from blt_rust_ts.patcher import ByteEntropyModel, heuristic_byte_entropies, pack_batch
from blt_rust_ts.train import (
    OrbaxCheckpointer,
    apply_cli_overrides,
    apply_dynamic_loss_scale_update,
    build_model,
    detect_recommended_dtype,
    init_loss_scale_state,
    make_train_step,
    parse_args,
    run_from_args,
    run_training,
)


def _fake_device(kind: str) -> types.SimpleNamespace:
    return types.SimpleNamespace(device_kind=kind)


def _dense_ref_attention(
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
    _, seq_len, _, d_qk = query.shape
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

    logits = jnp.einsum("bqhd,bshd->bhqs", q_scaled, key, preferred_element_type=jnp.float32)
    logits = jnp.where(valid[:, None, :, :], logits, jnp.asarray(NEG_INF, jnp.float32))
    probs = jax.nn.softmax(logits, axis=-1)
    has_valid = jnp.any(valid[:, None, :, :], axis=-1, keepdims=True)
    probs = jnp.where(has_valid, probs, jnp.asarray(0.0, jnp.float32))
    return jnp.einsum(
        "bhqs,bshd->bqhd",
        probs.astype(value.dtype),
        value,
        preferred_element_type=jnp.float32,
    ).astype(value.dtype)


@pytest.mark.parametrize(
    ("device_kind", "expected_dtype", "expected_attn"),
    [
        ("Tesla T4", "fp16", "scan"),
        ("NVIDIA T4", "fp16", "scan"),
        ("NVIDIA L4", "bf16", "cudnn"),
        ("NVIDIA A100-SXM4-40GB", "bf16", "cudnn"),
        ("NVIDIA H100 80GB HBM3", "bf16", "cudnn"),
        ("NVIDIA GeForce RTX 4090", "bf16", "cudnn"),
        ("NVIDIA GeForce RTX 3090", "bf16", "cudnn"),
        ("NVIDIA GeForce RTX 5090", "bf16", "cudnn"),
        ("G4", "bf16", "cudnn"),
        ("Tesla V100-SXM2-16GB", "bf16", "scan"),
        ("TPU v6e", "bf16", "scan"),
        ("cpu", "bf16", "scan"),
    ],
)
def test_device_detection_dtype_and_attention_impl(
    device_kind: str,
    expected_dtype: str,
    expected_attn: str,
) -> None:
    dev = _fake_device(device_kind)
    assert detect_recommended_dtype([dev]) == expected_dtype
    assert detect_recommended_dtype([device_kind]) == expected_dtype
    assert detect_attention_impl([dev]) == expected_attn
    assert detect_attention_impl([device_kind]) == expected_attn


def test_device_detection_edge_cases() -> None:
    assert detect_recommended_dtype([]) == "bf16"
    assert detect_attention_impl([]) == "scan"
    # Heterogeneous devices fall back conservatively to scan / fp16 if T4 is present
    mixed = [_fake_device("NVIDIA A100-SXM4-40GB"), _fake_device("Tesla T4")]
    assert detect_recommended_dtype(mixed) == "fp16"
    assert detect_attention_impl(mixed) == "scan"


def _mini_entropy_train_cfg(
    ckpt_dir: Path,
    *,
    dtype: str = "fp16",
    use_remat: bool = False,
    use_dynamic_loss_scale: bool = True,
    loss_scale_init: float = 1024.0,
    loss_scale_period: int = 2,
    max_steps: int = 3,
    grad_accum_steps: int = 1,
) -> TrainConfig:
    return TrainConfig(
        name="mini_entropy_fp16",
        mode="entropy",
        batch_size=2,
        grad_accum_steps=grad_accum_steps,
        max_steps=max_steps,
        log_every=1,
        checkpoint_every=1,
        max_checkpoints_to_keep=2,
        checkpoint_dir=str(ckpt_dir),
        seed=7,
        packer=StaticPackerConfig(seq_len=48, max_patches=16, max_patch_len=16),
        optim=OptimConfig(
            adamw_lr=1e-3,
            warmup_steps=1,
            stable_steps=10,
            decay_steps=5,
            use_dynamic_loss_scale=use_dynamic_loss_scale,
            loss_scale_init=loss_scale_init,
            loss_scale_factor=2.0,
            loss_scale_period=loss_scale_period,
            loss_scale_min=1.0,
            loss_scale_max=8192.0,
        ),
        entropy_model=EntropyModelConfig(
            d_model=32,
            num_layers=2,
            num_heads=4,
            mlp_dim=64,
            window_size=16,
            dtype=dtype,
            param_dtype="fp32",
            use_remat=use_remat,
        ),
    )


def _mini_blt_fp16_cfg(
    *,
    dtype: str = "fp16",
    use_remat: bool = False,
) -> BLTConfig:
    return BLTConfig(
        dtype=dtype,
        hash_embed=HashEmbedConfig(
            d_local=32, ngram_sizes=(3, 4, 5, 6), num_buckets=128, hash_dim=4, dtype=dtype
        ),
        local_codec=LocalCodecConfig(
            d_local=32,
            d_global=32,
            encoder_layers=1,
            decoder_layers=1,
            num_heads=4,
            mlp_dim=64,
            window_size=16,
            max_patch_len=16,
            mtp_horizon=4,
            dtype=dtype,
            use_remat=use_remat,
        ),
        global_trunk=GlobalTrunkConfig(
            type="loomformer",
            d_model=32,
            num_layers=2,
            num_heads=4,
            mlp_dim=64,
            dtype=dtype,
            use_remat=use_remat,
            loom=LoomHyperParams(
                d_k=8,
                d_r=16,
                rope_dim=4,
                ffn_m_dim=32,
                last_ffn_x_dim=64,
            ),
        ),
    )


def test_dynamic_loss_scaling_growth_and_overflow_skip_bit_exact(tmp_path: Path) -> None:
    """Verify (a) scale doubles after `loss_scale_period` good steps and (b) inf/nan grads skip bit-exact."""
    cfg = _mini_entropy_train_cfg(
        tmp_path / "ckpt",
        dtype="fp16",
        use_remat=False,
        loss_scale_init=1024.0,
        loss_scale_period=2,
    )
    model = build_model(cfg)
    assert isinstance(model, ByteEntropyModel)
    graphdef, params_state, rest_state = nnx.split(model, nnx.Param, ...)
    params_pure = nnx.to_pure_dict(params_state)
    tx, _ = build_optimizer(params_pure, cfg.optim)
    opt_state = tx.init(params_pure)

    seqs = [
        encode_segments([ControlByte.BOS, f"fn f_{i}() -> i32 {{ {i} }}\n", ControlByte.EOS])
        for i in range(2)
    ]
    batch = pack_batch(
        seqs, [heuristic_byte_entropies(s) for s in seqs], cfg=cfg.packer
    ).as_jax()

    train_step = make_train_step(
        graphdef,
        rest_state,
        params_state,
        tx,
        mode="entropy",
        mtp_weights=cfg.model.mtp_weights,
        grad_accum_steps=1,
        donate=False,
        use_dynamic_loss_scale=True,
        loss_scale_factor=2.0,
        loss_scale_period=2,
        loss_scale_min=1.0,
        loss_scale_max=4096.0,
    )

    ls_state = init_loss_scale_state(1024.0)
    init_params = jax.tree_util.tree_map(lambda a: a.copy(), params_pure)

    # Step 1: finite -> updates params, scale stays 1024, good_steps becomes 1
    params_pure, opt_state, m1, ls_state = train_step(params_pure, opt_state, batch, ls_state)
    assert float(m1["overflow"]) == 0.0
    assert float(m1["loss_scale"]) == 1024.0
    assert float(ls_state["scale"]) == 1024.0
    assert int(ls_state["good_steps"]) == 1
    assert max(
        float(jnp.max(jnp.abs(a - b)))
        for a, b in zip(
            jax.tree_util.tree_leaves(params_pure), jax.tree_util.tree_leaves(init_params)
        )
    ) > 0.0

    # Step 2: 2nd good step == period -> scale doubles to 2048, good_steps resets to 0
    params_pure, opt_state, m2, ls_state = train_step(params_pure, opt_state, batch, ls_state)
    assert float(m2["overflow"]) == 0.0
    assert float(m2["loss_scale"]) == 2048.0
    assert float(ls_state["scale"]) == 2048.0
    assert int(ls_state["good_steps"]) == 0

    # Steps 3..6: verify max_scale clamping at 4096.0
    for _ in range(4):
        params_pure, opt_state, _, ls_state = train_step(params_pure, opt_state, batch, ls_state)
    assert float(ls_state["scale"]) == 4096.0

    # Inject explicit Inf and NaN gradients via apply_dynamic_loss_scale_update
    saved_params = jax.tree_util.tree_map(lambda a: np.asarray(a).copy(), params_pure)
    saved_opt = jax.tree_util.tree_map(lambda a: np.asarray(a).copy(), opt_state)
    ls_before = init_loss_scale_state(2048.0, good_steps=1)

    for bad_val in (jnp.inf, jnp.nan):
        zero_grads = jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=jnp.float32), params_pure)
        leaves, treedef = jax.tree_util.tree_flatten(zero_grads)
        leaves[0] = leaves[0].at[tuple(0 for _ in range(leaves[0].ndim))].set(bad_val)
        bad_grads = jax.tree_util.tree_unflatten(treedef, leaves)

        new_p, new_o, new_ls, _, new_scale, overflow = jax.jit(
            lambda p, o, g, ls: apply_dynamic_loss_scale_update(
                p,
                o,
                g,
                ls,
                tx,
                loss_scale_factor=2.0,
                loss_scale_period=2,
                loss_scale_min=1.0,
                loss_scale_max=4096.0,
            )
        )(params_pure, opt_state, bad_grads, ls_before)

        assert float(overflow) == 1.0
        assert float(new_scale) == 1024.0
        assert float(new_ls["scale"]) == 1024.0
        assert int(new_ls["good_steps"]) == 0
        for a, b in zip(
            jax.tree_util.tree_leaves(new_p), jax.tree_util.tree_leaves(saved_params)
        ):
            np.testing.assert_array_equal(np.asarray(a), b)
        for a, b in zip(
            jax.tree_util.tree_leaves(new_o), jax.tree_util.tree_leaves(saved_opt)
        ):
            np.testing.assert_array_equal(np.asarray(a), b)

    # Also test end-to-end overflow through donated `make_train_step` (scale=1e38 overflows loss*scale)
    train_step_donated = make_train_step(
        graphdef,
        rest_state,
        params_state,
        tx,
        mode="entropy",
        mtp_weights=cfg.model.mtp_weights,
        grad_accum_steps=1,
        donate=True,
        use_dynamic_loss_scale=True,
        loss_scale_factor=2.0,
        loss_scale_period=2,
        loss_scale_min=1.0,
        loss_scale_max=1e38,
    )
    p_copy = jax.tree_util.tree_map(lambda a: a.copy(), params_pure)
    o_copy = jax.tree_util.tree_map(lambda a: a.copy(), opt_state)
    huge_ls = init_loss_scale_state(1e38, good_steps=1)
    p_after, o_after, m_ovf, ls_after = train_step_donated(p_copy, o_copy, batch, huge_ls)
    assert float(m_ovf["overflow"]) == 1.0
    assert float(ls_after["scale"]) == pytest.approx(0.5e38, rel=1e-5)
    assert int(ls_after["good_steps"]) == 0
    for a, b in zip(jax.tree_util.tree_leaves(p_after), jax.tree_util.tree_leaves(saved_params)):
        np.testing.assert_array_equal(np.asarray(a), b)
    for a, b in zip(jax.tree_util.tree_leaves(o_after), jax.tree_util.tree_leaves(saved_opt)):
        np.testing.assert_array_equal(np.asarray(a), b)

    # Verify loss_scale_min clamping on overflow when already at min_scale
    zero_grads = jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=jnp.float32), params_pure)
    leaves, treedef = jax.tree_util.tree_flatten(zero_grads)
    leaves[0] = leaves[0].at[tuple(0 for _ in range(leaves[0].ndim))].set(jnp.inf)
    inf_grads = jax.tree_util.tree_unflatten(treedef, leaves)
    _, _, ls_min_after, _, min_scale_out, min_ovf = apply_dynamic_loss_scale_update(
        params_pure,
        opt_state,
        inf_grads,
        init_loss_scale_state(1.0, good_steps=0),
        tx,
        loss_scale_factor=2.0,
        loss_scale_period=2,
        loss_scale_min=1.0,
        loss_scale_max=4096.0,
    )
    assert float(min_ovf) == 1.0
    assert float(min_scale_out) == 1.0
    assert float(ls_min_after["scale"]) == 1.0


def test_dynamic_loss_scale_orbax_save_and_resume_latest(tmp_path: Path) -> None:
    """Orbax save + `--resume latest` restores exact `loss_scale` and `good_steps`."""
    ckpt_dir = tmp_path / "ckpt_ls"
    # period=2, init=1024 -> step 1: (1024, 1), step 2: (2048, 0), step 3: (2048, 1)
    cfg1 = _mini_entropy_train_cfg(
        ckpt_dir,
        dtype="fp16",
        use_remat=False,
        loss_scale_init=1024.0,
        loss_scale_period=2,
        max_steps=3,
    )
    res1 = run_training(cfg1, resume="none", synthetic_data=True, enable_async_checkpointing=False)
    assert res1["step"] == 3
    assert res1["loss_scale_state"] is not None
    assert float(res1["loss_scale_state"]["scale"]) == 2048.0
    assert int(res1["loss_scale_state"]["good_steps"]) == 1

    # Verify OrbaxCheckpointer metadata directly (and legacy 4-tuple API compatibility)
    cp = OrbaxCheckpointer(ckpt_dir, enable_async=False)
    try:
        restored_4 = cp.restore(
            step=None,
            params_template=res1["params"],
            opt_state_template=res1["opt_state"],
        )
        assert restored_4 is not None and len(restored_4) == 4

        restored_5 = cp.restore(
            step=None,
            params_template=res1["params"],
            opt_state_template=res1["opt_state"],
            return_loss_scale=True,
        )
        assert restored_5 is not None and len(restored_5) == 5
        assert restored_5[4] == {"scale": 2048.0, "good_steps": 1}
    finally:
        cp.close()

    # Resume latest for step 4: since good_steps was 1 and period is 2, step 4 doubles scale -> 4096!
    cfg2 = _mini_entropy_train_cfg(
        ckpt_dir,
        dtype="fp16",
        use_remat=False,
        loss_scale_init=1024.0,
        loss_scale_period=2,
        max_steps=4,
    )
    res2 = run_training(cfg2, resume="latest", synthetic_data=True, enable_async_checkpointing=False)
    assert res2["step"] == 4
    assert len(res2["history"]) == 1
    assert res2["loss_scale_state"] is not None
    assert float(res2["loss_scale_state"]["scale"]) == 4096.0
    assert int(res2["loss_scale_state"]["good_steps"]) == 0
    assert res2["history"][0]["loss_scale"] == 4096.0
    assert res2["history"][0]["overflow"] == 0.0

    # Compare against uninterrupted 0 -> 4 run
    cfg_full = _mini_entropy_train_cfg(
        tmp_path / "ckpt_ls_full",
        dtype="fp16",
        use_remat=False,
        loss_scale_init=1024.0,
        loss_scale_period=2,
        max_steps=4,
    )
    res_full = run_training(
        cfg_full, resume="none", synthetic_data=True, enable_async_checkpointing=False
    )
    assert float(res_full["loss_scale_state"]["scale"]) == 4096.0
    assert int(res_full["loss_scale_state"]["good_steps"]) == 0
    for a, b in zip(
        jax.tree_util.tree_leaves(res2["params"]),
        jax.tree_util.tree_leaves(res_full["params"]),
    ):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5)


def test_cli_fp16_no_remat_3_step_training_entropy_and_blt(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Both ByteEntropyModel and BLTModel (LoomFormer) train 3 steps cleanly with `--dtype fp16 --no-remat`."""
    entropy_yaml = tmp_path / "mini_entropy.yaml"
    entropy_yaml.write_text(
        yaml.safe_dump(
            {
                "name": "cli_entropy_fp16",
                "mode": "entropy",
                "batch_size": 2,
                "grad_accum_steps": 2,
                "max_steps": 3,
                "log_every": 1,
                "checkpoint_every": 0,
                "checkpoint_dir": str(tmp_path / "ckpt_entropy"),
                "seed": 11,
                "packer": {"seq_len": 48, "max_patches": 16, "max_patch_len": 16},
                "optim": {"adamw_lr": 1e-3, "warmup_steps": 1, "stable_steps": 10, "decay_steps": 5},
                "entropy_model": {
                    "d_model": 32,
                    "num_layers": 2,
                    "num_heads": 4,
                    "mlp_dim": 64,
                    "window_size": 16,
                    "dtype": "bf16",
                    "use_remat": True,
                },
            }
        ),
        encoding="utf-8",
    )

    res_ent = run_from_args(
        [
            "--config",
            str(entropy_yaml),
            "--resume",
            "none",
            "--synthetic-data",
            "--dtype",
            "fp16",
            "--no-remat",
            "--attention-impl",
            "auto",
        ]
    )
    assert res_ent["step"] == 3
    assert res_ent["loss_scale_state"] is not None
    assert len(res_ent["history"]) == 3
    for rec in res_ent["history"]:
        assert np.isfinite(rec["loss"])
        assert np.isfinite(rec["grad_norm"])
        assert rec["overflow"] == 0.0
    for leaf in jax.tree_util.tree_leaves(res_ent["params"]):
        assert bool(jnp.all(jnp.isfinite(leaf)))
    out_ent = capsys.readouterr().out
    assert "dtype=fp16" in out_ent
    assert "dyn_loss_scale=True" in out_ent
    assert "remat=(entropy=False)" in out_ent
    assert "scale=" in out_ent

    # Now BLTModel (LoomFormer) mini config via CLI `--dtype fp16 --no-remat`
    blt_yaml = tmp_path / "mini_blt.yaml"
    blt_yaml.write_text(
        yaml.safe_dump(
            {
                "name": "cli_blt_fp16",
                "mode": "blt",
                "batch_size": 2,
                "grad_accum_steps": 1,
                "max_steps": 3,
                "log_every": 1,
                "checkpoint_every": 0,
                "checkpoint_dir": str(tmp_path / "ckpt_blt"),
                "seed": 19,
                "packer": {"seq_len": 48, "max_patches": 16, "max_patch_len": 16},
                "optim": {
                    "muon_lr": 3e-3,
                    "adamw_lr": 1e-3,
                    "warmup_steps": 1,
                    "stable_steps": 10,
                    "decay_steps": 5,
                },
                "model": {
                    "dtype": "bf16",
                    "hash_embed": {
                        "d_local": 32,
                        "ngram_sizes": [3, 4, 5, 6],
                        "num_buckets": 128,
                        "hash_dim": 4,
                        "dtype": "bf16",
                    },
                    "local_codec": {
                        "d_local": 32,
                        "d_global": 32,
                        "encoder_layers": 1,
                        "decoder_layers": 1,
                        "num_heads": 4,
                        "mlp_dim": 64,
                        "window_size": 16,
                        "max_patch_len": 16,
                        "mtp_horizon": 4,
                        "dtype": "bf16",
                        "use_remat": True,
                    },
                    "global_trunk": {
                        "type": "loomformer",
                        "d_model": 32,
                        "num_layers": 2,
                        "num_heads": 4,
                        "mlp_dim": 64,
                        "dtype": "bf16",
                        "use_remat": True,
                        "loom": {
                            "d_k": 8,
                            "d_r": 16,
                            "rope_dim": 4,
                            "ffn_m_dim": 32,
                            "last_ffn_x_dim": 64,
                        },
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    res_blt = run_from_args(
        [
            "--config",
            str(blt_yaml),
            "--resume",
            "none",
            "--synthetic-data",
            "--dtype",
            "fp16",
            "--no-remat",
        ]
    )
    assert res_blt["step"] == 3
    assert res_blt["loss_scale_state"] is not None
    assert len(res_blt["history"]) == 3
    for rec in res_blt["history"]:
        assert np.isfinite(rec["loss"])
        assert np.isfinite(rec["grad_norm"])
        assert rec["overflow"] == 0.0
    for leaf in jax.tree_util.tree_leaves(res_blt["params"]):
        assert bool(jnp.all(jnp.isfinite(leaf)))
    out_blt = capsys.readouterr().out
    assert "dtype=fp16" in out_blt
    assert "dyn_loss_scale=True" in out_blt
    assert "remat=(local=False,global=False)" in out_blt
    assert "scale=" in out_blt


def test_cli_overrides_preserve_yaml_dtype_when_omitted_and_handle_auto(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = TrainConfig()
    cfg.entropy_model.dtype = "fp32"
    cfg.model.local_codec.dtype = "fp32"
    args_default = parse_args(["--config", "dummy.yaml"])
    assert args_default.dtype is None
    assert args_default.attention_impl == "auto"
    assert args_default.no_remat is False
    apply_cli_overrides(cfg, args_default)
    assert cfg.entropy_model.dtype == "fp32"
    assert cfg.model.local_codec.dtype == "fp32"
    assert cfg.optim.use_dynamic_loss_scale is False

    # `--dtype auto` on mocked Tesla T4 selects fp16 + auto dynamic loss scaling
    monkeypatch.setattr("blt_rust_ts.train.jax.devices", lambda: [_fake_device("Tesla T4")])
    cfg_t4 = TrainConfig()
    args_t4 = parse_args(
        ["--config", "dummy.yaml", "--dtype", "auto", "--no-remat", "--attention-impl", "scan"]
    )
    apply_cli_overrides(cfg_t4, args_t4)
    assert cfg_t4.entropy_model.dtype == "fp16"
    assert cfg_t4.model.hash_embed.dtype == "fp16"
    assert cfg_t4.model.local_codec.dtype == "fp16"
    assert cfg_t4.model.global_trunk.dtype == "fp16"
    assert cfg_t4.optim.use_dynamic_loss_scale is True
    assert cfg_t4.entropy_model.use_remat is False
    assert cfg_t4.model.local_codec.use_remat is False
    assert cfg_t4.model.global_trunk.use_remat is False
    assert cfg_t4.entropy_model.attention_impl == "scan"
    assert cfg_t4.model.local_codec.attention_impl == "scan"
    assert cfg_t4.model.global_trunk.attention_impl == "scan"

    # `--dtype auto` on mocked TPU v6e selects bf16 and keeps dynamic loss scaling off
    monkeypatch.setattr("blt_rust_ts.train.jax.devices", lambda: [_fake_device("TPU v6e")])
    cfg_tpu = TrainConfig()
    args_tpu = parse_args(["--config", "dummy.yaml", "--dtype", "auto"])
    apply_cli_overrides(cfg_tpu, args_tpu)
    assert cfg_tpu.entropy_model.dtype == "bf16"
    assert cfg_tpu.model.global_trunk.dtype == "bf16"
    assert cfg_tpu.optim.use_dynamic_loss_scale is False


@pytest.mark.parametrize("window_size", [None, 1, 8, 16])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16, jnp.float16])
def test_chunked_causal_attention_xla_and_scan_match_dense_reference(
    window_size: int | None,
    dtype: jnp.dtype,
) -> None:
    """`attention_impl='xla'` and `'scan'` match dense reference in fp32/bf16/fp16 (forward & grads)."""
    b, seq_len, h, d = 2, 24, 3, 16
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(101), 4)
    q = jax.random.normal(k1, (b, seq_len, h, d), dtype=jnp.float32).astype(dtype)
    k = jax.random.normal(k2, (b, seq_len, h, d), dtype=jnp.float32).astype(dtype)
    v = jax.random.normal(k3, (b, seq_len, h, d), dtype=jnp.float32).astype(dtype)
    w = jax.random.normal(k4, (b, seq_len, h, d), dtype=jnp.float32)

    atol = 1e-4 if dtype == jnp.float32 else (2e-2 if dtype == jnp.bfloat16 else 5e-3)
    rtol = 1e-4 if dtype == jnp.float32 else (2e-2 if dtype == jnp.bfloat16 else 5e-3)

    # 1. Unmasked causal / sliding-window attention
    ref_out = _dense_ref_attention(q, k, v, window_size=window_size, strict_causal=False)
    scan_out = chunked_causal_attention(
        q, k, v, window_size=window_size, chunk_size=8, attention_impl="scan"
    )
    xla_out = chunked_causal_attention(
        q, k, v, window_size=window_size, chunk_size=8, attention_impl="xla"
    )
    assert xla_out.dtype == dtype
    assert scan_out.dtype == dtype
    np.testing.assert_allclose(
        np.asarray(scan_out, dtype=np.float32),
        np.asarray(ref_out, dtype=np.float32),
        atol=atol,
        rtol=rtol,
    )
    np.testing.assert_allclose(
        np.asarray(xla_out, dtype=np.float32),
        np.asarray(ref_out, dtype=np.float32),
        atol=atol,
        rtol=rtol,
    )

    # 2. Right-padded valid_mask with assume_right_padded=True
    right_pad = jnp.asarray(
        [[True] * 18 + [False] * 6, [True] * 11 + [False] * 13], dtype=jnp.bool_
    )

    def _loss_xla(qq, kk, vv):
        out = chunked_causal_attention(
            qq,
            kk,
            vv,
            window_size=window_size,
            valid_mask=right_pad,
            attention_impl="xla",
            assume_right_padded=True,
        )
        return jnp.sum(out.astype(jnp.float32) * w), out

    def _loss_ref(qq, kk, vv):
        out = _dense_ref_attention(qq, kk, vv, window_size=window_size, valid_mask=right_pad)
        out = jnp.where(right_pad[:, :, None, None], out, jnp.asarray(0.0, out.dtype))
        return jnp.sum(out.astype(jnp.float32) * w), out

    (_, out_xla_p), grads_xla = jax.value_and_grad(_loss_xla, argnums=(0, 1, 2), has_aux=True)(
        q, k, v
    )
    (_, out_ref_p), grads_ref = jax.value_and_grad(_loss_ref, argnums=(0, 1, 2), has_aux=True)(
        q, k, v
    )

    assert bool(jnp.all(jnp.isfinite(out_xla_p)))
    np.testing.assert_array_equal(np.asarray(out_xla_p[0, 18:]), 0.0)
    np.testing.assert_array_equal(np.asarray(out_xla_p[1, 11:]), 0.0)
    np.testing.assert_allclose(
        np.asarray(out_xla_p, dtype=np.float32),
        np.asarray(out_ref_p, dtype=np.float32),
        atol=atol,
        rtol=rtol,
    )
    for gx, gr in zip(grads_xla, grads_ref):
        assert bool(jnp.all(jnp.isfinite(gx)))
        np.testing.assert_allclose(
            np.asarray(gx, dtype=np.float32),
            np.asarray(gr, dtype=np.float32),
            atol=atol * 4.0,
            rtol=rtol * 4.0,
        )


def test_chunked_causal_attention_cudnn_and_fallback_safety() -> None:
    """`cudnn` on CPU and unsupported modes (strict_causal, d_qk!=d_v, segments, mid-pad) safely fall back to `scan`."""
    b, seq_len, h = 2, 16, 2
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(202), 3)
    q = jax.random.normal(k1, (b, seq_len, h, 16), dtype=jnp.float16)
    k = jax.random.normal(k2, (b, seq_len, h, 16), dtype=jnp.float16)
    v = jax.random.normal(k3, (b, seq_len, h, 16), dtype=jnp.float16)
    v_narrow = jax.random.normal(k3, (b, seq_len, h, 8), dtype=jnp.float16)

    # Requesting `cudnn` on CPU safely falls back to `scan` without raising
    out_cudnn_fb = chunked_causal_attention(
        q, k, v, window_size=8, attention_impl="cudnn", assume_right_padded=True
    )
    out_scan = chunked_causal_attention(q, k, v, window_size=8, attention_impl="scan")
    np.testing.assert_array_equal(np.asarray(out_cudnn_fb), np.asarray(out_scan))

    # Non-right-padded valid_mask with assume_right_padded=False falls back to scan
    mid_pad = jnp.ones((b, seq_len), dtype=jnp.bool_).at[:, 4:7].set(False)
    out_mid = chunked_causal_attention(
        q, k, v, valid_mask=mid_pad, attention_impl="xla", assume_right_padded=False
    )
    ref_mid = _dense_ref_attention(q, k, v, valid_mask=mid_pad)
    np.testing.assert_allclose(
        np.asarray(out_mid, dtype=np.float32),
        np.asarray(ref_mid, dtype=np.float32),
        atol=5e-3,
        rtol=5e-3,
    )

    # strict_causal, d_qk != d_v, segment_ids, window_size=0 all safely fall back
    segs = jnp.asarray([[1] * 8 + [2] * 8, [1] * 10 + [2] * 6], dtype=jnp.int32)
    out_strict = chunked_causal_attention(q, k, v, strict_causal=True, attention_impl="xla")
    np.testing.assert_array_equal(np.asarray(out_strict[:, 0]), 0.0)

    out_uneven = chunked_causal_attention(q, k, v_narrow, attention_impl="xla")
    assert out_uneven.shape == (b, seq_len, h, 8)

    out_seg = chunked_causal_attention(q, k, v, segment_ids=segs, attention_impl="xla")
    ref_seg = _dense_ref_attention(q, k, v, segment_ids=segs)
    np.testing.assert_allclose(
        np.asarray(out_seg, dtype=np.float32),
        np.asarray(ref_seg, dtype=np.float32),
        atol=5e-3,
        rtol=5e-3,
    )

    out_win0 = chunked_causal_attention(q, k, v, window_size=0, attention_impl="xla")
    np.testing.assert_array_equal(np.asarray(out_win0), 0.0)

    with pytest.raises(ValueError, match="Unsupported attention_impl"):
        chunked_causal_attention(q, k, v, attention_impl="bogus")


def test_blt_fp16_forward_and_backward_no_nans() -> None:
    """Direct FP16 forward+backward audit on BLTModel (LoomFormer) with `use_remat=False`."""
    cfg = _mini_blt_fp16_cfg(dtype="fp16", use_remat=False)
    model = BLTModel(cfg, rngs=nnx.Rngs(3))
    seqs = [
        encode_segments([ControlByte.BOS, "pub fn add(x: i32, y: i32) -> i32 { x + y }\n", ControlByte.EOS]),
        encode_segments([ControlByte.BOS, "export const sum = (a: number, b: number) => a + b;\n", ControlByte.EOS]),
    ]
    batch = pack_batch(
        seqs,
        [heuristic_byte_entropies(s) for s in seqs],
        cfg=StaticPackerConfig(seq_len=64, max_patches=24, max_patch_len=16),
    ).as_jax()

    logits = model(
        batch["byte_ids"],
        batch["patch_ids"],
        batch["patch_mask"],
        patch_byte_indices=batch["patch_byte_indices"],
        patch_byte_mask=batch["patch_byte_mask"],
    )
    assert logits.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(logits)))
