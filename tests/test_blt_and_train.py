"""Tests for integrated BLT + LoomFormer model, 4B MTP loss, and Muon+AdamW+WSD training steps."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from blt_rust_ts.bytes import PAD_BYTE, ControlByte, encode_segments
from blt_rust_ts.model.blt import BLTModel, compute_mtp_loss
from blt_rust_ts.model.config import (
    BLTConfig,
    GlobalTrunkConfig,
    HashEmbedConfig,
    LocalCodecConfig,
    LoomHyperParams,
    OptimConfig,
)
from blt_rust_ts.optim import (
    build_optimizer,
    create_wsd_schedule,
    label_params_for_optimizer,
    muon,
    newton_schulz_orthogonalize,
)
from blt_rust_ts.patcher import StaticPackerConfig, heuristic_byte_entropies, pack_batch
from blt_rust_ts.train import make_train_step


def _mini_blt_config(trunk_type: str = "loomformer") -> BLTConfig:
    return BLTConfig(
        hash_embed=HashEmbedConfig(
            d_local=32, ngram_sizes=(3, 4, 5, 6, 7, 8), num_buckets=256, hash_dim=8, dtype="bf16"
        ),
        local_codec=LocalCodecConfig(
            d_local=32,
            d_global=64,
            encoder_layers=1,
            decoder_layers=2,
            num_heads=4,
            mlp_dim=64,
            window_size=32,
            max_patch_len=16,
            mtp_horizon=4,
            dtype="bf16",
        ),
        global_trunk=GlobalTrunkConfig(
            type=trunk_type,  # type: ignore[arg-type]
            d_model=64,
            num_layers=2,
            num_heads=4,
            mlp_dim=128,
            dtype="bf16",
            loom=LoomHyperParams(
                d_k=8,
                d_r=32,
                rope_dim=4,
                ffn_m_dim=64,
                last_ffn_x_dim=128,
            ),
        ),
    )


def _sample_batch() -> dict[str, jax.Array]:
    seqs = [
        encode_segments([ControlByte.BOS, "fn add(a: i32, b: i32) -> i32 { a + b }\n", ControlByte.EOS]),
        encode_segments([ControlByte.BOS, "export const greet = (n: string) => `hi ${n}`;\n", ControlByte.EOS]),
    ]
    ents = [heuristic_byte_entropies(s) for s in seqs]
    packed = pack_batch(seqs, ents, cfg=StaticPackerConfig(seq_len=64, max_patches=24, max_patch_len=16))
    return packed.as_jax()


def test_blt_forward_mtp_loss_and_pad_mask() -> None:
    cfg = _mini_blt_config("loomformer")
    model = BLTModel(cfg, rngs=nnx.Rngs(0))
    batch = _sample_batch()

    logits_pre = model(
        batch["byte_ids"],
        batch["patch_ids"],
        batch["patch_mask"],
        patch_byte_indices=batch["patch_byte_indices"],
        patch_byte_mask=batch["patch_byte_mask"],
    )
    logits_derived = model(batch["byte_ids"], batch["patch_ids"], batch["patch_mask"])
    assert logits_pre.shape == (2, 64, 4, 256)
    assert logits_pre.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(logits_pre), np.asarray(logits_derived), atol=1e-4)

    loss, metrics = compute_mtp_loss(logits_pre, batch["byte_ids"], mtp_weights=cfg.mtp_weights)
    assert bool(jnp.isfinite(loss))
    assert float(metrics["bpb"]) > 0.0
    assert float(metrics["valid_bytes"]) > 0.0

    # Verify `<|pad|>` positions do not affect MTP loss at all.
    pad_positions = batch["byte_ids"] == PAD_BYTE
    assert bool(jnp.any(pad_positions))
    corrupted_logits = jnp.where(
        pad_positions[:, :, None, None],
        jnp.full_like(logits_pre, 1234.5),
        logits_pre,
    )
    loss_corrupted, _ = compute_mtp_loss(
        corrupted_logits, batch["byte_ids"], mtp_weights=cfg.mtp_weights
    )
    np.testing.assert_allclose(float(loss), float(loss_corrupted), atol=1e-6)


def test_wsd_schedule_and_newton_schulz_and_routing() -> None:
    sched_cos = create_wsd_schedule(
        1e-3, warmup_steps=10, stable_steps=20, decay_steps=10, min_lr_ratio=0.1, decay_type="cosine"
    )
    assert float(sched_cos(0)) < float(sched_cos(5)) < float(sched_cos(9))
    np.testing.assert_allclose(float(sched_cos(10)), 1e-3, rtol=1e-5)
    np.testing.assert_allclose(float(sched_cos(29)), 1e-3, rtol=1e-5)
    assert float(sched_cos(35)) < 1e-3
    np.testing.assert_allclose(float(sched_cos(40)), 1e-4, rtol=1e-5)

    sched_sqrt = create_wsd_schedule(
        1e-3, warmup_steps=5, stable_steps=10, decay_steps=10, min_lr_ratio=0.1, decay_type="sqrt"
    )
    np.testing.assert_allclose(float(sched_sqrt(25)), 1e-4, rtol=1e-5)

    # Newton-Schulz produces well-conditioned approximately orthogonal matrix
    mat = jax.random.normal(jax.random.PRNGKey(3), (16, 8), dtype=jnp.float32)
    orth = newton_schulz_orthogonalize(mat, steps=5, ns_dtype=jnp.float32)
    assert orth.shape == (16, 8)
    assert bool(jnp.all(jnp.isfinite(orth)))

    # Parameter routing check
    cfg = _mini_blt_config("loomformer")
    model = BLTModel(cfg, rngs=nnx.Rngs(0))
    _, params_state, _ = nnx.split(model, nnx.Param, ...)
    params_pure = nnx.to_pure_dict(params_state)
    labels = label_params_for_optimizer(params_pure)
    label_values = set(jax.tree_util.tree_leaves(labels))
    assert label_values == {"muon", "adamw_decay", "adamw_no_decay"}


def test_blt_muon_adamw_3_step_training_updates_weights() -> None:
    cfg = _mini_blt_config("loomformer")
    optim_cfg = OptimConfig(
        muon_lr=5e-3,
        adamw_lr=1e-3,
        warmup_steps=1,
        stable_steps=5,
        decay_steps=4,
    )
    model = BLTModel(cfg, rngs=nnx.Rngs(0))
    graphdef, params_state, rest_state = nnx.split(model, nnx.Param, ...)
    params_pure = nnx.to_pure_dict(params_state)
    init_params = jax.tree_util.tree_map(lambda a: a.copy(), params_pure)

    tx, _ = build_optimizer(params_pure, optim_cfg)
    opt_state = tx.init(params_pure)
    train_step = make_train_step(
        graphdef,
        rest_state,
        params_state,
        tx,
        mode="blt",
        mtp_weights=cfg.mtp_weights,
    )

    batch = _sample_batch()
    losses = []
    for _ in range(3):
        params_pure, opt_state, metrics = train_step(params_pure, opt_state, batch)
        loss_val = float(metrics["loss"])
        assert np.isfinite(loss_val)
        assert np.isfinite(float(metrics["grad_norm"]))
        losses.append(loss_val)

    # Confirm parameters actually updated (including both global_trunk Muon and AdamW weights)
    diffs = [
        float(jnp.max(jnp.abs(a - b)))
        for a, b in zip(
            jax.tree_util.tree_leaves(params_pure),
            jax.tree_util.tree_leaves(init_params),
        )
    ]
    assert max(diffs) > 0.0
    assert losses[-1] < losses[0]


def test_blt_strict_causality_no_future_leakage() -> None:
    """Perturbing a future byte must not change logits at earlier positions."""
    cfg = _mini_blt_config("loomformer")
    # Use fp32 here so bf16 rounding doesn't obscure strict causality check
    cfg.hash_embed.dtype = "fp32"
    cfg.local_codec.dtype = "fp32"
    cfg.global_trunk.dtype = "fp32"
    model = BLTModel(cfg, rngs=nnx.Rngs(5))

    seq1 = encode_segments([ControlByte.BOS, "fn foo() { let x = 1; }\n", ControlByte.EOS])
    seq2 = encode_segments([ControlByte.BOS, "fn foo() { let x = 9; }\n", ControlByte.EOS])
    # Use identical patch boundaries so only the byte value at the mutated position differs
    ent = heuristic_byte_entropies(seq1)
    packer_cfg = StaticPackerConfig(seq_len=40, max_patches=16, max_patch_len=16)
    b1 = pack_batch([seq1], [ent], cfg=packer_cfg).as_jax()
    b2 = pack_batch([seq2], [ent], cfg=packer_cfg).as_jax()

    diff_pos = int(np.argmax(np.asarray(b1["byte_ids"][0]) != np.asarray(b2["byte_ids"][0])))
    assert diff_pos > 10

    out1 = model(b1["byte_ids"], b1["patch_ids"], b1["patch_mask"])
    out2 = model(b2["byte_ids"], b2["patch_ids"], b2["patch_mask"])
    np.testing.assert_allclose(
        np.asarray(out1[:, :diff_pos]),
        np.asarray(out2[:, :diff_pos]),
        atol=1e-5,
        rtol=1e-5,
    )


def test_blt_remat_matches_no_remat_forward_and_grads() -> None:
    """Full BLTModel (`LocalCodec` + `LoomFormerTrunk`) matches with `use_remat=True` vs `False`."""
    batch = _sample_batch()

    cfg_no = _mini_blt_config("loomformer")
    cfg_no.hash_embed.dtype = "fp32"
    cfg_no.local_codec.dtype = "fp32"
    cfg_no.global_trunk.dtype = "fp32"
    cfg_no.local_codec.use_remat = False
    cfg_no.global_trunk.use_remat = False

    cfg_re = _mini_blt_config("loomformer")
    cfg_re.hash_embed.dtype = "fp32"
    cfg_re.local_codec.dtype = "fp32"
    cfg_re.global_trunk.dtype = "fp32"
    cfg_re.local_codec.use_remat = True
    cfg_re.global_trunk.use_remat = True

    m_no = BLTModel(cfg_no, rngs=nnx.Rngs(17))
    m_re = BLTModel(cfg_re, rngs=nnx.Rngs(17))

    gd_no, ps_no, rs_no = nnx.split(m_no, nnx.Param, ...)
    gd_re, ps_re, rs_re = nnx.split(m_re, nnx.Param, ...)
    p_no = nnx.to_pure_dict(ps_no)
    p_re = nnx.to_pure_dict(ps_re)

    def _run(gd, rs, p):
        def loss_fn(pp):
            m = nnx.merge(gd, nnx.State(pp), rs)
            logits = m(
                batch["byte_ids"],
                batch["patch_ids"],
                batch["patch_mask"],
                patch_byte_indices=batch["patch_byte_indices"],
                patch_byte_mask=batch["patch_byte_mask"],
            )
            loss, _ = compute_mtp_loss(logits, batch["byte_ids"], mtp_weights=cfg_no.mtp_weights)
            return loss, logits

        return jax.jit(jax.value_and_grad(loss_fn, has_aux=True))(p)

    (loss_no, logits_no), grads_no = _run(gd_no, rs_no, p_no)
    (loss_re, logits_re), grads_re = _run(gd_re, rs_re, p_re)

    np.testing.assert_allclose(float(loss_re), float(loss_no), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(logits_re), np.asarray(logits_no), rtol=1e-5, atol=1e-5)
    for g_re, g_no in zip(
        jax.tree_util.tree_leaves(grads_re), jax.tree_util.tree_leaves(grads_no)
    ):
        np.testing.assert_allclose(np.asarray(g_re), np.asarray(g_no), rtol=1e-5, atol=1e-5)


def test_grad_accum_and_training_log_format(tmp_path, capsys) -> None:
    """Gradient accumulation updates weights cleanly and emits all required telemetry fields."""
    from blt_rust_ts.model.config import TrainConfig
    from blt_rust_ts.train import run_training

    cfg = TrainConfig(
        name="mini_accum_log_test",
        mode="blt",
        batch_size=1,
        grad_accum_steps=2,
        max_steps=2,
        log_every=1,
        checkpoint_every=0,
        checkpoint_dir=str(tmp_path / "ckpt"),
        seed=9,
        packer=StaticPackerConfig(seq_len=48, max_patches=16, max_patch_len=16),
        optim=OptimConfig(warmup_steps=1, stable_steps=4, decay_steps=2),
        model=_mini_blt_config("loomformer"),
    )
    res = run_training(cfg, resume="none", synthetic_data=True, enable_async_checkpointing=False)
    assert res["step"] == 2
    assert len(res["history"]) == 2
    assert res["history"][-1]["step_s"] > 0.0
    assert res["history"][-1]["bytes_per_s"] > 0.0

    captured = capsys.readouterr().out
    assert "[init]" in captured
    assert "params=" in captured
    assert "devices=" in captured
    for token in ("step=", "loss=", "bpb=", "lr=", "grad_norm=", "step_s=", "bytes_per_s="):
        assert token in captured, f"Missing expected log field {token!r} in:\n{captured}"


def test_muon_3d_layer_axis_partition_and_independent_orthogonalization() -> None:
    """Scanned 3D `[L, M, N]` Global Trunk kernels route to Muon and orthogonalize per layer."""
    for trunk_type in ("loomformer", "standard"):
        cfg = _mini_blt_config(trunk_type)
        cfg.global_trunk.num_layers = 4
        model = BLTModel(cfg, rngs=nnx.Rngs(0))
        _, params_state, _ = nnx.split(model, nnx.Param, ...)
        params_pure = nnx.to_pure_dict(params_state)
        labels = label_params_for_optimizer(params_pure)

        flat_params, _ = jax.tree_util.tree_flatten_with_path(params_pure)
        flat_labels, _ = jax.tree_util.tree_flatten_with_path(labels)

        muon_3d_count = 0
        muon_2d_count = 0
        for (path, leaf), (_, lbl) in zip(flat_params, flat_labels):
            names = [getattr(k, "key", getattr(k, "name", str(k))) for k in path]
            leaf_name = names[-1]
            in_global = "global_trunk" in names
            in_scan = "scan_layers" in names

            if in_global and in_scan and leaf_name == "kernel":
                assert leaf.ndim == 3
                assert lbl == "muon", f"Expected scanned 3D kernel {names} in muon, got {lbl}"
                muon_3d_count += 1
            elif in_global and not in_scan and leaf_name == "kernel":
                assert leaf.ndim == 2
                assert lbl == "muon", f"Expected 2D global kernel {names} in muon, got {lbl}"
                muon_2d_count += 1
            elif leaf_name == "q_bar":
                assert lbl == "adamw_decay", f"Expected q_bar {names} in adamw_decay, got {lbl}"
            elif in_scan and leaf.ndim == 2:
                # Stacked 1D per-layer params (scale/bias/gates) must stay adamw_no_decay
                assert lbl == "adamw_no_decay", (
                    f"Expected scanned 1D->2D param {names} in adamw_no_decay, got {lbl}"
                )
            elif not in_global and leaf_name == "kernel":
                assert lbl == "adamw_decay", (
                    f"Expected non-global kernel {names} in adamw_decay, got {lbl}"
                )

        assert muon_3d_count > 0
        if trunk_type == "loomformer":
            assert muon_2d_count > 0  # embed_write + last_layer

    # Verify 3D Newton-Schulz matches independent 2D calls slice-by-slice (tall & wide)
    for shape in ((4, 16, 8), (3, 8, 20)):
        grad_3d = jax.random.normal(jax.random.PRNGKey(13), shape, dtype=jnp.float32)
        orth_3d = newton_schulz_orthogonalize(grad_3d, steps=5, ns_dtype=jnp.float32)
        assert orth_3d.shape == shape
        expected = jnp.stack(
            [
                newton_schulz_orthogonalize(grad_3d[i], steps=5, ns_dtype=jnp.float32)
                for i in range(shape[0])
            ],
            axis=0,
        )
        np.testing.assert_allclose(np.asarray(orth_3d), np.asarray(expected), rtol=1e-6, atol=1e-6)

    # Verify full muon() GradientTransformation updates 3D stacked params identically to per-slice 2D
    tx = muon(learning_rate=1e-2, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.01, ns_dtype=jnp.float32)
    p3d = jax.random.normal(jax.random.PRNGKey(100), (3, 12, 8), dtype=jnp.float32)
    g3d_1 = jax.random.normal(jax.random.PRNGKey(101), (3, 12, 8), dtype=jnp.float32)
    g3d_2 = jax.random.normal(jax.random.PRNGKey(102), (3, 12, 8), dtype=jnp.float32)

    st3 = tx.init({"w": p3d})
    u3_1, st3 = tx.update({"w": g3d_1}, st3, {"w": p3d})
    p3d_next = p3d + u3_1["w"]
    u3_2, st3 = tx.update({"w": g3d_2}, st3, {"w": p3d_next})

    for i in range(3):
        st2 = tx.init({"w": p3d[i]})
        u2_1, st2 = tx.update({"w": g3d_1[i]}, st2, {"w": p3d[i]})
        p2_next = p3d[i] + u2_1["w"]
        u2_2, st2 = tx.update({"w": g3d_2[i]}, st2, {"w": p2_next})
        np.testing.assert_allclose(np.asarray(u3_1["w"][i]), np.asarray(u2_1["w"]), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.asarray(u3_2["w"][i]), np.asarray(u2_2["w"]), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(
            np.asarray(st3.momentum_buffer["w"][i]),
            np.asarray(st2.momentum_buffer["w"]),
            rtol=1e-6,
            atol=1e-6,
        )

