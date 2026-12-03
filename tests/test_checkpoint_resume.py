"""Tests for shard writing/reading and Orbax `--resume latest` checkpoint restoration."""

from __future__ import annotations

from pathlib import Path

import jax
import numpy as np

from blt_rust_ts.bytes import ControlByte, encode_segments
from blt_rust_ts.data_pipeline import (
    ResumableShardLoader,
    SourceFile,
    format_repo_concatenation,
    should_keep_source,
    write_packed_shard,
    write_shard_manifest,
)
from blt_rust_ts.model.config import (
    BLTConfig,
    GlobalTrunkConfig,
    HashEmbedConfig,
    LocalCodecConfig,
    LoomHyperParams,
    OptimConfig,
    TrainConfig,
)
from blt_rust_ts.patcher import StaticPackerConfig, heuristic_byte_entropies, pack_batch
from blt_rust_ts.train import OrbaxCheckpointer, build_model, make_train_step, run_training


def _make_mini_train_config(ckpt_dir: Path, shard_dir: Path | None, max_steps: int) -> TrainConfig:
    return TrainConfig(
        name="mini_resume_test",
        mode="blt",
        batch_size=2,
        max_steps=max_steps,
        log_every=1,
        checkpoint_every=1,
        max_checkpoints_to_keep=2,
        checkpoint_dir=str(ckpt_dir),
        shard_dir=str(shard_dir) if shard_dir is not None else None,
        seed=123,
        packer=StaticPackerConfig(seq_len=48, max_patches=16, max_patch_len=16),
        optim=OptimConfig(
            muon_lr=5e-3,
            adamw_lr=1e-3,
            warmup_steps=1,
            stable_steps=10,
            decay_steps=5,
        ),
        model=BLTConfig(
            hash_embed=HashEmbedConfig(d_local=32, num_buckets=128, hash_dim=4, dtype="bf16"),
            local_codec=LocalCodecConfig(
                d_local=32,
                d_global=32,
                encoder_layers=1,
                decoder_layers=1,
                num_heads=4,
                mlp_dim=64,
                window_size=32,
                max_patch_len=16,
                mtp_horizon=4,
                dtype="bf16",
            ),
            global_trunk=GlobalTrunkConfig(
                type="loomformer",
                d_model=32,
                num_layers=2,
                num_heads=4,
                mlp_dim=64,
                dtype="bf16",
                loom=LoomHyperParams(
                    d_k=8,
                    d_r=16,
                    rope_dim=4,
                    ffn_m_dim=32,
                    last_ffn_x_dim=64,
                ),
            ),
        ),
    )


def test_source_filter_and_shard_loader_cursor_restore(tmp_path: Path) -> None:
    assert should_keep_source("src/lib.rs", "pub fn ok() -> i32 {\n    42\n}\n" * 2)
    assert should_keep_source("src/app.ts", "export function ok(): number {\n  return 42;\n}\n" * 2)
    assert not should_keep_source("node_modules/pkg/index.ts", "export const a = 1;\n" * 4)
    assert not should_keep_source("target/debug/out.rs", "fn a() {}\n" * 4)

    packer_cfg = StaticPackerConfig(seq_len=48, max_patches=16, max_patch_len=16)
    shard_dir = tmp_path / "shards"
    shard_names = []
    for s_idx in range(2):
        seqs = [
            format_repo_concatenation(
                [
                    SourceFile("Cargo.toml", f'[package]\nname = "p{s_idx}_{i}"\n'),
                    SourceFile("src/lib.rs", f"pub fn f{s_idx}_{i}() -> usize {{ {i} }}\n"),
                ]
            )
            for i in range(4)
        ]
        packed = pack_batch(seqs, [heuristic_byte_entropies(s) for s in seqs], cfg=packer_cfg)
        p = write_packed_shard(shard_dir, s_idx, packed)
        shard_names.append(Path(p).name)
    write_shard_manifest(shard_dir, shard_names, {"seq_len": 48})

    loader_a = ResumableShardLoader(shard_dir, batch_size=2, shuffle=True, seed=99)
    _ = loader_a.next_batch()
    saved_cursor = loader_a.get_state()
    expected_next = loader_a.next_batch()

    loader_b = ResumableShardLoader(shard_dir, batch_size=2, shuffle=True, seed=99)
    loader_b.set_state(saved_cursor)
    restored_next = loader_b.next_batch()
    np.testing.assert_array_equal(restored_next.byte_ids, expected_next.byte_ids)
    np.testing.assert_array_equal(restored_next.patch_ids, expected_next.patch_ids)


def test_orbax_checkpoint_save_and_resume_latest_exact_match(tmp_path: Path) -> None:
    # Build a small local shard directory so we also verify data cursor restoration!
    packer_cfg = StaticPackerConfig(seq_len=48, max_patches=16, max_patch_len=16)
    shard_dir = tmp_path / "shards"
    seqs = [
        encode_segments([ControlByte.BOS, f"pub fn sample_{i}() -> i32 {{ {i} }}\n", ControlByte.EOS])
        for i in range(8)
    ]
    packed = pack_batch(seqs, [heuristic_byte_entropies(s) for s in seqs], cfg=packer_cfg)
    shard_path = write_packed_shard(shard_dir, 0, packed)
    write_shard_manifest(shard_dir, [Path(shard_path).name], {"seq_len": 48})

    ckpt_dir = tmp_path / "ckpt"

    # Run 1: train steps 0 -> 2 and save checkpoint at step 2
    cfg_part1 = _make_mini_train_config(ckpt_dir, shard_dir, max_steps=2)
    res1 = run_training(cfg_part1, resume="none", enable_async_checkpointing=False)
    assert res1["step"] == 2

    # Direct Orbax restore verification: step, weights, and data cursor match identically
    checkpointer = OrbaxCheckpointer(ckpt_dir, enable_async=False)
    try:
        assert checkpointer.latest_step() == 2
        restored = checkpointer.restore(
            step=None,
            params_template=res1["params"],
            opt_state_template=res1["opt_state"],
        )
        assert restored is not None
        r_step, r_params, _, r_data_state = restored
        assert r_step == 2
        assert r_data_state == res1["data_state"]
        for a, b in zip(
            jax.tree_util.tree_leaves(res1["params"]),
            jax.tree_util.tree_leaves(r_params),
        ):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    finally:
        checkpointer.close()

    # Run 2: resume="latest" from step 2 -> 4 and compare against uninterrupted 0 -> 4 run
    cfg_part2 = _make_mini_train_config(ckpt_dir, shard_dir, max_steps=4)
    res2 = run_training(cfg_part2, resume="latest", enable_async_checkpointing=False)
    assert res2["step"] == 4
    assert len(res2["history"]) == 2  # only steps 3 and 4 were executed

    ckpt_full = tmp_path / "ckpt_full"
    cfg_full = _make_mini_train_config(ckpt_full, shard_dir, max_steps=4)
    res_full = run_training(cfg_full, resume="none", enable_async_checkpointing=False)
    assert res_full["step"] == 4
    assert res2["data_state"] == res_full["data_state"]

    # Weights after resumed run match uninterrupted run closely
    for a, b in zip(
        jax.tree_util.tree_leaves(res2["params"]),
        jax.tree_util.tree_leaves(res_full["params"]),
    ):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5)


def test_donate_argnums_3_step_training_and_orbax_async_resume(tmp_path: Path) -> None:
    """`make_train_step(..., donate=True)` aliases `(params, opt_state)` and resumes cleanly via Orbax."""
    from flax import nnx

    from blt_rust_ts.optim import build_optimizer

    ckpt_dir = tmp_path / "ckpt_donate"
    cfg = _make_mini_train_config(ckpt_dir, shard_dir=None, max_steps=3)
    model = build_model(cfg)
    graphdef, params_state, rest_state = nnx.split(model, nnx.Param, ...)
    params_pure = nnx.to_pure_dict(params_state)
    tx, _ = build_optimizer(params_pure, cfg.optim)
    opt_state = tx.init(params_pure)

    seqs = [
        encode_segments([ControlByte.BOS, f"pub fn f_{i}() -> i32 {{ {i} }}\n", ControlByte.EOS])
        for i in range(2)
    ]
    batch = pack_batch(
        seqs, [heuristic_byte_entropies(s) for s in seqs], cfg=cfg.packer
    ).as_jax()

    step_donated = make_train_step(
        graphdef,
        rest_state,
        params_state,
        tx,
        mode=cfg.mode,
        mtp_weights=cfg.model.mtp_weights,
        donate=True,
    )
    step_no_donate = make_train_step(
        graphdef,
        rest_state,
        params_state,
        tx,
        mode=cfg.mode,
        mtp_weights=cfg.model.mtp_weights,
        donate=False,
    )

    hlo_donated = step_donated.lower(params_pure, opt_state, batch).as_text("hlo")
    hlo_no_donate = step_no_donate.lower(params_pure, opt_state, batch).as_text("hlo")
    assert "input_output_alias" in hlo_donated
    assert "input_output_alias" not in hlo_no_donate

    # Snapshot initial weights before donated 3-step execution
    init_snapshot = jax.tree_util.tree_map(lambda a: a.copy(), params_pure)
    losses = []
    for _ in range(3):
        params_pure, opt_state, metrics = step_donated(params_pure, opt_state, batch)
        loss_val = float(metrics["loss"])
        assert np.isfinite(loss_val)
        losses.append(loss_val)
    assert losses[-1] < losses[0]
    assert max(
        float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
        for a, b in zip(
            jax.tree_util.tree_leaves(params_pure), jax.tree_util.tree_leaves(init_snapshot)
        )
    ) > 0.0

    # End-to-end 3-step run with async checkpointing + donate -> resume="latest" to step 5
    cfg_p1 = _make_mini_train_config(ckpt_dir, shard_dir=None, max_steps=3)
    res_p1 = run_training(cfg_p1, resume="none", synthetic_data=True, enable_async_checkpointing=True)
    assert res_p1["step"] == 3

    cfg_p2 = _make_mini_train_config(ckpt_dir, shard_dir=None, max_steps=5)
    res_p2 = run_training(
        cfg_p2, resume="latest", synthetic_data=True, enable_async_checkpointing=True
    )
    assert res_p2["step"] == 5
    assert len(res_p2["history"]) == 2

    cfg_full = _make_mini_train_config(tmp_path / "ckpt_full_donate", shard_dir=None, max_steps=5)
    res_full = run_training(
        cfg_full, resume="none", synthetic_data=True, enable_async_checkpointing=False
    )
    for a, b in zip(
        jax.tree_util.tree_leaves(res_p2["params"]),
        jax.tree_util.tree_leaves(res_full["params"]),
    ):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5)
