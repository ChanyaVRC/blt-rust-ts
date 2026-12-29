"""TDD tests for Phase 7B TS-balanced Turn-2 collection, KL-anchored Joint SFT, and Turn-2 RLOO."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from blt_rust_ts.model.config import (
    BLTConfig,
    GlobalTrunkConfig,
    HashEmbedConfig,
    LocalCodecConfig,
    LoomHyperParams,
    TrainConfig,
)
from blt_rust_ts.repair.protocol import RepairTask
from blt_rust_ts.rft import (
    Turn2PromptRecord,
    build_phase7b_balanced_joint_tasks,
    compute_exact_categorical_kl,
    make_kl_sft_train_step,
    should_accept_phase7b_checkpoint,
)


def _dummy_task(tid: str, lang: str, turn: int = 1, case: str = "compile_fail") -> RepairTask:
    if lang == "rust":
        buggy = f"pub fn f_{tid}() -> i32 {{\n    let x = 1;\n    x += 1;\n    x\n}}\n"
        fixed = f"pub fn f_{tid}() -> i32 {{\n    let mut x = 1;\n    x += 1;\n    x\n}}\n"
        fp = f"src/f_{tid}.rs"
    else:
        buggy = f"export function f_{tid}(a: number): number {{\n  return a;\n}}\n"
        fixed = f"export function f_{tid}(a: number): number {{\n  return a + 1;\n}}\n"
        fp = f"src/f_{tid}.ts"
    meta = {"turn": turn, "turn2_case": case} if turn == 2 else {}
    return RepairTask(
        task_id=tid,
        split="train",
        language=lang,
        cluster_id=f"c_{tid}",
        file_path=fp,
        bug_category="test_cat",
        buggy_code=buggy,
        fixed_code=fixed,
        compiler_diag="err\n",
        metadata=meta,
    )


def _tiny_cfg() -> TrainConfig:
    cfg = TrainConfig()
    cfg.batch_size = 2
    cfg.grad_accum_steps = 1
    cfg.packer.seq_len = 64
    cfg.packer.max_patches = 32
    cfg.model = BLTConfig(
        dtype="fp32",
        param_dtype="fp32",
        hash_embed=HashEmbedConfig(
            d_local=32, ngram_sizes=(3, 4), num_buckets=128, hash_dim=8, dtype="fp32"
        ),
        local_codec=LocalCodecConfig(
            d_local=32,
            d_global=48,
            encoder_layers=1,
            decoder_layers=1,
            num_heads=4,
            mlp_dim=64,
            window_size=32,
            max_patch_len=8,
            mtp_horizon=2,
            dtype="fp32",
            use_remat=False,
        ),
        global_trunk=GlobalTrunkConfig(
            type="loomformer",
            d_model=48,
            num_layers=2,
            num_heads=4,
            mlp_dim=64,
            dtype="fp32",
            use_remat=False,
            loom=LoomHyperParams(
                d_k=8,
                d_r=16,
                rope_dim=4,
                ffn_m_dim=32,
                last_ffn_x_dim=64,
            ),
        ),
        mtp_weights=(1.0, 0.5),
    )
    return cfg


def test_exact_categorical_kl_loss_zero_at_ref_and_positive_when_perturbed() -> None:
    logits = jnp.array([[[0.5, -0.2, 1.3, 0.0], [0.1, 0.2, 0.3, 0.4]]], dtype=jnp.float32)
    mask = jnp.array([[True, True]], dtype=jnp.bool_)
    kl_same = float(compute_exact_categorical_kl(logits, logits, mask))
    assert abs(kl_same) < 1e-6

    perturbed = logits + jnp.array([[[0.0, 0.8, -0.5, 0.2], [-0.4, 0.3, 0.0, 0.1]]], dtype=jnp.float32)
    kl_diff = float(compute_exact_categorical_kl(perturbed, logits, mask))
    assert kl_diff > 1e-3

    # Empty mask must safely return 0.0 without NaN
    kl_empty = float(compute_exact_categorical_kl(perturbed, logits, jnp.zeros_like(mask)))
    assert kl_empty == 0.0


def test_build_phase7b_balanced_joint_tasks_balances_rust_ts_turn2_and_preserves_t1_anchor() -> None:
    t1_self = [_dummy_task(f"r1_{i}", "rust") for i in range(40)] + [
        _dummy_task(f"t1_{i}", "typescript") for i in range(40)
    ]
    t1_gold = [_dummy_task(f"rg_{i}", "rust") for i in range(10)] + [
        _dummy_task(f"tg_{i}", "typescript") for i in range(10)
    ]
    # Skewed self Turn-2 (20 Rust vs 6 TS) and balanced gold Turn-2 (10 Rust vs 10 TS)
    t2_self = [_dummy_task(f"r2s_{i}", "rust", turn=2) for i in range(20)] + [
        _dummy_task(f"t2s_{i}", "typescript", turn=2) for i in range(6)
    ]
    t2_gold = [_dummy_task(f"r2g_{i}", "rust", turn=2, case="apply_fail") for i in range(10)] + [
        _dummy_task(f"t2g_{i}", "typescript", turn=2, case="apply_fail") for i in range(10)
    ]

    mixed, stats = build_phase7b_balanced_joint_tasks(
        turn1_self_tasks=t1_self,
        turn1_unsolved_gold_tasks=t1_gold,
        turn2_self_tasks=t2_self,
        turn2_gold_tasks=t2_gold,
        seed=742,
    )
    assert len(mixed) == stats["total_mixed"]
    t2_by_lang = stats["turn2_by_language"]
    # Turn-2 Rust and TS copies must be closely balanced (ratio between 0.75 and 1.35)
    rs_t2 = t2_by_lang["rust"]
    ts_t2 = t2_by_lang["typescript"]
    assert 0.75 <= (ts_t2 / max(rs_t2, 1)) <= 1.35, f"Unbalanced Turn-2 languages: {t2_by_lang}"
    # Turn-1 anchor must remain majority (>= 55%) to protect 1-turn skill
    assert stats["turn2_ratio"] <= 0.45


def test_should_accept_phase7b_checkpoint_guards_cheat_bpb_and_ts_regression() -> None:
    # Reject cheat
    assert not should_accept_phase7b_checkpoint(
        turn2_pass_at_1=0.75,
        turn1_pass_at_1=0.50,
        ts_turn2_pass_at_1=0.60,
        comp_bpb=0.25,
        mean_reward=0.50,
        turn1_cheat_count=0,
        turn2_cheat_count=1,
        best_turn2_pass_at_1=0.50,
        best_turn1_pass_at_1=0.45,
        best_comp_bpb=0.26,
        best_mean_reward=0.30,
        init_comp_bpb=0.26,
        min_ts_turn2_pass_at_1=0.35,
    )
    # Reject severe TS regression even if overall 2T increased
    assert not should_accept_phase7b_checkpoint(
        turn2_pass_at_1=0.5625,
        turn1_pass_at_1=0.45,
        ts_turn2_pass_at_1=0.25,
        comp_bpb=0.255,
        mean_reward=0.35,
        turn1_cheat_count=0,
        turn2_cheat_count=0,
        best_turn2_pass_at_1=0.50,
        best_turn1_pass_at_1=0.45,
        best_comp_bpb=0.26,
        best_mean_reward=0.30,
        init_comp_bpb=0.26,
        min_ts_turn2_pass_at_1=0.375,
    )
    # Accept clean 0-cheat improvement preserving TS and BPB
    assert should_accept_phase7b_checkpoint(
        turn2_pass_at_1=0.5625,
        turn1_pass_at_1=0.45,
        ts_turn2_pass_at_1=0.50,
        comp_bpb=0.258,
        mean_reward=0.38,
        turn1_cheat_count=0,
        turn2_cheat_count=0,
        best_turn2_pass_at_1=0.50,
        best_turn1_pass_at_1=0.45,
        best_comp_bpb=0.26,
        best_mean_reward=0.30,
        init_comp_bpb=0.26,
        min_ts_turn2_pass_at_1=0.375,
    )


def test_kl_sft_train_step_tiny_model_runs_finite_with_kl_anchor() -> None:
    from blt_rust_ts.bytes import BOS_BYTE, DIFF_NEW_BYTE, EOS_BYTE, PAD_BYTE
    from blt_rust_ts.optim import build_optimizer
    from blt_rust_ts.train import build_model

    cfg = _tiny_cfg()
    model = build_model(cfg)
    graphdef, params_state, rest_state = nnx.split(model, nnx.Param, ...)
    params_pure = nnx.to_pure_dict(params_state)
    ref_pure = jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), params_pure)
    tx, _ = build_optimizer(params_pure, cfg.optim)
    opt_state = tx.init(params_pure)

    step_fn = make_kl_sft_train_step(
        graphdef,
        rest_state,
        tx,
        mtp_weights=cfg.model.mtp_weights,
        prompt_loss_weight=0.05,
        kl_coef=0.10,
        grad_accum_steps=1,
        donate=False,
    )

    byte_ids = np.full((2, 64), PAD_BYTE, dtype=np.int32)
    for row in range(2):
        seq = [BOS_BYTE, 65, 66, DIFF_NEW_BYTE, 67, 68, 69, EOS_BYTE]
        byte_ids[row, : len(seq)] = seq
    patch_ids = np.zeros((2, 64), dtype=np.int32)
    patch_ids[:, :8] = np.arange(8, dtype=np.int32)[None, :]
    patch_mask = np.zeros((2, 32), dtype=np.bool_)
    patch_mask[:, :8] = True
    batch = {
        "byte_ids": jnp.asarray(byte_ids),
        "patch_ids": jnp.asarray(patch_ids),
        "patch_mask": jnp.asarray(patch_mask),
    }

    p1, o1, m1 = step_fn(params_pure, opt_state, ref_pure, batch)
    assert float(m1["kl_loss"]) < 1e-5, f"At init params==ref, KL must be ~0, got {m1['kl_loss']}"
    assert np.isfinite(float(m1["loss"]))
    # Step 2 should have small positive KL after first update
    _, _, m2 = step_fn(p1, o1, ref_pure, batch)
    assert np.isfinite(float(m2["loss"]))
    assert float(m2["kl_loss"]) >= 0.0

    # Verify Turn2PromptRecord roundtrip dict serialization
    rec = Turn2PromptRecord(
        task=_dummy_task("x1", "typescript", turn=1),
        case="apply_fail",
        base_code="export function f_x1(a: number): number {\n  return a;\n}\n",
        turn2_diag="[apply_error: span_not_found(L2); target_lines: L02: return a;]\nerr\n",
        prompt_bytes=b"\x02hello\xfd",
    )
    rt = Turn2PromptRecord.from_dict(rec.to_dict())
    assert rt.task.task_id == "x1"
    assert rt.case == "apply_fail"
    assert rt.prompt_bytes == b"\x02hello\xfd"
