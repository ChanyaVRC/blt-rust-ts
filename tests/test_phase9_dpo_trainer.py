"""TDD tests for Phase 9 on-policy preference pair builder and RPO-style DPO+NLL+KL trainer."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from blt_rust_ts.dpo import (
    PreferencePair,
    balance_preference_pairs,
    build_preference_pairs_from_rollouts,
    compute_dpo_nll_kl_loss,
    load_preference_pairs,
    make_dpo_nll_kl_train_step,
    pack_preference_pairs,
    save_preference_pairs,
    should_accept_phase9_checkpoint,
)
from blt_rust_ts.model.config import (
    BLTConfig,
    GlobalTrunkConfig,
    HashEmbedConfig,
    LocalCodecConfig,
    LoomHyperParams,
    TrainConfig,
)
from blt_rust_ts.optim import build_optimizer
from blt_rust_ts.repair.hunk import extract_minimal_hunk_patch
from blt_rust_ts.repair.protocol import RepairTask
from blt_rust_ts.repair.verifier import RepairVerification
from blt_rust_ts.train import build_model


def _make_task(tid: str, lang: str) -> RepairTask:
    if lang == "rust":
        buggy = f"pub fn {tid}() -> i32 {{\n    let x = 1;\n    x += 2;\n    x\n}}\n"
        fixed = f"pub fn {tid}() -> i32 {{\n    let mut x = 1;\n    x += 2;\n    x\n}}\n"
        fp = f"src/{tid}.rs"
    else:
        buggy = f"export function {tid}(a: string | null): number {{\n  return a.length;\n}}\n"
        fixed = (
            f"export function {tid}(a: string | null): number {{\n"
            f"  if (a === null) {{\n"
            f"    return 0;\n"
            f"  }}\n"
            f"  return a.length;\n"
            f"}}\n"
        )
        fp = f"src/{tid}.ts"
    return RepairTask(
        task_id=tid,
        split="train",
        language=lang,
        cluster_id=f"c_{tid}",
        file_path=fp,
        bug_category="test_bug",
        buggy_code=buggy,
        fixed_code=fixed,
        compiler_diag="error: sample\n",
    )


def _ver(
    tid: str,
    lang: str,
    *,
    passed: bool = False,
    patch_applied: bool = True,
    compile_ok: bool = False,
    is_cheat: bool = False,
    patch_error: str = "",
    patched_code: str = "",
    reward: float = -0.3,
    min_diff: float = 0.9,
) -> RepairVerification:
    return RepairVerification(
        task_id=tid,
        language=lang,
        passed=passed,
        compile_ok=compile_ok,
        tests_ok=passed,
        warnings_clean=passed,
        is_cheat=is_cheat,
        cheat_reasons=("cheat",) if is_cheat else (),
        reward=reward,
        error_count=0 if compile_ok else 1,
        warning_count=0,
        similarity_to_buggy=0.9,
        minimal_diff_score=min_diff,
        edit_distance_ratio=0.1,
        exact_match_reference=False,
        normalized_diag="",
        patch_applied=patch_applied,
        patch_error=patch_error,
        patched_code=patched_code,
    )


def _tiny_cfg() -> TrainConfig:
    cfg = TrainConfig()
    cfg.batch_size = 2
    cfg.grad_accum_steps = 1
    cfg.packer.seq_len = 256
    cfg.packer.max_patches = 96
    cfg.optim.muon_lr = 1.0e-3
    cfg.optim.adamw_lr = 1.0e-3
    cfg.optim.warmup_steps = 1
    cfg.optim.stable_steps = 10
    cfg.optim.decay_steps = 10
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
            window_size=64,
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


def test_build_balance_and_roundtrip_preference_pairs(tmp_path: Path) -> None:
    t_rs = _make_task("rs_demo", "rust")
    t_ts = _make_task("ts_demo", "typescript")
    gold_rs = extract_minimal_hunk_patch(t_rs.buggy_code, t_rs.fixed_code)
    gold_ts = extract_minimal_hunk_patch(t_ts.buggy_code, t_ts.fixed_code)
    noop_rs = "@L02 s\n-let x = 1;\n+let x = 1;\n"
    comp_fail_rs = "@L02 s\n-let x = 1;\n+let x: u64 = 1;\n"
    noop_ts = "@L02 s\n-  return a.length;\n+  return a.length;\n"

    built = build_preference_pairs_from_rollouts(
        tasks=[t_rs, t_ts],
        prompt_bytes_list=[t_rs.prompt_bytes(repair_format="hunk"), t_ts.prompt_bytes(repair_format="hunk")],
        candidates_per_task=[
            [noop_rs, comp_fail_rs, gold_rs],
            [noop_ts],
        ],
        verifications_per_task=[
            [
                _ver("rs_demo", "rust", patch_applied=False, patch_error="noop_span(line 2)"),
                _ver("rs_demo", "rust", patch_applied=True, compile_ok=False),
                _ver("rs_demo", "rust", passed=True, compile_ok=True, patched_code=t_rs.fixed_code, reward=0.98),
            ],
            [
                _ver("ts_demo", "typescript", patch_applied=False, patch_error="noop_span(line 2)"),
            ],
        ],
        turn=1,
        max_pairs_per_task=2,
    )
    pairs = built["pairs"]
    assert len(pairs) == 3
    # First pair for rs_demo must prioritize noop_span and use self_rollout chosen!
    rs_pairs = [p for p in pairs if p.task_id == "rs_demo"]
    assert rs_pairs[0].failure_type == "noop_span"
    assert rs_pairs[0].chosen_source == "self_rollout"
    assert rs_pairs[1].failure_type == "compile_fail"
    # ts_demo had 0/k self-pass so falls back to gold_hunk
    ts_pairs = [p for p in pairs if p.task_id == "ts_demo"]
    assert len(ts_pairs) == 1
    assert ts_pairs[0].failure_type == "noop_span"
    assert ts_pairs[0].chosen_source == "gold_hunk"
    assert ts_pairs[0].chosen_bytes() == gold_ts.encode("utf-8")

    # Roundtrip JSONL
    jsonl_p = tmp_path / "pairs.jsonl"
    save_preference_pairs(pairs, jsonl_p)
    loaded = load_preference_pairs(jsonl_p)
    assert len(loaded) == len(pairs)
    assert loaded[0].prompt_bytes() == pairs[0].prompt_bytes()
    assert loaded[0].chosen_bytes() == pairs[0].chosen_bytes()
    assert loaded[0].rejected_bytes() == pairs[0].rejected_bytes()

    # Balance Rust/TS 50:50 and upweight noop_span
    balanced, bstats = balance_preference_pairs(loaded, noop_weight=2, seed=42)
    assert bstats["by_language"]["rust"] == bstats["by_language"]["typescript"]
    assert bstats["by_failure_type"]["noop_span"] > bstats["by_failure_type"]["compile_fail"]
    assert len(balanced) >= 4


def test_dpo_nll_kl_loss_numerical_properties_and_noop_suppression() -> None:
    cfg = _tiny_cfg()
    t_rs = _make_task("rs_opt", "rust")
    t_ts = _make_task("ts_opt", "typescript")
    gold_rs = extract_minimal_hunk_patch(t_rs.buggy_code, t_rs.fixed_code)
    gold_ts = extract_minimal_hunk_patch(t_ts.buggy_code, t_ts.fixed_code)
    noop_rs = "@L02 s\n-let x = 1;\n+let x = 1;\n"
    noop_ts = "@L02 s\n-  return a.length;\n+  return a.length;\n"

    pairs = [
        PreferencePair.from_bytes(
            pair_id="p0",
            task_id=t_rs.task_id,
            cluster_id=t_rs.cluster_id,
            language="rust",
            turn=1,
            failure_type="noop_span",
            chosen_source="gold_hunk",
            prompt_bytes=t_rs.prompt_bytes(repair_format="hunk"),
            chosen_bytes=gold_rs.encode("utf-8"),
            rejected_bytes=noop_rs.encode("utf-8"),
        ),
        PreferencePair.from_bytes(
            pair_id="p1",
            task_id=t_ts.task_id,
            cluster_id=t_ts.cluster_id,
            language="typescript",
            turn=1,
            failure_type="noop_span",
            chosen_source="gold_hunk",
            prompt_bytes=t_ts.prompt_bytes(repair_format="hunk"),
            chosen_bytes=gold_ts.encode("utf-8"),
            rejected_bytes=noop_ts.encode("utf-8"),
        ),
    ]
    packed = pack_preference_pairs(
        pairs,
        seq_len=cfg.packer.seq_len,
        max_patches=cfg.packer.max_patches,
        max_patch_len=cfg.model.local_codec.max_patch_len,
    )
    assert packed["truncated_chosen_ratio"] == 0.0
    assert packed["truncated_rejected_ratio"] == 0.0

    model = build_model(cfg)
    graphdef, params_state, rest_state = nnx.split(model, nnx.Param, ...)
    params_init = nnx.to_pure_dict(params_state)
    ref_pure = jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), params_init)

    batch = {
        k: jnp.asarray(v)
        for k, v in packed.items()
        if k.startswith("chosen_") or k.startswith("rejected_")
    }

    # At theta == ref: KL must be 0.0, margin must be 0.0, DPO loss == ln(2)
    m_ref = nnx.merge(graphdef, nnx.State(ref_pure), rest_state)
    lc = m_ref(batch["chosen_byte_ids"], batch["chosen_patch_ids"], batch["chosen_patch_mask"])
    lr = m_ref(batch["rejected_byte_ids"], batch["rejected_patch_ids"], batch["rejected_patch_mask"])
    loss0, met0 = compute_dpo_nll_kl_loss(
        lc,
        lr,
        jax.lax.stop_gradient(lc),
        jax.lax.stop_gradient(lr),
        batch["chosen_byte_ids"],
        batch["rejected_byte_ids"],
        beta=2.0,
        w_dpo=0.5,
        w_sft=1.0,
        w_kl=0.8,
        length_norm="mean",
        mtp_weights=cfg.model.mtp_weights,
    )
    assert np.isfinite(float(loss0))
    assert abs(float(met0["kl_loss"])) < 1e-6
    assert abs(float(met0["margin"])) < 1e-6
    assert abs(float(met0["dpo_loss"]) - np.log(2.0)) < 1e-5

    # Run 6 optimization steps with DPO+NLL+KL trainer -> margin MUST strictly increase,
    # noop_span rejected_delta must drop below chosen_delta, KL >= 0, all grads finite!
    tx, _ = build_optimizer(params_init, cfg.optim)
    opt_state = tx.init(params_init)
    train_step = make_dpo_nll_kl_train_step(
        graphdef,
        rest_state,
        tx,
        beta=2.5,
        w_dpo=1.0,
        w_sft=0.5,
        w_kl=0.2,
        length_norm="mean",
        mtp_weights=cfg.model.mtp_weights,
        prompt_loss_weight=0.05,
        grad_accum_steps=1,
        donate=False,
    )
    p = jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), params_init)
    last_metrics = None
    for _ in range(6):
        p, opt_state, last_metrics = train_step(p, opt_state, ref_pure, batch)
        assert np.isfinite(float(last_metrics["loss"]))
        assert np.isfinite(float(last_metrics["grad_norm"]))
        assert float(last_metrics["kl_loss"]) >= -1e-6

    assert last_metrics is not None
    assert float(last_metrics["margin"]) > 0.10, f"Expected positive DPO margin, got {last_metrics}"
    assert float(last_metrics["chosen_delta"]) > float(last_metrics["rejected_delta"])
    assert float(last_metrics["rejected_delta"]) < 0.0, "Expected noop_span rejected logprob to decrease"
    assert float(last_metrics["pref_acc"]) == 1.0


def test_should_accept_phase9_checkpoint_guards_cheat_bpb_ts_and_prefers_lower_noop() -> None:
    base = dict(
        best_turn2_pass_at_1=0.40625,
        best_turn1_pass_at_1=0.375,
        best_total_noop_span=4,
        best_comp_bpb=0.280,
        best_mean_reward=0.30,
        init_comp_bpb=0.280,
        max_bpb_degradation=0.015,
        min_ts_turn2_pass_at_1=0.4375,
    )
    # Any cheat -> REJECT even if pass@1 is 100%
    assert not should_accept_phase9_checkpoint(
        turn2_pass_at_1=1.0,
        turn1_pass_at_1=1.0,
        ts_turn2_pass_at_1=1.0,
        total_noop_span=0,
        comp_bpb=0.250,
        mean_reward=0.9,
        turn1_cheat_count=0,
        turn2_cheat_count=1,
        **base,
    )
    # BPB drift > max_bpb_degradation -> REJECT
    assert not should_accept_phase9_checkpoint(
        turn2_pass_at_1=0.50,
        turn1_pass_at_1=0.45,
        ts_turn2_pass_at_1=0.50,
        total_noop_span=0,
        comp_bpb=0.310,
        mean_reward=0.5,
        turn1_cheat_count=0,
        turn2_cheat_count=0,
        **base,
    )
    # TS regression below guard -> REJECT
    assert not should_accept_phase9_checkpoint(
        turn2_pass_at_1=0.50,
        turn1_pass_at_1=0.45,
        ts_turn2_pass_at_1=0.375,
        total_noop_span=0,
        comp_bpb=0.275,
        mean_reward=0.5,
        turn1_cheat_count=0,
        turn2_cheat_count=0,
        **base,
    )
    # Tied 2T and 1T pass@1, fewer noop_span -> ACCEPT!
    assert should_accept_phase9_checkpoint(
        turn2_pass_at_1=0.40625,
        turn1_pass_at_1=0.375,
        ts_turn2_pass_at_1=0.50,
        total_noop_span=1,
        comp_bpb=0.281,
        mean_reward=0.30,
        turn1_cheat_count=0,
        turn2_cheat_count=0,
        **base,
    )
    # Tied 2T and 1T pass@1, MORE noop_span -> REJECT even if BPB slightly lower
    assert not should_accept_phase9_checkpoint(
        turn2_pass_at_1=0.40625,
        turn1_pass_at_1=0.375,
        ts_turn2_pass_at_1=0.50,
        total_noop_span=6,
        comp_bpb=0.275,
        mean_reward=0.35,
        turn1_cheat_count=0,
        turn2_cheat_count=0,
        **base,
    )
