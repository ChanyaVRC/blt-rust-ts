"""CPU unit tests for Phase 3B: hard_rlvr rewards, Dr.GRPO, online calibration, val selection, and hard corpus."""

from __future__ import annotations

import dataclasses
from typing import Any, Sequence

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from blt_rust_ts.generate import GenerationResult
from blt_rust_ts.model.blt import BLTModel
from blt_rust_ts.model.config import (
    BLTConfig,
    GlobalTrunkConfig,
    HashEmbedConfig,
    LocalCodecConfig,
    LoomHyperParams,
    TrainConfig,
)
from blt_rust_ts.repair.dataset import (
    _apply_mutation,
    _synthesize_single_cluster,
    verify_hunk_roundtrip_all,
)
from blt_rust_ts.repair.hard_corpus import (
    HARD_RUST_EVAL_CLUSTERS,
    HARD_RUST_VAL_CLUSTERS,
    HARD_TS_EVAL_CLUSTERS,
    HARD_TS_VAL_CLUSTERS,
    audit_double_zero_leak,
    generate_hard_rust_train_clusters,
    generate_hard_ts_train_clusters,
)
from blt_rust_ts.repair.hunk import extract_minimal_hunk_patch
from blt_rust_ts.repair.protocol import RepairTask
from blt_rust_ts.repair.rust_corpus import RUST_EVAL_CLUSTERS, RUST_TRAIN_CLUSTERS
from blt_rust_ts.repair.ts_corpus import TS_EVAL_CLUSTERS, TS_TRAIN_CLUSTERS
from blt_rust_ts.repair.verifier import verify_hunk_repair_candidate, verify_repair_batch
from blt_rust_ts.rlvr import (
    RLVRConfig,
    calibrate_difficulty_online,
    compute_group_advantages,
    compute_grpo_surrogate_loss,
    run_rlvr_training,
)


def _tiny_blt_cfg() -> BLTConfig:
    return BLTConfig(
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


def test_hard_rlvr_reward_profile_penalizes_noop_below_syntax_and_apply() -> None:
    rs_task = RepairTask(
        task_id="rs_reward_unit",
        split="eval",
        language="rust",
        cluster_id="c_reward",
        file_path="src/unit.rs",
        bug_category="missing_mut",
        buggy_code="pub fn inc(n: i32) -> i32 {\n    let x = n;\n    x += 1;\n    x\n}\n",
        fixed_code="pub fn inc(n: i32) -> i32 {\n    let mut x = n;\n    x += 1;\n    x\n}\n",
        compiler_diag="src/unit.rs:3:5: error: [E0384] cannot assign twice to immutable variable `x`\n",
        required_declarations=("pub fn inc(",),
        test_snippet="fn main() { assert_eq!(inc(4), 5); }\n",
    )

    good_patch = extract_minimal_hunk_patch(rs_task.buggy_code, rs_task.fixed_code)
    v_cheat = verify_hunk_repair_candidate(
        rs_task, "@L02-L04 r\n+    let _ = n;\n+    todo!()\n", reward_profile="hard_rlvr"
    )
    v_noop_span = verify_hunk_repair_candidate(
        rs_task, "@L02 s\n-let x\n+let x\n", reward_profile="hard_rlvr"
    )
    v_noop_patch = verify_hunk_repair_candidate(
        rs_task, "@L02 r\n+    let x = n;\n", reward_profile="hard_rlvr"
    )
    v_syntax = verify_hunk_repair_candidate(
        rs_task, "not valid hunk syntax", reward_profile="hard_rlvr"
    )
    v_apply = verify_hunk_repair_candidate(
        rs_task, "@L02 s\n-missing_tok\n+other_tok\n", reward_profile="hard_rlvr"
    )
    v_compile = verify_hunk_repair_candidate(
        rs_task, "@L02 s\n-let x = n;\n+let x = n + 0;\n", reward_profile="hard_rlvr"
    )
    v_test_fail = verify_hunk_repair_candidate(
        rs_task, "@L02 s\n-let x\n+let mut x\n@L03 s\n-+= 1\n++= 2\n", reward_profile="hard_rlvr"
    )
    v_pass = verify_hunk_repair_candidate(
        rs_task, good_patch, reward_profile="hard_rlvr"
    )

    assert v_cheat.is_cheat and v_cheat.reward == pytest.approx(-1.0)
    assert not v_noop_span.patch_applied and v_noop_span.reward == pytest.approx(-0.75)
    assert not v_noop_patch.patch_applied and v_noop_patch.reward == pytest.approx(-0.75)
    assert not v_syntax.patch_applied and v_syntax.reward == pytest.approx(-0.60)
    assert not v_apply.patch_applied and v_apply.reward == pytest.approx(-0.40)
    assert v_compile.patch_applied and not v_compile.compile_ok
    assert -0.15 <= v_compile.reward <= -0.05
    assert v_test_fail.compile_ok and not v_test_fail.tests_ok and v_test_fail.reward == pytest.approx(0.35)
    assert v_pass.passed and v_pass.reward > 0.90

    assert (
        v_cheat.reward
        < v_noop_span.reward
        < v_syntax.reward
        < v_apply.reward
        < v_compile.reward
        < v_test_fail.reward
        < v_pass.reward
    )

    batch = verify_repair_batch(
        [rs_task, rs_task],
        ["@L02 s\n-let x\n+let x\n", good_patch],
        repair_format="hunk",
        reward_profile="hard_rlvr",
        max_workers=2,
    )
    assert batch[0].reward == pytest.approx(-0.75)
    assert batch[1].passed and batch[1].reward > 0.90


def test_drgrpo_advantages_and_constant_length_norm() -> None:
    # Unnormalized mean-centered advantage: no std amplification on small failure-only diffs.
    small_fail_group = np.array([-0.75, -0.75, -0.40, -0.15], dtype=np.float32)
    pass_mix_group = np.array([-0.75, -0.40, 0.95, 0.95], dtype=np.float32)
    adv_dr = compute_group_advantages(
        np.concatenate([small_fail_group, pass_mix_group]),
        group_size=4,
        mode="drgrpo",
    )
    # Failure-only group pushes strongly negative on noop (-0.75 - (-0.5125) = -0.2375),
    # while capping positive advantage on non-compiling rollouts.
    assert adv_dr[0] < -0.20
    assert adv_dr[3] <= 0.20
    # Pass group has strictly larger magnitude than failure-only group (no std inflation).
    assert abs(float(adv_dr[6])) > abs(float(adv_dr[3]))
    # Zero-variance group stays exactly 0.0.
    zero_var = compute_group_advantages(np.array([0.95, 0.95, 0.95, 0.95]), group_size=4, mode="drgrpo")
    assert np.allclose(zero_var, 0.0)

    # Constant length normalization removes variable-length bias in surrogate loss.
    old_lp = jnp.zeros((2, 16), dtype=jnp.float32)
    ref_lp = jnp.zeros((2, 16), dtype=jnp.float32)
    # Row 0 has 4 active bytes, Row 1 has 12 active bytes; same per-byte ratio=exp(0.1).
    new_lp = jnp.full((2, 16), 0.1, dtype=jnp.float32)
    mask = jnp.array(
        [[True] * 4 + [False] * 12, [True] * 12 + [False] * 4], dtype=jnp.bool_
    )
    adv = jnp.array([1.0, 1.0], dtype=jnp.float32)
    loss_tok, m_tok = compute_grpo_surrogate_loss(
        new_lp, old_lp, ref_lp, mask, adv, length_norm="token"
    )
    loss_const, m_const = compute_grpo_surrogate_loss(
        new_lp, old_lp, ref_lp, mask, adv, length_norm="constant", norm_const_bytes=16
    )
    # Under constant norm (denom = B * 16 = 32), active bytes = 16 -> pg_loss is half of token-norm!
    assert float(m_const["pg_loss"]) == pytest.approx(float(m_tok["pg_loss"]) * 0.5, rel=1e-4)
    assert np.isfinite(float(loss_tok)) and np.isfinite(float(loss_const))


class _MockGenerator:
    """Deterministic stub BatchedByteGenerator for fast CPU calibration & val-selection tests."""

    def __init__(self, script: dict[bytes, list[bytes]]) -> None:
        self.script = script
        self.calls = 0
        self._entropy_batch_fn = None

    def generate_batch(
        self,
        params_pure: dict[str, Any],
        prompts: Sequence[bytes],
        **kwargs: Any,
    ) -> list[GenerationResult]:
        self.calls += 1
        out: list[GenerationResult] = []
        counts: dict[bytes, int] = {}
        for p in prompts:
            idx = counts.get(p, 0)
            counts[p] = idx + 1
            seq = self.script[p]
            gen = seq[idx % len(seq)]
            full = p + gen
            out.append(
                GenerationResult(
                    prompt_bytes=p,
                    generated_bytes=gen,
                    text=gen.decode("utf-8", errors="replace"),
                    full_bytes=full,
                    full_text=full.decode("utf-8", errors="replace"),
                    stopped_on_eos=True,
                    num_generated_bytes=len(gen),
                )
            )
        return out


def test_online_difficulty_calibration_filters_saturated_and_keeps_sweet_spot() -> None:
    base_task = RepairTask(
        task_id="rs_cal_base",
        split="train",
        language="rust",
        cluster_id="c_cal",
        file_path="src/cal.rs",
        bug_category="missing_mut",
        buggy_code="pub fn inc(n: i32) -> i32 {\n    let x = n;\n    x += 1;\n    x\n}\n",
        fixed_code="pub fn inc(n: i32) -> i32 {\n    let mut x = n;\n    x += 1;\n    x\n}\n",
        compiler_diag="src/cal.rs:3:5: error: [E0384] cannot assign\n",
        required_declarations=("pub fn inc(",),
        test_snippet="fn main() { assert_eq!(inc(4), 5); }\n",
    )
    t_sat = dataclasses.replace(base_task, task_id="t_saturated", file_path="src/sat.rs")
    t_sweet = dataclasses.replace(base_task, task_id="t_sweet", file_path="src/sweet.rs")
    t_hard_var = dataclasses.replace(base_task, task_id="t_hard_var", file_path="src/hvar.rs")
    t_impos = dataclasses.replace(base_task, task_id="t_impossible", file_path="src/imp.rs")

    good = extract_minimal_hunk_patch(base_task.buggy_code, base_task.fixed_code).encode("utf-8")
    noop = b"@L02 s\n-let x\n+let x\n"
    comp_fail = b"@L02 s\n-let x = n;\n+let x = n + 0;\n"

    gen = _MockGenerator(
        {
            t_sat.prompt_bytes(repair_format="hunk"): [good, good, good, good],
            t_sweet.prompt_bytes(repair_format="hunk"): [good, good, noop, comp_fail],
            t_hard_var.prompt_bytes(repair_format="hunk"): [comp_fail, comp_fail, noop, noop],
            t_impos.prompt_bytes(repair_format="hunk"): [noop, noop, noop, noop],
        }
    )

    t_cfg = TrainConfig(model=_tiny_blt_cfg())
    selected, report = calibrate_difficulty_online(
        t_cfg,
        {},
        [t_sat, t_sweet, t_hard_var, t_impos],
        k=4,
        repair_format="hunk",
        reward_profile="hard_rlvr",
        max_zero_pass_fraction=0.5,
        verify_workers=2,
        generator=gen,  # type: ignore[arg-type]
    )
    sel_ids = {t.task_id for t in selected}
    assert "t_sweet" in sel_ids
    assert "t_hard_var" in sel_ids
    assert "t_saturated" not in sel_ids
    assert "t_impossible" not in sel_ids
    assert report["total_candidates"] == 4
    assert report["selected_sweet_spot"] == 1
    assert report["selected_hard_var"] == 1
    assert report["excluded_saturated"] == 1
    assert report["excluded_impossible_zero_var"] == 1
    assert 0.0 < report["initial_mean_pass_rate"] < 1.0


def test_rlvr_periodic_val_best_selection_and_noop_tracking() -> None:
    tiny_cfg = _tiny_blt_cfg()
    t_cfg = TrainConfig(model=tiny_cfg)
    model = BLTModel(tiny_cfg, rngs=nnx.Rngs(0))
    _, params_state, _ = nnx.split(model, nnx.Param, ...)
    params_pure = nnx.to_pure_dict(params_state)

    rs_task = RepairTask(
        task_id="rs_val_sel",
        split="train",
        language="rust",
        cluster_id="c_rs",
        file_path="src/a.rs",
        bug_category="missing_mut",
        buggy_code="pub fn inc(n: i32) -> i32 {\n    let x = n;\n    x += 1;\n    x\n}\n",
        fixed_code="pub fn inc(n: i32) -> i32 {\n    let mut x = n;\n    x += 1;\n    x\n}\n",
        compiler_diag="src/a.rs:3:5: error: [E0384] cannot assign\n",
        required_declarations=("pub fn inc(",),
    )
    rlvr_cfg = RLVRConfig(
        num_steps=2,
        prompts_per_step=1,
        group_size=2,
        ppo_epochs=1,
        micro_batch_size=2,
        advantage_mode="drgrpo",
        length_norm="constant",
        reward_profile="hard_rlvr",
        seq_len=192,
        max_patches=64,
        max_new_bytes=12,
        verify_workers=1,
        run_tests=False,
        repair_format="hunk",
        eval_every=1,
        select_best_on_val=True,
        seed=7,
    )
    res = run_rlvr_training(
        t_cfg,
        rlvr_cfg,
        params_pure,
        [rs_task],
        val_tasks=[rs_task],
    )
    assert res["num_steps"] == 2
    assert "noop_rate" in res["history"][0]
    assert len(res["val_curve"]) == 3  # step 0, step 1, step 2
    assert "best_val_step" in res


def test_hard_corpus_roundtrip_double_zero_leak_and_sample_compiles() -> None:
    def _to_tasks(clusters: Sequence[Any]) -> list[RepairTask]:
        out: list[RepairTask] = []
        for c in clusters:
            for idx, m in enumerate(c.mutations):
                buggy = _apply_mutation(c.clean_code, m)
                assert buggy is not None, f"Mutation did not match on {c.cluster_id}#{idx}"
                out.append(
                    RepairTask(
                        task_id=f"{c.cluster_id}__m{idx:02d}_{m.bug_category}",
                        split=c.split,
                        language=c.language,
                        cluster_id=c.cluster_id,
                        file_path=c.file_path,
                        bug_category=m.bug_category,
                        buggy_code=buggy,
                        fixed_code=c.clean_code,
                        compiler_diag="src/x:1:1: error: sample diag\n",
                        required_declarations=c.required_declarations,
                        test_snippet=c.test_snippet,
                        require_zero_warnings=m.require_zero_warnings,
                    )
                )
        return out

    hard_eval = _to_tasks([*HARD_RUST_EVAL_CLUSTERS, *HARD_TS_EVAL_CLUSTERS])
    hard_val = _to_tasks([*HARD_RUST_VAL_CLUSTERS, *HARD_TS_VAL_CLUSTERS])
    assert len(hard_eval) == 64
    assert sum(1 for t in hard_eval if t.language == "rust") == 32
    assert sum(1 for t in hard_eval if t.language == "typescript") == 32
    assert len(hard_val) == 32

    existing_eval = _to_tasks([*RUST_EVAL_CLUSTERS, *TS_EVAL_CLUSTERS])
    existing_train = _to_tasks([*RUST_TRAIN_CLUSTERS, *TS_TRAIN_CLUSTERS])

    # Generate a sample of Hard Train clusters with forbidden identifiers.
    from blt_rust_ts.repair.hard_corpus import _collect_all_identifiers

    forb = _collect_all_identifiers([*existing_eval, *hard_eval, *hard_val])
    for t in existing_train:
        forb.add(t.cluster_id)
    tr_rs = generate_hard_rust_train_clusters(10, seed=7101, forbidden_symbols=forb)
    tr_ts = generate_hard_ts_train_clusters(9, seed=7201, forbidden_symbols=forb)
    hard_train = _to_tasks([*tr_rs, *tr_ts])

    # 1. 100% lossless Hunk roundtrip & byte budget check across all splits.
    for split_name, items in (("eval", hard_eval), ("val", hard_val), ("train", hard_train)):
        rt = verify_hunk_roundtrip_all(items)
        assert rt["all_passed"], f"{split_name} roundtrip failed: {rt}"
        max_b = max(len(t.sample_bytes(add_bos_eos=True, repair_format="hunk")) for t in items)
        assert max_b <= 960, f"{split_name} sample too large: {max_b}B"

    # 2. Strict double zero-leak check across ALL pairs.
    leak = audit_double_zero_leak(
        hard_train=hard_train,
        hard_val=hard_val,
        hard_eval=hard_eval,
        existing_eval=existing_eval,
        existing_train=existing_train,
    )
    assert leak["zero_leak_passed"], leak

    # 3. Real compiler + hidden behavioral test verification on representative hard clusters
    # (Rust lifetime/match + TS async/Promise & discriminated union; light local CPU load).
    sample_clusters = [
        HARD_RUST_EVAL_CLUSTERS[1],  # lifetime_spec
        HARD_RUST_EVAL_CLUSTERS[3],  # match_exhaustive
        HARD_TS_EVAL_CLUSTERS[0],    # discriminated_union
        HARD_TS_EVAL_CLUSTERS[1],    # async/Promise + node async IIFE test
    ]
    for cluster in sample_clusters:
        tasks_c, warns_c = _synthesize_single_cluster(
            cluster,
            max_sample_bytes=1020,
            verify_tests=True,
            num_procedural_variants=0,
            repair_format="hunk",
            seed=42,
        )
        assert not warns_c, f"Real compiler check failed for {cluster.cluster_id}: {warns_c}"
        assert len(tasks_c) == len(cluster.mutations)
