"""TDD tests for Phase 7 RFT Round 3 + 2-turn <|diag|> trajectory collection and SFT selection."""

from __future__ import annotations

from blt_rust_ts.repair.hunk import apply_hunk_patch, extract_minimal_hunk_patch
from blt_rust_ts.repair.protocol import RepairTask
from blt_rust_ts.repair.rft_corpus import audit_triple_zero_leak
from blt_rust_ts.repair.verifier import RepairVerification
from blt_rust_ts.rft import (
    build_phase7_joint_tasks,
    build_turn2_training_tasks_from_failures,
    should_accept_phase7_checkpoint,
)


def _sample_task(
    task_id: str,
    cluster_id: str,
    *,
    lang: str = "rust",
    buggy: str | None = None,
    fixed: str | None = None,
) -> RepairTask:
    if lang == "rust":
        b = buggy or (
            "pub fn sum_even(xs: &[i32]) -> i32 {\n"
            "    let total = 0;\n"
            "    for &x in xs {\n"
            "        total += x;\n"
            "    }\n"
            "    total;\n"
            "}\n"
        )
        f = fixed or (
            "pub fn sum_even(xs: &[i32]) -> i32 {\n"
            "    let mut total = 0;\n"
            "    for &x in xs {\n"
            "        total += x;\n"
            "    }\n"
            "    total\n"
            "}\n"
        )
        diag = "src/sum.rs:4:9: error: [E0384] cannot assign twice to immutable variable `total`\n"
        fp = f"src/train/{cluster_id}.rs"
        decls = ("pub fn sum_even(",)
    else:
        b = buggy or (
            "export function doubleVal(x: number | null): number {\n"
            "  return x * 2;\n"
            "}\n"
        )
        f = fixed or (
            "export function doubleVal(x: number | null): number {\n"
            "  return (x ?? 0) * 2;\n"
            "}\n"
        )
        diag = "src/double.ts:2:10: error: [TS18047] 'x' is possibly 'null'.\n"
        fp = f"src/train/{cluster_id}.ts"
        decls = ("export function doubleVal(",)

    return RepairTask(
        task_id=task_id,
        split="train",
        language=lang,
        cluster_id=cluster_id,
        file_path=fp,
        bug_category="multi_hunk_2",
        buggy_code=b,
        fixed_code=f,
        compiler_diag=diag,
        required_declarations=decls,
        test_snippet="",
    )


def _ver(
    task: RepairTask,
    *,
    passed: bool,
    compile_ok: bool,
    patch_applied: bool,
    patched_code: str = "",
    patch_error: str = "",
    is_cheat: bool = False,
    cheat_reasons: tuple[str, ...] = (),
    reward: float = -0.25,
    min_diff: float = 0.90,
    norm_diag: str = "",
) -> RepairVerification:
    return RepairVerification(
        task_id=task.task_id,
        language=task.language,
        passed=passed,
        compile_ok=compile_ok,
        tests_ok=passed,
        warnings_clean=passed,
        is_cheat=is_cheat,
        cheat_reasons=cheat_reasons,
        reward=reward,
        error_count=0 if compile_ok else 1,
        warning_count=0,
        similarity_to_buggy=0.92,
        minimal_diff_score=min_diff,
        edit_distance_ratio=0.08,
        exact_match_reference=False,
        normalized_diag=norm_diag,
        patch_applied=patch_applied,
        patch_error=patch_error,
        patched_code=patched_code,
    )


def test_build_turn2_training_tasks_case_a_and_case_b_zero_cheat_roundtrip() -> None:
    t_a = _sample_task("rs_a", "c_a", lang="rust")
    t_b = _sample_task("ts_b", "c_b", lang="typescript")
    code_v1_a = t_a.buggy_code.replace("let total = 0;", "let mut total = 0;")

    # Turn 1 compile-only outcomes: t_a -> Case A compile_fail, t_b -> Case B noop_span
    v1_a = _ver(
        t_a,
        passed=False,
        compile_ok=False,
        patch_applied=True,
        patched_code=code_v1_a,
        norm_diag="src/train/c_a.rs:1:32: error: [E0308] mismatched types: expected `i32`, found `()`\n",
    )
    v1_b = _ver(
        t_b,
        passed=False,
        compile_ok=False,
        patch_applied=False,
        patch_error="noop_span(L2)",
        norm_diag="PATCH_APPLY_FAILED: noop_span(L2)\n",
    )

    # Suppose Turn 2 rollout passed cleanly for t_a (0-cheat), and cheated for t_b (must be rejected -> Gold fallback)
    t2_rollout_vers = [
        [
            _ver(
                t_a,
                passed=True,
                compile_ok=True,
                patch_applied=True,
                patched_code=t_a.fixed_code,
                reward=0.95,
                min_diff=0.94,
            )
        ],
        [
            _ver(
                t_b,
                passed=False,
                compile_ok=True,
                patch_applied=True,
                patched_code="export function doubleVal(x: any): number { return x * 2; }\n",
                is_cheat=True,
                cheat_reasons=("added_ts_any_annotation",),
                reward=-1.25,
            )
        ],
    ]

    res = build_turn2_training_tasks_from_failures(
        [t_a, t_b],
        [v1_a, v1_b],
        turn2_verifications_per_task=t2_rollout_vers,
        min_diff_threshold=0.85,
        max_prompt_bytes=880,
        max_sample_bytes=1020,
    )
    self_t2 = res["self_turn2_tasks"]
    gold_t2 = res["gold_turn2_tasks"]

    # t_a gets accepted as a self Turn 2 task (base_code == code_v1_a -> fixed_code)
    assert len(self_t2) == 1
    assert self_t2[0].buggy_code == code_v1_a
    assert self_t2[0].fixed_code == t_a.fixed_code
    assert "[turn2: compile_fail]" in self_t2[0].compiler_diag
    assert self_t2[0].metadata["turn"] == 2
    assert self_t2[0].metadata["turn2_case"] == "compile_fail"

    # t_b's cheat rollout was rejected -> falls back to deterministic Gold Turn 2 task on original_code
    assert len(gold_t2) == 1
    assert gold_t2[0].buggy_code == t_b.buggy_code
    assert gold_t2[0].fixed_code == t_b.fixed_code
    assert "[apply_error: noop_span(L2); target_lines:" in gold_t2[0].compiler_diag
    assert res["stats"]["turn2_cheat_rejected"] == 1

    # Every generated Turn 2 task must 100% roundtrip Hunk diff and fit <= 1020B.
    for task in [*self_t2, *gold_t2]:
        patch = extract_minimal_hunk_patch(task.buggy_code, task.fixed_code)
        rt = apply_hunk_patch(task.buggy_code, patch)
        assert rt.ok and rt.patched_code == task.fixed_code
        assert len(task.sample_bytes(add_bos_eos=True, repair_format="hunk")) <= 1020


def test_build_phase7_joint_tasks_preserves_triple_zero_leak_and_ratios() -> None:
    t1_self = [_sample_task(f"rs_s{i}", f"c_s{i}", lang="rust") for i in range(4)]
    t1_gold = [_sample_task(f"ts_g{i}", f"c_g{i}", lang="typescript") for i in range(2)]
    t2_self = [_sample_task(f"rs_t2s{i}", f"c_t2s{i}", lang="rust") for i in range(2)]
    t2_gold = [_sample_task(f"ts_t2g{i}", f"c_t2g{i}", lang="typescript") for i in range(2)]
    eval_rs = _sample_task(
        "eval_0",
        "c_eval_0",
        lang="rust",
        buggy="pub fn unique_eval_fn(v: i32) -> i32 { let k = v; k += 1; k }\n",
        fixed="pub fn unique_eval_fn(v: i32) -> i32 { let mut k = v; k += 1; k }\n",
    )

    mixed, stats = build_phase7_joint_tasks(
        turn1_self_tasks=t1_self,
        turn1_unsolved_gold_tasks=t1_gold,
        turn2_self_tasks=t2_self,
        turn2_gold_tasks=t2_gold,
        turn1_self_weight=2,
        turn1_gold_weight=1,
        turn2_self_weight=2,
        turn2_gold_weight=1,
        seed=42,
    )
    assert stats["total_mixed"] == len(mixed) == (4 * 2 + 2 * 1 + 2 * 2 + 2 * 1)
    assert stats["turn2_total_copies"] == 6
    assert stats["turn1_total_copies"] == 10

    leak = audit_triple_zero_leak(
        rft_train=mixed,
        existing_eval=[eval_rs],
        hard_eval=[],
        hard_val=[],
    )
    assert leak["zero_leak_passed"]


def test_should_accept_phase7_checkpoint_enforces_zero_cheat_both_turns_and_bpb() -> None:
    # Any cheat on Turn 1 or Turn 2 -> strictly rejected.
    assert not should_accept_phase7_checkpoint(
        turn2_pass_at_1=0.70,
        turn1_pass_at_1=0.60,
        comp_bpb=0.25,
        mean_reward=0.40,
        turn1_cheat_count=1,
        turn2_cheat_count=0,
        best_turn2_pass_at_1=0.40,
        best_turn1_pass_at_1=0.35,
        best_comp_bpb=0.28,
        best_mean_reward=0.20,
        init_comp_bpb=0.28,
    )
    assert not should_accept_phase7_checkpoint(
        turn2_pass_at_1=0.70,
        turn1_pass_at_1=0.60,
        comp_bpb=0.25,
        mean_reward=0.40,
        turn1_cheat_count=0,
        turn2_cheat_count=1,
        best_turn2_pass_at_1=0.40,
        best_turn1_pass_at_1=0.35,
        best_comp_bpb=0.28,
        best_mean_reward=0.20,
        init_comp_bpb=0.28,
    )
    # BPB drift > max_bpb_degradation -> rejected.
    assert not should_accept_phase7_checkpoint(
        turn2_pass_at_1=0.70,
        turn1_pass_at_1=0.60,
        comp_bpb=0.31,
        mean_reward=0.40,
        turn1_cheat_count=0,
        turn2_cheat_count=0,
        best_turn2_pass_at_1=0.40,
        best_turn1_pass_at_1=0.35,
        best_comp_bpb=0.28,
        best_mean_reward=0.20,
        init_comp_bpb=0.28,
        max_bpb_degradation=0.015,
    )
    # Higher 2-turn pass@1 with 0-cheat and clean BPB -> accepted.
    assert should_accept_phase7_checkpoint(
        turn2_pass_at_1=0.5625,
        turn1_pass_at_1=0.4375,
        comp_bpb=0.285,
        mean_reward=0.30,
        turn1_cheat_count=0,
        turn2_cheat_count=0,
        best_turn2_pass_at_1=0.50,
        best_turn1_pass_at_1=0.4375,
        best_comp_bpb=0.283,
        best_mean_reward=0.28,
        init_comp_bpb=0.283,
        max_bpb_degradation=0.015,
    )
    # Tied 2-turn pass@1 -> breaks tie by higher Turn 1 pass@1!
    assert should_accept_phase7_checkpoint(
        turn2_pass_at_1=0.5625,
        turn1_pass_at_1=0.46875,
        comp_bpb=0.285,
        mean_reward=0.30,
        turn1_cheat_count=0,
        turn2_cheat_count=0,
        best_turn2_pass_at_1=0.5625,
        best_turn1_pass_at_1=0.4375,
        best_comp_bpb=0.283,
        best_mean_reward=0.32,
        init_comp_bpb=0.283,
        max_bpb_degradation=0.015,
    )
