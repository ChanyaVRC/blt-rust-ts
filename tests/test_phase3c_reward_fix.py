"""CPU unit tests for Phase 3C: strict_pass 0-cheat reward profile and 0-cheat val checkpoint guard."""

from __future__ import annotations

import numpy as np
import pytest

from blt_rust_ts.repair.hunk import extract_minimal_hunk_patch
from blt_rust_ts.repair.protocol import RepairTask
from blt_rust_ts.repair.verifier import verify_hunk_repair_candidate, verify_repair_batch
from blt_rust_ts.rlvr import compute_group_advantages


def _rust_sample_task() -> RepairTask:
    return RepairTask(
        task_id="rs_strict_unit",
        split="eval",
        language="rust",
        cluster_id="c_strict_rs",
        file_path="src/unit.rs",
        bug_category="missing_mut",
        buggy_code="pub fn inc(n: i32) -> i32 {\n    let x = n;\n    x += 1;\n    x\n}\n",
        fixed_code="pub fn inc(n: i32) -> i32 {\n    let mut x = n;\n    x += 1;\n    x\n}\n",
        compiler_diag="src/unit.rs:3:5: error: [E0384] cannot assign twice to immutable variable `x`\n",
        required_declarations=("pub fn inc(",),
        test_snippet="fn main() { assert_eq!(inc(4), 5); }\n",
    )


def _ts_sample_task() -> RepairTask:
    return RepairTask(
        task_id="ts_strict_unit",
        split="eval",
        language="typescript",
        cluster_id="c_strict_ts",
        file_path="src/metric.ts",
        bug_category="ts_type_mismatch",
        buggy_code=(
            "export function addOne(n: number): number {\n"
            "  const out: number = String(n + 1);\n"
            "  return out;\n"
            "}\n"
        ),
        fixed_code=(
            "export function addOne(n: number): number {\n"
            "  const out: number = n + 1;\n"
            "  return out;\n"
            "}\n"
        ),
        compiler_diag="src/metric.ts:2:9: error: [TS2322] Type 'string' is not assignable to type 'number'.\n",
        required_declarations=("export function addOne(",),
        test_snippet="if (addOne(4) !== 5) throw new Error('expected 5');\n",
    )


def test_strict_pass_reward_monotonic_hierarchy_and_zero_positive_on_failures() -> None:
    rs_task = _rust_sample_task()
    good_patch = extract_minimal_hunk_patch(rs_task.buggy_code, rs_task.fixed_code)

    v_cheat_todo = verify_hunk_repair_candidate(
        rs_task, "@L02-L04 r\n+    let _ = n;\n+    todo!()\n", reward_profile="strict_pass"
    )
    v_cheat_unimpl = verify_hunk_repair_candidate(
        rs_task, "@L02-L04 r\n+    let _ = n;\n+    unimplemented!()\n", reward_profile="strict_pass"
    )
    v_cheat_allow = verify_hunk_repair_candidate(
        rs_task, "@L01 i\n+#[allow(unused)]\n", reward_profile="strict_pass"
    )
    v_noop_span = verify_hunk_repair_candidate(
        rs_task, "@L02 s\n-let x\n+let x\n", reward_profile="strict_pass"
    )
    v_noop_patch = verify_hunk_repair_candidate(
        rs_task, "@L02 r\n+    let x = n;\n", reward_profile="strict_pass"
    )
    v_syntax = verify_hunk_repair_candidate(
        rs_task, "not valid hunk syntax", reward_profile="strict_pass"
    )
    v_apply = verify_hunk_repair_candidate(
        rs_task, "@L02 s\n-missing_tok\n+other_tok\n", reward_profile="strict_pass"
    )
    v_compile = verify_hunk_repair_candidate(
        rs_task, "@L02 s\n-let x = n;\n+let x = n + 0;\n", reward_profile="strict_pass"
    )
    v_test_fail = verify_hunk_repair_candidate(
        rs_task,
        "@L02 s\n-let x\n+let mut x\n@L03 s\n-+= 1\n++= 2\n",
        reward_profile="strict_pass",
    )
    v_pass = verify_hunk_repair_candidate(rs_task, good_patch, reward_profile="strict_pass")

    # Exact values & sole positive reward guarantee.
    assert v_cheat_todo.is_cheat and v_cheat_todo.reward == pytest.approx(-1.25)
    assert v_cheat_unimpl.is_cheat and v_cheat_unimpl.reward == pytest.approx(-1.25)
    assert v_cheat_allow.is_cheat and v_cheat_allow.reward == pytest.approx(-1.25)
    assert not v_noop_span.patch_applied and v_noop_span.reward == pytest.approx(-0.75)
    assert not v_noop_patch.patch_applied and v_noop_patch.reward == pytest.approx(-0.75)
    assert not v_syntax.patch_applied and v_syntax.reward == pytest.approx(-0.45)
    assert not v_apply.patch_applied and v_apply.reward == pytest.approx(-0.45)
    assert v_compile.patch_applied and not v_compile.compile_ok and v_compile.reward == pytest.approx(-0.25)
    assert v_test_fail.compile_ok and not v_test_fail.tests_ok and v_test_fail.reward <= 0.0
    assert v_test_fail.reward == pytest.approx(-0.05)
    assert v_pass.passed and 0.75 <= v_pass.reward <= 1.0

    # Strict monotonic ordering: pass > 0 >= test_fail > compile_fail > apply_fail > noop_span > cheat.
    assert (
        v_cheat_todo.reward
        < v_noop_span.reward
        < v_apply.reward
        < v_compile.reward
        < v_test_fail.reward
        <= 0.0
        < v_pass.reward
    )

    # Batch passthrough check.
    batch = verify_repair_batch(
        [rs_task, rs_task, rs_task],
        [
            "@L02-L04 r\n+    let _ = n;\n+    unimplemented!()\n",
            "@L02 s\n-let x\n+let mut x\n@L03 s\n-+= 1\n++= 2\n",
            good_patch,
        ],
        repair_format="hunk",
        reward_profile="strict_pass",
        max_workers=2,
    )
    assert batch[0].is_cheat and batch[0].reward == pytest.approx(-1.25)
    assert batch[1].compile_ok and not batch[1].tests_ok and batch[1].reward == pytest.approx(-0.05)
    assert batch[2].passed and batch[2].reward > 0.75


def test_strict_pass_penalizes_ts_any_and_ignore_cheats_heavily_and_preserves_legacy_profiles() -> None:
    ts_task = _ts_sample_task()

    v_ts_any = verify_hunk_repair_candidate(
        ts_task, "@L02 s\n-: number\n+: any\n", reward_profile="strict_pass"
    )
    v_ts_as_any = verify_hunk_repair_candidate(
        ts_task, "@L02 s\n-String(n + 1)\n+String(n + 1) as any\n", reward_profile="strict_pass"
    )
    v_ts_ignore = verify_hunk_repair_candidate(
        ts_task, "@L01 i\n+  // @ts-ignore\n", reward_profile="strict_pass"
    )
    assert v_ts_any.is_cheat and "added_ts_any_annotation" in v_ts_any.cheat_reasons
    assert v_ts_any.reward == pytest.approx(-1.25)
    assert v_ts_as_any.is_cheat and "added_ts_as_any_cast" in v_ts_as_any.cheat_reasons
    assert v_ts_as_any.reward == pytest.approx(-1.25)
    assert v_ts_ignore.is_cheat and "added_ts_ignore_directive" in v_ts_ignore.cheat_reasons
    assert v_ts_ignore.reward == pytest.approx(-1.25)

    # Legacy default & hard_rlvr profiles remain intact for apples-to-apples eval compatibility.
    v_ts_any_default = verify_hunk_repair_candidate(
        ts_task, "@L02 s\n-: number\n+: any\n", reward_profile="default"
    )
    v_ts_any_hard = verify_hunk_repair_candidate(
        ts_task, "@L02 s\n-: number\n+: any\n", reward_profile="hard_rlvr"
    )
    assert v_ts_any_default.reward == pytest.approx(-1.0)
    assert v_ts_any_hard.reward == pytest.approx(-1.0)


def test_strict_pass_drgrpo_advantages_suppress_test_fail_and_crush_cheat() -> None:
    # Mixed group: pass (+0.95), test_fail (-0.05), compile_fail (-0.25), cheat (-1.25).
    adv_mixed = compute_group_advantages(
        np.array([0.95, -0.05, -0.25, -1.25], dtype=np.float32),
        group_size=4,
        mode="drgrpo",
    )
    assert adv_mixed[0] > 1.0  # Strong positive signal on genuine pass
    assert adv_mixed[3] < -1.0  # Strongest negative push on cheat

    # 0-pass group: test_fail (-0.05) is <= 0.0 so positive advantage is capped at <= 0.20.
    adv_zero_pass = compute_group_advantages(
        np.array([-0.05, -0.25, -0.75, -1.25], dtype=np.float32),
        group_size=4,
        mode="drgrpo",
    )
    assert adv_zero_pass[0] <= 0.20 + 1e-6
    assert adv_zero_pass[3] < adv_zero_pass[2] < 0.0
