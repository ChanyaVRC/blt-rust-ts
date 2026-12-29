"""TDD tests for Phase 7B timeout/flake fix, Case B anchor hints, and unique-only offset resolution."""

from __future__ import annotations

import inspect
import threading
import time
from pathlib import Path
from typing import Sequence

from blt_rust_ts.eval.verifier import CommandResult
from blt_rust_ts.repair.eval_harness import evaluate_repair_tasks, evaluate_repair_tasks_two_turn
from blt_rust_ts.repair.protocol import RepairTask
from blt_rust_ts.repair.verifier import (
    DEFAULT_EXEC_TIMEOUT,
    run_behavioral_test,
    verify_hunk_repair_candidate,
    verify_hunk_turn2_batch,
    verify_hunk_turn2_candidate,
    verify_repair_batch,
    verify_repair_candidate,
)
from blt_rust_ts.rft import Turn2CollectConfig


def _ts_task(idx: int) -> RepairTask:
    return RepairTask(
        task_id=f"ts_{idx}",
        split="eval",
        language="typescript",
        cluster_id=f"c_ts_{idx}",
        file_path=f"src/mod_{idx}.ts",
        bug_category="ts_type",
        buggy_code="export function add(a: number, b: number): number {\n  return a;\n}\n",
        fixed_code="export function add(a: number, b: number): number {\n  return a + b;\n}\n",
        compiler_diag="src/mod.ts(2,10): error TS2322: bad\n",
        required_declarations=("export function add(",),
        test_snippet="if (add(2, 3) !== 5) { throw new Error('fail'); }\n",
    )


def test_default_exec_timeout_is_15s_across_verifier_eval_and_rft() -> None:
    assert DEFAULT_EXEC_TIMEOUT == 15.0
    for fn in (
        run_behavioral_test,
        verify_repair_candidate,
        verify_hunk_turn2_candidate,
        verify_hunk_repair_candidate,
        verify_hunk_turn2_batch,
        verify_repair_batch,
        evaluate_repair_tasks,
        evaluate_repair_tasks_two_turn,
    ):
        sig = inspect.signature(fn)
        assert "exec_timeout" in sig.parameters, f"{fn.__name__} missing exec_timeout"
        assert sig.parameters["exec_timeout"].default == 15.0, (
            f"{fn.__name__} exec_timeout default={sig.parameters['exec_timeout'].default}"
        )
    assert Turn2CollectConfig().exec_timeout == 15.0


def test_verify_batch_passes_15s_exec_timeout_and_caps_ts_concurrency() -> None:
    lock = threading.Lock()
    active_ts = 0
    max_active_ts = 0
    seen_exec_timeouts: list[float] = []

    def _fake_ts_runner(cmd: Sequence[str], cwd: Path | None, timeout: float) -> CommandResult:
        nonlocal active_ts, max_active_ts
        cmd_tuple = tuple(str(c) for c in cmd)
        # Detect node execution vs tsc compile
        if cmd_tuple and Path(cmd_tuple[0]).name.lower().startswith("node"):
            with lock:
                seen_exec_timeouts.append(timeout)
                active_ts += 1
                if active_ts > max_active_ts:
                    max_active_ts = active_ts
            time.sleep(0.03)
            with lock:
                active_ts -= 1
            return CommandResult(command=cmd_tuple, returncode=0, stdout="", stderr="")

        # tsc compilation (create fake js if --outDir is passed)
        if "--outDir" in cmd_tuple:
            out_idx = cmd_tuple.index("--outDir") + 1
            out_dir = Path(cmd_tuple[out_idx])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "test_unit.js").write_text("console.log('ok');\n", encoding="utf-8")
        return CommandResult(command=cmd_tuple, returncode=0, stdout="", stderr="")

    tasks = [_ts_task(i) for i in range(12)]
    patches = ["@L02 s\n-return a;\n+return a + b;\n"] * len(tasks)
    vers = verify_repair_batch(
        tasks,
        patches,
        repair_format="hunk",
        run_tests=True,
        max_workers=12,
        ts_max_workers=3,
        runner=_fake_ts_runner,
    )
    assert all(v.passed for v in vers)
    assert len(seen_exec_timeouts) == 12
    assert all(t == 15.0 for t in seen_exec_timeouts)
    assert max_active_ts <= 3, f"Expected TS concurrency <= 3, saw {max_active_ts}"


def test_unique_offset_resolution_accepts_unique_nearby_and_rejects_ambiguous_or_far() -> None:
    from blt_rust_ts.repair.hunk import apply_hunk_patch

    code = (
        "pub fn compute(n: i32) -> i32 {\n"
        "    let base_val = n * 2;\n"
        "    let mut sum = 0;\n"
        "    let dup = 1;\n"
        "    sum += base_val + dup;\n"
        "    let dup_two = dup;\n"
        "    let far_target = 99;\n"
        "    sum + dup_two + far_target\n"
        "}\n"
    )
    # 1. Exact span unique in whole file, off by +2 lines (L04 instead of L02):
    #    - strict mode MUST reject with span_not_found(L4)
    #    - allow_unique_offset=True MUST resolve to L02 and report unique_offset_resolutions == 1
    patch_ok = "@L04 s\n-let base_val = n * 2;\n+let base_val = n * 3;\n"
    strict_res = apply_hunk_patch(code, patch_ok)
    assert not strict_res.ok
    assert strict_res.error == "span_not_found(L4)"

    safe_res = apply_hunk_patch(code, patch_ok, allow_unique_offset=True, max_line_offset=3)
    assert safe_res.ok, f"Expected safe unique resolution, got {safe_res.error}"
    assert safe_res.unique_offset_resolutions == 1
    assert "    let base_val = n * 3;\n" in safe_res.patched_code

    # 2. Ambiguous span appearing on multiple lines (`dup` appears on L04, L05, L06, L08): MUST REJECT!
    patch_ambig = "@L02 s\n-dup\n+dup_x\n"
    ambig_res = apply_hunk_patch(code, patch_ambig, allow_unique_offset=True, max_line_offset=3)
    assert not ambig_res.ok
    assert ambig_res.error == "span_not_found(L2)"

    # 3. Unique span but beyond max_line_offset=3 (`far_target` is at L07, requested at L02 -> delta=5): MUST REJECT!
    patch_far = "@L02 s\n-far_target = 99;\n+far_target = 42;\n"
    far_res = apply_hunk_patch(code, patch_far, allow_unique_offset=True, max_line_offset=3)
    assert not far_res.ok
    assert far_res.error == "span_not_found(L2)"

    # 4. Short trivial span (<3 non-ws chars, e.g. `99`) even if unique: MUST REJECT!
    patch_short = "@L06 s\n-99\n+42\n"
    short_res = apply_hunk_patch(code, patch_short, allow_unique_offset=True, max_line_offset=3)
    assert not short_res.ok
    assert short_res.error == "span_not_found(L6)"

    # 5. Collision with range op (`@L02 d` deletes L02 while `@L04 s` tries to relocate to L02): MUST REJECT!
    patch_collide = "@L02 d\n@L04 s\n-let base_val = n * 2;\n+let base_val = n * 3;\n"
    collide_res = apply_hunk_patch(code, patch_collide, allow_unique_offset=True, max_line_offset=3)
    assert not collide_res.ok
    assert collide_res.error == "span_not_found(L4)"

