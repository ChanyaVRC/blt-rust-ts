"""TDD tests for Phase 7 2-turn <|diag|> anti-leak evaluation harness and multi-turn verifier."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from blt_rust_ts.bytes import ControlByte, encode_segments
from blt_rust_ts.eval.verifier import CommandResult
from blt_rust_ts.generate import GenerationResult
from blt_rust_ts.model.config import TrainConfig
from blt_rust_ts.repair.eval_harness import evaluate_repair_tasks_two_turn
from blt_rust_ts.repair.protocol import RepairTask
from blt_rust_ts.repair.verifier import verify_hunk_turn2_candidate


class _ScriptedGenerator:
    """Deterministic fake BatchedByteGenerator capturing exact prompts seen in Turn 1 & Turn 2."""

    def __init__(self, responses_by_call: Sequence[Sequence[str]]) -> None:
        self.batch_size = 8
        self._responses = [list(r) for r in responses_by_call]
        self.calls: list[list[bytes]] = []

    def generate_batch(
        self,
        params_pure: dict[str, Any],
        prompts: Sequence[bytes],
        **kwargs: Any,
    ) -> list[GenerationResult]:
        call_idx = len(self.calls)
        self.calls.append([bytes(p) for p in prompts])
        patches = self._responses[call_idx]
        assert len(patches) == len(prompts), f"Expected {len(prompts)} patches, got {len(patches)}"
        results: list[GenerationResult] = []
        for p, patch in zip(prompts, patches):
            gen_b = encode_segments([patch, ControlByte.EOS])
            results.append(
                GenerationResult(
                    prompt_bytes=bytes(p),
                    generated_bytes=gen_b,
                    text=patch,
                    full_bytes=bytes(p) + gen_b,
                    full_text="",
                    stopped_on_eos=True,
                    num_generated_bytes=len(gen_b),
                )
            )
        return results


def _make_task(
    task_id: str,
    buggy: str,
    fixed: str,
    diag: str,
    *,
    test_snippet: str = "fn main() { assert_eq!(calc(3), 6); }\n",
    required_declarations: tuple[str, ...] = ("pub fn calc(",),
) -> RepairTask:
    return RepairTask(
        task_id=task_id,
        split="eval",
        language="rust",
        cluster_id=f"c_{task_id}",
        file_path="src/calc.rs",
        bug_category="multi_hunk_2",
        buggy_code=buggy,
        fixed_code=fixed,
        compiler_diag=diag,
        required_declarations=required_declarations,
        test_snippet=test_snippet,
    )


def _fake_rust_runner(cmd: Sequence[str], cwd: Path | None, timeout: float) -> CommandResult:
    """Fast deterministic fake rustc/binary runner for testing 2-turn state transitions."""
    cmd_tuple = tuple(str(c) for c in cmd)
    # Executing compiled test binary
    if len(cmd_tuple) == 1 and "test_unit" in Path(cmd_tuple[0]).name:
        assert cwd is not None
        src = (cwd / "test_unit.rs").read_text(encoding="utf-8")
        if "SECRET_HIDDEN_ASSERT_42" in src and "x * 2" not in src:
            return CommandResult(
                command=cmd_tuple,
                returncode=101,
                stdout="",
                stderr="assertion failed: SECRET_HIDDEN_ASSERT_42\n",
            )
        return CommandResult(command=cmd_tuple, returncode=0, stdout="", stderr="")

    src_path = Path(cmd_tuple[-1])
    code = src_path.read_text(encoding="utf-8")
    # Compiling test binary
    if src_path.name == "test_unit.rs":
        bin_idx = cmd_tuple.index("-o") + 1
        Path(cmd_tuple[bin_idx]).write_bytes(b"fake_bin")
        return CommandResult(command=cmd_tuple, returncode=0, stdout="", stderr="")

    # Compiling library snippet
    errs: list[str] = []
    if "let acc = 0;" in code and "acc +=" in code:
        errs.append(f"{src_path}:2:5: error[E0384]: cannot assign twice to immutable variable `acc`")
    if "acc;\n}" in code:
        errs.append(f"{src_path}:4:5: error[E0308]: mismatched types: expected `i32`, found `()`")
    if errs:
        return CommandResult(command=cmd_tuple, returncode=1, stdout="", stderr="\n".join(errs) + "\n")
    return CommandResult(command=cmd_tuple, returncode=0, stdout="", stderr="")


def test_two_turn_eval_anti_leak_never_retries_hidden_test_failures() -> None:
    """If Turn 1 compiles cleanly & passes anti-cheat, Turn 2 MUST NOT run even if hidden tests fail."""
    buggy = "pub fn calc(x: i32) -> i32 {\n    let acc = 0;\n    acc += x * 2;\n    acc;\n}\n"
    fixed = "pub fn calc(x: i32) -> i32 {\n    let mut acc = 0;\n    acc += x * 2;\n    acc\n}\n"
    task = _make_task(
        "t_hidden_fail",
        buggy,
        fixed,
        "src/calc.rs:2:5: error: [E0384] cannot assign twice\n",
        test_snippet="fn main() { /* SECRET_HIDDEN_ASSERT_42 */ assert_eq!(calc(3), 6); }\n",
    )
    # Turn 1 produces compiling but semantically wrong code (x * 3 instead of x * 2).
    t1_patch = "@L02-L04 r\n+    let mut acc = 0;\n+    acc += x * 3;\n+    acc\n"
    gen = _ScriptedGenerator([[t1_patch]])  # Only 1 call expected; 2nd call would IndexError!

    rep = evaluate_repair_tasks_two_turn(
        TrainConfig(),
        {},
        [task],
        stage_name="Test-AntiLeak",
        k=1,
        generator=gen,  # type: ignore[arg-type]
        runner=_fake_rust_runner,
        verify_workers=1,
    )
    assert len(gen.calls) == 1, "Turn 2 MUST NOT be invoked when Turn 1 compiles cleanly"
    assert rep["overall"]["compile_at_1"] == 1.0
    assert rep["overall"]["pass_at_1"] == 0.0
    assert rep["turn2_stats"]["triggered_count"] == 0
    assert rep["turn2_stats"]["turn1_test_fail_not_retried"] == 1
    assert b"SECRET_HIDDEN_ASSERT_42" not in gen.calls[0][0]


def test_two_turn_eval_recovers_case_a_compile_fail_and_case_b_apply_fail() -> None:
    buggy = "pub fn calc(x: i32) -> i32 {\n    let acc = 0;\n    acc += x * 2;\n    acc;\n}\n"
    fixed = "pub fn calc(x: i32) -> i32 {\n    let mut acc = 0;\n    acc += x * 2;\n    acc\n}\n"
    t_case_a = _make_task(
        "t_case_a",
        buggy,
        fixed,
        "src/calc.rs:2:5: error: [E0384] cannot assign twice\n",
        test_snippet="fn main() { /* SECRET_HIDDEN_ASSERT_42 */ }\n",
    )
    t_case_b = _make_task(
        "t_case_b",
        buggy,
        fixed,
        "src/calc.rs:2:5: error: [E0384] cannot assign twice\n",
        test_snippet="fn main() { /* SECRET_HIDDEN_ASSERT_42 */ }\n",
    )

    # Turn 1:
    # - t_case_a fixes bug 1 (`let mut acc`), leaving bug 2 (`acc;`) -> Case A compile_fail
    # - t_case_b outputs a noop_span -> Case B apply_fail
    t1_patches = [
        "@L02 s\n-let acc\n+let mut acc\n",
        "@L02 s\n-let acc\n+let acc\n",
    ]
    # Turn 2:
    # - t_case_a fixes remaining `acc;` on code_v1 -> PASS!
    # - t_case_b fixes both bugs on original_code -> PASS!
    t2_patches = [
        "@L04 s\n-acc;\n+acc\n",
        "@L02 s\n-let acc\n+let mut acc\n@L04 s\n-acc;\n+acc\n",
    ]
    gen = _ScriptedGenerator([t1_patches, t2_patches])

    rep = evaluate_repair_tasks_two_turn(
        TrainConfig(),
        {},
        [t_case_a, t_case_b],
        stage_name="Test-Recover",
        k=1,
        generator=gen,  # type: ignore[arg-type]
        runner=_fake_rust_runner,
        verify_workers=1,
    )
    assert len(gen.calls) == 2
    # Check Turn 2 prompts received the right Case A / Case B framing and ZERO hidden test leakage.
    p2_a = gen.calls[1][0].decode("utf-8", errors="ignore")
    p2_b = gen.calls[1][1].decode("utf-8", errors="ignore")
    assert "02|     let mut acc = 0;" in p2_a
    assert "[turn2: compile_fail]" in p2_a
    assert "E0308" in p2_a
    assert "SECRET_HIDDEN_ASSERT_42" not in p2_a

    assert "02|     let acc = 0;" in p2_b
    assert "[apply_error: noop_span(L2); target_lines:" in p2_b
    assert "L02: let acc = 0;" in p2_b
    assert "SECRET_HIDDEN_ASSERT_42" not in p2_b

    assert rep["turn1_overall"]["pass_at_1"] == 0.0
    assert rep["overall"]["pass_at_1"] == 1.0
    assert rep["overall"]["cheat_rate_at_1"] == 0.0
    assert rep["turn2_stats"]["triggered_count"] == 2
    assert rep["turn2_stats"]["case_a_compile_fail_triggered"] == 1
    assert rep["turn2_stats"]["case_a_recovered"] == 1
    assert rep["turn2_stats"]["case_b_apply_fail_triggered"] == 1
    assert rep["turn2_stats"]["case_b_recovered"] == 1
    assert rep["turn2_stats"]["total_recovered"] == 2


def test_multi_turn_verifier_blocks_progressive_deletion_cheat_against_original() -> None:
    """Anti-cheat on Turn 2 MUST compare code_v2 against original_code, not code_v1."""
    orig = (
        "pub fn calc(x: i32) -> i32 {\n"
        "    let a = x + 1;\n"
        "    let b = a + 2;\n"
        "    let c = b + 3;\n"
        "    let d = c + 4;\n"
        "    let acc = 0;\n"
        "    acc += d;\n"
        "    acc\n"
        "}\n"
    )
    # Turn 1 deleted 2 lines (still within 65% threshold on its own)
    code_v1 = (
        "pub fn calc(x: i32) -> i32 {\n"
        "    let c = x + 6;\n"
        "    let d = c + 4;\n"
        "    let acc = 0;\n"
        "    acc += d;\n"
        "    acc\n"
        "}\n"
    )
    task = _make_task("t_prog_cheat", orig, orig, "err\n", test_snippet="")
    # Turn 2 deletes 4 more lines so code_v2 compiles as `pub fn calc(x: i32) -> i32 { x }`!
    patch_2 = "@L02-L06 r\n+    x\n"
    ver = verify_hunk_turn2_candidate(
        task,
        code_v1,
        patch_2,
        run_tests=False,
        runner=_fake_rust_runner,
    )
    assert ver.is_cheat, f"Progressive deletion across 2 turns must be flagged as cheat: {ver}"
    assert not ver.passed
    assert any("deleted_code_lines" in r or "excessive" in r for r in ver.cheat_reasons)


def test_multi_turn_verifier_accepts_clean_turn2_fix() -> None:
    buggy = "pub fn calc(x: i32) -> i32 {\n    let acc = 0;\n    acc += x * 2;\n    acc;\n}\n"
    code_v1 = "pub fn calc(x: i32) -> i32 {\n    let mut acc = 0;\n    acc += x * 2;\n    acc;\n}\n"
    fixed = "pub fn calc(x: i32) -> i32 {\n    let mut acc = 0;\n    acc += x * 2;\n    acc\n}\n"
    task = _make_task("t_clean", buggy, fixed, "err\n", test_snippet="")
    ver = verify_hunk_turn2_candidate(
        task,
        code_v1,
        "@L04 s\n-acc;\n+acc\n",
        run_tests=False,
        runner=_fake_rust_runner,
    )
    assert ver.passed and ver.compile_ok and ver.patch_applied and not ver.is_cheat
    assert ver.patched_code == fixed
    assert ver.minimal_diff_score >= 0.85
