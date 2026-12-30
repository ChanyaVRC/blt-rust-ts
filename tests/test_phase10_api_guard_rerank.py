"""Phase 10 Stage 1 unit tests: public API guard, anti-stub quality scorer, and adaptive Best-of-K reranker."""

from __future__ import annotations

from pathlib import Path

from blt_rust_ts.eval.verifier import CommandResult
from blt_rust_ts.repair.api_guard import (
    assess_quality,
    candidate_temperature,
    check_public_api_preserved,
    compute_rerank_score,
    extract_public_signatures,
    format_api_guard_feedback,
    format_quality_guard_feedback,
    is_clean_pass,
    quality_tier,
)
from blt_rust_ts.repair.local_engine import (
    GeneratedCandidate,
    repair_file,
    select_best_candidate,
    verify_file_candidate,
)
from blt_rust_ts.repair.protocol import build_turn2_guard_prompt


def _always_ok_runner(cmd: list[str], cwd: Path, timeout: float) -> CommandResult:
    return CommandResult(command=tuple(cmd), returncode=0, stdout="", stderr="")


def test_extract_and_check_rust_and_ts_public_signatures() -> None:
    rs_orig = (
        "// pub fn ignored() -> i32 {}\n"
        "pub const LIMIT: usize = 10;\n"
        "pub fn first_positive(nums: &[i32]) -> i32 {\n"
        "    nums.iter().copied().find(|&x| x > 0)\n"
        "}\n"
    )
    sigs = extract_public_signatures("rust", rs_orig)
    assert [(s.kind, s.name) for s in sigs] == [("const", "LIMIT"), ("fn", "first_positive")]
    assert sigs[0].header == "pub const LIMIT: usize"

    rs_bad = rs_orig.replace("-> i32 {", "-> Option<i32> {")
    rs_good = rs_orig.replace("find(|&x| x > 0)", "find(|&x| x > 0).unwrap_or(0)")
    rep_bad = check_public_api_preserved("rust", rs_orig, rs_bad)
    assert not rep_bad.api_preserved
    assert "preserve public signature `pub fn first_positive" in format_api_guard_feedback(rep_bad)
    assert check_public_api_preserved("rust", rs_orig, rs_good).api_preserved

    ts_orig = (
        "export interface ScoreEntry { player: string; points?: number; }\n"
        "export async function pickIds<T extends { readonly id: string }>(\n"
        "  rows: readonly T[],\n"
        "  fn: (v: T) => string,\n"
        "): Promise<string[]> {\n"
        "  return rows.map(fn);\n"
        "}\n"
    )
    ts_sigs = extract_public_signatures("typescript", ts_orig)
    assert [(s.kind, s.name) for s in ts_sigs] == [("interface", "ScoreEntry"), ("function", "pickIds")]
    assert "Promise<string[]>" in ts_sigs[1].header
    assert not check_public_api_preserved("typescript", ts_orig, ts_orig.replace("Promise<string[]>", "Promise<number[]>")).api_preserved


def test_anti_stub_quality_scoring_and_no_false_positives() -> None:
    ts_orig = "export function formatUserLabel(name: string | null): string {\n  return name.trim().toUpperCase();\n}\n"
    ts_stub = (
        "export function formatUserLabel(name: string | null): string {\n"
        "  if (name === null) {\n"
        "    return 'null';\n"
        "  }\n"
        "  return name.trim().toUpperCase();\n"
        "}\n"
    )
    ts_clean = "export function formatUserLabel(name: string | null): string {\n  return (name ?? '').trim().toUpperCase();\n}\n"

    q_stub = assess_quality("typescript", ts_orig, ts_stub)
    assert q_stub.has_unnatural_stub
    assert q_stub.stub_reasons == ("added_null_string_literal",)
    assert q_stub.idiomatic_bonus == 0.0
    assert "added_null_string_literal" in format_quality_guard_feedback(q_stub)

    q_clean = assess_quality("typescript", ts_orig, ts_clean)
    assert not q_clean.has_unnatural_stub
    assert q_clean.idiomatic_bonus > 0.0

    # Pre-existing "null" literal or "nullable" must NOT trigger false positive.
    orig_existing = 'export function f(s: string | null): string { const x = "nullable"; const y = "null"; return s.trim() + x + y; }\n'
    fixed_existing = orig_existing.replace("s.trim()", "(s ?? '').trim()")
    assert not assess_quality("typescript", orig_existing, fixed_existing).has_unnatural_stub


def test_reranker_tiers_and_strict_vs_prefer_modes() -> None:
    rs_orig = "pub fn first_positive(nums: &[i32]) -> i32 {\n    nums.iter().copied().find(|&x| x > 0)\n}\n"
    c_mut = verify_file_candidate(
        "rust",
        "find_first_positive.rs",
        rs_orig,
        GeneratedCandidate(0, 0.0, 42, "@L01 s\n-> i32\n+> Option<i32>\n", True, 29),
        required_declarations=("fn first_positive",),
        api_guard="prefer",
        runner=_always_ok_runner,
    )
    c_body = verify_file_candidate(
        "rust",
        "find_first_positive.rs",
        rs_orig,
        GeneratedCandidate(1, 0.35, 43, "@L02 s\n-find(|&x| x > 0)\n+find(|&x| x > 0).unwrap_or(0)\n", True, 52),
        required_declarations=("fn first_positive",),
        api_guard="prefer",
        runner=_always_ok_runner,
    )
    assert not c_mut.api_preserved
    assert c_body.api_preserved
    best = select_best_candidate([c_mut, c_body], api_guard="prefer")
    assert best is not None and best.index == 1

    # Strict rejects API mutation outright
    c_strict = verify_file_candidate(
        "rust",
        "find_first_positive.rs",
        rs_orig,
        GeneratedCandidate(0, 0.0, 42, "@L01 s\n-> i32\n+> Option<i32>\n", True, 29),
        required_declarations=("fn first_positive",),
        api_guard="strict",
        runner=_always_ok_runner,
    )
    assert not c_strict.passed
    assert select_best_candidate([c_strict], api_guard="strict") is None

    # Temperature schedule & clean-pass helpers
    assert candidate_temperature(0, 0.65) == 0.0
    assert abs(candidate_temperature(1, 0.65) - 0.35) < 1e-6
    assert abs(candidate_temperature(2, 0.65) - 0.55) < 1e-6
    assert abs(candidate_temperature(3, 0.65) - 0.75) < 1e-6
    assert quality_tier(True, False, "prefer") == 3
    assert quality_tier(True, True, "prefer") == 2
    assert quality_tier(False, False, "prefer") == 1
    assert quality_tier(False, False, "strict") is None
    assert is_clean_pass(True, False, True, False, "prefer")
    assert not is_clean_pass(True, False, False, False, "prefer")
    assert compute_rerank_score(0.85, 0.02, -0.2) > compute_rerank_score(0.85, 0.0, -1.0)


def test_turn2_api_guard_feedback_triggers_body_repair(tmp_path: Path) -> None:
    target = tmp_path / "find_first_positive.rs"
    target.write_text(
        "pub fn first_positive(nums: &[i32]) -> i32 {\n    nums.iter().copied().find(|&x| x > 0)\n}\n",
        encoding="utf-8",
    )
    prompts_seen: list[bytes] = []

    def fake_gen(prompt: bytes, k: int, temp: float, seed: int) -> list[GeneratedCandidate]:
        prompts_seen.append(prompt)
        if len(prompts_seen) == 1:
            return [GeneratedCandidate(0, 0.0, seed, "@L01 s\n-> i32\n+> Option<i32>\n", True, 29)]
        return [
            GeneratedCandidate(
                0,
                0.0,
                seed,
                "@L02 s\n-find(|&x| x > 0)\n+find(|&x| x > 0).unwrap_or(0)\n",
                True,
                52,
            )
        ]

    # Fail on initial check, pass on any patched code
    call_n = {"n": 0}

    def runner(cmd: list[str], cwd: Path, timeout: float) -> CommandResult:
        call_n["n"] += 1
        if call_n["n"] == 1:
            return CommandResult(
                command=tuple(cmd),
                returncode=1,
                stdout="",
                stderr="find_first_positive.rs:2:5: error[E0308]: mismatched types",
            )
        return CommandResult(command=tuple(cmd), returncode=0, stdout="", stderr="")

    out = repair_file(
        target,
        generator_fn=fake_gen,
        k=1,
        turns=2,
        api_guard="prefer",
        runner=runner,
    )
    assert out.repaired
    assert out.turns_used == 2
    assert len(prompts_seen) == 2
    assert b"[api_guard: preserve public signature" in prompts_seen[1]
    assert out.selected is not None
    assert out.selected.api_preserved
    assert ".unwrap_or(0)" in out.selected.patched_code

    spec = build_turn2_guard_prompt(
        "find_first_positive.rs",
        target.read_text(encoding="utf-8"),
        "E0308\n",
        case="api_guard",
        guard_header="[api_guard: preserve public signature `pub fn first_positive(nums: &[i32]) -> i32`; fix the function body instead]",
        max_prompt_bytes=880,
    )
    assert spec.case == "api_guard"
    assert len(spec.prompt_bytes) <= 880


def test_dpo_pair_builder_prioritizes_api_mutated_and_unnatural_stub_negatives() -> None:
    from blt_rust_ts.dpo import build_preference_pairs_from_rollouts
    from blt_rust_ts.repair.protocol import RepairTask
    from blt_rust_ts.repair.verifier import RepairVerification

    rs_task = RepairTask(
        task_id="t_rs",
        split="train",
        language="rust",
        cluster_id="c_rs",
        file_path="src/x.rs",
        bug_category="rs_id",
        buggy_code="pub fn pick(xs: &[i32]) -> i32 {\n    xs.iter().copied().find(|&x| x > 0)\n}\n",
        fixed_code="pub fn pick(xs: &[i32]) -> i32 {\n    xs.iter().copied().find(|&x| x > 0).unwrap_or(0)\n}\n",
        compiler_diag="E0308\n",
    )
    ver_api_mut = RepairVerification(
        task_id="t_rs",
        language="rust",
        passed=False,
        compile_ok=True,
        tests_ok=False,
        warnings_clean=True,
        is_cheat=False,
        cheat_reasons=(),
        reward=0.15,
        error_count=0,
        warning_count=0,
        similarity_to_buggy=0.95,
        minimal_diff_score=0.88,
        edit_distance_ratio=0.05,
        exact_match_reference=False,
        normalized_diag="test_compile_failed\n",
        patch_applied=True,
        patched_code="pub fn pick(xs: &[i32]) -> Option<i32> {\n    xs.iter().copied().find(|&x| x > 0)\n}\n",
        api_preserved=False,
        api_violations=("changed(...)",),
    )
    res = build_preference_pairs_from_rollouts(
        tasks=[rs_task],
        prompt_bytes_list=[rs_task.prompt_bytes(repair_format="hunk")],
        candidates_per_task=[["@L01 s\n-> i32\n+> Option<i32>\n"]],
        verifications_per_task=[[ver_api_mut]],
        reject_api_mutated=True,
        reject_unnatural_stub=True,
    )
    assert len(res["pairs"]) == 1
    assert res["pairs"][0].failure_type == "api_mutated"
    assert res["stats"]["by_failure_type"]["api_mutated"] == 1

