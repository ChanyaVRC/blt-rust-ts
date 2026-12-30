"""TDD tests for Phase 7 Python `blt-repair` --turns <N> 2-turn <|diag|> feedback support."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from blt_rust_ts.cli_repair import build_parser
from blt_rust_ts.cli_repair import main as cli_main
from blt_rust_ts.eval.verifier import CommandResult
from blt_rust_ts.repair.local_engine import GeneratedCandidate, repair_file, repair_files


def _fake_rust_runner(cmd: Sequence[str], cwd: Path | None, timeout: float) -> CommandResult:
    cmd_tuple = tuple(str(c) for c in cmd)
    src_path = Path(cmd_tuple[-1])
    code = src_path.read_text(encoding="utf-8")
    errs: list[str] = []
    if "let acc = 0;" in code and "acc +=" in code:
        errs.append(f"{src_path}:2:5: error[E0384]: cannot assign twice to immutable variable `acc`")
    if "acc;\n}" in code:
        errs.append(f"{src_path}:4:5: error[E0308]: mismatched types: expected `i32`, found `()`")
    if errs:
        return CommandResult(command=cmd_tuple, returncode=1, stdout="", stderr="\n".join(errs) + "\n")
    return CommandResult(command=cmd_tuple, returncode=0, stdout="", stderr="")


def test_cli_parser_supports_turns_flag() -> None:
    parser = build_parser()
    ns_default = parser.parse_args(["demo.rs"])
    assert ns_default.turns == 1
    assert ns_default.preset == "phase10"
    ns_two = parser.parse_args(["demo.rs", "--turns", "2", "--preset", "phase7"])
    assert ns_two.turns == 2
    assert ns_two.preset == "phase7"
    ns_7b = parser.parse_args(["demo.rs", "--turns", "2", "--preset", "phase7b"])
    assert ns_7b.turns == 2
    assert ns_7b.preset == "phase7b"


def test_repair_file_two_turn_case_a_recovers_residual_compile_error(tmp_path: Path) -> None:
    target = tmp_path / "calc.rs"
    target.write_text(
        "pub fn calc(x: i32) -> i32 {\n    let acc = 0;\n    acc += x;\n    acc;\n}\n",
        encoding="utf-8",
    )
    prompts_seen: list[bytes] = []

    def gen_fn(prompt: bytes, k: int, temp: float, seed: int) -> list[GeneratedCandidate]:
        prompts_seen.append(prompt)
        if len(prompts_seen) == 1:
            return [
                GeneratedCandidate(
                    index=0,
                    temperature=0.0,
                    seed=seed,
                    patch_text="@L02 s\n-let acc\n+let mut acc\n",
                    stopped_on_eos=True,
                    num_generated_bytes=28,
                )
            ]
        return [
            GeneratedCandidate(
                index=0,
                temperature=0.0,
                seed=seed,
                patch_text="@L04 s\n-acc;\n+acc\n",
                stopped_on_eos=True,
                num_generated_bytes=18,
            )
        ]

    outcome = repair_file(
        target,
        generator_fn=gen_fn,
        k=1,
        turns=2,
        runner=_fake_rust_runner,
        temp_base=str(tmp_path),
    )
    assert outcome.repaired and outcome.status == "repaired_dry_run"
    assert outcome.turns_used == 2
    assert len(prompts_seen) == 2
    p2_text = prompts_seen[1].decode("utf-8", errors="ignore")
    assert "02|     let mut acc = 0;" in p2_text
    assert "[turn2: compile_fail]" in p2_text
    assert outcome.selected is not None
    assert outcome.selected.turn == 2
    assert "let mut acc = 0;" in outcome.selected.patched_code
    assert "acc\n}" in outcome.selected.patched_code


def test_repair_file_two_turn_case_b_recovers_apply_error_and_stops_early_on_t1_pass(tmp_path: Path) -> None:
    target = tmp_path / "calc.rs"
    target.write_text(
        "pub fn calc(x: i32) -> i32 {\n    let acc = 0;\n    acc += x;\n    acc\n}\n",
        encoding="utf-8",
    )
    prompts_seen: list[bytes] = []

    def gen_fn(prompt: bytes, k: int, temp: float, seed: int) -> list[GeneratedCandidate]:
        prompts_seen.append(prompt)
        if len(prompts_seen) == 1:
            return [
                GeneratedCandidate(
                    index=0,
                    temperature=0.0,
                    seed=seed,
                    patch_text="@L02 s\n-let acc\n+let acc\n",
                    stopped_on_eos=True,
                    num_generated_bytes=24,
                )
            ]
        return [
            GeneratedCandidate(
                index=0,
                temperature=0.0,
                seed=seed,
                patch_text="@L02 s\n-let acc\n+let mut acc\n",
                stopped_on_eos=True,
                num_generated_bytes=28,
            )
        ]

    rc = cli_main(
        [str(target), "--turns", "2", "--json"],
        generator_fn=gen_fn,
        runner=_fake_rust_runner,
    )
    assert rc == 0
    assert len(prompts_seen) == 2
    p2_decoded = prompts_seen[1].decode("utf-8", errors="ignore")
    assert "[apply_error: noop_span(L2); target_lines:" in p2_decoded
    assert "L02: let acc = 0;" in p2_decoded

    # Now verify Turn 1 pass stops immediately without calling Turn 2.
    calls = 0

    def instant_gen(prompt: bytes, k: int, temp: float, seed: int) -> list[GeneratedCandidate]:
        nonlocal calls
        calls += 1
        return [
            GeneratedCandidate(
                index=0,
                temperature=0.0,
                seed=seed,
                patch_text="@L02 s\n-let acc\n+let mut acc\n",
                stopped_on_eos=True,
                num_generated_bytes=28,
            )
        ]

    out = repair_file(target, generator_fn=instant_gen, k=1, turns=2, runner=_fake_rust_runner, temp_base=str(tmp_path))
    assert out.repaired and out.turns_used == 1 and calls == 1


def test_repair_files_batch_supports_two_turns(tmp_path: Path) -> None:
    f1 = tmp_path / "a.rs"
    f2 = tmp_path / "b.rs"
    f1.write_text("pub fn a(x: i32) -> i32 {\n    let acc = 0;\n    acc += x;\n    acc;\n}\n", encoding="utf-8")
    f2.write_text("pub fn b(x: i32) -> i32 {\n    x + 1\n}\n", encoding="utf-8")

    call_n = 0

    def gen_fn(prompt: bytes, k: int, temp: float, seed: int) -> list[GeneratedCandidate]:
        nonlocal call_n
        call_n += 1
        patch = "@L02 s\n-let acc\n+let mut acc\n" if call_n == 1 else "@L04 s\n-acc;\n+acc\n"
        return [GeneratedCandidate(index=0, temperature=0.0, seed=seed, patch_text=patch, stopped_on_eos=True, num_generated_bytes=len(patch))]

    batch = repair_files([f1, f2], generator_fn=gen_fn, k=1, turns=2, runner=_fake_rust_runner, temp_base=str(tmp_path))
    assert batch.all_ok
    assert batch.already_ok == 1
    assert batch.repaired == 1
    assert batch.files[0].turns_used == 2
    assert batch.files[1].turns_used == 0
