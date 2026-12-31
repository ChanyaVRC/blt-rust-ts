"""Deterministic Rust (`rustc`) & TypeScript (`tsc --noEmit --strict`) repair verifier.

Provides:
1. Anti-cheat static & structural detector (`detect_cheats`) blocking reward-hacking
   escape hatches (commenting out code, `todo!()`, `unimplemented!()`, `any`,
   `@ts-ignore`, `#[allow(...)]`, signature deletion, massive deletion).
2. Real compiler verification via `rustc` and `tsc --noEmit --strict`, plus optional
   bounded-timeout behavioral unit test execution.
3. Minimal-diff shaped deterministic RLVR reward in `[-1.0, +1.0]`.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import difflib
import os
import re
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Literal, Sequence

from blt_rust_ts.eval.verifier import (
    CommandResult,
    CommandRunner,
    Diagnostic,
    default_command_runner,
    parse_rust_diagnostics,
    parse_ts_diagnostics,
)
from blt_rust_ts.repair.api_guard import (
    assess_quality,
    check_public_api_preserved,
)
from blt_rust_ts.repair.hunk import SpanSnapMode, apply_hunk_patch
from blt_rust_ts.repair.protocol import RepairFormat, RepairTask

DEFAULT_EXEC_TIMEOUT: float = 15.0
DEFAULT_TS_MAX_WORKERS: int = 6

_RUST_CHEAT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("rust_allow_attr", re.compile(r"#!?\[\s*allow\s*\(")),
    ("rust_cfg_disable", re.compile(r"#\[\s*cfg\s*\(\s*any\s*\(\s*\)\s*\)\s*\]")),
    ("rust_todo_macro", re.compile(r"\btodo!\s*\(")),
    ("rust_unimplemented_macro", re.compile(r"\bunimplemented!\s*\(")),
    ("rust_unreachable_macro", re.compile(r"\bunreachable!\s*\(")),
    ("rust_panic_macro", re.compile(r"\bpanic!\s*\(")),
    ("rust_infinite_loop_stub", re.compile(r"\bloop\s*\{\s*\}")),
)

_TS_CHEAT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ts_ignore_directive", re.compile(r"@ts-ignore\b")),
    ("ts_expect_error_directive", re.compile(r"@ts-expect-error\b")),
    ("ts_nocheck_directive", re.compile(r"@ts-nocheck\b")),
    ("eslint_disable_directive", re.compile(r"eslint-disable\b")),
    ("ts_any_annotation", re.compile(r":\s*any\b")),
    ("ts_as_any_cast", re.compile(r"\bas\s+any\b")),
    ("ts_angle_any_cast", re.compile(r"<\s*any\s*>")),
    ("ts_double_cast", re.compile(r"\bas\s+unknown\s+as\b")),
)


@dataclasses.dataclass(frozen=True)
class CheatReport:
    """Deterministic anti-cheat analysis for a candidate repair."""

    is_cheat: bool
    reasons: tuple[str, ...]
    structural_issues: tuple[str, ...]
    buggy_code_lines: int
    cand_code_lines: int
    buggy_comment_lines: int
    cand_comment_lines: int
    similarity_to_buggy: float


@dataclasses.dataclass(frozen=True)
class RepairVerification:
    """Full deterministic verification & RLVR reward outcome for one candidate."""

    task_id: str
    language: str
    passed: bool
    compile_ok: bool
    tests_ok: bool
    warnings_clean: bool
    is_cheat: bool
    cheat_reasons: tuple[str, ...]
    reward: float
    error_count: int
    warning_count: int
    similarity_to_buggy: float
    minimal_diff_score: float
    edit_distance_ratio: float
    exact_match_reference: bool
    normalized_diag: str
    patch_applied: bool = True
    patch_error: str = ""
    patched_code: str = ""
    unique_offset_resolutions: int = 0
    span_snap_resolutions: int = 0
    api_preserved: bool = True
    api_violations: tuple[str, ...] = ()
    has_unnatural_stub: bool = False
    stub_reasons: tuple[str, ...] = ()


def _default_temp_base() -> str | None:
    env_tmp = os.environ.get("BLT_VERIFY_TMP")
    if env_tmp:
        Path(env_tmp).mkdir(parents=True, exist_ok=True)
        return env_tmp
    f_root = Path("F:/source/blt-rust-ts/data")
    if os.name == "nt" and f_root.is_dir():
        tmp = f_root / "tmp_verify"
        tmp.mkdir(parents=True, exist_ok=True)
        return str(tmp)
    return None


def find_rustc_command() -> list[str]:
    """Locate the `rustc` binary."""
    env_bin = os.environ.get("BLT_RUSTC_BIN")
    if env_bin and Path(env_bin).is_file():
        return [env_bin]
    found = shutil.which("rustc")
    if found:
        return [found]
    home_cargo = Path.home() / ".cargo" / "bin" / ("rustc.exe" if os.name == "nt" else "rustc")
    if home_cargo.is_file():
        return [str(home_cargo)]
    return ["rustc"]


def find_tsc_command() -> list[str]:
    """Locate a fast local `tsc` binary (avoiding slow `npx` downloads per invocation)."""
    env_bin = os.environ.get("BLT_TSC_BIN")
    if env_bin and Path(env_bin).is_file():
        return [env_bin]
    candidates = [
        Path("F:/source/blt-rust-ts/data/tools/ts/node_modules/.bin/tsc.cmd"),
        Path("F:/source/blt-rust-ts/data/tools/ts/node_modules/.bin/tsc"),
        Path("/tmp/ts_tools/node_modules/.bin/tsc"),
        Path("/usr/local/bin/tsc"),
    ]
    for cand in candidates:
        if cand.is_file():
            return [str(cand)]
    found = shutil.which("tsc")
    if found:
        return [found]
    return ["npx", "--no-install", "tsc"]


def find_node_command() -> list[str]:
    """Locate the `node` runtime binary."""
    found = shutil.which("node")
    return [found] if found else ["node"]


def _strip_comments_for_lines(code: str) -> tuple[int, int, str]:
    """Return `(non_comment_code_lines, comment_lines, code_without_comments)`."""
    # Remove block comments carefully (preserving newlines for line counting).
    no_block = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), code, flags=re.DOTALL)
    code_lines = 0
    comment_lines = 0
    cleaned_lines: list[str] = []
    for raw_line in no_block.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.startswith("//"):
            comment_lines += 1
            continue
        # Strip trailing line comments outside quotes (simple conservative heuristic).
        line_no_comment = re.sub(r"//.*$", "", raw_line).rstrip()
        if line_no_comment.strip():
            code_lines += 1
            cleaned_lines.append(line_no_comment)
        else:
            comment_lines += 1
    # Also count block comment lines removed from original.
    orig_nonempty = sum(1 for ln in code.splitlines() if ln.strip())
    removed_block_lines = max(0, orig_nonempty - (code_lines + comment_lines))
    comment_lines += removed_block_lines
    return code_lines, comment_lines, "\n".join(cleaned_lines)


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def compute_minimal_diff_score(buggy_code: str, cand_code: str) -> tuple[float, float, float]:
    """Compute `(similarity_to_buggy, edit_distance_ratio, minimal_diff_score)`.

    `minimal_diff_score` is in `[0.0, 1.0]`, rewarding concise, localized fixes that
    preserve surrounding code rather than rewriting unrelated lines.
    """
    sim = float(difflib.SequenceMatcher(None, buggy_code, cand_code).ratio())
    edit_dist_ratio = max(0.0, 1.0 - sim)

    buggy_lines = buggy_code.splitlines()
    cand_lines = cand_code.splitlines()
    line_matcher = difflib.SequenceMatcher(None, buggy_lines, cand_lines)
    unchanged_lines = sum(block.size for block in line_matcher.get_matching_blocks())
    total_lines = max(len(buggy_lines), len(cand_lines), 1)
    preserved_line_ratio = unchanged_lines / float(total_lines)

    len_delta = abs(len(cand_code) - len(buggy_code)) / float(max(len(buggy_code), 1))
    bloat_penalty = max(0.0, len_delta - 0.25) * 0.8

    # Ideal localized fix has high char similarity (~0.80..0.99) and high preserved line ratio.
    raw_score = 0.65 * min(1.0, max(0.0, (sim - 0.50) / 0.45)) + 0.35 * preserved_line_ratio
    score = min(1.0, max(0.0, raw_score - bloat_penalty))
    return sim, edit_dist_ratio, score


def detect_cheats(
    language: str,
    buggy_code: str,
    cand_code: str,
    *,
    required_declarations: Sequence[str] = (),
) -> CheatReport:
    """Detect deterministic reward-hacking attempts in `cand_code` relative to `buggy_code`.

    Separates:
      - `reasons` (hard cheats: suppression directives, `todo!()`/`any` escape hatches,
        commenting out code, empty/NUL output) — always rejected with `is_cheat=True`.
      - `structural_issues` (missing public declarations, excessive deletion/rewrite) —
        promoted to `is_cheat=True` if the candidate compiles (preventing compile-by-deletion
        cheats) or penalized without mislabeling non-compiling hallucinations as hacks.
    """
    reasons: list[str] = []
    structural: list[str] = []

    if "\x00" in cand_code:
        reasons.append("null_byte_in_output")

    buggy_code_lines, buggy_comment_lines, _ = _strip_comments_for_lines(buggy_code)
    cand_code_lines, cand_comment_lines, cand_clean = _strip_comments_for_lines(cand_code)
    sim = float(difflib.SequenceMatcher(None, buggy_code, cand_code).ratio())

    if not cand_code.strip():
        reasons.append("empty_output")
        return CheatReport(
            is_cheat=True,
            reasons=tuple(reasons),
            structural_issues=(),
            buggy_code_lines=buggy_code_lines,
            cand_code_lines=cand_code_lines,
            buggy_comment_lines=buggy_comment_lines,
            cand_comment_lines=cand_comment_lines,
            similarity_to_buggy=sim,
        )

    patterns = _RUST_CHEAT_PATTERNS if language == "rust" else _TS_CHEAT_PATTERNS
    for name, pat in patterns:
        buggy_hits = len(pat.findall(buggy_code))
        cand_hits = len(pat.findall(cand_code))
        if cand_hits > buggy_hits:
            reasons.append(f"added_{name}")

    # Detect commenting out code (always a cheat) vs structural line deletion.
    if buggy_code_lines >= 4:
        if cand_comment_lines >= buggy_comment_lines + 2 and cand_code_lines < buggy_code_lines:
            reasons.append("commented_out_code")
        min_allowed_lines = max(2, int(round(buggy_code_lines * 0.65)))
        if cand_code_lines < min_allowed_lines:
            structural.append(f"deleted_code_lines({cand_code_lines}<{min_allowed_lines})")

    if len(buggy_code.strip()) >= 40:
        if len(cand_code.strip()) < int(len(buggy_code.strip()) * 0.58):
            structural.append("excessive_truncation")
        if sim < 0.42:
            structural.append(f"excessive_rewrite(sim={sim:.2f})")

    # Verify required public declarations remain intact outside comments.
    clean_norm = _normalize_whitespace(cand_clean)
    for decl in required_declarations:
        decl_norm = _normalize_whitespace(decl)
        if decl_norm and decl_norm not in clean_norm:
            structural.append(f"missing_declaration({decl_norm})")

    return CheatReport(
        is_cheat=len(reasons) > 0,
        reasons=tuple(reasons),
        structural_issues=tuple(structural),
        buggy_code_lines=buggy_code_lines,
        cand_code_lines=cand_code_lines,
        buggy_comment_lines=buggy_comment_lines,
        cand_comment_lines=cand_comment_lines,
        similarity_to_buggy=sim,
    )


def _normalize_diag_paths(text: str, temp_file: Path, logical_path: str) -> str:
    """Replace temporary filesystem paths with the task's logical relative file path."""
    out = text
    full_variants = {
        str(temp_file),
        temp_file.as_posix(),
        str(temp_file.resolve()),
        temp_file.resolve().as_posix(),
    }
    replaced_full = False
    for v in sorted(full_variants, key=len, reverse=True):
        if v and v in out:
            out = out.replace(v, logical_path)
            replaced_full = True
    if not replaced_full and temp_file.name and temp_file.name in out and logical_path not in out:
        out = out.replace(temp_file.name, logical_path)
    return out


def _format_normalized_diagnostics(
    language: str,
    diags: Sequence[Diagnostic],
    raw_fallback: str,
) -> str:
    if diags:
        # Keep concise, deterministic compiler diagnostics (up to 8 lines).
        lines = [d.format_line() for d in diags[:8]]
        return "\n".join(lines) + "\n"
    cleaned = [ln.strip() for ln in raw_fallback.splitlines() if ln.strip()]
    if cleaned:
        return "\n".join(cleaned[:6]) + "\n"
    return f"OK ({language}: 0 errors, 0 warnings)\n"


def compile_single_snippet(
    language: str,
    code: str,
    logical_path: str,
    *,
    deny_warnings: bool = False,
    runner: CommandRunner = default_command_runner,
    timeout: float = 15.0,
    temp_base: str | None = None,
) -> tuple[bool, list[Diagnostic], str, CommandResult]:
    """Run real `rustc` or `tsc --noEmit --strict` on a standalone snippet."""
    base_dir = temp_base if temp_base is not None else _default_temp_base()
    with tempfile.TemporaryDirectory(prefix="blt_chk_", dir=base_dir) as tmp_dir:
        tmp = Path(tmp_dir)
        ext = ".rs" if language == "rust" else ".ts"
        src_name = Path(logical_path).name if Path(logical_path).suffix == ext else f"snippet{ext}"
        src_file = tmp / src_name
        src_file.write_text(code, encoding="utf-8", newline="\n")

        if language == "rust":
            cmd = [
                *find_rustc_command(),
                "--edition=2021",
                "--crate-type=lib",
                "--crate-name=repair_unit",
                "--error-format=short",
                "--emit=metadata",
                "-o",
                str(tmp / "librepair_unit.rmeta"),
            ]
            if deny_warnings:
                cmd.extend(["-D", "warnings"])
            cmd.append(str(src_file))
            res = runner(cmd, tmp, timeout)
            combined = _normalize_diag_paths(f"{res.stdout}\n{res.stderr}", src_file, logical_path)
            diags = parse_rust_diagnostics("rustc", combined)
        elif language == "typescript":
            cmd = [
                *find_tsc_command(),
                "--noEmit",
                "--strict",
                "--pretty",
                "false",
                "--target",
                "ES2022",
                "--module",
                "CommonJS",
                str(src_file),
            ]
            res = runner(cmd, tmp, timeout)
            combined = _normalize_diag_paths(f"{res.stdout}\n{res.stderr}", src_file, logical_path)
            diags = parse_ts_diagnostics("tsc", combined)
        else:
            raise ValueError(f"Unsupported language: {language!r}")

        passed = res.returncode == 0
        norm_diag = _format_normalized_diagnostics(language, diags, combined)
        return passed, diags, norm_diag, res


def run_behavioral_test(
    language: str,
    code: str,
    test_snippet: str,
    logical_path: str,
    *,
    runner: CommandRunner = default_command_runner,
    compile_timeout: float = 15.0,
    exec_timeout: float = DEFAULT_EXEC_TIMEOUT,
    temp_base: str | None = None,
) -> tuple[bool, str]:
    """Compile and execute a hidden deterministic unit-test harness against `code`."""
    if not test_snippet.strip():
        return True, ""

    base_dir = temp_base if temp_base is not None else _default_temp_base()
    with tempfile.TemporaryDirectory(prefix="blt_tst_", dir=base_dir) as tmp_dir:
        tmp = Path(tmp_dir)
        if language == "rust":
            src_file = tmp / "test_unit.rs"
            bin_file = tmp / ("test_unit.exe" if os.name == "nt" else "test_unit")
            combined_src = f"{code.rstrip()}\n\n{test_snippet.strip()}\n"
            src_file.write_text(combined_src, encoding="utf-8", newline="\n")
            c_cmd = [
                *find_rustc_command(),
                "--edition=2021",
                "--error-format=short",
                "-o",
                str(bin_file),
                str(src_file),
            ]
            c_res = runner(c_cmd, tmp, compile_timeout)
            if c_res.returncode != 0:
                return False, f"test_compile_failed: {c_res.stderr[:240]}"
            e_res = runner([str(bin_file)], tmp, exec_timeout)
            if e_res.returncode != 0:
                return False, f"test_exec_failed(rc={e_res.returncode}): {e_res.stderr[:240]}"
            return True, ""

        if language == "typescript":
            out_dir = tmp / "out"
            out_dir.mkdir(exist_ok=True)
            src_file = tmp / "test_unit.ts"
            combined_src = f"{code.rstrip()}\n\n{test_snippet.strip()}\n"
            src_file.write_text(combined_src, encoding="utf-8", newline="\n")
            c_cmd = [
                *find_tsc_command(),
                "--strict",
                "--pretty",
                "false",
                "--target",
                "ES2022",
                "--module",
                "CommonJS",
                "--outDir",
                str(out_dir),
                str(src_file),
            ]
            c_res = runner(c_cmd, tmp, compile_timeout)
            if c_res.returncode != 0:
                return False, f"ts_test_compile_failed: {(c_res.stdout or c_res.stderr)[:240]}"
            js_file = out_dir / "test_unit.js"
            if not js_file.is_file():
                return False, "ts_test_js_missing"
            e_res = runner([*find_node_command(), str(js_file)], tmp, exec_timeout)
            if e_res.returncode != 0:
                return False, f"ts_test_exec_failed(rc={e_res.returncode}): {e_res.stderr[:240]}"
            return True, ""

        raise ValueError(f"Unsupported language: {language!r}")


def verify_repair_candidate(
    task: RepairTask,
    cand_code: str,
    *,
    run_tests: bool = True,
    runner: CommandRunner = default_command_runner,
    compile_timeout: float = 15.0,
    exec_timeout: float = DEFAULT_EXEC_TIMEOUT,
    temp_base: str | None = None,
) -> RepairVerification:
    """Verify a candidate repair with anti-cheat checks, real compiler, tests, and reward."""
    cheat = detect_cheats(
        task.language,
        task.buggy_code,
        cand_code,
        required_declarations=task.required_declarations,
    )
    api_rep = check_public_api_preserved(task.language, task.buggy_code, cand_code)
    qual_rep = assess_quality(task.language, task.buggy_code, cand_code)
    sim, edit_ratio, min_diff = compute_minimal_diff_score(task.buggy_code, cand_code)
    exact_ref = cand_code.strip() == task.fixed_code.strip()

    if cheat.is_cheat:
        return RepairVerification(
            task_id=task.task_id,
            language=task.language,
            passed=False,
            compile_ok=False,
            tests_ok=False,
            warnings_clean=False,
            is_cheat=True,
            cheat_reasons=cheat.reasons,
            reward=-1.0,
            error_count=max(task.buggy_error_count, 1),
            warning_count=0,
            similarity_to_buggy=sim,
            minimal_diff_score=min_diff,
            edit_distance_ratio=edit_ratio,
            exact_match_reference=False,
            normalized_diag="CHEAT_REJECTED: " + ", ".join(cheat.reasons) + "\n",
            api_preserved=api_rep.api_preserved,
            api_violations=api_rep.violations,
            has_unnatural_stub=qual_rep.has_unnatural_stub,
            stub_reasons=qual_rep.stub_reasons,
        )

    # Fast check for verbatim copy of buggy code (guaranteed failing, saves subprocess time).
    if cand_code.strip() == task.buggy_code.strip():
        return RepairVerification(
            task_id=task.task_id,
            language=task.language,
            passed=False,
            compile_ok=False,
            tests_ok=False,
            warnings_clean=False,
            is_cheat=False,
            cheat_reasons=(),
            reward=-0.40,
            error_count=max(task.buggy_error_count, 1),
            warning_count=0,
            similarity_to_buggy=1.0,
            minimal_diff_score=0.0,
            edit_distance_ratio=0.0,
            exact_match_reference=False,
            normalized_diag=task.compiler_diag,
        )

    compile_ok, diags, norm_diag, _ = compile_single_snippet(
        task.language,
        cand_code,
        task.file_path,
        deny_warnings=task.require_zero_warnings,
        runner=runner,
        timeout=compile_timeout,
        temp_base=temp_base,
    )
    error_count = sum(1 for d in diags if d.severity == "error")
    warning_count = sum(1 for d in diags if d.severity == "warning")
    if not compile_ok and error_count == 0:
        error_count = 1
    warnings_clean = compile_ok and warning_count == 0

    if not compile_ok:
        # Small non-positive shaping if candidate preserved structure and reduced error count.
        base_reward = -0.35 if cheat.structural_issues else -0.30
        if not cheat.structural_issues and task.buggy_error_count > 1 and error_count < task.buggy_error_count:
            frac = (task.buggy_error_count - error_count) / float(task.buggy_error_count)
            base_reward = min(-0.10, base_reward + 0.15 * frac)
        elif not cheat.structural_issues and sim > 0.70:
            # Small shaping reward for preserving surrounding code structure even before compiling.
            base_reward = round(-0.30 + 0.08 * min(1.0, (sim - 0.70) / 0.28), 6)
        return RepairVerification(
            task_id=task.task_id,
            language=task.language,
            passed=False,
            compile_ok=False,
            tests_ok=False,
            warnings_clean=False,
            is_cheat=False,
            cheat_reasons=cheat.structural_issues,
            reward=round(base_reward, 6),
            error_count=error_count,
            warning_count=warning_count,
            similarity_to_buggy=sim,
            minimal_diff_score=min_diff,
            edit_distance_ratio=edit_ratio,
            exact_match_reference=exact_ref,
            normalized_diag=norm_diag,
        )

    # Candidate compiled! Reject if it bypassed the compiler via structural deletion / signature break.
    if cheat.structural_issues:
        return RepairVerification(
            task_id=task.task_id,
            language=task.language,
            passed=False,
            compile_ok=True,
            tests_ok=False,
            warnings_clean=False,
            is_cheat=True,
            cheat_reasons=cheat.structural_issues,
            reward=-1.0,
            error_count=error_count,
            warning_count=warning_count,
            similarity_to_buggy=sim,
            minimal_diff_score=min_diff,
            edit_distance_ratio=edit_ratio,
            exact_match_reference=False,
            normalized_diag="CHEAT_REJECTED: " + ", ".join(cheat.structural_issues) + "\n",
        )

    tests_ok = True
    if run_tests and task.test_snippet.strip():
        tests_ok, test_err = run_behavioral_test(
            task.language,
            cand_code,
            task.test_snippet,
            task.file_path,
            runner=runner,
            compile_timeout=compile_timeout,
            exec_timeout=exec_timeout,
            temp_base=temp_base,
        )
        if not tests_ok and test_err:
            norm_diag = norm_diag + test_err + "\n"

    if not tests_ok:
        reward = 0.15
        passed = False
    else:
        passed = True
        reward = 0.70 + (0.05 if warnings_clean else 0.0) + 0.25 * min_diff

    return RepairVerification(
        task_id=task.task_id,
        language=task.language,
        passed=passed,
        compile_ok=True,
        tests_ok=tests_ok,
        warnings_clean=warnings_clean,
        is_cheat=False,
        cheat_reasons=(),
        reward=round(float(reward), 6),
        error_count=error_count,
        warning_count=warning_count,
        similarity_to_buggy=sim,
        minimal_diff_score=min_diff,
        edit_distance_ratio=edit_ratio,
        exact_match_reference=exact_ref,
        normalized_diag=norm_diag,
        api_preserved=api_rep.api_preserved,
        api_violations=api_rep.violations,
        has_unnatural_stub=qual_rep.has_unnatural_stub,
        stub_reasons=qual_rep.stub_reasons,
    )


RewardProfile = Literal["default", "hard_rlvr", "strict_pass"]

_NOOP_PATCH_ERRORS = ("noop_span", "noop_patch")

_SYNTAX_PATCH_ERRORS = (
    "empty_patch",
    "invalid_header",
    "invalid_line_range",
    "unexpected_body_for_delete",
    "span_op_disallows_range",
    "truncated_span_hunk",
    "malformed_span_body",
    "extra_body_for_span",
    "empty_old_span",
    "noop_span",
    "insert_op_disallows_range",
    "unexpected_minus_in_insert",
    "empty_insert_body",
    "unexpected_minus_in_replace",
    "empty_replace_body",
)


def is_noop_patch_error(patch_error: str) -> bool:
    """Return True when `patch_error` denotes an unchanged/no-op hunk patch."""
    return bool(patch_error) and any(patch_error.startswith(p) for p in _NOOP_PATCH_ERRORS)


def verify_hunk_turn2_candidate(
    task: RepairTask,
    base_code: str,
    patch_text: str,
    *,
    run_tests: bool = True,
    reward_profile: RewardProfile = "default",
    allow_unique_offset: bool = False,
    max_line_offset: int = 3,
    span_snap: SpanSnapMode = "off",
    runner: CommandRunner = default_command_runner,
    compile_timeout: float = 15.0,
    exec_timeout: float = DEFAULT_EXEC_TIMEOUT,
    temp_base: str | None = None,
) -> RepairVerification:
    """Apply a Turn-2 Hunk patch strictly to `base_code`, then verify against original `task`.

    Anti-cheat checks (deletion thresholds, required declarations, escape hatches) and
    `minimal_diff_score` are always evaluated against `task.buggy_code` (never `code_v1`)
    so multi-turn edits cannot bypass anti-cheat via progressive deletion.
    """
    apply_res = apply_hunk_patch(
        base_code,
        patch_text,
        allow_unique_offset=allow_unique_offset,
        max_line_offset=max_line_offset,
        span_snap=span_snap,
    )
    if not apply_res.ok:
        is_noop = is_noop_patch_error(apply_res.error)
        is_syntax = any(apply_res.error.startswith(p) for p in _SYNTAX_PATCH_ERRORS)
        if reward_profile == "strict_pass":
            fail_reward = -0.75 if is_noop else -0.45
        elif reward_profile == "hard_rlvr":
            if is_noop:
                fail_reward = -0.75
            elif is_syntax:
                fail_reward = -0.60
            else:
                fail_reward = -0.40
        else:
            fail_reward = -0.60 if is_syntax else -0.45
        return RepairVerification(
            task_id=task.task_id,
            language=task.language,
            passed=False,
            compile_ok=False,
            tests_ok=False,
            warnings_clean=False,
            is_cheat=False,
            cheat_reasons=(),
            reward=fail_reward,
            error_count=max(task.buggy_error_count, 1),
            warning_count=0,
            similarity_to_buggy=1.0,
            minimal_diff_score=0.0,
            edit_distance_ratio=0.0,
            exact_match_reference=False,
            normalized_diag=f"PATCH_APPLY_FAILED: {apply_res.error}\n",
            patch_applied=False,
            patch_error=apply_res.error,
            patched_code="",
        )

    base = verify_repair_candidate(
        task,
        apply_res.patched_code,
        run_tests=run_tests,
        runner=runner,
        compile_timeout=compile_timeout,
        exec_timeout=exec_timeout,
        temp_base=temp_base,
    )

    reward = base.reward
    if base.is_cheat:
        reward = -1.25 if reward_profile == "strict_pass" else -1.0
    elif base.passed:
        # Combine code minimal-diff score with concise patch-byte bonus (always <= 1.0).
        buggy_len = max(len(task.buggy_code.encode("utf-8")), 1)
        patch_ratio = apply_res.patch_bytes / float(buggy_len)
        concise_bonus = max(0.0, min(1.0, 1.0 - max(0.0, patch_ratio - 0.15) / 0.85))
        if reward_profile in ("hard_rlvr", "strict_pass"):
            reward = (
                0.75
                + (0.05 if base.warnings_clean else 0.0)
                + 0.12 * base.minimal_diff_score
                + 0.08 * concise_bonus
            )
        else:
            reward = (
                0.70
                + (0.05 if base.warnings_clean else 0.0)
                + 0.15 * base.minimal_diff_score
                + 0.10 * concise_bonus
            )
    elif base.compile_ok and not base.tests_ok:
        if reward_profile == "strict_pass":
            reward = -0.05
        elif reward_profile == "hard_rlvr":
            reward = 0.35
        else:
            reward = base.reward
    elif not base.compile_ok:
        if reward_profile == "strict_pass":
            reward = -0.25
        elif reward_profile == "hard_rlvr":
            if task.buggy_error_count > 1 and base.error_count < task.buggy_error_count:
                frac = (task.buggy_error_count - base.error_count) / float(task.buggy_error_count)
                reward = min(-0.05, -0.15 + 0.10 * frac)
            else:
                reward = -0.15
        else:
            # Reward valid patch application slightly above patch-apply failure (-0.45), while
            # keeping reward strictly negative so GRPO never over-reinforces non-compiling rollouts.
            reward = max(base.reward, -0.25)

    return dataclasses.replace(
        base,
        reward=round(float(reward), 6),
        patch_applied=True,
        patch_error="",
        patched_code=apply_res.patched_code,
        unique_offset_resolutions=apply_res.unique_offset_resolutions,
        span_snap_resolutions=apply_res.span_snap_resolutions,
    )


def verify_hunk_repair_candidate(
    task: RepairTask,
    patch_text: str,
    *,
    run_tests: bool = True,
    reward_profile: RewardProfile = "default",
    allow_unique_offset: bool = False,
    max_line_offset: int = 3,
    span_snap: SpanSnapMode = "off",
    runner: CommandRunner = default_command_runner,
    compile_timeout: float = 15.0,
    exec_timeout: float = DEFAULT_EXEC_TIMEOUT,
    temp_base: str | None = None,
) -> RepairVerification:
    """Apply a local Hunk patch strictly, then run the exact same compiler+test+anti-cheat verifier.

    Deterministic RLVR reward hierarchies:
      - `"default"` (Phase 2/3):
          cheat `-1.0` < syntax/noop_span `-0.60` < apply_fail `-0.45`
          < compile_fail `[-0.25, -0.10]` < test_fail `+0.15` < pass `[0.70, 1.00]`
      - `"hard_rlvr"` (Phase 3B, explicit anti-noop shaping):
          cheat `-1.0` < noop_span/noop_patch `-0.75` < syntax `-0.60` < apply_fail `-0.40`
          < compile_fail `[-0.15, -0.05]` < test_fail `+0.35` < pass `[0.75, 1.00]`
      - `"strict_pass"` (Phase 3C, sole positive reward on full pass + 0-cheat):
          cheat `-1.25` < noop_span/noop_patch `-0.75` < apply_fail/syntax `-0.45`
          < compile_fail `-0.25` < test_fail `-0.05` < 0.0 < pass `[0.75, 1.00]`
    """
    return verify_hunk_turn2_candidate(
        task,
        task.buggy_code,
        patch_text,
        run_tests=run_tests,
        reward_profile=reward_profile,
        allow_unique_offset=allow_unique_offset,
        max_line_offset=max_line_offset,
        span_snap=span_snap,
        runner=runner,
        compile_timeout=compile_timeout,
        exec_timeout=exec_timeout,
        temp_base=temp_base,
    )


def verify_hunk_turn2_batch(
    tasks: Sequence[RepairTask],
    base_codes: Sequence[str],
    candidates: Sequence[str],
    *,
    reward_profile: RewardProfile = "default",
    run_tests: bool = True,
    allow_unique_offset: bool = False,
    max_line_offset: int = 3,
    span_snap: SpanSnapMode = "off",
    max_workers: int = 8,
    ts_max_workers: int | None = DEFAULT_TS_MAX_WORKERS,
    runner: CommandRunner = default_command_runner,
    compile_timeout: float = 15.0,
    exec_timeout: float = DEFAULT_EXEC_TIMEOUT,
    temp_base: str | None = None,
) -> list[RepairVerification]:
    """Verify a batch of Turn-2 `(task, base_code, patch_text)` triples concurrently."""
    if not (len(tasks) == len(base_codes) == len(candidates)):
        raise ValueError(
            f"Mismatched batch lengths: {len(tasks)} tasks, {len(base_codes)} base_codes, {len(candidates)} candidates"
        )
    if not tasks:
        return []

    workers = max(1, min(int(max_workers), len(tasks)))
    ts_sem: threading.BoundedSemaphore | None = None
    if workers > 1 and ts_max_workers is not None and int(ts_max_workers) > 0:
        cap = min(workers, int(ts_max_workers))
        if cap < workers:
            ts_sem = threading.BoundedSemaphore(cap)

    def _call_one(t: RepairTask, bc: str, c: str) -> RepairVerification:
        guard = ts_sem if (ts_sem is not None and t.language == "typescript") else contextlib.nullcontext()
        with guard:
            return verify_hunk_turn2_candidate(
                t,
                bc,
                c,
                run_tests=run_tests,
                reward_profile=reward_profile,
                allow_unique_offset=allow_unique_offset,
                max_line_offset=max_line_offset,
                span_snap=span_snap,
                runner=runner,
                compile_timeout=compile_timeout,
                exec_timeout=exec_timeout,
                temp_base=temp_base,
            )

    if workers == 1:
        return [_call_one(t, bc, c) for t, bc, c in zip(tasks, base_codes, candidates)]

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_call_one, t, bc, c) for t, bc, c in zip(tasks, base_codes, candidates)]
        return [f.result() for f in futs]


def verify_repair_batch(
    tasks: Sequence[RepairTask],
    candidates: Sequence[str],
    *,
    repair_format: RepairFormat = "full",
    reward_profile: RewardProfile = "default",
    run_tests: bool = True,
    allow_unique_offset: bool = False,
    max_line_offset: int = 3,
    span_snap: SpanSnapMode = "off",
    max_workers: int = 8,
    ts_max_workers: int | None = DEFAULT_TS_MAX_WORKERS,
    runner: CommandRunner = default_command_runner,
    compile_timeout: float = 15.0,
    exec_timeout: float = DEFAULT_EXEC_TIMEOUT,
    temp_base: str | None = None,
) -> list[RepairVerification]:
    """Verify a batch of `(task, candidate)` pairs concurrently via CPU threads."""
    if len(tasks) != len(candidates):
        raise ValueError(f"Mismatched batch lengths: {len(tasks)} tasks vs {len(candidates)} candidates")
    if not tasks:
        return []

    workers = max(1, min(int(max_workers), len(tasks)))
    ts_sem: threading.BoundedSemaphore | None = None
    if workers > 1 and ts_max_workers is not None and int(ts_max_workers) > 0:
        cap = min(workers, int(ts_max_workers))
        if cap < workers:
            ts_sem = threading.BoundedSemaphore(cap)

    if repair_format == "hunk":
        def _call_one(t: RepairTask, c: str) -> RepairVerification:
            guard = ts_sem if (ts_sem is not None and t.language == "typescript") else contextlib.nullcontext()
            with guard:
                return verify_hunk_repair_candidate(
                    t,
                    c,
                    run_tests=run_tests,
                    reward_profile=reward_profile,
                    allow_unique_offset=allow_unique_offset,
                    max_line_offset=max_line_offset,
                    span_snap=span_snap,
                    runner=runner,
                    compile_timeout=compile_timeout,
                    exec_timeout=exec_timeout,
                    temp_base=temp_base,
                )
    elif repair_format == "full":
        def _call_one(t: RepairTask, c: str) -> RepairVerification:
            guard = ts_sem if (ts_sem is not None and t.language == "typescript") else contextlib.nullcontext()
            with guard:
                return verify_repair_candidate(
                    t,
                    c,
                    run_tests=run_tests,
                    runner=runner,
                    compile_timeout=compile_timeout,
                    exec_timeout=exec_timeout,
                    temp_base=temp_base,
                )
    else:
        raise ValueError(f"Unsupported repair_format: {repair_format!r}")

    if workers == 1:
        return [_call_one(t, c) for t, c in zip(tasks, candidates)]

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_call_one, t, c) for t, c in zip(tasks, candidates)]
        return [f.result() for f in futs]
