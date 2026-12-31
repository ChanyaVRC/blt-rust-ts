"""Phase 11A TDD tests: Safe Unique Span Snap (Mode A edge trim + Mode B whitespace normalization)
and 100% golden parity with Rust `blt-cli/src/hunk.rs`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from blt_rust_ts.eval.verifier import CommandResult
from blt_rust_ts.repair.hunk import (
    VALID_SPAN_SNAP_MODES,
    apply_hunk_patch,
    try_safe_span_snap,
)
from blt_rust_ts.repair.protocol import RepairTask
from blt_rust_ts.repair.verifier import verify_hunk_repair_candidate, verify_repair_batch


def _always_ok_runner(cmd: list[str], cwd: Path, timeout: float) -> CommandResult:
    return CommandResult(command=tuple(cmd), returncode=0, stdout="", stderr="")


def test_safe_span_snap_edge_mode_accepts_1_and_2_char_common_edge_trims() -> None:
    assert VALID_SPAN_SNAP_MODES == ("off", "edge", "auto")

    # Real Phase 10 failure: find_first_positive.rs (@L02 -(0) +(0).unwrap_or(0))
    ffp = (
        "pub fn first_positive(nums: &[i32]) -> i32 {\n"
        "    nums.iter().copied().find(|&x| x > 0)\n"
        "}\n"
    )
    ffp_patch = "@L02 s\n-(0)\n+(0).unwrap_or(0)\n"
    assert not apply_hunk_patch(ffp, ffp_patch).ok
    off_res = apply_hunk_patch(ffp, ffp_patch, allow_unique_offset=True, max_line_offset=3, span_snap="off")
    assert not off_res.ok
    assert off_res.error == "span_not_found(L2)"
    assert off_res.span_snap_resolutions == 0

    edge_res = apply_hunk_patch(ffp, ffp_patch, allow_unique_offset=True, max_line_offset=3, span_snap="edge")
    assert edge_res.ok, f"err={edge_res.error}"
    assert edge_res.span_snap_resolutions == 1
    assert edge_res.unique_offset_resolutions == 0
    assert edge_res.patched_code == (
        "pub fn first_positive(nums: &[i32]) -> i32 {\n"
        "    nums.iter().copied().find(|&x| x > 0).unwrap_or(0)\n"
        "}\n"
    )

    # Trailing 1-char common trim (`;`)
    trail1 = apply_hunk_patch("    let x = 1\n", "@L01 s\n-let x = 1;\n+let mut x = 1;\n", span_snap="edge")
    assert trail1.ok, f"err={trail1.error}"
    assert trail1.patched_code == "    let mut x = 1\n"
    assert trail1.span_snap_resolutions == 1

    # Leading 2-char common trim (`((`)
    lead2 = apply_hunk_patch(ffp, "@L02 s\n-((0)\n+((0).unwrap_or(0)\n", span_snap="edge")
    assert lead2.ok, f"err={lead2.error}"
    assert "find(|&x| x > 0).unwrap_or(0)" in lead2.patched_code
    assert lead2.span_snap_resolutions == 1

    # Trailing 2-char common trim (`;;`)
    trail2 = apply_hunk_patch("    foo()\n", "@L01 s\n-foo();;\n+bar();;\n", span_snap="edge")
    assert trail2.ok, f"err={trail2.error}"
    assert trail2.patched_code == "    bar()\n"

    # Leading 1 + Trailing 1 common trim (`(` and `)`)
    both11 = apply_hunk_patch("    let y = foo + 1;\n", "@L01 s\n-(foo)\n+(foo_bar)\n", span_snap="edge")
    assert both11.ok, f"err={both11.error}"
    assert both11.patched_code == "    let y = foo_bar + 1;\n"

    # Token reduction via common-edge trim (`(` and `)`)
    del_mid = apply_hunk_patch("    let mut x = 1;\n", "@L01 s\n-(mut x)\n+(x)\n", span_snap="edge")
    assert del_mid.ok, f"err={del_mid.error}"
    assert del_mid.patched_code == "    let x = 1;\n"

    # Extra indentation spaces (all-whitespace edge trim preserving leading space)
    indent_trim = apply_hunk_patch(" let x = 1;\n", "@L01 s\n-   let x = 1;\n+   let mut x = 1;\n", span_snap="edge")
    assert indent_trim.ok, f"err={indent_trim.error}"
    assert indent_trim.patched_code == " let mut x = 1;\n"

    # Extra trailing spaces (all-whitespace trailing edge trim preserving trailing space)
    trail_indent = apply_hunk_patch(
        "let x = 1; \n",
        "@L01 s\n-let x = 1;   \n+let mut x = 1;   \n",
        span_snap="edge",
    )
    assert trail_indent.ok, f"err={trail_indent.error}"
    assert trail_indent.patched_code == "let mut x = 1; \n"

    # Untrimmed edge may still legitimately start/end with whitespace (lead=0 / trail=0)
    assert apply_hunk_patch("x foo\n", "@L01 s\n- foo;\n+bar;\n", span_snap="edge").patched_code == "xbar\n"
    assert apply_hunk_patch("foo x\n", "@L01 s\n-(foo \n+(bar\n", span_snap="edge").patched_code == "barx\n"

    # Boundary where len(new_span) == total_trim (trimmed_new becomes empty)
    assert apply_hunk_patch("let ab = 1;\n", "@L01 s\n-(ab\n+(\n", span_snap="edge").patched_code == "let  = 1;\n"

    # Boundary where new_span is empty (< total_trim) must not panic or match
    assert not apply_hunk_patch("let abc = 1;\n", "@L01 s\n-(abc)\n+\n", span_snap="edge").ok

    # Trailing non-whitespace trim leaving trailing space -> MUST reject
    assert not apply_hunk_patch(
        "let x = 1;  y\n",
        "@L01 s\n-let x = 1;  )\n+let mut x = 1; )\n",
        span_snap="edge",
    ).ok

    # UTF-8 multi-byte char boundary safety (1 char trim on Japanese bracket)
    utf8_res = apply_hunk_patch('let msg = "abc";\n', "@L01 s\n-「abc\n+「xyz\n", span_snap="edge")
    assert utf8_res.ok, f"err={utf8_res.error}"
    assert utf8_res.patched_code == 'let msg = "xyz";\n'


def test_safe_span_snap_edge_mode_rejects_ambiguous_short_whitespace_noncommon_and_3char() -> None:
    # Multiple occurrences of trimmed span on target line -> MUST reject
    dup_res = apply_hunk_patch("    f(x > 0) + g(y > 0)\n", "@L01 s\n-(0)\n+(0).unwrap_or(0)\n", span_snap="edge")
    assert not dup_res.ok
    assert dup_res.error == "span_not_found(L1)"

    # Ambiguous same-budget candidates `(1, 0)` vs `(0, 1)` producing different lines -> MUST reject
    ambig = apply_hunk_patch("x(foo + foo)y\n", "@L01 s\n-(foo)\n+(bar)\n", span_snap="edge")
    assert not ambig.ok
    assert ambig.error == "span_not_found(L1)"

    # Remaining trimmed_old has length 1 (< 2) -> MUST reject
    assert not apply_hunk_patch("let b = 1;\n", "@L01 s\n-ab\n+ac\n", span_snap="edge").ok

    # Remaining trimmed_old is whitespace-only -> MUST reject
    assert not apply_hunk_patch("a  b\n", "@L01 s\n-x  \n+x   \n", span_snap="edge").ok

    # Non-common leading/trailing edges -> MUST reject
    assert not apply_hunk_patch("    find(|&x| x > 0)\n", "@L01 s\n-(0)\n+[0).unwrap_or(0)\n", span_snap="edge").ok
    assert not apply_hunk_patch("    let x = 1\n", "@L01 s\n-let x = 1;\n+let mut x = 1,\n", span_snap="edge").ok

    # 3-char edge mismatch -> MUST reject (cap is strictly 1..=2)
    assert not apply_hunk_patch(
        "    nums.iter().copied().find(|&x| x > 0)\n",
        "@L01 s\n-(((0)\n+(((0).unwrap_or(0)\n",
        span_snap="edge",
    ).ok

    # Exact span_not_unique (hits > 1) must still fail with span_not_unique, never snap
    exact_dup = apply_hunk_patch("let a = foo + foo;\n", "@L01 s\n-foo\n+bar\n", span_snap="edge")
    assert not exact_dup.ok
    assert exact_dup.error == "span_not_unique(L1, count=2)"

    # Direct noop / off guards
    assert try_safe_span_snap("abc", "(bc", "(bc", "edge") is None
    assert try_safe_span_snap("abc", "(bc", "(xy", "off") is None

    # Edge trim must never drop a word-separating space and merge tokens (`a b` -> `ac`)
    assert not apply_hunk_patch("a b\n", "@L01 s\n-a  b\n+a c\n", span_snap="edge").ok
    assert not apply_hunk_patch("b a\n", "@L01 s\n-b  a\n+c a\n", span_snap="edge").ok


def test_safe_span_snap_auto_mode_whitespace_normalization_and_strict_rejections() -> None:
    # 1-space extra inside span: rejected by edge, accepted by auto
    code = "    if x > 0 {\n"
    patch_ws1 = "@L01 s\n-x  > 0\n+x >= 0\n"
    assert not apply_hunk_patch(code, patch_ws1, span_snap="edge").ok
    res_ws1 = apply_hunk_patch(code, patch_ws1, span_snap="auto")
    assert res_ws1.ok, f"err={res_ws1.error}"
    assert res_ws1.patched_code == "    if x >= 0 {\n"
    assert res_ws1.span_snap_resolutions == 1

    # 2-space total diff across two internal gaps (`1 + 1 = 2`)
    res_ws2 = apply_hunk_patch("    let a = 1;\n", "@L01 s\n-a  =  1\n+a = 2\n", span_snap="auto")
    assert res_ws2.ok, f"err={res_ws2.error}"
    assert res_ws2.patched_code == "    let a = 2;\n"

    # Tab vs space single-char whitespace diff and combined length + sub diff
    res_tab = apply_hunk_patch("    let a = 1;\n", "@L01 s\n-a\t= 1\n+a = 2\n", span_snap="auto")
    assert res_tab.ok, f"err={res_tab.error}"
    assert res_tab.patched_code == "    let a = 2;\n"

    res_tab_len = apply_hunk_patch("    let a = 1;\n", "@L01 s\n-a\t = 1\n+a = 2\n", span_snap="auto")
    assert res_tab_len.ok, f"err={res_tab_len.error}"
    assert res_tab_len.patched_code == "    let a = 2;\n"
    assert not apply_hunk_patch("    let a = 1;\n", "@L01 s\n-a\t  = 1\n+a = 2\n", span_snap="auto").ok

    # Minimal 3-run span (`m == 3`) on an exact 3-run line
    res_m3 = apply_hunk_patch("let x\n", "@L01 s\n-let  x\n+let mut x\n", span_snap="auto")
    assert res_m3.ok, f"err={res_m3.error}"
    assert res_m3.patched_code == "let mut x\n"

    # Leading/trailing whitespace excluded from Mode B; direct noop rejected
    assert try_safe_span_snap("  let x = 1;", "  let  x", "  let mut x", "auto") is None
    assert try_safe_span_snap("let x = 1;", "let  x ", "let mut x ", "auto") is None
    assert try_safe_span_snap("    if x > 0 {", "x  > 0", "x > 0", "auto") is None

    # 3-space diff -> MUST reject
    assert not apply_hunk_patch("    let a = 1;\n", "@L01 s\n-a    = 1\n+a = 2\n", span_snap="auto").ok

    # Multiple whitespace-normalized matches on line (even when second has >2 space diff) -> MUST reject
    assert not apply_hunk_patch(
        "    if x > 0 && x     > 0 {\n",
        "@L01 s\n-x  > 0\n+x >= 0\n",
        span_snap="auto",
    ).ok

    # Noop after whitespace snap (`x  > 0` -> `x > 0` on line with `x > 0`) -> MUST reject
    assert not apply_hunk_patch("    if x > 0 {\n", "@L01 s\n-x  > 0\n+x > 0\n", span_snap="auto").ok

    # Exact nearby unique-offset takes precedence over same-line snap
    multi = "pub fn f() -> i32 {\n    let target_v = 1;\n    let other = 1;\n    target_v + other\n}\n"
    res_uoff = apply_hunk_patch(
        multi,
        "@L03 s\n-let target_v = 1;\n+let mut target_v = 1;\n",
        allow_unique_offset=True,
        max_line_offset=3,
        span_snap="auto",
    )
    assert res_uoff.ok, f"err={res_uoff.error}"
    assert res_uoff.unique_offset_resolutions == 1
    assert res_uoff.span_snap_resolutions == 0
    assert "    let mut target_v = 1;\n" in res_uoff.patched_code

    # Invalid span_snap mode raises ValueError
    with pytest.raises(ValueError):
        apply_hunk_patch(code, patch_ws1, span_snap="bogus")  # type: ignore[arg-type]


def test_verifier_propagates_span_snap_mode_and_resolution_count() -> None:
    task = RepairTask(
        task_id="ffp_snap",
        split="eval",
        language="rust",
        cluster_id="c_ffp",
        file_path="src/find_first_positive.rs",
        bug_category="rs_type",
        buggy_code=(
            "pub fn first_positive(nums: &[i32]) -> i32 {\n"
            "    nums.iter().copied().find(|&x| x > 0)\n"
            "}\n"
        ),
        fixed_code=(
            "pub fn first_positive(nums: &[i32]) -> i32 {\n"
            "    nums.iter().copied().find(|&x| x > 0).unwrap_or(0)\n"
            "}\n"
        ),
        compiler_diag="src/find_first_positive.rs:2:5: error[E0308]: mismatched types\n",
        required_declarations=("pub fn first_positive(",),
    )
    patch = "@L02 s\n-(0)\n+(0).unwrap_or(0)\n"

    v_off = verify_hunk_repair_candidate(task, patch, run_tests=False, span_snap="off", runner=_always_ok_runner)
    assert not v_off.patch_applied
    assert v_off.span_snap_resolutions == 0

    v_edge = verify_hunk_repair_candidate(task, patch, run_tests=False, span_snap="edge", runner=_always_ok_runner)
    assert v_edge.patch_applied
    assert v_edge.passed
    assert v_edge.api_preserved
    assert v_edge.span_snap_resolutions == 1
    assert ".unwrap_or(0)" in v_edge.patched_code

    batch = verify_repair_batch(
        [task],
        [patch],
        repair_format="hunk",
        run_tests=False,
        span_snap="edge",
        runner=_always_ok_runner,
    )
    assert len(batch) == 1
    assert batch[0].passed
    assert batch[0].span_snap_resolutions == 1


def test_python_cli_span_snap_flags_and_find_first_positive_rescue(tmp_path: Path, capsys) -> None:
    import json

    from blt_rust_ts.cli_repair import build_parser, main
    from blt_rust_ts.repair.local_engine import GeneratedCandidate

    parser = build_parser()
    a_def = parser.parse_args(["demo.rs"])
    assert a_def.span_snap is None
    assert a_def.no_span_snap is False

    a_auto = parser.parse_args(["demo.rs", "--span-snap", "auto"])
    assert a_auto.span_snap == "auto"

    a_off = parser.parse_args(["demo.rs", "--no-span-snap"])
    assert a_off.no_span_snap is True

    with pytest.raises(SystemExit):
        parser.parse_args(["demo.rs", "--span-snap", "edge", "--no-span-snap"])

    src = tmp_path / "find_first_positive.rs"
    src.write_text(
        "pub fn first_positive(nums: &[i32]) -> i32 {\n"
        "    nums.iter().copied().find(|&x| x > 0)\n"
        "}\n",
        encoding="utf-8",
        newline="\n",
    )

    def _gen(prompt_bytes: bytes, k: int, temperature: float, seed: int):
        return [
            GeneratedCandidate(
                index=0,
                temperature=0.0,
                seed=seed,
                patch_text="@L02 s\n-(0)\n+(0).unwrap_or(0)\n",
                stopped_on_eos=True,
                num_generated_bytes=27,
            )
        ]

    def _runner(cmd: list[str], cwd: Path, timeout: float) -> CommandResult:
        txt = Path(cmd[-1]).read_text(encoding="utf-8")
        ok = ".unwrap_or(0)" in txt
        return CommandResult(
            command=tuple(cmd),
            returncode=0 if ok else 1,
            stdout="",
            stderr="" if ok else "find_first_positive.rs:2:5: error[E0308]: mismatched types\n",
        )

    rc_off = main([str(src), "--no-span-snap", "--json"], generator_fn=_gen, runner=_runner)
    assert rc_off == 1
    out_off = json.loads(capsys.readouterr().out)
    assert out_off["status"] == "failed"

    rc_edge = main(
        [str(src), "--span-snap", "edge", "--api-guard", "strict", "--json"],
        generator_fn=_gen,
        runner=_runner,
    )
    assert rc_edge == 0
    out_edge = json.loads(capsys.readouterr().out)
    assert out_edge["status"] == "repaired_dry_run"
    assert out_edge["selected"]["api_preserved"] is True
    assert out_edge["selected"]["span_snap_resolutions"] == 1
    assert ".unwrap_or(0)" in out_edge["selected"]["patched_code"]

