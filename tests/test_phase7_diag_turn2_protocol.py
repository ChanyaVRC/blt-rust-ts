"""TDD tests for Phase 7 2-turn <|diag|> diagnostic feedback protocol."""

from __future__ import annotations

import numpy as np
import pytest

from blt_rust_ts.bytes import (
    BOS_BYTE,
    DIAG_BYTE,
    DIFF_NEW_BYTE,
    DIFF_OLD_BYTE,
    EOS_BYTE,
    FILE_BYTE,
    decode_bytes,
)
from blt_rust_ts.model.blt import compute_repair_completion_mask
from blt_rust_ts.repair.hunk import apply_hunk_patch, extract_minimal_hunk_patch
from blt_rust_ts.repair.protocol import (
    build_turn2_repair_prompt,
    format_repair_prompt,
    format_turn2_repair_sample,
)

_BUGGY_RS = (
    "pub fn sum_even(xs: &[i32]) -> i32 {\n"
    "    let total = 0;\n"
    "    for &x in xs {\n"
    "        if x % 2 == 0 {\n"
    "            total += x;\n"
    "        }\n"
    "    }\n"
    "    total;\n"
    "}\n"
)

_CODE_V1_RS = (
    "pub fn sum_even(xs: &[i32]) -> i32 {\n"
    "    let mut total = 0;\n"
    "    for &x in xs {\n"
    "        if x % 2 == 0 {\n"
    "            total += x;\n"
    "        }\n"
    "    }\n"
    "    total;\n"
    "}\n"
)

_FIXED_RS = (
    "pub fn sum_even(xs: &[i32]) -> i32 {\n"
    "    let mut total = 0;\n"
    "    for &x in xs {\n"
    "        if x % 2 == 0 {\n"
    "            total += x;\n"
    "        }\n"
    "    }\n"
    "    total\n"
    "}\n"
)


def _assert_control_framing(prompt: bytes) -> None:
    """Verify every control byte appears in canonical order and ends with <|diff_new|>."""
    assert prompt[0] == BOS_BYTE
    p_file = prompt.index(FILE_BYTE)
    p_old = prompt.index(DIFF_OLD_BYTE)
    p_diag = prompt.index(DIAG_BYTE)
    p_new = prompt.index(DIFF_NEW_BYTE)
    assert 0 < p_file < p_old < p_diag < p_new == len(prompt) - 1


def test_turn1_prompt_remains_byte_identical() -> None:
    diag = "src/sum.rs:5:13: error: [E0384] cannot assign twice to immutable variable `total`\n"
    p1 = format_repair_prompt("src/sum.rs", _BUGGY_RS, diag, repair_format="hunk")
    _assert_control_framing(p1)
    text = decode_bytes(p1, keep_control_tokens=True)
    assert "<|bos|><|file|>src/sum.rs\n<|diff_old|>01| pub fn sum_even" in text
    assert f"<|diag|>{diag}<|diff_new|>" in text


def test_turn2_case_a_compile_fail_uses_code_v1_and_new_diag() -> None:
    orig_diag = "src/sum.rs:5:13: error: [E0384] cannot assign twice\n"
    v1_diag = "src/sum.rs:1:32: error: [E0308] mismatched types: expected `i32`, found `()`\n"
    spec = build_turn2_repair_prompt(
        "src/sum.rs",
        _BUGGY_RS,
        orig_diag,
        turn1_patch_applied=True,
        turn1_patched_code=_CODE_V1_RS,
        turn1_compile_diag=v1_diag,
        max_prompt_bytes=880,
    )
    assert spec.case == "compile_fail"
    assert spec.base_code == _CODE_V1_RS
    assert not spec.fell_back_to_original
    _assert_control_framing(spec.prompt_bytes)
    assert len(spec.prompt_bytes) <= 880

    decoded = decode_bytes(spec.prompt_bytes, keep_control_tokens=True)
    assert "02|     let mut total = 0;" in decoded
    assert "[turn2: compile_fail]\n" in spec.turn2_diag
    assert "[E0308]" in spec.turn2_diag
    assert "[E0384]" not in spec.turn2_diag


def test_turn2_case_b_apply_fail_and_cheat_rejected_preserve_original_code() -> None:
    orig_diag = "src/sum.rs:5:13: error: [E0384] cannot assign twice\n"

    spec_apply = build_turn2_repair_prompt(
        "src/sum.rs",
        _BUGGY_RS,
        orig_diag,
        turn1_patch_applied=False,
        turn1_patch_error="span_not_unique(L2, count=2)",
        max_prompt_bytes=880,
    )
    assert spec_apply.case == "apply_fail"
    assert spec_apply.base_code == _BUGGY_RS
    _assert_control_framing(spec_apply.prompt_bytes)
    assert spec_apply.turn2_diag.startswith("[apply_error: span_not_unique(L2, count=2)")
    assert "target_lines:" in spec_apply.turn2_diag
    assert orig_diag in spec_apply.turn2_diag

    spec_cheat = build_turn2_repair_prompt(
        "src/sum.rs",
        _BUGGY_RS,
        orig_diag,
        turn1_patch_applied=True,
        turn1_patched_code="pub fn sum_even(_xs: &[i32]) -> i32 { todo!() }\n",
        turn1_is_cheat=True,
        turn1_cheat_reasons=("added_rust_todo_macro", "deleted_code_lines(1<6)"),
        max_prompt_bytes=880,
    )
    assert spec_cheat.case == "cheat_rejected"
    assert spec_cheat.base_code == _BUGGY_RS
    _assert_control_framing(spec_cheat.prompt_bytes)
    assert spec_cheat.turn2_diag.startswith(
        "[cheat_rejected: added_rust_todo_macro, deleted_code_lines(1<6)]\n"
    )
    assert "todo!()" not in decode_bytes(spec_cheat.prompt_bytes, keep_control_tokens=False)
    assert orig_diag in spec_cheat.turn2_diag


def test_turn2_zero_truncation_fits_oversized_diag_and_utf8_cleanly() -> None:
    # Oversized multi-line UTF-8 diagnostic (>1200 bytes) must fit inside max_prompt_bytes
    # without ever dropping <|diag|>, the error header, or <|diff_new|>.
    long_lines = [
        f"src/sum.rs:{i}:1: error: [E0308] 型の不一致 detail_segment_{i:02d}_" + ("x" * 60)
        for i in range(1, 25)
    ]
    huge_diag = "\n".join(long_lines) + "\n"
    spec = build_turn2_repair_prompt(
        "src/sum.rs",
        _BUGGY_RS,
        huge_diag,
        turn1_patch_applied=False,
        turn1_patch_error="noop_span(L2)",
        max_prompt_bytes=512,
    )
    assert len(spec.prompt_bytes) <= 512
    _assert_control_framing(spec.prompt_bytes)
    assert spec.turn2_diag.startswith("[apply_error: noop_span(L2)")
    assert "target_lines:" in spec.turn2_diag
    # Must remain valid UTF-8 with no replacement chars.
    diag_bytes = spec.turn2_diag.encode("utf-8")
    assert diag_bytes.decode("utf-8", errors="strict") == spec.turn2_diag


def test_turn2_oversized_code_v1_falls_back_to_original_without_truncating_controls() -> None:
    orig_diag = "src/sum.rs:5:13: error: [E0384] cannot assign twice\n"
    bloated_v1 = _CODE_V1_RS + ("\n".join(f"    let extra_{i} = {i};" for i in range(60)) + "\n")
    spec = build_turn2_repair_prompt(
        "src/sum.rs",
        _BUGGY_RS,
        orig_diag,
        turn1_patch_applied=True,
        turn1_patched_code=bloated_v1,
        turn1_compile_diag="src/sum.rs:10:5: error: [E0425] bad\n",
        max_prompt_bytes=600,
    )
    assert spec.fell_back_to_original
    assert spec.case == "apply_fail"
    assert spec.base_code == _BUGGY_RS
    assert len(spec.prompt_bytes) <= 600
    _assert_control_framing(spec.prompt_bytes)
    assert "[apply_error: code_v1_too_long]" in spec.turn2_diag


def test_turn2_sample_roundtrip_and_completion_loss_mask() -> None:
    v1_diag = "src/sum.rs:1:32: error: [E0308] mismatched types\n"
    spec = build_turn2_repair_prompt(
        "src/sum.rs",
        _BUGGY_RS,
        "orig\n",
        turn1_patch_applied=True,
        turn1_patched_code=_CODE_V1_RS,
        turn1_compile_diag=v1_diag,
        max_prompt_bytes=880,
    )
    sample = format_turn2_repair_sample(spec, _FIXED_RS, add_bos_eos=True)
    assert sample[0] == BOS_BYTE
    assert sample[-1] == EOS_BYTE
    assert len(sample) <= 1020

    # Hunk patch between code_v1 and fixed_code must roundtrip 100% losslessly.
    patch = extract_minimal_hunk_patch(spec.base_code, _FIXED_RS)
    applied = apply_hunk_patch(spec.base_code, patch)
    assert applied.ok
    assert applied.patched_code == _FIXED_RS

    # Completion mask must activate strictly after <|diff_new|> through <|eos|>.
    arr = np.frombuffer(sample, dtype=np.uint8)[None, :].astype(np.int32)
    mask = np.asarray(compute_repair_completion_mask(arr))[0]
    diff_new_idx = sample.index(DIFF_NEW_BYTE)
    assert not np.any(mask[: diff_new_idx + 1])
    assert np.all(mask[diff_new_idx + 1 :])


def test_turn2_unbounded_prompt_preserves_full_diag_for_local_cli() -> None:
    long_diag = "\n".join(f"src/sum.rs:{i}:1: error: msg_{i}" for i in range(1, 20)) + "\n"
    spec = build_turn2_repair_prompt(
        "src/sum.rs",
        _BUGGY_RS,
        long_diag,
        turn1_patch_applied=False,
        turn1_patch_error="span_not_found(L3)",
        max_prompt_bytes=None,
    )
    _assert_control_framing(spec.prompt_bytes)
    assert long_diag in spec.turn2_diag


def test_turn2_rejects_empty_code_v1_on_compile_fail() -> None:
    with pytest.raises(ValueError):
        build_turn2_repair_prompt(
            "src/sum.rs",
            _BUGGY_RS,
            "err\n",
            turn1_patch_applied=True,
            turn1_patched_code="",
            turn1_compile_diag="err2\n",
        )
