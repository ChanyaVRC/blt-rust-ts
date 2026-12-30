"""TDD tests for Phase 8 decoder-side `noop_span` ban constraints (Strategy A & Strategy B)."""

from __future__ import annotations

import numpy as np
import pytest

from blt_rust_ts.bytes import DIFF_OLD_BYTE, EOS_BYTE, PAD_BYTE
from blt_rust_ts.cli_repair import build_parser
from blt_rust_ts.repair.local_engine import GeneratedCandidate, verify_file_candidate
from blt_rust_ts.repair.noop_ban import (
    NoopBanFsm,
    find_noop_span_range,
    pick_min_margin_rollbacks,
    record_step_choice,
    resolve_noop_ban_mode,
    sample_next_byte_masked,
)


def _make_logits(pairs: list[tuple[int, float]]) -> np.ndarray:
    logits = np.full((256,), -10.0, dtype=np.float32)
    for b, v in pairs:
        logits[b] = v
    return logits


def test_strategy_a_fsm_escapes_single_line_noop_span() -> None:
    prefix = b"@L05 s\n-return 0\n+return 0"
    fsm = NoopBanFsm()
    for b in prefix:
        assert b not in fsm.forbidden_bytes()
        fsm.advance(b)

    banned = fsm.forbidden_bytes()
    assert ord("\n") in banned
    assert ord("\r") in banned
    assert EOS_BYTE in banned
    assert ord(";") not in banned

    logits = _make_logits([(ord("\n"), 10.0), (EOS_BYTE, 9.0), (ord(";"), 7.0)])
    rng = np.random.default_rng(42)
    chosen = sample_next_byte_masked(logits, temperature=0.0, top_p=0.95, rng=rng, forbidden=banned)
    assert chosen == ord(";")

    fsm.advance(chosen)
    assert ord("\n") not in fsm.forbidden_bytes()
    assert EOS_BYTE not in fsm.forbidden_bytes()


def test_strategy_a_fsm_preserves_multiline_additions_and_span_extensions() -> None:
    # 1. Valid span prefix extension: `-let x\n+let x: usize\n`
    fsm = NoopBanFsm()
    for b in b"@L02 s\n-let x\n+let x: usize\n":
        assert b not in fsm.forbidden_bytes()
        fsm.advance(b)
    assert EOS_BYTE not in fsm.forbidden_bytes()

    # 2. Multi-line replace `@L02 r\n+old\n+added\n`
    fsm = NoopBanFsm()
    for b in b"@L02 r\n+old\n+added\n":
        assert len(fsm.forbidden_bytes()) == 0
        fsm.advance(b)
    assert EOS_BYTE not in fsm.forbidden_bytes()

    # 3. Multi-line insert `@L02 i\n+old\n+added\n`
    fsm = NoopBanFsm()
    for b in b"@L02 i\n+old\n+added\n":
        assert len(fsm.forbidden_bytes()) == 0
        fsm.advance(b)

    # 4. Generic `-old\n+old\n+added\n`: `+` allowed at line start, only EOS/`@` banned
    fsm = NoopBanFsm()
    for b in b"-old\n+old\n":
        assert b not in fsm.forbidden_bytes()
        fsm.advance(b)
    banned = fsm.forbidden_bytes()
    assert EOS_BYTE in banned
    assert ord("@") in banned
    assert ord("+") not in banned
    for b in b"+added\n":
        assert b not in fsm.forbidden_bytes()
        fsm.advance(b)
    assert EOS_BYTE not in fsm.forbidden_bytes()


def test_find_noop_span_range_detects_only_true_noop_spans() -> None:
    raw = b"@L05 s\n-return 0\n+return 0\n"
    m = find_noop_span_range(raw, stopped_on_eos=True)
    assert m is not None
    assert raw[m.plus_payload_start : m.plus_payload_end] == b"return 0"
    assert m.terminator_pos == 26

    raw_eos = b"@L05 s\n-return 0\n+return 0"
    m_eos = find_noop_span_range(raw_eos, stopped_on_eos=True)
    assert m_eos is not None
    assert m_eos.terminator_pos == 26

    multi = b"@L01 s\n-a\n+b\n@L02 s\n-foo\n+foo\n"
    m2 = find_noop_span_range(multi, stopped_on_eos=True)
    assert m2 is not None
    assert multi[m2.plus_payload_start : m2.plus_payload_end] == b"foo"

    # Non-noop cases must return None
    assert find_noop_span_range(b"@L01 s\n-let x\n+let mut x\n", stopped_on_eos=True) is None
    assert find_noop_span_range(b"@L01 s\n-let x\n+let x: usize\n", stopped_on_eos=True) is None
    assert find_noop_span_range(b"@L02 r\n+old\n+added\n", stopped_on_eos=True) is None
    assert find_noop_span_range(b"@L02 i\n+old\n+added\n", stopped_on_eos=True) is None
    assert find_noop_span_range(b"-old\n+old\n+added\n", stopped_on_eos=True) is None


def test_strategy_b_picks_minimum_margin_position_and_skips_invalid_alts() -> None:
    generated = b"@L01 s\n-let x\n+let x\n"
    noop = find_noop_span_range(generated, stopped_on_eos=True)
    assert noop is not None

    choices = []
    for idx, b in enumerate(generated):
        if idx == noop.plus_payload_start + 4:
            logits = _make_logits([(ord("x"), 5.0), (ord("m"), 4.9), (ord("y"), 2.0)])
        elif idx == noop.terminator_pos:
            logits = _make_logits(
                [
                    (ord("\n"), 6.0),
                    (EOS_BYTE, 5.95),
                    (ord("\r"), 5.92),
                    (DIFF_OLD_BYTE, 5.90),
                    (PAD_BYTE, 5.88),
                    (ord(":"), 5.5),
                ]
            )
        else:
            logits = _make_logits([(b, 10.0), (ord("z"), 1.0)])
        choices.append(record_step_choice(logits, b, forbid_pad=True))

    cands = pick_min_margin_rollbacks(noop, choices, max_candidates=2)
    assert len(cands) == 2
    assert cands[0].pos == noop.plus_payload_start + 4
    assert cands[0].alt_byte == ord("m")
    assert abs(cands[0].margin - 0.1) < 1e-4

    assert cands[1].pos == noop.terminator_pos
    assert cands[1].alt_byte == ord(":")
    assert abs(cands[1].margin - 0.5) < 1e-4


def test_noop_escape_never_bypasses_anticheat() -> None:
    buggy = "pub fn calc(x: i32) -> i32 {\n    let a = x + 1;\n    a\n}\n"
    cheat_patch = "@L02 s\n-let a = x + 1;\n+todo!()\n"
    res = verify_file_candidate(
        "rust",
        "calc.rs",
        buggy,
        GeneratedCandidate(
            index=0,
            temperature=0.0,
            seed=42,
            patch_text=cheat_patch,
            stopped_on_eos=True,
            num_generated_bytes=len(cheat_patch),
        ),
        required_declarations=("fn calc",),
    )
    assert res.is_cheat
    assert not res.passed


def test_cli_repair_parses_ban_noop_and_strategy_flags() -> None:
    parser = build_parser()

    args_default = parser.parse_args(["a.rs"])
    assert (
        resolve_noop_ban_mode(
            args_default.ban_noop, args_default.no_ban_noop, args_default.noop_ban_strategy
        )
        == "rollback"
    )

    args_ban = parser.parse_args(["a.rs", "--ban-noop"])
    assert args_ban.ban_noop is True
    assert args_ban.no_ban_noop is False
    assert resolve_noop_ban_mode(args_ban.ban_noop, args_ban.no_ban_noop, args_ban.noop_ban_strategy) == "rollback"

    args_no = parser.parse_args(["a.rs", "--no-ban-noop"])
    assert resolve_noop_ban_mode(args_no.ban_noop, args_no.no_ban_noop, args_no.noop_ban_strategy) == "off"

    args_fsm = parser.parse_args(["a.rs", "--ban-noop", "--noop-ban-strategy", "fsm"])
    assert resolve_noop_ban_mode(args_fsm.ban_noop, args_fsm.no_ban_noop, args_fsm.noop_ban_strategy) == "fsm"

    with pytest.raises(SystemExit):
        parser.parse_args(["a.rs", "--ban-noop", "--no-ban-noop"])
