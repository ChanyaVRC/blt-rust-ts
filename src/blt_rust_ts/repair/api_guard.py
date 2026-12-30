"""Deterministic public API signature guard, anti-stub quality scorer, and Best-of-K rerank helpers.

Exact behavioral parity with Rust `rust/crates/blt-cli/src/api_guard.rs`.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Literal, Sequence

ApiGuardMode = Literal["prefer", "strict", "off"]
VALID_API_GUARD_MODES: tuple[str, ...] = ("prefer", "strict", "off")
DEFAULT_API_GUARD_MODE: ApiGuardMode = "prefer"


@dataclasses.dataclass(frozen=True)
class PublicSignature:
    """Extracted public declaration header."""

    kind: str
    name: str
    header: str


@dataclasses.dataclass(frozen=True)
class ApiGuardReport:
    """Comparison result between original and candidate public API signatures."""

    api_preserved: bool
    original_signatures: tuple[PublicSignature, ...]
    violations: tuple[str, ...]
    primary_original_header: str | None


@dataclasses.dataclass(frozen=True)
class QualityReport:
    """Anti-stub and idiomatic fallback quality assessment for a candidate patch."""

    has_unnatural_stub: bool
    stub_reasons: tuple[str, ...]
    idiomatic_bonus: float
    idiomatic_signals: tuple[str, ...]


def _is_rust_ident_char(ch: str) -> bool:
    return (ch.isascii() and ch.isalnum()) or ch == "_"


def _is_ts_ident_char(ch: str) -> bool:
    return (ch.isascii() and ch.isalnum()) or ch in ("_", "$")


def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def strip_comments(language: str, code: str) -> str:
    """Strip `//` and `/* ... */` comments outside string literals while preserving line structure.

    For Rust, single quotes are not treated as multi-char strings so lifetimes (`'a`) stay intact.
    """
    n = len(code)
    out: list[str] = []
    i = 0
    is_rust = language == "rust"

    while i < n:
        ch = code[i]
        if ch == '"':
            out.append(ch)
            i += 1
            while i < n:
                c = code[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n:
                    out.append(code[i])
                    i += 1
                elif c == '"':
                    break
            continue
        if not is_rust and ch in ("'", "`"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = code[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n:
                    out.append(code[i])
                    i += 1
                elif c == quote:
                    break
            continue
        if ch == "/" and i + 1 < n and code[i + 1] == "/":
            i += 2
            while i < n and code[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and code[i + 1] == "*":
            i += 2
            while i + 1 < n and not (code[i] == "*" and code[i + 1] == "/"):
                if code[i] == "\n":
                    out.append("\n")
                i += 1
            if i + 1 < n:
                i += 2
            else:
                i = n
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _collect_header(lines: Sequence[str], start_idx: int, stop_chars: tuple[str, ...], *, is_ts: bool) -> str:
    raw: list[str] = []
    paren_depth = 0
    bracket_depth = 0
    angle_depth = 0

    for offset, line in enumerate(lines[start_idx:]):
        sl = line.lstrip()
        if offset > 0:
            raw.append(" ")
        for idx, ch in enumerate(sl):
            prev = sl[idx - 1] if idx > 0 else None
            nxt = sl[idx + 1] if idx + 1 < len(sl) else None

            if paren_depth == 0 and bracket_depth == 0 and angle_depth == 0 and ch in stop_chars:
                if ch == "=" and is_ts and nxt == ">":
                    raw.append(ch)
                    continue
                return _normalize_ws("".join(raw))

            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                paren_depth = max(0, paren_depth - 1)
            elif ch == "[":
                bracket_depth += 1
            elif ch == "]":
                bracket_depth = max(0, bracket_depth - 1)
            elif ch == "<":
                angle_depth += 1
            elif ch == ">":
                if prev not in ("-", "="):
                    angle_depth = max(0, angle_depth - 1)
            raw.append(ch)
    return _normalize_ws("".join(raw))


def _strip_word_prefix(s: str, word: str) -> str | None:
    if not s.startswith(word):
        return None
    rest = s[len(word) :]
    if rest and rest[0].isspace():
        return rest.lstrip()
    return None


def _extract_rust_public_sig(lines: Sequence[str], idx: int, trimmed: str) -> PublicSignature | None:
    if not trimmed.startswith("pub"):
        return None
    after_pub = trimmed[3:]
    if after_pub.startswith("("):
        close_pos = after_pub.find(")")
        if close_pos < 0:
            return None
        after_close = after_pub[close_pos + 1 :]
        if not (after_close and after_close[0].isspace()):
            return None
        cur = after_close.lstrip()
    elif after_pub and after_pub[0].isspace():
        cur = after_pub.lstrip()
    else:
        return None

    for qual in ("async", "unsafe"):
        nxt = _strip_word_prefix(cur, qual)
        if nxt is not None:
            cur = nxt
    after_const = _strip_word_prefix(cur, "const")
    if after_const is not None and _strip_word_prefix(after_const, "fn") is not None:
        cur = after_const

    kind: str | None = None
    after_kw = ""
    for kw in ("fn", "struct", "enum", "trait", "type", "const"):
        nxt = _strip_word_prefix(cur, kw)
        if nxt is not None:
            kind = kw
            after_kw = nxt
            break
    if kind is None:
        return None

    name_chars: list[str] = []
    for c in after_kw:
        if _is_rust_ident_char(c):
            name_chars.append(c)
        else:
            break
    name = "".join(name_chars)
    if not name:
        return None

    if kind == "const":
        stop_chars: tuple[str, ...] = ("=", ";")
    elif kind == "type":
        stop_chars = (";",)
    else:
        stop_chars = ("{", ";")
    header = _collect_header(lines, idx, stop_chars, is_ts=False)
    return PublicSignature(kind=kind, name=name, header=header)


def _extract_ts_public_sig(lines: Sequence[str], idx: int, trimmed: str) -> PublicSignature | None:
    cur = _strip_word_prefix(trimmed, "export")
    if cur is None:
        return None
    for qual in ("default", "declare", "abstract", "async"):
        nxt = _strip_word_prefix(cur, qual)
        if nxt is not None:
            cur = nxt

    kind: str | None = None
    after_kw = ""
    for kw in ("function", "interface", "type", "class", "const"):
        nxt = _strip_word_prefix(cur, kw)
        if nxt is not None:
            kind = kw
            after_kw = nxt
            break
    if kind is None:
        return None

    name_chars: list[str] = []
    for c in after_kw:
        if _is_ts_ident_char(c):
            name_chars.append(c)
        else:
            break
    name = "".join(name_chars)
    if not name:
        return None

    stop_chars: tuple[str, ...] = ("=", ";") if kind in ("const", "type") else ("{", ";")
    header = _collect_header(lines, idx, stop_chars, is_ts=True)
    return PublicSignature(kind=kind, name=name, header=header)


def extract_public_signatures(language: str, code: str) -> list[PublicSignature]:
    """Extract deterministic public declaration headers from Rust (`pub ...`) or TypeScript (`export ...`)."""
    cleaned = strip_comments(language, code)
    lines = cleaned.splitlines()
    sigs: list[PublicSignature] = []
    for idx, line in enumerate(lines):
        trimmed = line.lstrip()
        found = (
            _extract_rust_public_sig(lines, idx, trimmed)
            if language == "rust"
            else _extract_ts_public_sig(lines, idx, trimmed)
        )
        if found is not None:
            sigs.append(found)
    return sigs


def check_public_api_preserved(language: str, original_code: str, cand_code: str) -> ApiGuardReport:
    """Compare candidate public API signatures against original public API signatures."""
    orig_sigs = extract_public_signatures(language, original_code)
    cand_sigs = extract_public_signatures(language, cand_code)
    violations: list[str] = []
    primary_orig: str | None = None

    for orig in orig_sigs:
        if any(c.kind == orig.kind and c.name == orig.name and c.header == orig.header for c in cand_sigs):
            continue
        if primary_orig is None:
            primary_orig = orig.header
        mutated = next((c for c in cand_sigs if c.kind == orig.kind and c.name == orig.name), None)
        if mutated is not None:
            violations.append(f"changed({orig.header} -> {mutated.header})")
        else:
            violations.append(f"removed({orig.header})")

    return ApiGuardReport(
        api_preserved=len(violations) == 0,
        original_signatures=tuple(orig_sigs),
        violations=tuple(violations),
        primary_original_header=primary_orig,
    )


def _count_exact_string_literal(language: str, cleaned_code: str, target: str) -> int:
    n = len(cleaned_code)
    is_rust = language == "rust"
    count = 0
    i = 0
    while i < n:
        ch = cleaned_code[i]
        is_quote = ch == '"' or (not is_rust and ch in ("'", "`"))
        if is_quote:
            quote = ch
            i += 1
            lit: list[str] = []
            closed = False
            while i < n:
                c = cleaned_code[i]
                i += 1
                if c == "\\" and i < n:
                    lit.append(c)
                    lit.append(cleaned_code[i])
                    i += 1
                elif c == quote:
                    closed = True
                    break
                else:
                    lit.append(c)
            if closed and "".join(lit) == target:
                count += 1
        else:
            i += 1
    return count


def _count_unimplemented_throw(cleaned_code: str) -> int:
    lower = cleaned_code.lower()
    needle = "throw new error("
    count = 0
    start = 0
    while True:
        pos = lower.find(needle, start)
        if pos < 0:
            break
        abs_start = pos + len(needle)
        end = lower.find(")", abs_start)
        arg = lower[abs_start:] if end < 0 else lower[abs_start:end]
        if any(k in arg for k in ("not implemented", "unimplemented", "todo", "stub")):
            count += 1
        start = abs_start
    return count


def assess_quality(language: str, original_code: str, cand_code: str) -> QualityReport:
    """Assess unnatural stubs (e.g., `'null'` / `'undefined'` string fallbacks) and idiomatic bonuses."""
    orig_clean = strip_comments(language, original_code)
    cand_clean = strip_comments(language, cand_code)

    stub_reasons: list[str] = []
    if _count_exact_string_literal(language, cand_clean, "null") > _count_exact_string_literal(
        language, orig_clean, "null"
    ):
        stub_reasons.append("added_null_string_literal")
    if _count_exact_string_literal(language, cand_clean, "undefined") > _count_exact_string_literal(
        language, orig_clean, "undefined"
    ):
        stub_reasons.append("added_undefined_string_literal")
    if language != "rust" and _count_unimplemented_throw(cand_clean) > _count_unimplemented_throw(orig_clean):
        stub_reasons.append("added_unimplemented_throw")

    has_stub = len(stub_reasons) > 0
    idiomatic_signals: list[str] = []
    idiomatic_bonus = 0.0

    if not has_stub:
        markers = (
            (
                (".unwrap_or(", "unwrap_or"),
                (".unwrap_or_default()", "unwrap_or_default"),
                (".unwrap_or_else(", "unwrap_or_else"),
                ("if let Some(", "if_let_some"),
                ("let Some(", "let_some"),
                (".copied()", "copied"),
                (".cloned()", "cloned"),
            )
            if language == "rust"
            else (
                ("??", "nullish_coalescing"),
                ("?.", "optional_chaining"),
                ("=== null", "null_guard"),
                ("=== undefined", "undefined_guard"),
                ("!== null", "non_null_guard"),
                ("!== undefined", "non_undefined_guard"),
                ("return ''", "empty_string_fallback"),
                ('return ""', "empty_string_fallback"),
                ("return 0", "zero_fallback"),
            )
        )
        for needle, label in markers:
            if cand_clean.count(needle) > orig_clean.count(needle):
                if label not in idiomatic_signals:
                    idiomatic_signals.append(label)
                idiomatic_bonus = min(0.04, idiomatic_bonus + 0.02)

    return QualityReport(
        has_unnatural_stub=has_stub,
        stub_reasons=tuple(stub_reasons),
        idiomatic_bonus=idiomatic_bonus,
        idiomatic_signals=tuple(idiomatic_signals),
    )


def candidate_temperature(c_idx: int, base_temp: float = 0.65) -> float:
    """Deterministic Best-of-K temperature schedule matching Rust `api_guard::candidate_temperature`."""
    schedule = (0.35, 0.55, 0.75, 0.85)
    if c_idx == 0:
        return 0.0
    slot = schedule[min(c_idx - 1, len(schedule) - 1)]
    scale = (float(base_temp) / 0.65) if base_temp > 0.0 else 1.0
    return max(0.15, min(1.25, slot * scale))


def quality_tier(api_preserved: bool, has_unnatural_stub: bool, mode: ApiGuardMode = "prefer") -> int | None:
    """Compute strict quality tier in `0..=3` for deterministic candidate reranking."""
    if mode == "off":
        return 1 if has_unnatural_stub else 3
    if mode == "strict":
        if not api_preserved:
            return None
        return 2 if has_unnatural_stub else 3
    # prefer
    if api_preserved and not has_unnatural_stub:
        return 3
    if api_preserved and has_unnatural_stub:
        return 2
    if not api_preserved and not has_unnatural_stub:
        return 1
    return 0


def is_clean_pass(
    passed: bool,
    is_cheat: bool,
    api_preserved: bool,
    has_unnatural_stub: bool,
    mode: ApiGuardMode = "prefer",
) -> bool:
    """Return True iff the candidate is a top-tier clean pass eligible for Adaptive K early exit."""
    return passed and (not is_cheat) and (not has_unnatural_stub) and (mode == "off" or api_preserved)


def compute_rerank_score(
    minimal_diff_score: float,
    idiomatic_bonus: float,
    mean_logprob: float = 0.0,
) -> float:
    """Deterministic within-tier rerank score combining `minimal_diff_score`, `idiomatic_bonus`, and `mean_logprob`."""
    if math.isfinite(mean_logprob):
        lp_term = 0.02 * max(-5.0, min(0.0, float(mean_logprob)))
    else:
        lp_term = -0.10
    return float(minimal_diff_score) + float(idiomatic_bonus) + lp_term


def format_api_guard_feedback(report: ApiGuardReport) -> str:
    """Format concise Turn-2 `<|diag|>` feedback requesting a body-only fix without mutating public API."""
    if report.primary_original_header:
        return f"[api_guard: preserve public signature `{report.primary_original_header}`; fix the function body instead]"
    return "[api_guard: preserve public signature; fix the function body instead]"


def format_quality_guard_feedback(report: QualityReport) -> str:
    """Format concise Turn-2 `<|diag|>` feedback requesting an idiomatic fallback instead of an unnatural stub."""
    reasons = ", ".join(report.stub_reasons) if report.stub_reasons else "unnatural_stub"
    return (
        f"[quality_guard: avoid unnatural stub ({reasons}); "
        "use an idiomatic fallback in the function body instead]"
    )
