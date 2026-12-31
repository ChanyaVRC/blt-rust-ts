"""Generic line-anchored minimal Hunk / Search-Replace diff protocol and strict applier.

Numbered source input (`<|diff_old|>`):
    01| pub fn compute_backoff_ms(attempt: u32, base_ms: u64, cap_ms: u64) -> u64 {
    02|     let delay = base_ms;
    ...

Generic patch output (`<|diff_new|>`), supporting 1..N hunks in original 1-based line coordinates:
    1. Intra-line minimal unique Search/Replace (`s`):
           @L02 s
           -let delay
           +let mut delay
       Matches `old_span` strictly once (`line.count(old_span) == 1`) on original line `n`
       and replaces it with `new_span` without touching unrelated identifiers on that line.

    2. Line-range Replace (`r`):
           @L07-L08 r
           +  const next = state.remaining > 0 ? state.remaining - 1 : 0;
           +  return { remaining: next, label: state.label };
       (Single-line replace uses `@L07 r`.)

    3. Insert lines after line `n` (`i`, where `@L00 i` inserts before line 1):
           @L00 i
           +use std::collections::HashSet;
           +

    4. Delete lines (`d`):
           @L02 d
       (Multi-line delete uses `@L02-L03 d`.)
"""

from __future__ import annotations

import dataclasses
import difflib
import re
from typing import Literal

HunkOp = Literal["s", "r", "i", "d"]
SpanSnapMode = Literal["off", "edge", "auto"]
VALID_SPAN_SNAP_MODES: tuple[SpanSnapMode, ...] = ("off", "edge", "auto")
DEFAULT_SPAN_SNAP_MODE: SpanSnapMode = "edge"

_HEADER_RE = re.compile(r"^@L(\d+)(?:-L(\d+))?\s+([srid])$")
_SPAN_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|\s+|[^\w\s]")


@dataclasses.dataclass(frozen=True)
class HunkEdit:
    """Single parsed line-anchored hunk operation in original 1-based coordinates."""

    op: HunkOp
    start_line: int
    end_line: int
    old_span: str = ""
    new_lines: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class HunkApplyResult:
    """Deterministic result of validating and applying a hunk patch to `buggy_code`."""

    ok: bool
    patched_code: str
    error: str = ""
    num_hunks: int = 0
    patch_bytes: int = 0
    unique_offset_resolutions: int = 0
    span_snap_resolutions: int = 0


def format_numbered_source(code: str) -> str:
    """Prefix every line of `code` with 1-based zero-padded line numbers (`01| ...`).

    Line numbers match `rustc` and `tsc` 1-based diagnostic line numbers exactly, while
    fixed-width prefixes preserve visual indentation across lines 9 and 10.
    """
    if not code:
        return ""
    lines = code.splitlines()
    width = max(2, len(str(len(lines))))
    numbered = [f"{idx:0{width}d}| {line}" for idx, line in enumerate(lines, start=1)]
    trailing = "\n" if code.endswith("\n") else ""
    return "\n".join(numbered) + trailing


def _fmt_line_tag(line_no: int, width: int) -> str:
    return f"L{line_no:0{width}d}"


def _extract_minimal_line_span(old_line: str, new_line: str) -> tuple[str, str] | None:
    """Find a short, token-aligned, strictly unique `(old_span, new_span)` on a single line.

    Returns `None` if no unique intra-line span exists or if the span is not meaningfully
    shorter than replacing the whole line.
    """
    if old_line == new_line or not old_line:
        return None

    old_toks = _SPAN_TOKEN_RE.findall(old_line)
    new_toks = _SPAN_TOKEN_RE.findall(new_line)
    if not old_toks:
        return None

    # Common prefix tokens
    prefix = 0
    max_pref = min(len(old_toks), len(new_toks))
    while prefix < max_pref and old_toks[prefix] == new_toks[prefix]:
        prefix += 1

    # Common suffix tokens (strictly non-overlapping with prefix)
    suffix = 0
    max_suff = min(len(old_toks) - prefix, len(new_toks) - prefix)
    while (
        suffix < max_suff
        and old_toks[len(old_toks) - 1 - suffix] == new_toks[len(new_toks) - 1 - suffix]
    ):
        suffix += 1

    left = prefix
    right_old = len(old_toks) - suffix
    right_new = len(new_toks) - suffix

    def _cur_spans() -> tuple[str, str]:
        return (
            "".join(old_toks[left:right_old]),
            "".join(new_toks[left:right_new]),
        )

    def _is_good(o_span: str, n_span: str) -> bool:
        if not o_span or o_span == n_span:
            return False
        if old_line.count(o_span) != 1:
            return False
        # Avoid invisible leading/trailing whitespace edges whenever neighboring tokens exist.
        if o_span[0].isspace() and left > 0:
            return False
        if o_span[-1].isspace() and right_old < len(old_toks):
            return False
        # Require either at least 3 non-whitespace chars or full-line span.
        if len(o_span.strip()) >= 3:
            return True
        if left == 0 and right_old == len(old_toks):
            return True
        return False

    # Expand outward cleanly (grabbing non-whitespace tokens together with intervening spaces)
    # until the old span is strictly unique in `old_line` and has visible non-whitespace edges.
    expand_left_next = True
    while True:
        o_span, n_span = _cur_spans()
        if _is_good(o_span, n_span):
            break
        if left == 0 and right_old == len(old_toks):
            break

        # If one edge currently ends/starts in whitespace, fix that edge first!
        if o_span and o_span[-1].isspace() and right_old < len(old_toks):
            right_old += 1
            right_new += 1
            continue
        if o_span and o_span[0].isspace() and left > 0:
            left -= 1
            continue

        if expand_left_next and left > 0:
            left -= 1
            if left > 0 and old_toks[left].isspace() and not old_toks[left - 1].isspace():
                left -= 1
            expand_left_next = False
        elif right_old < len(old_toks):
            right_old += 1
            right_new += 1
            if (
                right_old < len(old_toks)
                and old_toks[right_old - 1].isspace()
                and not old_toks[right_old].isspace()
            ):
                right_old += 1
                right_new += 1
            expand_left_next = True
        elif left > 0:
            left -= 1
            expand_left_next = False
        else:
            break

    o_span, n_span = _cur_spans()
    if not o_span or o_span == n_span or old_line.count(o_span) != 1:
        return None

    # Strip matching leading/trailing whitespace if the trimmed span remains strictly unique.
    lead_ws = len(o_span) - len(o_span.lstrip(" \t"))
    if lead_ws > 0 and n_span.startswith(o_span[:lead_ws]):
        cand_o = o_span[lead_ws:]
        cand_n = n_span[lead_ws:]
        if cand_o and cand_o != cand_n and len(cand_o.strip()) >= 3 and old_line.count(cand_o) == 1:
            o_span, n_span = cand_o, cand_n
    trail_ws = len(o_span) - len(o_span.rstrip(" \t"))
    if trail_ws > 0 and n_span.endswith(o_span[-trail_ws:]):
        cand_o = o_span[:-trail_ws]
        cand_n = n_span[:-trail_ws]
        if cand_o and cand_o != cand_n and len(cand_o.strip()) >= 3 and old_line.count(cand_o) == 1:
            o_span, n_span = cand_o, cand_n

    return o_span, n_span


def _format_single_line_replace_or_span(
    line_no: int,
    old_line: str,
    new_line: str,
    width: int,
) -> list[str]:
    """Emit either `@Lxx s` (minimal span) or `@Lxx r` (full line), picking the more compact."""
    tag = _fmt_line_tag(line_no, width)
    r_lines = [f"@{tag} r", f"+{new_line}"]
    r_bytes = len("\n".join(r_lines).encode("utf-8"))

    span = _extract_minimal_line_span(old_line, new_line)
    if span is not None:
        o_span, n_span = span
        # Prefer `s` whenever it meaningfully avoids copying unrelated parts of `old_line`
        # (even if `s` has a tiny 2-6B overhead for the `-` line on medium lines, avoiding
        # copying an unseen function/struct name or indentation pays off massively).
        s_lines = [f"@{tag} s", f"-{o_span}", f"+{n_span}"]
        s_bytes = len("\n".join(s_lines).encode("utf-8"))
        old_coverage = len(o_span) / float(max(len(old_line), 1))
        if old_coverage <= 0.72 and s_bytes <= r_bytes + 12:
            return s_lines
    return r_lines


def extract_minimal_hunk_patch(buggy_code: str, fixed_code: str) -> str:
    """Automatically extract a minimal, unambiguous, 100%-roundtrip hunk patch.

    Works on arbitrary Rust/TypeScript (or any UTF-8 text) files using original 1-based
    line coordinates. Raises `ValueError` if `buggy_code == fixed_code`.
    """
    if buggy_code == fixed_code:
        raise ValueError("buggy_code and fixed_code are identical; no hunk patch to extract")

    buggy_lines = buggy_code.splitlines()
    fixed_lines = fixed_code.splitlines()
    width = max(2, len(str(max(len(buggy_lines), 1))))

    sm = difflib.SequenceMatcher(None, buggy_lines, fixed_lines, autojunk=False)
    out_lines: list[str] = []

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if tag == "delete":
            s_tag = _fmt_line_tag(i1 + 1, width)
            if i2 - i1 == 1:
                out_lines.append(f"@{s_tag} d")
            else:
                e_tag = _fmt_line_tag(i2, width)
                out_lines.append(f"@{s_tag}-{e_tag} d")
        elif tag == "insert":
            # 0-based `i1` equals the 1-based line immediately preceding the insertion point
            # (`i1 == 0` -> `@L00 i` inserts before line 1).
            anchor_tag = _fmt_line_tag(i1, width)
            out_lines.append(f"@{anchor_tag} i")
            for ln in fixed_lines[j1:j2]:
                out_lines.append(f"+{ln}")
        elif tag == "replace":
            old_n = i2 - i1
            new_n = j2 - j1
            if old_n == 1 and new_n == 1:
                out_lines.extend(
                    _format_single_line_replace_or_span(
                        i1 + 1, buggy_lines[i1], fixed_lines[j1], width
                    )
                )
            elif old_n == new_n:
                # Compare per-line minimal `s`/`r` hunks vs a single range `@Lstart-Lend r`.
                per_line_out: list[str] = []
                all_span_friendly = True
                for offset in range(old_n):
                    o_ln = buggy_lines[i1 + offset]
                    n_ln = fixed_lines[j1 + offset]
                    if o_ln == n_ln:
                        continue
                    chunk = _format_single_line_replace_or_span(i1 + offset + 1, o_ln, n_ln, width)
                    if not chunk[0].endswith(" s"):
                        all_span_friendly = False
                    per_line_out.extend(chunk)

                s_tag = _fmt_line_tag(i1 + 1, width)
                e_tag = _fmt_line_tag(i2, width)
                range_out = [f"@{s_tag}-{e_tag} r", *(f"+{ln}" for ln in fixed_lines[j1:j2])]
                per_bytes = len("\n".join(per_line_out).encode("utf-8"))
                rng_bytes = len("\n".join(range_out).encode("utf-8"))
                if all_span_friendly and per_bytes <= rng_bytes + 8:
                    out_lines.extend(per_line_out)
                else:
                    out_lines.extend(range_out)
            else:
                s_tag = _fmt_line_tag(i1 + 1, width)
                if old_n == 1:
                    out_lines.append(f"@{s_tag} r")
                else:
                    e_tag = _fmt_line_tag(i2, width)
                    out_lines.append(f"@{s_tag}-{e_tag} r")
                for ln in fixed_lines[j1:j2]:
                    out_lines.append(f"+{ln}")

    if not out_lines:
        # Only trailing newline differed (extremely rare edge case).
        raise ValueError("buggy_code and fixed_code differ only by trailing newline")

    return "\n".join(out_lines) + "\n"


def parse_hunk_patch(patch_text: str) -> tuple[list[HunkEdit], str]:
    """Parse `patch_text` into a list of `HunkEdit` records.

    Returns `(edits, error)`. On any syntax violation, `error` is a non-empty string.
    """
    if not patch_text or not patch_text.strip():
        return [], "empty_patch"

    raw_lines = patch_text.splitlines()
    edits: list[HunkEdit] = []
    idx = 0
    n = len(raw_lines)

    while idx < n:
        line = raw_lines[idx]
        # Skip blank separator lines between hunks.
        if not line.strip():
            idx += 1
            continue

        m = _HEADER_RE.match(line.strip())
        if m is None:
            return [], f"invalid_header(line={idx + 1})"

        start_line = int(m.group(1))
        end_str = m.group(2)
        op: HunkOp = m.group(3)  # type: ignore[assignment]
        end_line = int(end_str) if end_str is not None else start_line
        if end_line < start_line:
            return [], f"invalid_line_range(L{start_line}-L{end_line})"
        idx += 1

        if op == "d":
            # Delete takes zero body lines.
            if idx < n and raw_lines[idx].startswith(("+", "-")):
                return [], f"unexpected_body_for_delete(L{start_line})"
            edits.append(HunkEdit(op="d", start_line=start_line, end_line=end_line))
            continue

        if op == "s":
            if end_str is not None:
                return [], f"span_op_disallows_range(L{start_line}-L{end_line})"
            if idx + 1 >= n:
                return [], f"truncated_span_hunk(L{start_line})"
            minus_line = raw_lines[idx]
            plus_line = raw_lines[idx + 1]
            if not minus_line.startswith("-") or not plus_line.startswith("+"):
                return [], f"malformed_span_body(L{start_line})"
            old_span = minus_line[1:]
            new_span = plus_line[1:]
            idx += 2
            if idx < n and raw_lines[idx].startswith(("+", "-")):
                return [], f"extra_body_for_span(L{start_line})"
            if not old_span:
                return [], f"empty_old_span(L{start_line})"
            if old_span == new_span:
                return [], f"noop_span(L{start_line})"
            edits.append(
                HunkEdit(
                    op="s",
                    start_line=start_line,
                    end_line=start_line,
                    old_span=old_span,
                    new_lines=(new_span,),
                )
            )
            continue

        if op == "i":
            if end_str is not None:
                return [], f"insert_op_disallows_range(L{start_line}-L{end_line})"
            plus_payloads: list[str] = []
            while idx < n and raw_lines[idx].startswith("+"):
                plus_payloads.append(raw_lines[idx][1:])
                idx += 1
            if idx < n and raw_lines[idx].startswith("-"):
                return [], f"unexpected_minus_in_insert(L{start_line})"
            if not plus_payloads:
                return [], f"empty_insert_body(L{start_line})"
            edits.append(
                HunkEdit(
                    op="i",
                    start_line=start_line,
                    end_line=start_line,
                    new_lines=tuple(plus_payloads),
                )
            )
            continue

        # op == "r"
        plus_payloads = []
        while idx < n and raw_lines[idx].startswith("+"):
            plus_payloads.append(raw_lines[idx][1:])
            idx += 1
        if idx < n and raw_lines[idx].startswith("-"):
            return [], f"unexpected_minus_in_replace(L{start_line})"
        if not plus_payloads:
            return [], f"empty_replace_body(L{start_line})"
        edits.append(
            HunkEdit(
                op="r",
                start_line=start_line,
                end_line=end_line,
                new_lines=tuple(plus_payloads),
            )
        )

    if not edits:
        return [], "empty_patch"
    return edits, ""


def _is_hws(ch: str) -> bool:
    return ch in (" ", "\t")


def _split_ws_runs(text: str) -> list[tuple[bool, int, int]]:
    if not text:
        return []
    runs: list[tuple[bool, int, int]] = []
    run_start = 0
    run_ws = _is_hws(text[0])
    for idx in range(1, len(text)):
        ch_ws = _is_hws(text[idx])
        if ch_ws != run_ws:
            runs.append((run_ws, run_start, idx))
            run_start = idx
            run_ws = ch_ws
    runs.append((run_ws, run_start, len(text)))
    return runs


def _ws_run_diff(a: str, b: str) -> int:
    common = min(len(a), len(b))
    subs = sum(1 for i in range(common) if a[i] != b[i])
    return abs(len(a) - len(b)) + subs


def _try_common_edge_trim_snap(
    line: str,
    old_span: str,
    new_span: str,
) -> tuple[str, str] | None:
    old_len = len(old_span)
    new_len = len(new_span)

    for total_trim in (1, 2):
        if old_len < total_trim + 2 or new_len < total_trim:
            continue
        best: tuple[str, str, str] | None = None
        for lead in range(total_trim, -1, -1):
            trail = total_trim - lead
            old_prefix = old_span[:lead]
            new_prefix = new_span[:lead]
            old_suffix = old_span[old_len - trail :] if trail > 0 else ""
            new_suffix = new_span[new_len - trail :] if trail > 0 else ""
            if old_prefix != new_prefix or old_suffix != new_suffix:
                continue
            trimmed_old = old_span[lead : old_len - trail]
            if not trimmed_old.strip():
                continue
            trimmed_new = new_span[lead : new_len - trail]
            if (
                lead > 0
                and _is_hws(trimmed_old[0])
                and not (all(_is_hws(c) for c in old_prefix) and bool(trimmed_new) and _is_hws(trimmed_new[0]))
            ):
                continue
            if (
                trail > 0
                and _is_hws(trimmed_old[-1])
                and not (all(_is_hws(c) for c in old_suffix) and bool(trimmed_new) and _is_hws(trimmed_new[-1]))
            ):
                continue
            if line.count(trimmed_old) != 1:
                continue
            result_line = line.replace(trimmed_old, trimmed_new, 1)
            if best is not None:
                if best[2] != result_line:
                    return None
            else:
                best = (trimmed_old, trimmed_new, result_line)
        if best is not None:
            return best[0], best[1]
    return None


def _try_whitespace_normalized_snap(
    line: str,
    old_span: str,
    new_span: str,
) -> tuple[str, str] | None:
    old_runs = _split_ws_runs(old_span)
    m = len(old_runs)
    if m < 3 or old_runs[0][0] or old_runs[m - 1][0]:
        return None
    line_runs = _split_ws_runs(line)
    if len(line_runs) < m:
        return None

    o_first = old_span[old_runs[0][1] : old_runs[0][2]]
    o_last = old_span[old_runs[m - 1][1] : old_runs[m - 1][2]]
    sole_match: tuple[int, int, int] | None = None

    for k in range(len(line_runs) - m + 1):
        if line_runs[k][0]:
            continue
        l_first = line[line_runs[k][1] : line_runs[k][2]]
        if not l_first.endswith(o_first):
            continue
        l_last = line[line_runs[k + m - 1][1] : line_runs[k + m - 1][2]]
        if not l_last.startswith(o_last):
            continue

        total_ws_diff = 0
        matched = True
        for j in range(1, m - 1):
            is_ws, os_idx, oe_idx = old_runs[j]
            _, ls_idx, le_idx = line_runs[k + j]
            o_seg = old_span[os_idx:oe_idx]
            l_seg = line[ls_idx:le_idx]
            if is_ws:
                total_ws_diff += _ws_run_diff(o_seg, l_seg)
            elif o_seg != l_seg:
                matched = False
                break
        if not matched:
            continue
        if sole_match is not None:
            return None
        start = line_runs[k][2] - len(o_first)
        end = line_runs[k + m - 1][1] + len(o_last)
        sole_match = (start, end, total_ws_diff)

    if sole_match is None:
        return None
    start, end, diff = sole_match
    if not (1 <= diff <= 2):
        return None
    matched_slice = line[start:end]
    if matched_slice == new_span or line.count(matched_slice) != 1:
        return None
    return matched_slice, new_span


def try_safe_span_snap(
    line: str,
    old_span: str,
    new_span: str,
    mode: SpanSnapMode,
) -> tuple[str, str] | None:
    """Deterministically snap an unmatched `s` span `(old_span, new_span)` on `line`.

    Exact specification parity with Rust `blt_cli::hunk::try_safe_span_snap`.
    """
    if mode not in VALID_SPAN_SNAP_MODES:
        raise ValueError(f"Unsupported span_snap mode: {mode!r}; expected one of {VALID_SPAN_SNAP_MODES}")
    if mode == "off" or not old_span or old_span == new_span:
        return None
    snapped = _try_common_edge_trim_snap(line, old_span, new_span)
    if snapped is not None:
        return snapped
    if mode == "auto":
        return _try_whitespace_normalized_snap(line, old_span, new_span)
    return None


def apply_hunk_patch(
    buggy_code: str,
    patch_text: str,
    *,
    allow_unique_offset: bool = False,
    max_line_offset: int = 3,
    span_snap: SpanSnapMode = "off",
) -> HunkApplyResult:
    """Strictly validate and deterministically apply `patch_text` to `buggy_code`.

    All line indices refer to original 1-based line numbers in `buggy_code`.
    Fails cleanly (`ok=False`) on malformed syntax, out-of-range lines, overlapping edits,
    missing or non-unique search spans (`count != 1`), or no-op patches.

    When `allow_unique_offset=True`, a `span_not_found` on a `s` hunk may be relocated ONLY IF:
      1. `len(old_span.strip()) >= 3`,
      2. `old_span` occurs strictly once across the ENTIRE original file (`total_hits == 1`),
      3. `abs(resolved_line - start_line) <= max_line_offset`, and
      4. `resolved_line` does not collide with any range (`r`/`d`) or other span edit.
    Ambiguous or distant spans are 100% rejected.

    When `span_snap` is `"edge"` or `"auto"`, a remaining `span_not_found` on the target line
    may snap ONLY via `try_safe_span_snap` (strictly unique match on that line).
    """
    if span_snap not in VALID_SPAN_SNAP_MODES:
        raise ValueError(f"Unsupported span_snap mode: {span_snap!r}; expected one of {VALID_SPAN_SNAP_MODES}")
    patch_bytes = len(patch_text.encode("utf-8", errors="replace"))
    edits, parse_err = parse_hunk_patch(patch_text)
    if parse_err:
        return HunkApplyResult(
            ok=False,
            patched_code="",
            error=parse_err,
            num_hunks=0,
            patch_bytes=patch_bytes,
        )

    orig_lines = buggy_code.splitlines()
    num_lines = len(orig_lines)
    trailing_nl = buggy_code.endswith("\n")

    # Organize edits by original 1-based coordinates and validate bounds + non-overlap.
    span_edits_by_line: dict[int, list[HunkEdit]] = {}
    range_ops_by_start: dict[int, HunkEdit] = {}
    covered_by_range: set[int] = set()
    strictly_inside_range: set[int] = set()
    inserts_after: dict[int, tuple[str, ...]] = {}

    for ed in edits:
        if ed.op == "i":
            if ed.start_line < 0 or ed.start_line > num_lines:
                return HunkApplyResult(
                    ok=False,
                    patched_code="",
                    error=f"line_out_of_range(L{ed.start_line}, max={num_lines})",
                    num_hunks=len(edits),
                    patch_bytes=patch_bytes,
                )
            if ed.start_line in inserts_after:
                return HunkApplyResult(
                    ok=False,
                    patched_code="",
                    error=f"overlapping_insert(L{ed.start_line})",
                    num_hunks=len(edits),
                    patch_bytes=patch_bytes,
                )
            inserts_after[ed.start_line] = ed.new_lines
        elif ed.op == "s":
            if ed.start_line < 1 or ed.start_line > num_lines:
                return HunkApplyResult(
                    ok=False,
                    patched_code="",
                    error=f"line_out_of_range(L{ed.start_line}, max={num_lines})",
                    num_hunks=len(edits),
                    patch_bytes=patch_bytes,
                )
            span_edits_by_line.setdefault(ed.start_line, []).append(ed)
        else:
            # "r" or "d"
            if ed.start_line < 1 or ed.end_line > num_lines:
                return HunkApplyResult(
                    ok=False,
                    patched_code="",
                    error=f"line_out_of_range(L{ed.start_line}-L{ed.end_line}, max={num_lines})",
                    num_hunks=len(edits),
                    patch_bytes=patch_bytes,
                )
            for ln in range(ed.start_line, ed.end_line + 1):
                if ln in covered_by_range:
                    return HunkApplyResult(
                        ok=False,
                        patched_code="",
                        error=f"overlapping_hunks(L{ln})",
                        num_hunks=len(edits),
                        patch_bytes=patch_bytes,
                    )
                covered_by_range.add(ln)
            for ln in range(ed.start_line, ed.end_line):
                strictly_inside_range.add(ln)
            range_ops_by_start[ed.start_line] = ed

    # Reject any `s` targeting a line covered by `r`/`d`, or any `i` strictly inside a range.
    for ln in span_edits_by_line:
        if ln in covered_by_range:
            return HunkApplyResult(
                ok=False,
                patched_code="",
                error=f"overlapping_span_and_range(L{ln})",
                num_hunks=len(edits),
                patch_bytes=patch_bytes,
            )
    for anc in inserts_after:
        if anc in strictly_inside_range:
            return HunkApplyResult(
                ok=False,
                patched_code="",
                error=f"overlapping_insert_in_range(L{anc})",
                num_hunks=len(edits),
                patch_bytes=patch_bytes,
            )

    # Pre-resolve span edits (strict exact line match, optional unique-only nearby offset,
    # and optional safe unique intra-line span snap).
    original_span_lines = set(span_edits_by_line.keys())
    resolved_span_by_line: dict[int, list[tuple[str, str]]] = {}
    unique_offset_resolutions = 0
    span_snap_resolutions = 0

    for orig_ln in sorted(span_edits_by_line.keys()):
        orig_line_text = orig_lines[orig_ln - 1]
        for ed in span_edits_by_line[orig_ln]:
            hits = orig_line_text.count(ed.old_span)
            if hits == 1:
                resolved_span_by_line.setdefault(orig_ln, []).append((ed.old_span, ed.new_lines[0]))
                continue
            if hits > 1:
                return HunkApplyResult(
                    ok=False,
                    patched_code="",
                    error=f"span_not_unique(L{orig_ln}, count={hits})",
                    num_hunks=len(edits),
                    patch_bytes=patch_bytes,
                )
            # hits == 0: try safe unique-only nearby offset resolution if explicitly enabled.
            relocated_ln: int | None = None
            if allow_unique_offset and max_line_offset > 0 and len(ed.old_span.strip()) >= 3:
                total_hits = 0
                sole_line = 0
                for cand_ln, cand_text in enumerate(orig_lines, start=1):
                    c = cand_text.count(ed.old_span)
                    if c > 0:
                        total_hits += c
                        sole_line = cand_ln
                        if total_hits > 1:
                            break
                if (
                    total_hits == 1
                    and abs(sole_line - orig_ln) <= max_line_offset
                    and sole_line not in covered_by_range
                    and sole_line not in original_span_lines
                    and sole_line not in resolved_span_by_line
                ):
                    relocated_ln = sole_line

            if relocated_ln is not None:
                resolved_span_by_line.setdefault(relocated_ln, []).append((ed.old_span, ed.new_lines[0]))
                unique_offset_resolutions += 1
                continue

            snapped = try_safe_span_snap(orig_line_text, ed.old_span, ed.new_lines[0], span_snap)
            if snapped is not None:
                resolved_span_by_line.setdefault(orig_ln, []).append(snapped)
                span_snap_resolutions += 1
                continue

            return HunkApplyResult(
                ok=False,
                patched_code="",
                error=f"span_not_found(L{orig_ln})",
                num_hunks=len(edits),
                patch_bytes=patch_bytes,
            )

    # Apply in ascending original 1-based line order.
    out_lines: list[str] = []
    if 0 in inserts_after:
        out_lines.extend(inserts_after[0])

    cur_line_no = 1
    while cur_line_no <= num_lines:
        if cur_line_no in range_ops_by_start:
            ed = range_ops_by_start[cur_line_no]
            if ed.op == "r":
                out_lines.extend(ed.new_lines)
            # For "d", emit nothing.
            if ed.end_line in inserts_after:
                out_lines.extend(inserts_after[ed.end_line])
            cur_line_no = ed.end_line + 1
            continue

        line_text = orig_lines[cur_line_no - 1]
        if cur_line_no in resolved_span_by_line:
            for old_span, new_span in resolved_span_by_line[cur_line_no]:
                hits = line_text.count(old_span)
                if hits == 0:
                    return HunkApplyResult(
                        ok=False,
                        patched_code="",
                        error=f"span_not_found(L{cur_line_no})",
                        num_hunks=len(edits),
                        patch_bytes=patch_bytes,
                    )
                if hits > 1:
                    return HunkApplyResult(
                        ok=False,
                        patched_code="",
                        error=f"span_not_unique(L{cur_line_no}, count={hits})",
                        num_hunks=len(edits),
                        patch_bytes=patch_bytes,
                    )
                line_text = line_text.replace(old_span, new_span, 1)

        out_lines.append(line_text)
        if cur_line_no in inserts_after:
            out_lines.extend(inserts_after[cur_line_no])
        cur_line_no += 1

    patched_code = "\n".join(out_lines) + ("\n" if (trailing_nl and out_lines) else "")
    if patched_code == buggy_code:
        return HunkApplyResult(
            ok=False,
            patched_code="",
            error="noop_patch",
            num_hunks=len(edits),
            patch_bytes=patch_bytes,
        )

    return HunkApplyResult(
        ok=True,
        patched_code=patched_code,
        error="",
        num_hunks=len(edits),
        patch_bytes=patch_bytes,
        unique_offset_resolutions=unique_offset_resolutions,
        span_snap_resolutions=span_snap_resolutions,
    )
