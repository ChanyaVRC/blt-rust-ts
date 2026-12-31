//! Line-anchored minimal Hunk Diff parser, strict applier, prompt formatter, and unified diff renderer.

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;

use blt_bytes::{
    BOS_BYTE, DIAG_BYTE, DIFF_NEW_BYTE, DIFF_OLD_BYTE, EOS_BYTE, FILE_BYTE, decode_bytes,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HunkOp {
    Span,
    Replace,
    Insert,
    Delete,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HunkEdit {
    pub op: HunkOp,
    pub start_line: usize,
    pub end_line: usize,
    pub old_span: String,
    pub new_lines: Vec<String>,
}

/// Policy for safe unique intra-line span snapping when an `s` hunk has 0 exact hits on its target line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpanSnapMode {
    Off,
    Edge,
    Auto,
}

impl SpanSnapMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Edge => "edge",
            Self::Auto => "auto",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HunkApplyOptions {
    pub allow_unique_offset: bool,
    pub max_line_offset: usize,
    pub span_snap: SpanSnapMode,
}

impl HunkApplyOptions {
    pub const fn strict() -> Self {
        Self {
            allow_unique_offset: false,
            max_line_offset: 3,
            span_snap: SpanSnapMode::Off,
        }
    }

    pub const fn unique_offset(max_line_offset: usize) -> Self {
        Self {
            allow_unique_offset: true,
            max_line_offset,
            span_snap: SpanSnapMode::Off,
        }
    }

    #[must_use]
    pub const fn with_span_snap(mut self, span_snap: SpanSnapMode) -> Self {
        self.span_snap = span_snap;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HunkApplyResult {
    pub ok: bool,
    pub patched_code: String,
    pub error: String,
    pub num_hunks: usize,
    pub patch_bytes: usize,
    pub unique_offset_resolutions: usize,
    pub span_snap_resolutions: usize,
}

/// Prefix every line of `code` with 1-based zero-padded line numbers (`01| ...`).
pub fn format_numbered_source(code: &str) -> String {
    if code.is_empty() {
        return String::new();
    }
    let lines: Vec<&str> = code.lines().collect();
    let width = lines.len().to_string().len().max(2);
    let mut out = String::with_capacity(code.len() + lines.len() * (width + 2));
    for (idx, line) in lines.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let _ = write!(out, "{:0width$}| {line}", idx + 1);
    }
    if code.ends_with('\n') {
        out.push('\n');
    }
    out
}

/// Format a Hunk-mode repair prompt ending right after `<|diff_new|>`.
///
/// Exact byte-for-byte match with `protocol.format_repair_prompt(..., repair_format="hunk")`.
pub fn format_repair_prompt(file_path: &str, buggy_code: &str, compiler_diag: &str) -> Vec<u8> {
    let numbered = format_numbered_source(buggy_code);
    let cap = 6 + file_path.len() + numbered.len() + compiler_diag.len();
    let mut out = Vec::with_capacity(cap);
    out.push(BOS_BYTE);
    out.push(FILE_BYTE);
    out.extend_from_slice(file_path.as_bytes());
    out.push(b'\n');
    out.push(DIFF_OLD_BYTE);
    out.extend_from_slice(numbered.as_bytes());
    out.push(DIAG_BYTE);
    out.extend_from_slice(compiler_diag.as_bytes());
    out.push(DIFF_NEW_BYTE);
    out
}

/// Default bounded prompt byte budget for Turn-2 `<|diag|>` prompts in 1024B-window eval.
pub const DEFAULT_TURN2_MAX_PROMPT_BYTES: usize = 880;
const MIN_TURN2_DIAG_BUDGET: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Turn2Case {
    CompileFail,
    ApplyFail,
    CheatRejected,
    ApiGuard,
    QualityGuard,
}

impl Turn2Case {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CompileFail => "compile_fail",
            Self::ApplyFail => "apply_fail",
            Self::CheatRejected => "cheat_rejected",
            Self::ApiGuard => "api_guard",
            Self::QualityGuard => "quality_guard",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Turn2PromptSpec {
    pub case: Turn2Case,
    pub base_code: String,
    pub turn2_diag: String,
    pub prompt_bytes: Vec<u8>,
    pub fell_back_to_original: bool,
}

fn truncate_utf8_bytes(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

fn ensure_trailing_newline(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    if text.ends_with('\n') {
        text.to_string()
    } else {
        format!("{text}\n")
    }
}

/// Fit `header + diag_body` within `max_diag_bytes` without ever dropping `header` or breaking UTF-8.
///
/// Matches Python `protocol.fit_diag_to_budget` byte-for-byte.
pub fn fit_diag_to_budget(header: &str, diag_body: &str, max_diag_bytes: Option<usize>) -> String {
    let hdr_trimmed = header.trim_matches(|c| c == '\r' || c == '\n');
    let hdr = if header.trim().is_empty() {
        String::new()
    } else {
        ensure_trailing_newline(hdr_trimmed)
    };
    let body_trimmed = diag_body.trim_matches(|c| c == '\r' || c == '\n');
    let body = if diag_body.trim().is_empty() {
        String::new()
    } else {
        ensure_trailing_newline(body_trimmed)
    };
    let full = format!("{hdr}{body}");
    let Some(budget) = max_diag_bytes else {
        return full;
    };
    if full.len() <= budget {
        return full;
    }
    if hdr.len() > budget {
        if budget >= 2 {
            let trimmed = hdr.trim_end_matches('\n');
            return format!("{}\n", truncate_utf8_bytes(trimmed, budget - 1));
        }
        return truncate_utf8_bytes(&hdr, budget).to_string();
    }
    let rem = budget - hdr.len();
    if rem == 0 || body.is_empty() {
        return hdr;
    }

    let lines: Vec<&str> = body.lines().collect();
    let mut kept: Vec<&str> = Vec::new();
    let mut used = 0usize;
    for &ln in &lines {
        let ln_bytes = ln.len() + 1;
        if used + ln_bytes <= rem {
            kept.push(ln);
            used += ln_bytes;
        } else {
            break;
        }
    }
    if !kept.is_empty() {
        return format!("{hdr}{}\n", kept.join("\n"));
    }
    let first = lines[0];
    let clipped = if rem >= 5 {
        format!("{}...\n", truncate_utf8_bytes(first, rem - 4))
    } else if rem >= 2 {
        format!("{}\n", truncate_utf8_bytes(first, rem - 1))
    } else {
        truncate_utf8_bytes(first, rem).to_string()
    };
    format!("{hdr}{clipped}")
}

fn parse_first_line_no_from_error(patch_error: &str) -> Option<usize> {
    let bytes = patch_error.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'L' && idx > 0 && matches!(bytes[idx - 1], b'(' | b'-' | b' ') {
            let mut end = idx + 1;
            while end < bytes.len() && bytes[end].is_ascii_digit() {
                end += 1;
            }
            if end > idx + 1
                && let Ok(val) = patch_error[idx + 1..end].parse::<usize>()
            {
                return Some(val);
            }
        }
    }
    None
}

fn parse_target_and_minus_from_patch(patch_text: &str) -> (Option<usize>, &str) {
    let mut target_line: Option<usize> = None;
    let mut minus_span: &str = "";
    for raw in patch_text.lines() {
        let trimmed = raw.trim();
        if target_line.is_none()
            && let Some(rest) = trimmed.strip_prefix("@L")
        {
            let digits_end = rest.bytes().take_while(u8::is_ascii_digit).count();
            if digits_end > 0
                && let Ok(val) = rest[..digits_end].parse::<usize>()
            {
                target_line = Some(val);
            }
        }
        if minus_span.is_empty()
            && let Some(span) = raw.strip_prefix('-')
            && !span.is_empty()
        {
            minus_span = span;
        }
        if target_line.is_some() && !minus_span.is_empty() {
            break;
        }
    }
    (target_line, minus_span)
}

/// Extract 1..3 exact real numbered source lines near a Case B `apply_fail` error.
///
/// Exact byte-for-byte parity with Python `protocol.extract_case_b_anchor_hint`.
#[allow(clippy::too_many_lines)]
pub fn extract_case_b_anchor_hint(
    original_code: &str,
    patch_error: &str,
    patch_text: &str,
    max_lines: usize,
    max_line_bytes: usize,
    max_hint_bytes: usize,
) -> String {
    if max_lines == 0 || max_hint_bytes < 12 || original_code.is_empty() {
        return String::new();
    }
    let orig_lines: Vec<&str> = original_code.lines().collect();
    let num_lines = orig_lines.len();
    if num_lines == 0 {
        return String::new();
    }
    let width = num_lines.to_string().len().max(2);

    let (patch_line, minus_span) = parse_target_and_minus_from_patch(patch_text);
    let err_line = parse_first_line_no_from_error(patch_error);
    let target_line = err_line.or(patch_line);

    let mut best_ln: Option<usize> = None;
    if !minus_span.is_empty() {
        let mut matches: Vec<usize> = orig_lines
            .iter()
            .enumerate()
            .filter_map(|(i, txt)| txt.contains(minus_span).then_some(i + 1))
            .collect();
        if matches.is_empty() {
            let trimmed_span = minus_span.trim();
            if trimmed_span != minus_span && trimmed_span.chars().count() >= 3 {
                matches = orig_lines
                    .iter()
                    .enumerate()
                    .filter_map(|(i, txt)| txt.contains(trimmed_span).then_some(i + 1))
                    .collect();
            }
        }
        if !matches.is_empty() {
            best_ln = if let Some(tl) = target_line {
                matches.into_iter().min_by_key(|&ln| (ln.abs_diff(tl), ln))
            } else {
                matches.first().copied()
            };
        }
    }

    let mut picked: Vec<usize> = Vec::with_capacity(max_lines);
    if let Some(bln) = best_ln {
        picked.push(bln);
        if let Some(tl) = target_line
            && (1..=num_lines).contains(&tl)
            && tl != bln
        {
            picked.push(tl);
        }
        if picked.len() < max_lines && bln > 1 && !picked.contains(&(bln - 1)) {
            picked.push(bln - 1);
        }
        if picked.len() < max_lines && bln < num_lines && !picked.contains(&(bln + 1)) {
            picked.push(bln + 1);
        }
        picked.sort_unstable();
    } else if let Some(tl) = target_line {
        let center = tl.clamp(1, num_lines);
        for cand in [center.saturating_sub(1), center, center + 1] {
            if (1..=num_lines).contains(&cand)
                && !picked.contains(&cand)
                && picked.len() < max_lines
            {
                picked.push(cand);
            }
        }
    } else {
        return String::new();
    }

    let mut entries: Vec<String> = Vec::with_capacity(picked.len());
    for &ln in picked.iter().take(max_lines) {
        let cleaned = orig_lines[ln - 1].replace('\t', " ");
        let trimmed = cleaned.trim();
        let display = if trimmed.len() > max_line_bytes {
            if max_line_bytes >= 4 {
                format!("{}...", truncate_utf8_bytes(trimmed, max_line_bytes - 3))
            } else {
                truncate_utf8_bytes(trimmed, max_line_bytes).to_string()
            }
        } else {
            trimmed.to_string()
        };
        entries.push(format!("L{ln:0width$}: {display}"));
    }

    let mut kept: Vec<&str> = Vec::with_capacity(entries.len());
    for entry in &entries {
        let cand_len = if kept.is_empty() {
            entry.len()
        } else {
            kept.iter().map(|s| s.len()).sum::<usize>() + 3 * kept.len() + entry.len()
        };
        if cand_len <= max_hint_bytes {
            kept.push(entry.as_str());
        } else {
            break;
        }
    }

    if !kept.is_empty() {
        return kept.join(" | ");
    }
    if let Some(first) = entries.first() {
        return format!("{}...", truncate_utf8_bytes(first, max_hint_bytes - 3));
    }
    String::new()
}

/// Build a backward-compatible, zero-truncation Turn-2 `<|diag|>` feedback Hunk prompt.
///
/// Exact byte-for-byte parity with Python `protocol.build_turn2_repair_prompt`.
#[allow(clippy::too_many_arguments)]
pub fn build_turn2_repair_prompt(
    file_path: &str,
    original_code: &str,
    original_diag: &str,
    turn1_patch_applied: bool,
    turn1_patched_code: &str,
    turn1_patch_error: &str,
    turn1_is_cheat: bool,
    turn1_cheat_reasons: &[String],
    turn1_compile_diag: &str,
    max_prompt_bytes: Option<usize>,
) -> Result<Turn2PromptSpec, String> {
    build_turn2_repair_prompt_with_hint(
        file_path,
        original_code,
        original_diag,
        turn1_patch_applied,
        turn1_patched_code,
        turn1_patch_error,
        "",
        turn1_is_cheat,
        turn1_cheat_reasons,
        turn1_compile_diag,
        true,
        max_prompt_bytes,
    )
}

/// Build a Turn-2 `<|diag|>` feedback prompt with explicit Turn-1 patch text and Case B anchor hint toggle.
///
/// Exact byte-for-byte parity with Python `protocol.build_turn2_repair_prompt`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn build_turn2_repair_prompt_with_hint(
    file_path: &str,
    original_code: &str,
    original_diag: &str,
    turn1_patch_applied: bool,
    turn1_patched_code: &str,
    turn1_patch_error: &str,
    turn1_patch_text: &str,
    turn1_is_cheat: bool,
    turn1_cheat_reasons: &[String],
    turn1_compile_diag: &str,
    include_case_b_anchor_hint: bool,
    max_prompt_bytes: Option<usize>,
) -> Result<Turn2PromptSpec, String> {
    let fixed_overhead = |code: &str| -> usize {
        // BOS + FILE + path + '\n' + DIFF_OLD + numbered + DIAG + DIFF_NEW = 6 + path + numbered
        6 + file_path.len() + format_numbered_source(code).len()
    };

    let mut fell_back = false;
    let (mut case, mut header, mut base_code, mut raw_diag): (Turn2Case, String, String, String) =
        if turn1_is_cheat {
            let reasons: Vec<&str> = turn1_cheat_reasons
                .iter()
                .map(String::as_str)
                .filter(|s| !s.is_empty())
                .take(3)
                .collect();
            let reason_txt = if reasons.is_empty() {
                "policy_violation".to_string()
            } else {
                reasons.join(", ")
            };
            (
                Turn2Case::CheatRejected,
                format!("[cheat_rejected: {reason_txt}]"),
                original_code.to_string(),
                original_diag.to_string(),
            )
        } else if !turn1_patch_applied {
            let err_txt = if turn1_patch_error.trim().is_empty() {
                "patch_apply_failed"
            } else {
                turn1_patch_error.trim()
            };
            let base_header = format!("[apply_error: {err_txt}]");
            let mut hdr = base_header.clone();
            if include_case_b_anchor_hint {
                let hint_budget: usize = if let Some(limit) = max_prompt_bytes {
                    let diag_budget = limit.saturating_sub(fixed_overhead(original_code));
                    let first_diag_len = original_diag
                        .trim_matches(|c| c == '\r' || c == '\n')
                        .lines()
                        .next()
                        .map_or(0, |l| l.len() + 1);
                    let min_diag_reserve = first_diag_len.min(96);
                    let used = (base_header.len() + 1) + 16 + min_diag_reserve;
                    diag_budget.saturating_sub(used).min(180)
                } else {
                    220
                };
                if hint_budget >= 16 {
                    let hint = extract_case_b_anchor_hint(
                        original_code,
                        err_txt,
                        turn1_patch_text,
                        3,
                        56,
                        hint_budget,
                    );
                    if !hint.is_empty() {
                        hdr = format!("[apply_error: {err_txt}; target_lines: {hint}]");
                    }
                }
            }
            (
                Turn2Case::ApplyFail,
                hdr,
                original_code.to_string(),
                original_diag.to_string(),
            )
        } else {
            if turn1_patched_code.trim().is_empty() {
                return Err(
                    "turn1_patched_code must be non-empty when turn1_patch_applied=true"
                        .to_string(),
                );
            }
            let diag = if turn1_compile_diag.trim().is_empty() {
                original_diag
            } else {
                turn1_compile_diag
            };
            (
                Turn2Case::CompileFail,
                "[turn2: compile_fail]".to_string(),
                turn1_patched_code.to_string(),
                diag.to_string(),
            )
        };

    let turn2_diag = if let Some(limit) = max_prompt_bytes {
        let mut overhead = fixed_overhead(&base_code);
        let mut diag_budget = limit.saturating_sub(overhead);
        if case == Turn2Case::CompileFail && diag_budget < MIN_TURN2_DIAG_BUDGET {
            fell_back = true;
            case = Turn2Case::ApplyFail;
            header = "[apply_error: code_v1_too_long]".to_string();
            base_code = original_code.to_string();
            raw_diag = original_diag.to_string();
            overhead = fixed_overhead(&base_code);
            diag_budget = limit.saturating_sub(overhead);
        }
        fit_diag_to_budget(&header, &raw_diag, Some(diag_budget))
    } else {
        fit_diag_to_budget(&header, &raw_diag, None)
    };

    let prompt_bytes = format_repair_prompt(file_path, &base_code, &turn2_diag);
    Ok(Turn2PromptSpec {
        case,
        base_code,
        turn2_diag,
        prompt_bytes,
        fell_back_to_original: fell_back,
    })
}

/// Build a Turn-2 `<|diag|>` feedback prompt on `original_code` with an explicit guard directive
/// (`[api_guard: ...]` or `[quality_guard: ...]`), preserving original diagnostics within budget.
pub fn build_turn2_guard_prompt(
    file_path: &str,
    original_code: &str,
    original_diag: &str,
    case: Turn2Case,
    guard_header: &str,
    max_prompt_bytes: Option<usize>,
) -> Turn2PromptSpec {
    let overhead = 6 + file_path.len() + format_numbered_source(original_code).len();
    let turn2_diag = if let Some(limit) = max_prompt_bytes {
        let diag_budget = limit.saturating_sub(overhead);
        fit_diag_to_budget(guard_header, original_diag, Some(diag_budget))
    } else {
        fit_diag_to_budget(guard_header, original_diag, None)
    };
    let prompt_bytes = format_repair_prompt(file_path, original_code, &turn2_diag);
    Turn2PromptSpec {
        case,
        base_code: original_code.to_string(),
        turn2_diag,
        prompt_bytes,
        fell_back_to_original: false,
    }
}

/// Extract candidate completion text from generated bytes (matches `protocol.extract_repair_completion`).
pub fn extract_repair_completion(raw_bytes: &[u8]) -> String {
    let mut slice = raw_bytes;
    if let Some(pos) = slice.iter().rposition(|&b| b == DIFF_NEW_BYTE) {
        slice = &slice[pos + 1..];
    }
    if let Some(pos) = slice.iter().position(|&b| b == EOS_BYTE) {
        slice = &slice[..pos];
    }
    decode_bytes(slice, false, true)
}

fn parse_header(line: &str) -> Option<(usize, Option<usize>, HunkOp)> {
    let trimmed = line.trim();
    let rest = trimmed.strip_prefix("@L")?;
    let (range_part, op_part) = rest.split_once(char::is_whitespace)?;
    let op = match op_part.trim() {
        "s" => HunkOp::Span,
        "r" => HunkOp::Replace,
        "i" => HunkOp::Insert,
        "d" => HunkOp::Delete,
        _ => return None,
    };
    if let Some((start_s, end_s)) = range_part.split_once("-L") {
        if start_s.is_empty()
            || end_s.is_empty()
            || !start_s.bytes().all(|b| b.is_ascii_digit())
            || !end_s.bytes().all(|b| b.is_ascii_digit())
        {
            return None;
        }
        let s = start_s.parse::<usize>().ok()?;
        let e = end_s.parse::<usize>().ok()?;
        Some((s, Some(e), op))
    } else {
        if range_part.is_empty() || !range_part.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let s = range_part.parse::<usize>().ok()?;
        Some((s, None, op))
    }
}

/// Parse `patch_text` into a list of [`HunkEdit`] records (matching `hunk.parse_hunk_patch`).
#[allow(clippy::too_many_lines)]
pub fn parse_hunk_patch(patch_text: &str) -> Result<Vec<HunkEdit>, String> {
    if patch_text.trim().is_empty() {
        return Err("empty_patch".to_string());
    }
    let raw_lines: Vec<&str> = patch_text.lines().collect();
    let mut edits = Vec::new();
    let mut idx = 0usize;
    let n = raw_lines.len();

    while idx < n {
        let line = raw_lines[idx];
        if line.trim().is_empty() {
            idx += 1;
            continue;
        }
        let Some((start_line, end_opt, op)) = parse_header(line) else {
            return Err(format!("invalid_header(line={})", idx + 1));
        };
        let end_line = end_opt.unwrap_or(start_line);
        if end_line < start_line {
            return Err(format!("invalid_line_range(L{start_line}-L{end_line})"));
        }
        idx += 1;

        match op {
            HunkOp::Delete => {
                if idx < n && (raw_lines[idx].starts_with('+') || raw_lines[idx].starts_with('-')) {
                    return Err(format!("unexpected_body_for_delete(L{start_line})"));
                }
                edits.push(HunkEdit {
                    op,
                    start_line,
                    end_line,
                    old_span: String::new(),
                    new_lines: Vec::new(),
                });
            }
            HunkOp::Span => {
                if end_opt.is_some() {
                    return Err(format!(
                        "span_op_disallows_range(L{start_line}-L{end_line})"
                    ));
                }
                if idx + 1 >= n {
                    return Err(format!("truncated_span_hunk(L{start_line})"));
                }
                let minus_line = raw_lines[idx];
                let plus_line = raw_lines[idx + 1];
                let (Some(old_span), Some(new_span)) =
                    (minus_line.strip_prefix('-'), plus_line.strip_prefix('+'))
                else {
                    return Err(format!("malformed_span_body(L{start_line})"));
                };
                idx += 2;
                if idx < n && (raw_lines[idx].starts_with('+') || raw_lines[idx].starts_with('-')) {
                    return Err(format!("extra_body_for_span(L{start_line})"));
                }
                if old_span.is_empty() {
                    return Err(format!("empty_old_span(L{start_line})"));
                }
                if old_span == new_span {
                    return Err(format!("noop_span(L{start_line})"));
                }
                edits.push(HunkEdit {
                    op,
                    start_line,
                    end_line: start_line,
                    old_span: old_span.to_string(),
                    new_lines: vec![new_span.to_string()],
                });
            }
            HunkOp::Insert => {
                if end_opt.is_some() {
                    return Err(format!(
                        "insert_op_disallows_range(L{start_line}-L{end_line})"
                    ));
                }
                let mut plus = Vec::new();
                while idx < n {
                    if let Some(payload) = raw_lines[idx].strip_prefix('+') {
                        plus.push(payload.to_string());
                        idx += 1;
                    } else {
                        break;
                    }
                }
                if idx < n && raw_lines[idx].starts_with('-') {
                    return Err(format!("unexpected_minus_in_insert(L{start_line})"));
                }
                if plus.is_empty() {
                    return Err(format!("empty_insert_body(L{start_line})"));
                }
                edits.push(HunkEdit {
                    op,
                    start_line,
                    end_line: start_line,
                    old_span: String::new(),
                    new_lines: plus,
                });
            }
            HunkOp::Replace => {
                let mut plus = Vec::new();
                while idx < n {
                    if let Some(payload) = raw_lines[idx].strip_prefix('+') {
                        plus.push(payload.to_string());
                        idx += 1;
                    } else {
                        break;
                    }
                }
                if idx < n && raw_lines[idx].starts_with('-') {
                    return Err(format!("unexpected_minus_in_replace(L{start_line})"));
                }
                if plus.is_empty() {
                    return Err(format!("empty_replace_body(L{start_line})"));
                }
                edits.push(HunkEdit {
                    op,
                    start_line,
                    end_line,
                    old_span: String::new(),
                    new_lines: plus,
                });
            }
        }
    }

    if edits.is_empty() {
        return Err("empty_patch".to_string());
    }
    Ok(edits)
}

fn is_hws(c: char) -> bool {
    matches!(c, ' ' | '\t')
}

fn split_ws_runs(s: &str) -> Vec<(bool, usize, usize)> {
    let mut runs = Vec::new();
    let mut chars = s.char_indices();
    let Some((mut run_start, first_ch)) = chars.next() else {
        return runs;
    };
    let mut run_ws = is_hws(first_ch);
    for (idx, ch) in chars {
        let ch_ws = is_hws(ch);
        if ch_ws != run_ws {
            runs.push((run_ws, run_start, idx));
            run_start = idx;
            run_ws = ch_ws;
        }
    }
    runs.push((run_ws, run_start, s.len()));
    runs
}

fn ws_run_diff(a: &str, b: &str) -> usize {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let common = ab.len().min(bb.len());
    let subs = (0..common).filter(|&i| ab[i] != bb[i]).count();
    ab.len().abs_diff(bb.len()) + subs
}

fn try_common_edge_trim_snap(
    line: &str,
    old_span: &str,
    new_span: &str,
) -> Option<(String, String)> {
    let old_chars: Vec<char> = old_span.chars().collect();
    let new_chars: Vec<char> = new_span.chars().collect();
    let old_len = old_chars.len();
    let new_len = new_chars.len();

    for total_trim in 1..=2 {
        if old_len < total_trim + 2 || new_len < total_trim {
            continue;
        }
        let mut best: Option<(String, String, String)> = None;
        for lead in (0..=total_trim).rev() {
            let trail = total_trim - lead;
            if old_chars[..lead] != new_chars[..lead]
                || old_chars[old_len - trail..] != new_chars[new_len - trail..]
            {
                continue;
            }
            let trimmed_old: String = old_chars[lead..old_len - trail].iter().collect();
            if trimmed_old.trim().is_empty() {
                continue;
            }
            let trimmed_new: String = new_chars[lead..new_len - trail].iter().collect();
            // Do not expose a dangling whitespace boundary after stripping non-whitespace
            // characters or when the replacement drops the whitespace separator.
            if lead > 0
                && trimmed_old.starts_with(is_hws)
                && !(old_chars[..lead].iter().all(|&c| is_hws(c))
                    && trimmed_new.starts_with(is_hws))
            {
                continue;
            }
            if trail > 0
                && trimmed_old.ends_with(is_hws)
                && !(old_chars[old_len - trail..].iter().all(|&c| is_hws(c))
                    && trimmed_new.ends_with(is_hws))
            {
                continue;
            }
            if line.matches(&trimmed_old).count() != 1 {
                continue;
            }
            let result_line = line.replacen(&trimmed_old, &trimmed_new, 1);
            if let Some((_, _, ref prev_line)) = best {
                if *prev_line != result_line {
                    return None;
                }
            } else {
                best = Some((trimmed_old, trimmed_new, result_line));
            }
        }
        if let Some((trimmed_old, trimmed_new, _)) = best {
            return Some((trimmed_old, trimmed_new));
        }
    }
    None
}

fn try_whitespace_normalized_snap(
    line: &str,
    old_span: &str,
    new_span: &str,
) -> Option<(String, String)> {
    let old_runs = split_ws_runs(old_span);
    let m = old_runs.len();
    if m < 3 || old_runs[0].0 || old_runs[m - 1].0 {
        return None;
    }
    let line_runs = split_ws_runs(line);
    if line_runs.len() < m {
        return None;
    }

    let o_first = &old_span[old_runs[0].1..old_runs[0].2];
    let o_last = &old_span[old_runs[m - 1].1..old_runs[m - 1].2];
    let mut sole_match: Option<(usize, usize, usize)> = None;

    for k in 0..=line_runs.len() - m {
        if line_runs[k].0 {
            continue;
        }
        let l_first = &line[line_runs[k].1..line_runs[k].2];
        if !l_first.ends_with(o_first) {
            continue;
        }
        let l_last = &line[line_runs[k + m - 1].1..line_runs[k + m - 1].2];
        if !l_last.starts_with(o_last) {
            continue;
        }

        let mut total_ws_diff = 0usize;
        let mut matched = true;
        for j in 1..m - 1 {
            let (is_ws, os, oe) = old_runs[j];
            let (_, ls, le) = line_runs[k + j];
            let o_seg = &old_span[os..oe];
            let l_seg = &line[ls..le];
            if is_ws {
                total_ws_diff += ws_run_diff(o_seg, l_seg);
            } else if o_seg != l_seg {
                matched = false;
                break;
            }
        }
        if !matched {
            continue;
        }
        if sole_match.is_some() {
            return None;
        }
        let start = line_runs[k].2 - o_first.len();
        let end = line_runs[k + m - 1].1 + o_last.len();
        sole_match = Some((start, end, total_ws_diff));
    }

    let (start, end, diff) = sole_match?;
    if !(1..=2).contains(&diff) {
        return None;
    }
    let matched_slice = &line[start..end];
    if matched_slice == new_span {
        return None;
    }
    Some((matched_slice.to_string(), new_span.to_string()))
}

/// Deterministically snap an unmatched `s` span `(old_span, new_span)` on `line`
/// via 1-2 char common-edge trim (`Edge`/`Auto`) or 1-2 char internal whitespace run
/// normalization (`Auto`). Returns `None` on any ambiguity, noop, or unsafe match.
///
/// Exact specification parity with Python `hunk.try_safe_span_snap`.
pub fn try_safe_span_snap(
    line: &str,
    old_span: &str,
    new_span: &str,
    mode: SpanSnapMode,
) -> Option<(String, String)> {
    if mode == SpanSnapMode::Off || old_span.is_empty() || old_span == new_span {
        return None;
    }
    if let Some(snapped) = try_common_edge_trim_snap(line, old_span, new_span) {
        return Some(snapped);
    }
    if mode == SpanSnapMode::Auto {
        return try_whitespace_normalized_snap(line, old_span, new_span);
    }
    None
}

/// Strictly validate and deterministically apply `patch_text` to `buggy_code`.
pub fn apply_hunk_patch(buggy_code: &str, patch_text: &str) -> HunkApplyResult {
    apply_hunk_patch_with_options(buggy_code, patch_text, HunkApplyOptions::strict())
}

/// Validate and apply `patch_text` to `buggy_code` with configurable safe unique-offset and span-snap resolution.
///
/// Exact specification parity with Python `hunk.apply_hunk_patch`.
#[allow(clippy::too_many_lines)]
pub fn apply_hunk_patch_with_options(
    buggy_code: &str,
    patch_text: &str,
    opts: HunkApplyOptions,
) -> HunkApplyResult {
    let patch_bytes = patch_text.len();
    let edits = match parse_hunk_patch(patch_text) {
        Ok(e) => e,
        Err(err) => {
            return HunkApplyResult {
                ok: false,
                patched_code: String::new(),
                error: err,
                num_hunks: 0,
                patch_bytes,
                unique_offset_resolutions: 0,
                span_snap_resolutions: 0,
            };
        }
    };

    let orig_lines: Vec<&str> = buggy_code.lines().collect();
    let num_lines = orig_lines.len();
    let trailing_nl = buggy_code.ends_with('\n');
    let num_hunks = edits.len();

    let fail = |error: String| HunkApplyResult {
        ok: false,
        patched_code: String::new(),
        error,
        num_hunks,
        patch_bytes,
        unique_offset_resolutions: 0,
        span_snap_resolutions: 0,
    };

    let mut span_by_line: BTreeMap<usize, Vec<&HunkEdit>> = BTreeMap::new();
    let mut range_by_start: BTreeMap<usize, &HunkEdit> = BTreeMap::new();
    let mut covered_by_range: HashSet<usize> = HashSet::new();
    let mut strictly_inside_range: HashSet<usize> = HashSet::new();
    let mut inserts_after: BTreeMap<usize, &[String]> = BTreeMap::new();

    for ed in &edits {
        match ed.op {
            HunkOp::Insert => {
                if ed.start_line > num_lines {
                    return fail(format!(
                        "line_out_of_range(L{}, max={num_lines})",
                        ed.start_line
                    ));
                }
                if inserts_after.insert(ed.start_line, &ed.new_lines).is_some() {
                    return fail(format!("overlapping_insert(L{})", ed.start_line));
                }
            }
            HunkOp::Span => {
                if ed.start_line < 1 || ed.start_line > num_lines {
                    return fail(format!(
                        "line_out_of_range(L{}, max={num_lines})",
                        ed.start_line
                    ));
                }
                span_by_line.entry(ed.start_line).or_default().push(ed);
            }
            HunkOp::Replace | HunkOp::Delete => {
                if ed.start_line < 1 || ed.end_line > num_lines {
                    return fail(format!(
                        "line_out_of_range(L{}-L{}, max={num_lines})",
                        ed.start_line, ed.end_line
                    ));
                }
                for ln in ed.start_line..=ed.end_line {
                    if !covered_by_range.insert(ln) {
                        return fail(format!("overlapping_hunks(L{ln})"));
                    }
                }
                for ln in ed.start_line..ed.end_line {
                    strictly_inside_range.insert(ln);
                }
                range_by_start.insert(ed.start_line, ed);
            }
        }
    }

    for &ln in span_by_line.keys() {
        if covered_by_range.contains(&ln) {
            return fail(format!("overlapping_span_and_range(L{ln})"));
        }
    }
    for &anc in inserts_after.keys() {
        if strictly_inside_range.contains(&anc) {
            return fail(format!("overlapping_insert_in_range(L{anc})"));
        }
    }

    // Pre-resolve span edits (strict exact line match, optional unique-only nearby offset,
    // and optional safe unique intra-line span snap).
    let original_span_lines: HashSet<usize> = span_by_line.keys().copied().collect();
    let mut resolved_span_by_line: BTreeMap<usize, Vec<(String, String)>> = BTreeMap::new();
    let mut unique_offset_resolutions = 0usize;
    let mut span_snap_resolutions = 0usize;

    for (&orig_ln, spans) in &span_by_line {
        let orig_line_text = orig_lines[orig_ln - 1];
        for &ed in spans {
            let hits = orig_line_text.matches(&ed.old_span).count();
            if hits == 1 {
                resolved_span_by_line
                    .entry(orig_ln)
                    .or_default()
                    .push((ed.old_span.clone(), ed.new_lines[0].clone()));
                continue;
            }
            if hits > 1 {
                return fail(format!("span_not_unique(L{orig_ln}, count={hits})"));
            }
            // hits == 0: first try safe unique-only nearby offset resolution if enabled.
            let mut relocated_ln: Option<usize> = None;
            if opts.allow_unique_offset
                && opts.max_line_offset > 0
                && ed.old_span.trim().chars().count() >= 3
            {
                let mut total_hits = 0usize;
                let mut sole_line = 0usize;
                for (idx, cand_text) in orig_lines.iter().enumerate() {
                    let c = cand_text.matches(&ed.old_span).count();
                    if c > 0 {
                        total_hits += c;
                        sole_line = idx + 1;
                        if total_hits > 1 {
                            break;
                        }
                    }
                }
                if total_hits == 1
                    && sole_line.abs_diff(orig_ln) <= opts.max_line_offset
                    && !covered_by_range.contains(&sole_line)
                    && !original_span_lines.contains(&sole_line)
                    && !resolved_span_by_line.contains_key(&sole_line)
                {
                    relocated_ln = Some(sole_line);
                }
            }
            if let Some(dest_ln) = relocated_ln {
                resolved_span_by_line
                    .entry(dest_ln)
                    .or_default()
                    .push((ed.old_span.clone(), ed.new_lines[0].clone()));
                unique_offset_resolutions += 1;
                continue;
            }
            // Next try safe unique intra-line span snap on the target line.
            if let Some((snapped_old, snapped_new)) = try_safe_span_snap(
                orig_line_text,
                &ed.old_span,
                &ed.new_lines[0],
                opts.span_snap,
            ) {
                resolved_span_by_line
                    .entry(orig_ln)
                    .or_default()
                    .push((snapped_old, snapped_new));
                span_snap_resolutions += 1;
                continue;
            }
            return fail(format!("span_not_found(L{orig_ln})"));
        }
    }

    let mut out_lines: Vec<String> = Vec::with_capacity(num_lines + 8);
    if let Some(ins) = inserts_after.get(&0) {
        out_lines.extend(ins.iter().cloned());
    }

    let mut cur_line_no = 1usize;
    while cur_line_no <= num_lines {
        if let Some(ed) = range_by_start.get(&cur_line_no) {
            if ed.op == HunkOp::Replace {
                out_lines.extend(ed.new_lines.iter().cloned());
            }
            if let Some(ins) = inserts_after.get(&ed.end_line) {
                out_lines.extend(ins.iter().cloned());
            }
            cur_line_no = ed.end_line + 1;
            continue;
        }

        let mut line_text = orig_lines[cur_line_no - 1].to_string();
        if let Some(spans) = resolved_span_by_line.get(&cur_line_no) {
            for (old_span, new_span) in spans {
                let hits = line_text.matches(old_span.as_str()).count();
                if hits == 0 {
                    return fail(format!("span_not_found(L{cur_line_no})"));
                }
                if hits > 1 {
                    return fail(format!("span_not_unique(L{cur_line_no}, count={hits})"));
                }
                line_text = line_text.replacen(old_span.as_str(), new_span.as_str(), 1);
            }
        }
        out_lines.push(line_text);
        if let Some(ins) = inserts_after.get(&cur_line_no) {
            out_lines.extend(ins.iter().cloned());
        }
        cur_line_no += 1;
    }

    let mut patched_code = out_lines.join("\n");
    if trailing_nl && !out_lines.is_empty() {
        patched_code.push('\n');
    }
    if patched_code == buggy_code {
        return fail("noop_patch".to_string());
    }

    HunkApplyResult {
        ok: true,
        patched_code,
        error: String::new(),
        num_hunks,
        patch_bytes,
        unique_offset_resolutions,
        span_snap_resolutions,
    }
}

/// Render a clean unified diff (`--- a/<path>` / `+++ b/<path>`) between `original` and `patched`.
pub fn format_unified_diff(original: &str, patched: &str, logical_path: &str) -> String {
    #[derive(Clone, Copy)]
    enum DiffOp<'a> {
        Eq(&'a str),
        Del(&'a str),
        Ins(&'a str),
    }

    if original == patched {
        return String::new();
    }
    let old_lines: Vec<&str> = original.lines().collect();
    let new_lines: Vec<&str> = patched.lines().collect();

    let old_len = old_lines.len();
    let new_len = new_lines.len();
    let mut dp = vec![vec![0usize; new_len + 1]; old_len + 1];
    for row in (0..old_len).rev() {
        for col in (0..new_len).rev() {
            dp[row][col] = if old_lines[row] == new_lines[col] {
                dp[row + 1][col + 1] + 1
            } else {
                dp[row + 1][col].max(dp[row][col + 1])
            };
        }
    }

    let mut ops = Vec::with_capacity(old_len + new_len);
    let (mut row, mut col) = (0, 0);
    while row < old_len && col < new_len {
        if old_lines[row] == new_lines[col] {
            ops.push(DiffOp::Eq(old_lines[row]));
            row += 1;
            col += 1;
        } else if dp[row + 1][col] >= dp[row][col + 1] {
            ops.push(DiffOp::Del(old_lines[row]));
            row += 1;
        } else {
            ops.push(DiffOp::Ins(new_lines[col]));
            col += 1;
        }
    }
    while row < old_len {
        ops.push(DiffOp::Del(old_lines[row]));
        row += 1;
    }
    while col < new_len {
        ops.push(DiffOp::Ins(new_lines[col]));
        col += 1;
    }

    let mut out = String::new();
    let _ = writeln!(out, "--- a/{logical_path}");
    let _ = writeln!(out, "+++ b/{logical_path}");
    let _ = writeln!(out, "@@ -1,{old_len} +1,{new_len} @@");
    for op in ops {
        match op {
            DiffOp::Eq(line) => {
                let _ = writeln!(out, " {line}");
            }
            DiffOp::Del(line) => {
                let _ = writeln!(out, "-{line}");
            }
            DiffOp::Ins(line) => {
                let _ = writeln!(out, "+{line}");
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbered_source_and_hunk_applier_handle_all_ops() {
        let code = "pub fn f() {\n    let used = 0;\n    used += 1;\n}\n";
        let numbered = format_numbered_source(code);
        assert!(numbered.starts_with("01| pub fn f() {\n02|     let used = 0;\n"));

        let res_s = apply_hunk_patch(code, "@L02 s\n-let used\n+let mut used\n");
        assert!(res_s.ok, "err={}", res_s.error);
        assert!(res_s.patched_code.contains("let mut used = 0;"));

        let res_i = apply_hunk_patch(code, "@L01 i\n+    // guard\n");
        assert!(res_i.ok, "err={}", res_i.error);
        assert!(res_i.patched_code.contains("pub fn f() {\n    // guard\n"));

        let res_r = apply_hunk_patch(code, "@L02-L03 r\n+    let _ = 1;\n");
        assert!(res_r.ok, "err={}", res_r.error);
        assert_eq!(res_r.patched_code, "pub fn f() {\n    let _ = 1;\n}\n");

        let res_d = apply_hunk_patch(code, "@L03 d\n");
        assert!(res_d.ok);
        assert!(!res_d.patched_code.contains("used += 1"));

        // Non-unique, noop, and out-of-range must fail cleanly
        assert!(!apply_hunk_patch("let a = a;\n", "@L01 s\n-a\n+b\n").ok);
        assert!(!apply_hunk_patch(code, "@L02 s\n-let used\n+let used\n").ok);
        assert!(!apply_hunk_patch(code, "@L99 d\n").ok);
    }

    #[test]
    fn turn2_diag_prompt_handles_case_a_case_b_and_zero_truncation() {
        let orig = "pub fn f() -> i32 {\n    let acc = 0;\n    acc += 1;\n    acc;\n}\n";
        let v1 = "pub fn f() -> i32 {\n    let mut acc = 0;\n    acc += 1;\n    acc;\n}\n";
        let orig_diag = "src/f.rs:3:5: error: [E0384] cannot assign twice\n";
        let v1_diag = "src/f.rs:1:15: error: [E0308] mismatched types\n";

        let spec_a = build_turn2_repair_prompt(
            "src/f.rs",
            orig,
            orig_diag,
            true,
            v1,
            "",
            false,
            &[],
            v1_diag,
            Some(DEFAULT_TURN2_MAX_PROMPT_BYTES),
        )
        .unwrap();
        assert_eq!(spec_a.case, Turn2Case::CompileFail);
        assert_eq!(spec_a.base_code, v1);
        assert!(!spec_a.fell_back_to_original);
        assert!(spec_a.turn2_diag.starts_with("[turn2: compile_fail]\n"));
        assert!(spec_a.turn2_diag.contains("[E0308]"));
        assert_eq!(spec_a.prompt_bytes.first().copied(), Some(BOS_BYTE));
        assert_eq!(spec_a.prompt_bytes.last().copied(), Some(DIFF_NEW_BYTE));
        assert!(spec_a.prompt_bytes.contains(&DIAG_BYTE));

        let huge_diag = (1..=30)
            .map(|i| {
                format!("src/f.rs:{i}:1: error: 型の不一致_{i}_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx")
            })
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        let spec_b = build_turn2_repair_prompt(
            "src/f.rs",
            orig,
            &huge_diag,
            false,
            "",
            "noop_span(L2)",
            false,
            &[],
            "",
            Some(360),
        )
        .unwrap();
        assert_eq!(spec_b.case, Turn2Case::ApplyFail);
        assert_eq!(spec_b.base_code, orig);
        assert!(spec_b.prompt_bytes.len() <= 360);
        assert_eq!(spec_b.prompt_bytes.last().copied(), Some(DIFF_NEW_BYTE));
        assert!(spec_b.turn2_diag.starts_with("[apply_error: noop_span(L2)"));

        // Oversized code_v1 falls back cleanly to original_code without truncating controls.
        let mut bloated = String::from(v1);
        for i in 0..50 {
            let _ = writeln!(bloated, "    let pad_{i} = {i};");
        }
        let fallback_spec = build_turn2_repair_prompt(
            "src/f.rs",
            orig,
            orig_diag,
            true,
            &bloated,
            "",
            false,
            &[],
            v1_diag,
            Some(420),
        )
        .unwrap();
        assert!(fallback_spec.fell_back_to_original);
        assert_eq!(fallback_spec.case, Turn2Case::ApplyFail);
        assert_eq!(fallback_spec.base_code, orig);
        assert!(fallback_spec.prompt_bytes.len() <= 420);
        assert!(
            fallback_spec
                .turn2_diag
                .contains("[apply_error: code_v1_too_long]")
        );
    }

    #[test]
    fn unique_offset_resolution_matches_python_golden_specification() {
        let code = concat!(
            "pub fn compute(n: i32) -> i32 {\n",
            "    let base_val = n * 2;\n",
            "    let mut sum = 0;\n",
            "    let dup = 1;\n",
            "    sum += base_val + dup;\n",
            "    let dup_two = dup;\n",
            "    let far_target = 99;\n",
            "    sum + dup_two + far_target\n",
            "}\n",
        );
        let patch_ok = "@L04 s\n-let base_val = n * 2;\n+let base_val = n * 3;\n";
        let strict_res = apply_hunk_patch(code, patch_ok);
        assert!(!strict_res.ok);
        assert_eq!(strict_res.error, "span_not_found(L4)");

        let opts = HunkApplyOptions::unique_offset(3);
        let safe_res = apply_hunk_patch_with_options(code, patch_ok, opts);
        assert!(safe_res.ok, "err={}", safe_res.error);
        assert_eq!(safe_res.unique_offset_resolutions, 1);
        assert!(
            safe_res
                .patched_code
                .contains("    let base_val = n * 3;\n")
        );

        // Ambiguous span (multiple occurrences across file) must be rejected.
        let ambig = apply_hunk_patch_with_options(code, "@L02 s\n-dup\n+dup_x\n", opts);
        assert!(!ambig.ok);
        assert_eq!(ambig.error, "span_not_found(L2)");

        // Unique span beyond max_line_offset=3 must be rejected.
        let far = apply_hunk_patch_with_options(
            code,
            "@L02 s\n-far_target = 99;\n+far_target = 42;\n",
            opts,
        );
        assert!(!far.ok);
        assert_eq!(far.error, "span_not_found(L2)");

        // Short trivial span (<3 non-whitespace chars) must be rejected.
        let short = apply_hunk_patch_with_options(code, "@L06 s\n-99\n+42\n", opts);
        assert!(!short.ok);
        assert_eq!(short.error, "span_not_found(L6)");

        // Collision with range op (@L02 d) must be rejected.
        let collide = apply_hunk_patch_with_options(
            code,
            "@L02 d\n@L04 s\n-let base_val = n * 2;\n+let base_val = n * 3;\n",
            opts,
        );
        assert!(!collide.ok);
        assert_eq!(collide.error, "span_not_found(L4)");
    }

    #[test]
    fn case_b_anchor_hint_matches_python_golden_specification() {
        let code = concat!(
            "pub fn tally(items: &[i32]) -> i32 {\n",
            "    let mut acc = 0;\n",
            "    let scale = 2;\n",
            "    for &v in items {\n",
            "        acc += v * scale;\n",
            "    }\n",
            "    let total = acc;\n",
            "    total += 1;\n",
            "    total\n",
            "}\n",
        );
        let diag =
            "src/tally.rs:8:5: error: [E0384] cannot assign twice to immutable variable `total`\n";
        let failed_patch = "@L08 s\n-let total = acc;\n+let mut total = acc;\n";

        let hint = extract_case_b_anchor_hint(code, "span_not_found(L8)", failed_patch, 3, 56, 180);
        assert_eq!(hint, "L06: } | L07: let total = acc; | L08: total += 1;");

        let spec = build_turn2_repair_prompt_with_hint(
            "src/tally.rs",
            code,
            diag,
            false,
            "",
            "span_not_found(L8)",
            failed_patch,
            false,
            &[],
            "",
            true,
            Some(DEFAULT_TURN2_MAX_PROMPT_BYTES),
        )
        .unwrap();
        assert_eq!(spec.case, Turn2Case::ApplyFail);
        assert!(spec.turn2_diag.starts_with(
            "[apply_error: span_not_found(L8); target_lines: L06: } | L07: let total = acc; | L08: total += 1;]\n"
        ));
        assert!(spec.turn2_diag.contains(diag));
        assert!(spec.prompt_bytes.len() <= DEFAULT_TURN2_MAX_PROMPT_BYTES);

        let legacy = build_turn2_repair_prompt_with_hint(
            "src/tally.rs",
            code,
            diag,
            false,
            "",
            "span_not_found(L8)",
            failed_patch,
            false,
            &[],
            "",
            false,
            Some(DEFAULT_TURN2_MAX_PROMPT_BYTES),
        )
        .unwrap();
        assert_eq!(
            legacy.turn2_diag,
            format!("[apply_error: span_not_found(L8)]\n{diag}")
        );
    }

    #[test]
    fn turn2_case_as_str_and_guard_prompt_budget_boundary() {
        assert_eq!(Turn2Case::CompileFail.as_str(), "compile_fail");
        assert_eq!(Turn2Case::ApplyFail.as_str(), "apply_fail");
        assert_eq!(Turn2Case::CheatRejected.as_str(), "cheat_rejected");
        assert_eq!(Turn2Case::ApiGuard.as_str(), "api_guard");
        assert_eq!(Turn2Case::QualityGuard.as_str(), "quality_guard");

        let code = "pub fn f(x: i32) -> i32 {\n    x\n}\n";
        let orig_diag = "f.rs:2:5: error[E0308]: line one\nf.rs:2:5: error[E0308]: line two with extra detail\n";
        let hdr = "[api_guard: preserve public signature `pub fn f(x: i32) -> i32`; fix body]";
        let tight_limit =
            6 + "f.rs".len() + format_numbered_source(code).len() + hdr.len() + 1 + 40;
        let spec = build_turn2_guard_prompt(
            "f.rs",
            code,
            orig_diag,
            Turn2Case::ApiGuard,
            hdr,
            Some(tight_limit),
        );
        assert_eq!(spec.case, Turn2Case::ApiGuard);
        assert!(spec.turn2_diag.starts_with(hdr));
        assert!(spec.prompt_bytes.len() <= tight_limit);
        // Should keep line 1 of orig_diag and clip line 2 rather than dropping everything
        assert!(spec.turn2_diag.contains("line one"));
        assert!(!spec.turn2_diag.contains("line two"));
    }

    #[test]
    fn safe_span_snap_edge_mode_accepts_1_and_2_char_common_edge_trims() {
        // Real Phase 10 failure: find_first_positive.rs (@L02 -(0) +(0).unwrap_or(0))
        let ffp = concat!(
            "pub fn first_positive(nums: &[i32]) -> i32 {\n",
            "    nums.iter().copied().find(|&x| x > 0)\n",
            "}\n",
        );
        let ffp_patch = "@L02 s\n-(0)\n+(0).unwrap_or(0)\n";
        assert!(!apply_hunk_patch(ffp, ffp_patch).ok);
        let off_res = apply_hunk_patch_with_options(
            ffp,
            ffp_patch,
            HunkApplyOptions::unique_offset(3).with_span_snap(SpanSnapMode::Off),
        );
        assert!(!off_res.ok);
        assert_eq!(off_res.error, "span_not_found(L2)");
        assert_eq!(off_res.span_snap_resolutions, 0);

        let edge_opts = HunkApplyOptions::unique_offset(3).with_span_snap(SpanSnapMode::Edge);
        let edge_res = apply_hunk_patch_with_options(ffp, ffp_patch, edge_opts);
        assert!(edge_res.ok, "err={}", edge_res.error);
        assert_eq!(edge_res.span_snap_resolutions, 1);
        assert_eq!(edge_res.unique_offset_resolutions, 0);
        assert_eq!(
            edge_res.patched_code,
            concat!(
                "pub fn first_positive(nums: &[i32]) -> i32 {\n",
                "    nums.iter().copied().find(|&x| x > 0).unwrap_or(0)\n",
                "}\n",
            )
        );

        // Trailing 1-char common trim (`;`)
        let trail1 = apply_hunk_patch_with_options(
            "    let x = 1\n",
            "@L01 s\n-let x = 1;\n+let mut x = 1;\n",
            edge_opts,
        );
        assert!(trail1.ok, "err={}", trail1.error);
        assert_eq!(trail1.patched_code, "    let mut x = 1\n");
        assert_eq!(trail1.span_snap_resolutions, 1);

        // Leading 2-char common trim (`((`)
        let lead2 =
            apply_hunk_patch_with_options(ffp, "@L02 s\n-((0)\n+((0).unwrap_or(0)\n", edge_opts);
        assert!(lead2.ok, "err={}", lead2.error);
        assert!(lead2.patched_code.contains("find(|&x| x > 0).unwrap_or(0)"));
        assert_eq!(lead2.span_snap_resolutions, 1);

        // Trailing 2-char common trim (`;;`)
        let trail2 =
            apply_hunk_patch_with_options("    foo()\n", "@L01 s\n-foo();;\n+bar();;\n", edge_opts);
        assert!(trail2.ok, "err={}", trail2.error);
        assert_eq!(trail2.patched_code, "    bar()\n");

        // Leading 1 + Trailing 1 common trim (`(` and `)`)
        let both11 = apply_hunk_patch_with_options(
            "    let y = foo + 1;\n",
            "@L01 s\n-(foo)\n+(foo_bar)\n",
            edge_opts,
        );
        assert!(both11.ok, "err={}", both11.error);
        assert_eq!(both11.patched_code, "    let y = foo_bar + 1;\n");

        // Token reduction via common-edge trim (`(` and `)`)
        let del_mid = apply_hunk_patch_with_options(
            "    let mut x = 1;\n",
            "@L01 s\n-(mut x)\n+(x)\n",
            edge_opts,
        );
        assert!(del_mid.ok, "err={}", del_mid.error);
        assert_eq!(del_mid.patched_code, "    let x = 1;\n");

        // Extra indentation spaces (all-whitespace edge trim preserving leading space)
        let indent_trim = apply_hunk_patch_with_options(
            " let x = 1;\n",
            "@L01 s\n-   let x = 1;\n+   let mut x = 1;\n",
            edge_opts,
        );
        assert!(indent_trim.ok, "err={}", indent_trim.error);
        assert_eq!(indent_trim.patched_code, " let mut x = 1;\n");

        // UTF-8 multi-byte boundary safety (1 char trim on Japanese bracket)
        let utf8_res = apply_hunk_patch_with_options(
            "let msg = \"abc\";\n",
            "@L01 s\n-「abc\n+「xyz\n",
            edge_opts,
        );
        assert!(utf8_res.ok, "err={}", utf8_res.error);
        assert_eq!(utf8_res.patched_code, "let msg = \"xyz\";\n");
    }

    #[test]
    fn safe_span_snap_edge_mode_whitespace_and_empty_replacement_boundaries() {
        let edge_opts = HunkApplyOptions::unique_offset(3).with_span_snap(SpanSnapMode::Edge);

        // Extra trailing spaces (all-whitespace trailing edge trim preserving trailing space)
        let trail_indent_trim = apply_hunk_patch_with_options(
            "let x = 1; \n",
            "@L01 s\n-let x = 1;   \n+let mut x = 1;   \n",
            edge_opts,
        );
        assert!(trail_indent_trim.ok, "err={}", trail_indent_trim.error);
        assert_eq!(trail_indent_trim.patched_code, "let mut x = 1; \n");

        // Untrimmed edge may still legitimately start/end with whitespace (lead=0 / trail=0)
        let untrimmed_lead_ws =
            apply_hunk_patch_with_options("x foo\n", "@L01 s\n- foo;\n+bar;\n", edge_opts);
        assert!(untrimmed_lead_ws.ok, "err={}", untrimmed_lead_ws.error);
        assert_eq!(untrimmed_lead_ws.patched_code, "xbar\n");

        let untrimmed_trail_ws =
            apply_hunk_patch_with_options("foo x\n", "@L01 s\n-(foo \n+(bar\n", edge_opts);
        assert!(untrimmed_trail_ws.ok, "err={}", untrimmed_trail_ws.error);
        assert_eq!(untrimmed_trail_ws.patched_code, "barx\n");

        // Boundary where new_span.len() == total_trim (trimmed_new becomes empty)
        let exact_trim_del =
            apply_hunk_patch_with_options("let ab = 1;\n", "@L01 s\n-(ab\n+(\n", edge_opts);
        assert!(exact_trim_del.ok, "err={}", exact_trim_del.error);
        assert_eq!(exact_trim_del.patched_code, "let  = 1;\n");

        // Boundary where new_span is empty (< total_trim) must not panic or match
        assert!(
            !apply_hunk_patch_with_options("let abc = 1;\n", "@L01 s\n-(abc)\n+\n", edge_opts).ok
        );

        // Trailing non-whitespace trim leaving trailing space even if new_span ends with space -> MUST reject
        assert!(
            !apply_hunk_patch_with_options(
                "let x = 1;  y\n",
                "@L01 s\n-let x = 1;  )\n+let mut x = 1; )\n",
                edge_opts,
            )
            .ok
        );
    }

    #[test]
    fn safe_span_snap_edge_mode_rejects_ambiguous_short_whitespace_noncommon_and_3char() {
        let edge_opts = HunkApplyOptions::unique_offset(3).with_span_snap(SpanSnapMode::Edge);

        // Multiple occurrences of trimmed span on target line -> MUST reject
        let dup_res = apply_hunk_patch_with_options(
            "    f(x > 0) + g(y > 0)\n",
            "@L01 s\n-(0)\n+(0).unwrap_or(0)\n",
            edge_opts,
        );
        assert!(!dup_res.ok);
        assert_eq!(dup_res.error, "span_not_found(L1)");

        // Ambiguous same-budget candidates `(1, 0)` vs `(0, 1)` producing different lines -> MUST reject
        let ambig_budget =
            apply_hunk_patch_with_options("x(foo + foo)y\n", "@L01 s\n-(foo)\n+(bar)\n", edge_opts);
        assert!(!ambig_budget.ok);
        assert_eq!(ambig_budget.error, "span_not_found(L1)");

        // Remaining trimmed_old has length 1 (< 2) -> MUST reject
        let short_rem =
            apply_hunk_patch_with_options("let b = 1;\n", "@L01 s\n-ab\n+ac\n", edge_opts);
        assert!(!short_rem.ok);

        // Remaining trimmed_old is whitespace-only -> MUST reject
        let ws_only = apply_hunk_patch_with_options("a  b\n", "@L01 s\n-x  \n+x   \n", edge_opts);
        assert!(!ws_only.ok);

        // Non-common leading edge (`(` vs `[`) -> MUST reject
        let non_common_lead = apply_hunk_patch_with_options(
            "    find(|&x| x > 0)\n",
            "@L01 s\n-(0)\n+[0).unwrap_or(0)\n",
            edge_opts,
        );
        assert!(!non_common_lead.ok);

        // Non-common trailing edge (`;` vs `,`) -> MUST reject
        let non_common_trail = apply_hunk_patch_with_options(
            "    let x = 1\n",
            "@L01 s\n-let x = 1;\n+let mut x = 1,\n",
            edge_opts,
        );
        assert!(!non_common_trail.ok);

        // 3-char edge mismatch -> MUST reject (cap is strictly 1..=2)
        let three_char = apply_hunk_patch_with_options(
            "    nums.iter().copied().find(|&x| x > 0)\n",
            "@L01 s\n-(((0)\n+(((0).unwrap_or(0)\n",
            edge_opts,
        );
        assert!(!three_char.ok);

        // Exact span_not_unique (hits > 1) must still fail with span_not_unique, never snap
        let exact_dup = apply_hunk_patch_with_options(
            "let a = foo + foo;\n",
            "@L01 s\n-foo\n+bar\n",
            edge_opts,
        );
        assert!(!exact_dup.ok);
        assert_eq!(exact_dup.error, "span_not_unique(L1, count=2)");

        // Direct noop guard on try_safe_span_snap
        assert!(try_safe_span_snap("abc", "(bc", "(bc", SpanSnapMode::Edge).is_none());
        assert!(try_safe_span_snap("abc", "(bc", "(xy", SpanSnapMode::Off).is_none());

        // Edge trim must never drop a word-separating space and merge tokens (`a b` -> `ac`).
        assert!(!apply_hunk_patch_with_options("a b\n", "@L01 s\n-a  b\n+a c\n", edge_opts).ok);
        assert!(!apply_hunk_patch_with_options("b a\n", "@L01 s\n-b  a\n+c a\n", edge_opts).ok);
    }

    #[test]
    fn safe_span_snap_auto_mode_whitespace_normalization_and_strict_rejections() {
        let edge_opts = HunkApplyOptions::unique_offset(3).with_span_snap(SpanSnapMode::Edge);
        let auto_opts = HunkApplyOptions::unique_offset(3).with_span_snap(SpanSnapMode::Auto);

        // 1-space extra inside span: rejected by Edge, accepted by Auto
        let code = "    if x > 0 {\n";
        let patch_ws1 = "@L01 s\n-x  > 0\n+x >= 0\n";
        assert!(!apply_hunk_patch_with_options(code, patch_ws1, edge_opts).ok);
        let res_ws1 = apply_hunk_patch_with_options(code, patch_ws1, auto_opts);
        assert!(res_ws1.ok, "err={}", res_ws1.error);
        assert_eq!(res_ws1.patched_code, "    if x >= 0 {\n");
        assert_eq!(res_ws1.span_snap_resolutions, 1);

        // 2-space total diff across two internal gaps (`1 + 1 = 2`)
        let res_ws2 = apply_hunk_patch_with_options(
            "    let a = 1;\n",
            "@L01 s\n-a  =  1\n+a = 2\n",
            auto_opts,
        );
        assert!(res_ws2.ok, "err={}", res_ws2.error);
        assert_eq!(res_ws2.patched_code, "    let a = 2;\n");

        // Minimal 3-run span (`m == 3`) on an exact 3-run line (`line_runs.len() == m`)
        let res_m3 =
            apply_hunk_patch_with_options("let x\n", "@L01 s\n-let  x\n+let mut x\n", auto_opts);
        assert!(res_m3.ok, "err={}", res_m3.error);
        assert_eq!(res_m3.patched_code, "let mut x\n");

        // Combined length difference + tab/space substitution (`abs_diff=1 + subs=1 == 2` accepted; `2 + 1 == 3` rejected)
        let res_tab_len = apply_hunk_patch_with_options(
            "    let a = 1;\n",
            "@L01 s\n-a\t = 1\n+a = 2\n",
            auto_opts,
        );
        assert!(res_tab_len.ok, "err={}", res_tab_len.error);
        assert_eq!(res_tab_len.patched_code, "    let a = 2;\n");
        assert!(
            !apply_hunk_patch_with_options(
                "    let a = 1;\n",
                "@L01 s\n-a\t  = 1\n+a = 2\n",
                auto_opts,
            )
            .ok
        );

        // Leading or trailing whitespace in old_span is excluded from Mode B whitespace normalization
        assert!(
            try_safe_span_snap(
                "  let x = 1;",
                "  let  x",
                "  let mut x",
                SpanSnapMode::Auto
            )
            .is_none()
        );
        assert!(
            try_safe_span_snap("let x = 1;", "let  x ", "let mut x ", SpanSnapMode::Auto).is_none()
        );

        // Direct noop check on try_safe_span_snap under Auto mode
        assert!(
            try_safe_span_snap("    if x > 0 {", "x  > 0", "x > 0", SpanSnapMode::Auto).is_none()
        );

        // 3-space diff -> MUST reject
        assert!(
            !apply_hunk_patch_with_options(
                "    let a = 1;\n",
                "@L01 s\n-a    = 1\n+a = 2\n",
                auto_opts,
            )
            .ok
        );

        // Multiple whitespace-normalized matches on line (even if second has large ws diff) -> MUST reject
        assert!(
            !apply_hunk_patch_with_options(
                "    if x > 0 && x     > 0 {\n",
                "@L01 s\n-x  > 0\n+x >= 0\n",
                auto_opts,
            )
            .ok
        );

        // Noop after whitespace snap (`x  > 0` -> `x > 0` on line with `x > 0`) -> MUST reject
        assert!(
            !apply_hunk_patch_with_options(
                "    if x > 0 {\n",
                "@L01 s\n-x  > 0\n+x > 0\n",
                auto_opts,
            )
            .ok
        );

        // Exact nearby unique-offset takes precedence over same-line snap
        let multi = "pub fn f() -> i32 {\n    let target_v = 1;\n    let other = 1;\n    target_v + other\n}\n";
        let res_uoff = apply_hunk_patch_with_options(
            multi,
            "@L03 s\n-let target_v = 1;\n+let mut target_v = 1;\n",
            auto_opts,
        );
        assert!(res_uoff.ok, "err={}", res_uoff.error);
        assert_eq!(res_uoff.unique_offset_resolutions, 1);
        assert_eq!(res_uoff.span_snap_resolutions, 0);
        assert!(
            res_uoff
                .patched_code
                .contains("    let mut target_v = 1;\n")
        );
        assert_eq!(SpanSnapMode::Off.as_str(), "off");
        assert_eq!(SpanSnapMode::Edge.as_str(), "edge");
        assert_eq!(SpanSnapMode::Auto.as_str(), "auto");
    }
}
