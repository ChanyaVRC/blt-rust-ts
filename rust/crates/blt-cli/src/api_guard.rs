//! Deterministic public API signature guard, anti-stub quality scorer, and Best-of-K rerank helpers.
//!
//! Mirrors `src/blt_rust_ts/repair/api_guard.py` so Rust `blt-cli` and Python `blt-repair`
//! apply identical public-API protection and anti-stub scoring semantics.

use serde::{Deserialize, Serialize};

/// Policy governing public API signature changes during code repair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ApiGuardMode {
    /// Strictly prioritize candidates that preserve all public signatures;
    /// if Turn 1 only produces API-mutating candidates, request a body-only fix on Turn 2.
    /// Falls back to an API-mutating fix only when no API-preserving fix compiles
    /// (preserves legitimate signature repairs in benchmarks).
    #[default]
    Prefer,
    /// Reject any candidate that alters or removes an existing public signature.
    Strict,
    /// Disable public API signature preference/rejection.
    Off,
}

impl ApiGuardMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Prefer => "prefer",
            Self::Strict => "strict",
            Self::Off => "off",
        }
    }
}

/// Extracted public declaration header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PublicSignature {
    pub kind: String,
    pub name: String,
    pub header: String,
}

/// Comparison result between original and candidate public API signatures.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ApiGuardReport {
    pub api_preserved: bool,
    pub original_signatures: Vec<PublicSignature>,
    pub violations: Vec<String>,
    pub primary_original_header: Option<String>,
}

/// Anti-stub and idiomatic fallback quality assessment for a candidate patch.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct QualityReport {
    pub has_unnatural_stub: bool,
    pub stub_reasons: Vec<String>,
    pub idiomatic_bonus: f64,
    pub idiomatic_signals: Vec<String>,
}

fn is_rust_ident_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_'
}

fn is_ts_ident_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_' || ch == '$'
}

fn normalize_ws(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Strip `//` and `/* ... */` comments outside string literals while preserving line structure.
///
/// For Rust, single quotes are not treated as multi-char strings so lifetimes (`'a`) stay intact.
pub fn strip_comments(language: &str, code: &str) -> String {
    let chars: Vec<char> = code.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(code.len());
    let mut i = 0usize;
    let is_rust = language == "rust";

    while i < n {
        let ch = chars[i];
        // Double-quoted string literal (both Rust and TS).
        if ch == '"' {
            out.push(ch);
            i += 1;
            while i < n {
                let c = chars[i];
                out.push(c);
                i += 1;
                if c == '\\' && i < n {
                    out.push(chars[i]);
                    i += 1;
                } else if c == '"' {
                    break;
                }
            }
            continue;
        }
        // Single-quoted or template string literal (TS only; Rust uses `'a` for lifetimes).
        if !is_rust && (ch == '\'' || ch == '`') {
            let quote = ch;
            out.push(ch);
            i += 1;
            while i < n {
                let c = chars[i];
                out.push(c);
                i += 1;
                if c == '\\' && i < n {
                    out.push(chars[i]);
                    i += 1;
                } else if c == quote {
                    break;
                }
            }
            continue;
        }
        // Line comment
        if ch == '/' && i + 1 < n && chars[i + 1] == '/' {
            i += 2;
            while i < n && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        // Block comment (preserve newlines)
        if ch == '/' && i + 1 < n && chars[i + 1] == '*' {
            i += 2;
            while i + 1 < n && !(chars[i] == '*' && chars[i + 1] == '/') {
                if chars[i] == '\n' {
                    out.push('\n');
                }
                i += 1;
            }
            if i + 1 < n {
                i += 2;
            } else {
                i = n;
            }
            continue;
        }
        out.push(ch);
        i += 1;
    }
    out
}

/// Collect a declaration header from `start_idx` across lines until a top-level delimiter.
fn collect_header(lines: &[&str], start_idx: usize, stop_chars: &[char], is_ts: bool) -> String {
    let mut raw = String::new();
    let mut paren_depth: usize = 0;
    let mut bracket_depth: usize = 0;
    let mut angle_depth: usize = 0;

    for (offset, &line) in lines[start_idx..].iter().enumerate() {
        let slice = if offset == 0 {
            line.trim_start()
        } else {
            raw.push(' ');
            line.trim_start()
        };
        let chars: Vec<char> = slice.chars().collect();
        for (idx, &ch) in chars.iter().enumerate() {
            let prev = if idx > 0 { Some(chars[idx - 1]) } else { None };
            let next = chars.get(idx + 1).copied();

            if paren_depth == 0
                && bracket_depth == 0
                && angle_depth == 0
                && stop_chars.contains(&ch)
            {
                // In TS `=>` is a fat arrow, not an assignment `=`.
                if ch == '=' && is_ts && next == Some('>') {
                    raw.push(ch);
                    continue;
                }
                return normalize_ws(&raw);
            }

            match ch {
                '(' => paren_depth += 1,
                ')' => paren_depth = paren_depth.saturating_sub(1),
                '[' => bracket_depth += 1,
                ']' => bracket_depth = bracket_depth.saturating_sub(1),
                '<' => angle_depth += 1,
                '>' => {
                    // Do not let Rust `->` or TS `=>` close a generic `<...>`.
                    if prev != Some('-') && prev != Some('=') {
                        angle_depth = angle_depth.saturating_sub(1);
                    }
                }
                _ => {}
            }
            raw.push(ch);
        }
    }
    normalize_ws(&raw)
}

fn strip_word_prefix<'a>(s: &'a str, word: &str) -> Option<&'a str> {
    let rest = s.strip_prefix(word)?;
    if rest.starts_with(char::is_whitespace) {
        Some(rest.trim_start())
    } else {
        None
    }
}

fn extract_rust_public_sig(lines: &[&str], idx: usize, trimmed: &str) -> Option<PublicSignature> {
    let after_pub = trimmed.strip_prefix("pub")?;
    let rest = if let Some(paren_inner) = after_pub.strip_prefix('(') {
        let close_pos = paren_inner.find(')')?;
        let after_close = &paren_inner[close_pos + 1..];
        if !after_close.starts_with(char::is_whitespace) {
            return None;
        }
        after_close.trim_start()
    } else if after_pub.starts_with(char::is_whitespace) {
        after_pub.trim_start()
    } else {
        return None;
    };

    let mut cur = rest;
    for qual in ["async", "unsafe"] {
        if let Some(next) = strip_word_prefix(cur, qual) {
            cur = next;
        }
    }
    // `pub const fn foo(...)` is a `fn`, whereas `pub const MAX: usize = ...` is a `const`.
    if let Some(after_const) = strip_word_prefix(cur, "const")
        && strip_word_prefix(after_const, "fn").is_some()
    {
        cur = after_const;
    }

    let (kind, after_kw) = ["fn", "struct", "enum", "trait", "type", "const"]
        .into_iter()
        .find_map(|kw| strip_word_prefix(cur, kw).map(|after| (kw, after)))?;
    let name: String = after_kw
        .chars()
        .take_while(|&c| is_rust_ident_char(c))
        .collect();
    if name.is_empty() {
        return None;
    }
    let stop_chars: &[char] = match kind {
        "const" => &['=', ';'],
        "type" => &[';'],
        _ => &['{', ';'],
    };
    let header = collect_header(lines, idx, stop_chars, false);
    Some(PublicSignature {
        kind: kind.to_string(),
        name,
        header,
    })
}

fn extract_ts_public_sig(lines: &[&str], idx: usize, trimmed: &str) -> Option<PublicSignature> {
    let mut cur = strip_word_prefix(trimmed, "export")?;
    for qual in ["default", "declare", "abstract", "async"] {
        if let Some(next) = strip_word_prefix(cur, qual) {
            cur = next;
        }
    }

    let (kind, after_kw) = ["function", "interface", "type", "class", "const"]
        .into_iter()
        .find_map(|kw| strip_word_prefix(cur, kw).map(|after| (kw, after)))?;
    let name: String = after_kw
        .chars()
        .take_while(|&c| is_ts_ident_char(c))
        .collect();
    if name.is_empty() {
        return None;
    }
    let stop_chars: &[char] = match kind {
        "const" | "type" => &['=', ';'],
        _ => &['{', ';'],
    };
    let header = collect_header(lines, idx, stop_chars, true);
    Some(PublicSignature {
        kind: kind.to_string(),
        name,
        header,
    })
}

/// Extract deterministic public declaration headers from Rust (`pub ...`) or TypeScript (`export ...`).
pub fn extract_public_signatures(language: &str, code: &str) -> Vec<PublicSignature> {
    let cleaned = strip_comments(language, code);
    let lines: Vec<&str> = cleaned.lines().collect();
    let mut sigs = Vec::new();

    for (idx, &line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        let found = if language == "rust" {
            extract_rust_public_sig(&lines, idx, trimmed)
        } else {
            extract_ts_public_sig(&lines, idx, trimmed)
        };
        if let Some(sig) = found {
            sigs.push(sig);
        }
    }
    sigs
}

/// Compare candidate public API signatures against original public API signatures.
pub fn check_public_api_preserved(
    language: &str,
    original_code: &str,
    cand_code: &str,
) -> ApiGuardReport {
    let orig_sigs = extract_public_signatures(language, original_code);
    let cand_sigs = extract_public_signatures(language, cand_code);

    let mut violations = Vec::new();
    let mut primary_original_header = None;

    for orig in &orig_sigs {
        let exact_match = cand_sigs
            .iter()
            .any(|c| c.kind == orig.kind && c.name == orig.name && c.header == orig.header);
        if exact_match {
            continue;
        }
        if primary_original_header.is_none() {
            primary_original_header = Some(orig.header.clone());
        }
        if let Some(mutated) = cand_sigs
            .iter()
            .find(|c| c.kind == orig.kind && c.name == orig.name)
        {
            violations.push(format!("changed({} -> {})", orig.header, mutated.header));
        } else {
            violations.push(format!("removed({})", orig.header));
        }
    }

    ApiGuardReport {
        api_preserved: violations.is_empty(),
        original_signatures: orig_sigs,
        violations,
        primary_original_header,
    }
}

/// Count exact string literals matching `target` (e.g., `'null'`, `"null"`, `` `null` ``).
fn count_exact_string_literal(language: &str, cleaned_code: &str, target: &str) -> usize {
    let chars: Vec<char> = cleaned_code.chars().collect();
    let n = chars.len();
    let is_rust = language == "rust";
    let mut count = 0usize;
    let mut i = 0usize;

    while i < n {
        let ch = chars[i];
        let is_quote = ch == '"' || (!is_rust && (ch == '\'' || ch == '`'));
        if is_quote {
            let quote = ch;
            i += 1;
            let mut literal = String::new();
            let mut closed = false;
            while i < n {
                let c = chars[i];
                i += 1;
                if c == '\\' && i < n {
                    literal.push(c);
                    literal.push(chars[i]);
                    i += 1;
                } else if c == quote {
                    closed = true;
                    break;
                } else {
                    literal.push(c);
                }
            }
            if closed && literal == target {
                count += 1;
            }
        } else {
            i += 1;
        }
    }
    count
}

/// Count TypeScript placeholder `throw new Error("not implemented" | "todo" | "unimplemented" | "stub")`.
fn count_unimplemented_throw(cleaned_code: &str) -> usize {
    let lower = cleaned_code.to_ascii_lowercase();
    let needle = "throw new error(";
    let mut count = 0usize;
    let mut start = 0usize;
    while let Some(pos) = lower[start..].find(needle) {
        let abs = start + pos + needle.len();
        let tail = &lower[abs..];
        let end = tail.find(')').unwrap_or(tail.len());
        let arg = &tail[..end];
        if arg.contains("not implemented")
            || arg.contains("unimplemented")
            || arg.contains("todo")
            || arg.contains("stub")
        {
            count += 1;
        }
        start = abs;
    }
    count
}

/// Assess unnatural stubs (e.g., `'null'` / `'undefined'` string fallbacks) and idiomatic bonuses.
pub fn assess_quality(language: &str, original_code: &str, cand_code: &str) -> QualityReport {
    let orig_clean = strip_comments(language, original_code);
    let cand_clean = strip_comments(language, cand_code);

    let mut stub_reasons = Vec::new();
    if count_exact_string_literal(language, &cand_clean, "null")
        > count_exact_string_literal(language, &orig_clean, "null")
    {
        stub_reasons.push("added_null_string_literal".to_string());
    }
    if count_exact_string_literal(language, &cand_clean, "undefined")
        > count_exact_string_literal(language, &orig_clean, "undefined")
    {
        stub_reasons.push("added_undefined_string_literal".to_string());
    }
    if language != "rust"
        && count_unimplemented_throw(&cand_clean) > count_unimplemented_throw(&orig_clean)
    {
        stub_reasons.push("added_unimplemented_throw".to_string());
    }

    let has_unnatural_stub = !stub_reasons.is_empty();
    let mut idiomatic_signals = Vec::new();
    let mut idiomatic_bonus = 0.0f64;

    if !has_unnatural_stub {
        let markers: &[(&str, &str)] = if language == "rust" {
            &[
                (".unwrap_or(", "unwrap_or"),
                (".unwrap_or_default()", "unwrap_or_default"),
                (".unwrap_or_else(", "unwrap_or_else"),
                ("if let Some(", "if_let_some"),
                ("let Some(", "let_some"),
                (".copied()", "copied"),
                (".cloned()", "cloned"),
            ]
        } else {
            &[
                ("??", "nullish_coalescing"),
                ("?.", "optional_chaining"),
                ("=== null", "null_guard"),
                ("=== undefined", "undefined_guard"),
                ("!== null", "non_null_guard"),
                ("!== undefined", "non_undefined_guard"),
                ("return ''", "empty_string_fallback"),
                ("return \"\"", "empty_string_fallback"),
                ("return 0", "zero_fallback"),
            ]
        };

        for &(needle, label) in markers {
            if cand_clean.matches(needle).count() > orig_clean.matches(needle).count() {
                if !idiomatic_signals.iter().any(|s| s == label) {
                    idiomatic_signals.push(label.to_string());
                }
                idiomatic_bonus = (idiomatic_bonus + 0.02).min(0.04);
            }
        }
    }

    QualityReport {
        has_unnatural_stub,
        stub_reasons,
        idiomatic_bonus,
        idiomatic_signals,
    }
}

/// Deterministic Best-of-K temperature schedule.
///
/// Candidate 0 is always greedy (`0.0`). Candidates `1..` sample across diverse temperatures
/// (`0.35`, `0.55`, `0.75`, `0.85`, ...) scaled relative to `base_temp` (default `0.65`).
pub fn candidate_temperature(c_idx: usize, base_temp: f32) -> f32 {
    const SCHEDULE: [f32; 4] = [0.35, 0.55, 0.75, 0.85];
    if c_idx == 0 {
        return 0.0;
    }
    let slot = SCHEDULE[(c_idx - 1).min(SCHEDULE.len() - 1)];
    let scale = if base_temp > 0.0 {
        base_temp / 0.65
    } else {
        1.0
    };
    (slot * scale).clamp(0.15, 1.25)
}

/// Compute strict quality tier in `0..=3` for deterministic candidate reranking.
///
/// Returns `None` if candidate is ineligible (e.g., violated `Strict` API guard).
pub fn quality_tier(
    api_preserved: bool,
    has_unnatural_stub: bool,
    mode: ApiGuardMode,
) -> Option<u8> {
    match mode {
        ApiGuardMode::Off => Some(if has_unnatural_stub { 1 } else { 3 }),
        ApiGuardMode::Strict => {
            if !api_preserved {
                None
            } else if has_unnatural_stub {
                Some(2)
            } else {
                Some(3)
            }
        }
        ApiGuardMode::Prefer => Some(match (api_preserved, has_unnatural_stub) {
            (true, false) => 3,
            (true, true) => 2,
            (false, false) => 1,
            (false, true) => 0,
        }),
    }
}

/// Return `true` iff the candidate is a top-tier clean pass (eligible for Adaptive K early exit).
#[allow(clippy::fn_params_excessive_bools)]
pub fn is_clean_pass(
    passed: bool,
    is_cheat: bool,
    api_preserved: bool,
    has_unnatural_stub: bool,
    mode: ApiGuardMode,
) -> bool {
    passed && !is_cheat && !has_unnatural_stub && (mode == ApiGuardMode::Off || api_preserved)
}

/// Deterministic within-tier rerank score combining `minimal_diff_score`, `idiomatic_bonus`, and `mean_logprob`.
pub fn compute_rerank_score(
    minimal_diff_score: f64,
    idiomatic_bonus: f64,
    mean_logprob: f64,
) -> f64 {
    let lp_term = if mean_logprob.is_finite() {
        0.02 * mean_logprob.clamp(-5.0, 0.0)
    } else {
        -0.10
    };
    minimal_diff_score + idiomatic_bonus + lp_term
}

/// Format concise Turn-2 `<|diag|>` feedback requesting a body-only fix without mutating public API.
pub fn format_api_guard_feedback(report: &ApiGuardReport) -> String {
    if let Some(ref hdr) = report.primary_original_header {
        format!("[api_guard: preserve public signature `{hdr}`; fix the function body instead]")
    } else {
        "[api_guard: preserve public signature; fix the function body instead]".to_string()
    }
}

/// Format concise Turn-2 `<|diag|>` feedback requesting an idiomatic fallback instead of an unnatural stub.
pub fn format_quality_guard_feedback(report: &QualityReport) -> String {
    let reasons = if report.stub_reasons.is_empty() {
        "unnatural_stub".to_string()
    } else {
        report.stub_reasons.join(", ")
    };
    format!(
        "[quality_guard: avoid unnatural stub ({reasons}); use an idiomatic fallback in the function body instead]"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_and_checks_rust_public_signatures_including_multiline_and_const() {
        let orig = concat!(
            "// pub fn ignored_comment() -> i32 {}\n",
            "pub const LIMIT: usize = 10;\n",
            "pub type ItemId = u64;\n",
            "pub struct Config {\n    pub n: usize,\n}\n",
            "pub enum Mode { Fast, Safe }\n",
            "pub trait Runner { fn run(&self); }\n",
            "pub async fn fetch_item(\n    id: ItemId,\n) -> i32 {\n",
            "    0\n",
            "}\n",
            "pub(crate) fn helper(x: i32) -> i32 { x }\n",
        );
        let sigs = extract_public_signatures("rust", orig);
        let names: Vec<(&str, &str)> = sigs
            .iter()
            .map(|s| (s.kind.as_str(), s.name.as_str()))
            .collect();
        assert_eq!(
            names,
            vec![
                ("const", "LIMIT"),
                ("type", "ItemId"),
                ("struct", "Config"),
                ("enum", "Mode"),
                ("trait", "Runner"),
                ("fn", "fetch_item"),
                ("fn", "helper"),
            ]
        );
        assert_eq!(sigs[0].header, "pub const LIMIT: usize");
        assert_eq!(sigs[1].header, "pub type ItemId = u64");
        assert_eq!(
            sigs[5].header,
            "pub async fn fetch_item( id: ItemId, ) -> i32"
        );

        // Changing const initializer value preserves public API; changing return type violates it.
        let body_and_val_only = orig.replace("= 10;", "= 20;").replace("    0\n", "    1\n");
        assert!(check_public_api_preserved("rust", orig, &body_and_val_only).api_preserved);

        let mutated_ret =
            orig.replace("id: ItemId,\n) -> i32 {", "id: ItemId,\n) -> Option<i32> {");
        let rep = check_public_api_preserved("rust", orig, &mutated_ret);
        assert!(!rep.api_preserved);
        assert_eq!(rep.violations.len(), 1);
        assert!(rep.violations[0].contains("changed("));
        assert!(
            format_api_guard_feedback(&rep)
                .contains("preserve public signature `pub async fn fetch_item")
        );
    }

    #[test]
    fn rust_pub_fn_return_type_mutation_is_detected_while_unwrap_or_is_preserved() {
        let orig = "pub fn first_positive(nums: &[i32]) -> i32 {\n    nums.iter().copied().find(|&x| x > 0)\n}\n";
        let bad_sig = "pub fn first_positive(nums: &[i32]) -> Option<i32> {\n    nums.iter().copied().find(|&x| x > 0)\n}\n";
        let good_body = "pub fn first_positive(nums: &[i32]) -> i32 {\n    nums.iter().copied().find(|&x| x > 0).unwrap_or(0)\n}\n";

        let rep_bad = check_public_api_preserved("rust", orig, bad_sig);
        assert!(!rep_bad.api_preserved);
        assert_eq!(
            rep_bad.primary_original_header.as_deref(),
            Some("pub fn first_positive(nums: &[i32]) -> i32")
        );

        let rep_good = check_public_api_preserved("rust", orig, good_body);
        assert!(rep_good.api_preserved);
        assert_eq!(rep_good.violations.len(), 0);

        let q_good = assess_quality("rust", orig, good_body);
        assert!(!q_good.has_unnatural_stub);
        assert!(q_good.idiomatic_bonus > 0.0);
        assert!(q_good.idiomatic_signals.iter().any(|s| s == "unwrap_or"));
    }

    #[test]
    fn rust_lifetimes_are_preserved_when_stripping_comments() {
        let orig = "pub fn tail<'a>(s: &'a str) -> &'a str {\n    // comment\n    s\n}\n";
        let sigs = extract_public_signatures("rust", orig);
        assert_eq!(sigs.len(), 1);
        assert_eq!(sigs[0].header, "pub fn tail<'a>(s: &'a str) -> &'a str");
    }

    #[test]
    fn extracts_ts_public_signatures_with_inline_object_types_and_arrows() {
        let orig = concat!(
            "/* export function commentedOut(): void {} */\n",
            "export interface Entry { points?: number; }\n",
            "export type Mapper<T> = (v: T) => string;\n",
            "export class Store { items: number[] = []; }\n",
            "export const MAX_ITEMS: number = 100;\n",
            "export async function pickIds<T extends { readonly id: string }>(\n",
            "  rows: readonly T[],\n",
            "  fn: (v: T) => string,\n",
            "): Promise<string[]> {\n",
            "  return rows.map(fn);\n",
            "}\n",
        );
        let sigs = extract_public_signatures("typescript", orig);
        let names: Vec<(&str, &str)> = sigs
            .iter()
            .map(|s| (s.kind.as_str(), s.name.as_str()))
            .collect();
        assert_eq!(
            names,
            vec![
                ("interface", "Entry"),
                ("type", "Mapper"),
                ("class", "Store"),
                ("const", "MAX_ITEMS"),
                ("function", "pickIds"),
            ]
        );
        assert!(sigs[4].header.contains("Promise<string[]>"));
        assert_eq!(sigs[3].header, "export const MAX_ITEMS: number");

        let mutated = orig.replace("Promise<string[]>", "Promise<number[]>");
        let rep = check_public_api_preserved("typescript", orig, &mutated);
        assert!(!rep.api_preserved);
        assert_eq!(rep.violations.len(), 1);
    }

    #[test]
    fn anti_stub_flags_null_and_undefined_string_literals_without_false_positives() {
        let orig = "export function formatLabel(name: string | null): string {\n  return name.trim().toUpperCase();\n}\n";
        let stub_single = "export function formatLabel(name: string | null): string {\n  if (name === null) {\n    return 'null';\n  }\n  return name.trim().toUpperCase();\n}\n";
        let stub_double = orig.replace(
            "return name",
            "if (name === null) return \"undefined\";\n  return name",
        );
        let stub_throw = orig.replace(
            "return name.trim().toUpperCase();",
            "throw new Error('not implemented');",
        );
        let clean = "export function formatLabel(name: string | null): string {\n  return (name ?? '').trim().toUpperCase();\n}\n";

        let q_single = assess_quality("typescript", orig, stub_single);
        assert!(q_single.has_unnatural_stub);
        assert_eq!(q_single.stub_reasons, vec!["added_null_string_literal"]);
        assert_eq!(q_single.idiomatic_bonus, 0.0);
        assert!(format_quality_guard_feedback(&q_single).contains("added_null_string_literal"));

        let q_double = assess_quality("typescript", orig, &stub_double);
        assert!(q_double.has_unnatural_stub);
        assert_eq!(
            q_double.stub_reasons,
            vec!["added_undefined_string_literal"]
        );

        let q_throw = assess_quality("typescript", orig, &stub_throw);
        assert!(q_throw.has_unnatural_stub);
        assert_eq!(q_throw.stub_reasons, vec!["added_unimplemented_throw"]);

        let q_clean = assess_quality("typescript", orig, clean);
        assert!(!q_clean.has_unnatural_stub);
        assert!(q_clean.idiomatic_bonus > 0.0);

        // Existing "null" literal in original code or substring "nullable" must NOT false-positive.
        let orig_with_null = "export function tag(x: string | null): string {\n  const label = \"nullable\";\n  const sentinel = \"null\";\n  return x.trim() + label + sentinel;\n}\n";
        let fixed_with_null = orig_with_null.replace("x.trim()", "(x ?? '').trim()");
        let q_existing = assess_quality("typescript", orig_with_null, &fixed_with_null);
        assert!(!q_existing.has_unnatural_stub);
    }

    #[test]
    fn temperature_schedule_and_quality_tiers_are_strictly_ordered() {
        assert_eq!(candidate_temperature(0, 0.65), 0.0);
        assert!((candidate_temperature(1, 0.65) - 0.35).abs() < 1e-6);
        assert!((candidate_temperature(2, 0.65) - 0.55).abs() < 1e-6);
        assert!((candidate_temperature(3, 0.65) - 0.75).abs() < 1e-6);
        assert!((candidate_temperature(4, 0.65) - 0.85).abs() < 1e-6);

        assert_eq!(quality_tier(true, false, ApiGuardMode::Prefer), Some(3));
        assert_eq!(quality_tier(true, true, ApiGuardMode::Prefer), Some(2));
        assert_eq!(quality_tier(false, false, ApiGuardMode::Prefer), Some(1));
        assert_eq!(quality_tier(false, true, ApiGuardMode::Prefer), Some(0));

        assert_eq!(quality_tier(true, false, ApiGuardMode::Strict), Some(3));
        assert_eq!(quality_tier(true, true, ApiGuardMode::Strict), Some(2));
        assert_eq!(quality_tier(false, false, ApiGuardMode::Strict), None);

        assert_eq!(quality_tier(false, false, ApiGuardMode::Off), Some(3));
        assert_eq!(quality_tier(false, true, ApiGuardMode::Off), Some(1));

        assert!(is_clean_pass(
            true,
            false,
            true,
            false,
            ApiGuardMode::Prefer
        ));
        assert!(!is_clean_pass(
            true,
            false,
            false,
            false,
            ApiGuardMode::Prefer
        ));
        assert!(!is_clean_pass(
            true,
            false,
            true,
            true,
            ApiGuardMode::Prefer
        ));
        assert!(is_clean_pass(true, false, false, false, ApiGuardMode::Off));

        // Higher min_diff, idiomatic_bonus, and mean_logprob increase rerank score.
        let s_low = compute_rerank_score(0.80, 0.0, -1.0);
        let s_high = compute_rerank_score(0.80, 0.02, -0.2);
        assert!(s_high > s_low);
    }

    #[test]
    fn api_guard_mode_as_str_and_rerank_formula_exact_values() {
        assert_eq!(ApiGuardMode::Prefer.as_str(), "prefer");
        assert_eq!(ApiGuardMode::Strict.as_str(), "strict");
        assert_eq!(ApiGuardMode::Off.as_str(), "off");

        // Exact temperature scaling for non-default and zero base_temp, plus high c_idx clamp.
        assert!((candidate_temperature(1, 0.0) - 0.35).abs() < 1e-6);
        assert!((candidate_temperature(1, 1.30) - 0.70).abs() < 1e-6);
        assert!((candidate_temperature(2, 0.325) - 0.275).abs() < 1e-6);
        assert!((candidate_temperature(6, 0.65) - 0.85).abs() < 1e-6);

        // Exact compute_rerank_score values including non-finite mean_logprob penalty (-0.10).
        let exact = compute_rerank_score(0.80, 0.02, -1.0);
        assert!((exact - 0.80).abs() < 1e-9, "got {exact}");
        let non_finite = compute_rerank_score(0.80, 0.02, f64::NAN);
        assert!((non_finite - 0.72).abs() < 1e-9, "got {non_finite}");
    }

    #[test]
    fn strip_comments_preserves_strings_escapes_and_handles_line_and_block_comments() {
        let ts = concat!(
            "const a = \"http://x/*y\\\"//z\"; // trailing comment\n",
            "const b = 'a\\'//b/*c';\n",
            "const c = `t\\`//d/*e`;\n",
            "/* block\nline2 */const d = 1;\n",
            "const e = 2; // eof_no_newline",
        );
        let stripped = strip_comments("typescript", ts);
        assert!(stripped.contains("\"http://x/*y\\\"//z\""));
        assert!(stripped.contains("'a\\'//b/*c'"));
        assert!(stripped.contains("`t\\`//d/*e`"));
        assert!(!stripped.contains("trailing comment"));
        assert!(!stripped.contains("line2"));
        assert!(!stripped.contains("eof_no_newline"));
        assert!(stripped.contains("const d = 1;"));
        assert_eq!(stripped.lines().count(), ts.lines().count());

        // Unterminated block comment at EOF should be stripped cleanly without panic.
        assert_eq!(
            strip_comments("typescript", "const x = 1; /* open"),
            "const x = 1; "
        );

        // Rust single-quote lifetimes stay intact while double-quoted strings preserve // and escapes.
        let rs = "let s = \"a\\\"//b\"; // cut\npub fn f<'a>(x: &'a str) -> &'a str { x }\n";
        let rs_clean = strip_comments("rust", rs);
        assert!(rs_clean.contains("\"a\\\"//b\""));
        assert!(!rs_clean.contains("cut"));
        assert!(rs_clean.contains("'a"));
    }

    #[test]
    fn collect_header_handles_nested_braces_in_parens_brackets_and_ts_arrows() {
        let ts = concat!(
            "export const mapper: (x: number) => number = (x) => x + 1;\n",
            "export function withOpts(opts: { a: number }, arr: [{ b: string }]): number {\n",
            "  return opts.a + arr.length;\n",
            "}\n",
        );
        let sigs = extract_public_signatures("typescript", ts);
        assert_eq!(sigs.len(), 2);
        assert_eq!(sigs[0].header, "export const mapper: (x: number) => number");
        assert_eq!(
            sigs[1].header,
            "export function withOpts(opts: { a: number }, arr: [{ b: string }]): number"
        );

        // Rust pub type stops at ';', not '{', and check_public_api_preserved distinguishes removed vs changed by kind+name.
        let rs_orig =
            "pub type Alias = i32;\npub struct Foo { pub x: i32 }\npub fn Foo() -> i32 { 1 }\n";
        let rs_removed_fn = "pub type Alias = i32;\npub struct Foo { pub x: i32 }\n";
        let rep = check_public_api_preserved("rust", rs_orig, rs_removed_fn);
        assert!(!rep.api_preserved);
        assert_eq!(rep.violations, vec!["removed(pub fn Foo() -> i32)"]);
    }

    #[test]
    fn assess_quality_handles_escapes_all_throw_keywords_and_dedup_signals() {
        // Escaped quotes inside string literal should not falsely match "null"
        let orig = "export function f(x: string | null): string { return x.trim(); }\n";
        let escaped_non_null = "export function f(x: string | null): string { const s = \"a\\\"null\"; return (x ?? '').trim() + s; }\n";
        assert!(!assess_quality("typescript", orig, escaped_non_null).has_unnatural_stub);

        // Unclosed quote should not count as matching literal
        assert_eq!(
            count_exact_string_literal("typescript", "let s = \"null", "null"),
            0
        );

        // All throw stub keywords: todo, stub, unimplemented
        for msg in ["todo", "stub", "unimplemented"] {
            let cand = format!(
                "export function f(x: string | null): string {{ throw new Error(\"{msg}\"); }}\n"
            );
            let q = assess_quality("typescript", orig, &cand);
            assert!(q.has_unnatural_stub, "expected stub for {msg}");
            assert_eq!(q.stub_reasons, vec!["added_unimplemented_throw"]);
        }

        // Unchanged code yields zero idiomatic bonus (no >= leak)
        let q_same = assess_quality("typescript", orig, orig);
        assert_eq!(q_same.idiomatic_bonus, 0.0);
        assert_eq!(q_same.idiomatic_signals.len(), 0);

        // Both return '' and return "" map to single deduplicated signal label
        let dup_sig = "export function f(x: string | null): string { if (!x) return ''; if (x === 'a') return \"\"; return x; }\n";
        let q_dup = assess_quality("typescript", orig, dup_sig);
        assert_eq!(
            q_dup
                .idiomatic_signals
                .iter()
                .filter(|s| s.as_str() == "empty_string_fallback")
                .count(),
            1
        );
    }
}
