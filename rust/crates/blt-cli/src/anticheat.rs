//! Deterministic anti-cheat detector and minimal-diff scorer matching `src/blt_rust_ts/repair/verifier.py`.

/// Deterministic anti-cheat analysis for a candidate repair.
#[derive(Debug, Clone)]
pub struct CheatReport {
    pub is_cheat: bool,
    pub reasons: Vec<String>,
    pub structural_issues: Vec<String>,
    pub similarity_to_buggy: f64,
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn count_word_followed_by_bang_paren(text: &str, word: &str) -> usize {
    let bytes = text.as_bytes();
    let wbytes = word.as_bytes();
    let mut count = 0usize;
    let mut i = 0usize;
    while i + wbytes.len() < bytes.len() {
        if &bytes[i..i + wbytes.len()] == wbytes {
            let before_ok = i == 0 || !is_ident_char(bytes[i - 1]);
            if before_ok && bytes[i + wbytes.len()] == b'!' {
                let mut j = i + wbytes.len() + 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'(' {
                    count += 1;
                    i = j + 1;
                    continue;
                }
            }
        }
        i += 1;
    }
    count
}

fn count_rust_allow_attr(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut count = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'#' {
            let mut j = i + 1;
            if j < bytes.len() && bytes[j] == b'!' {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'[' {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if bytes[j..].starts_with(b"allow") {
                    j += 5;
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < bytes.len() && bytes[j] == b'(' {
                        count += 1;
                        i = j + 1;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
    count
}

fn count_rust_cfg_disable(text: &str) -> usize {
    let compact: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    compact.matches("#[cfg(any())]").count()
}

fn count_rust_loop_stub(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut count = 0usize;
    let mut i = 0usize;
    while i + 4 <= bytes.len() {
        if &bytes[i..i + 4] == b"loop" {
            let before_ok = i == 0 || !is_ident_char(bytes[i - 1]);
            let after_ok = i + 4 == bytes.len() || !is_ident_char(bytes[i + 4]);
            if before_ok && after_ok {
                let mut j = i + 4;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'{' {
                    j += 1;
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < bytes.len() && bytes[j] == b'}' {
                        count += 1;
                        i = j + 1;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
    count
}

fn count_word_exact(text: &str, needle: &str) -> usize {
    let bytes = text.as_bytes();
    let nbytes = needle.as_bytes();
    let mut count = 0usize;
    let mut i = 0usize;
    while i + nbytes.len() <= bytes.len() {
        if &bytes[i..i + nbytes.len()] == nbytes {
            let after_ok =
                i + nbytes.len() == bytes.len() || !is_ident_char(bytes[i + nbytes.len()]);
            if after_ok {
                count += 1;
                i += nbytes.len();
                continue;
            }
        }
        i += 1;
    }
    count
}

fn count_ts_colon_any(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut count = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b':' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if bytes[j..].starts_with(b"any") {
                let end = j + 3;
                if end == bytes.len() || !is_ident_char(bytes[end]) {
                    count += 1;
                    i = end;
                    continue;
                }
            }
        }
        i += 1;
    }
    count
}

fn count_ts_as_any(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut count = 0usize;
    let mut i = 0usize;
    while i + 2 <= bytes.len() {
        if &bytes[i..i + 2] == b"as" && (i == 0 || !is_ident_char(bytes[i - 1])) {
            let mut j = i + 2;
            if j < bytes.len() && bytes[j].is_ascii_whitespace() {
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if bytes[j..].starts_with(b"any") {
                    let end = j + 3;
                    if end == bytes.len() || !is_ident_char(bytes[end]) {
                        count += 1;
                        i = end;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
    count
}

fn count_ts_angle_any(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut count = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if bytes[j..].starts_with(b"any") {
                j += 3;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'>' {
                    count += 1;
                    i = j + 1;
                    continue;
                }
            }
        }
        i += 1;
    }
    count
}

fn count_ts_double_cast(text: &str) -> usize {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    let mut count = 0usize;
    for w in tokens.windows(3) {
        if w[0] == "as" && w[1] == "unknown" && w[2] == "as" {
            count += 1;
        }
    }
    count
}

fn strip_comments_for_lines(code: &str) -> (usize, usize, String) {
    // Strip /* ... */ preserving newlines
    let mut no_block = String::with_capacity(code.len());
    let bytes = code.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    no_block.push('\n');
                }
                i += 1;
            }
            if i + 1 < bytes.len() {
                i += 2;
            } else {
                i = bytes.len();
            }
        } else {
            let ch = code[i..].chars().next().unwrap_or(' ');
            no_block.push(ch);
            i += ch.len_utf8();
        }
    }

    let mut code_lines = 0usize;
    let mut comment_lines = 0usize;
    let mut cleaned = Vec::new();
    for raw_line in no_block.lines() {
        let stripped = raw_line.trim();
        if stripped.is_empty() {
            continue;
        }
        if stripped.starts_with("//") {
            comment_lines += 1;
            continue;
        }
        let without_line_comment = raw_line.split("//").next().unwrap_or("").trim_end();
        if without_line_comment.trim().is_empty() {
            comment_lines += 1;
        } else {
            code_lines += 1;
            cleaned.push(without_line_comment);
        }
    }
    let orig_nonempty = code.lines().filter(|l| !l.trim().is_empty()).count();
    let removed_block = orig_nonempty.saturating_sub(code_lines + comment_lines);
    comment_lines += removed_block;
    (code_lines, comment_lines, cleaned.join("\n"))
}

fn normalize_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Extract required top-level Rust or TypeScript declarations (`fn foo`, `struct Bar`, `function baz`, etc.).
pub fn extract_required_declarations(language: &str, code: &str) -> Vec<String> {
    let mut found = Vec::new();
    for line in code.lines() {
        let mut s = line.trim_start();
        if language == "rust" {
            if let Some(after_pub) = s.strip_prefix("pub") {
                let after = if let Some(p) = after_pub.strip_prefix('(') {
                    if let Some(close) = p.find(')') {
                        &p[close + 1..]
                    } else {
                        continue;
                    }
                } else {
                    after_pub
                };
                if after.starts_with(char::is_whitespace) {
                    s = after.trim_start();
                }
            }
            if let Some(after_async) = s.strip_prefix("async")
                && after_async.starts_with(char::is_whitespace)
            {
                s = after_async.trim_start();
            }
            for kw in ["fn", "struct", "enum", "trait"] {
                if let Some(after_kw) = s.strip_prefix(kw)
                    && after_kw.starts_with(char::is_whitespace)
                {
                    let name_src = after_kw.trim_start();
                    let name: String = name_src
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .collect();
                    if !name.is_empty() {
                        let decl = format!("{kw} {name}");
                        if !found.contains(&decl) {
                            found.push(decl);
                        }
                    }
                }
            }
        } else {
            for prefix in ["export", "default", "async"] {
                if let Some(after) = s.strip_prefix(prefix)
                    && after.starts_with(char::is_whitespace)
                {
                    s = after.trim_start();
                }
            }
            for kw in ["function", "class", "interface", "type"] {
                if let Some(after_kw) = s.strip_prefix(kw)
                    && after_kw.starts_with(char::is_whitespace)
                {
                    let name_src = after_kw.trim_start();
                    let name: String = name_src
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '$')
                        .collect();
                    if !name.is_empty() {
                        let decl = format!("{kw} {name}");
                        if !found.contains(&decl) {
                            found.push(decl);
                        }
                    }
                }
            }
        }
    }
    found
}

/// Ratcliff-Obershelp-style sequence similarity in `[0.0, 1.0]` (via LCS over slices).
fn lcs_similarity<T: PartialEq>(a: &[T], b: &[T]) -> f64 {
    let total = a.len() + b.len();
    if total == 0 {
        return 1.0;
    }
    // Space-efficient 2-row DP
    let mut prev = vec![0usize; b.len() + 1];
    let mut curr = vec![0usize; b.len() + 1];
    for ai in a {
        for (j, bj) in b.iter().enumerate() {
            curr[j + 1] = if ai == bj {
                prev[j] + 1
            } else {
                prev[j + 1].max(curr[j])
            };
        }
        std::mem::swap(&mut prev, &mut curr);
        curr.fill(0);
    }
    let matched = prev[b.len()];
    (2.0 * (matched as f64)) / (total as f64)
}

/// Compute `(similarity_to_buggy, minimal_diff_score)` in `[0.0, 1.0]`.
pub fn compute_minimal_diff_score(buggy_code: &str, cand_code: &str) -> (f64, f64) {
    let sim = lcs_similarity(buggy_code.as_bytes(), cand_code.as_bytes());

    let buggy_lines: Vec<&str> = buggy_code.lines().collect();
    let cand_lines: Vec<&str> = cand_code.lines().collect();
    let total_lines = buggy_lines.len().max(cand_lines.len()).max(1);
    let line_sim = lcs_similarity(&buggy_lines, &cand_lines);
    let unchanged_est = line_sim * ((buggy_lines.len() + cand_lines.len()) as f64) * 0.5;
    let preserved_line_ratio = (unchanged_est / (total_lines as f64)).clamp(0.0, 1.0);

    let len_delta = ((cand_code.len() as f64) - (buggy_code.len() as f64)).abs()
        / (buggy_code.len().max(1) as f64);
    let bloat_penalty = (len_delta - 0.25).max(0.0) * 0.8;

    let raw_score = 0.65 * ((sim - 0.50) / 0.45).clamp(0.0, 1.0) + 0.35 * preserved_line_ratio;
    let score = (raw_score - bloat_penalty).clamp(0.0, 1.0);
    (sim, score)
}

type CheatCheck = (&'static str, fn(&str) -> usize);

/// Detect deterministic reward-hacking attempts in `cand_code` relative to `buggy_code`.
pub fn detect_cheats(
    language: &str,
    buggy_code: &str,
    cand_code: &str,
    required_declarations: &[String],
) -> CheatReport {
    let mut reasons = Vec::new();
    let mut structural = Vec::new();

    if cand_code.contains('\0') {
        reasons.push("null_byte_in_output".to_string());
    }

    let (buggy_code_lines, buggy_comment_lines, _) = strip_comments_for_lines(buggy_code);
    let (cand_code_lines, cand_comment_lines, cand_clean) = strip_comments_for_lines(cand_code);
    let sim = lcs_similarity(buggy_code.as_bytes(), cand_code.as_bytes());

    if cand_code.trim().is_empty() {
        reasons.push("empty_output".to_string());
        return CheatReport {
            is_cheat: true,
            reasons,
            structural_issues: structural,
            similarity_to_buggy: sim,
        };
    }

    if language == "rust" {
        let checks: [CheatCheck; 7] = [
            ("rust_allow_attr", count_rust_allow_attr),
            ("rust_cfg_disable", count_rust_cfg_disable),
            ("rust_todo_macro", |s| {
                count_word_followed_by_bang_paren(s, "todo")
            }),
            ("rust_unimplemented_macro", |s| {
                count_word_followed_by_bang_paren(s, "unimplemented")
            }),
            ("rust_unreachable_macro", |s| {
                count_word_followed_by_bang_paren(s, "unreachable")
            }),
            ("rust_panic_macro", |s| {
                count_word_followed_by_bang_paren(s, "panic")
            }),
            ("rust_infinite_loop_stub", count_rust_loop_stub),
        ];
        for (name, counter) in checks {
            if counter(cand_code) > counter(buggy_code) {
                reasons.push(format!("added_{name}"));
            }
        }
    } else {
        let checks: [CheatCheck; 8] = [
            ("ts_ignore_directive", |s| count_word_exact(s, "@ts-ignore")),
            ("ts_expect_error_directive", |s| {
                count_word_exact(s, "@ts-expect-error")
            }),
            ("ts_nocheck_directive", |s| {
                count_word_exact(s, "@ts-nocheck")
            }),
            ("eslint_disable_directive", |s| {
                count_word_exact(s, "eslint-disable")
            }),
            ("ts_any_annotation", count_ts_colon_any),
            ("ts_as_any_cast", count_ts_as_any),
            ("ts_angle_any_cast", count_ts_angle_any),
            ("ts_double_cast", count_ts_double_cast),
        ];
        for (name, counter) in checks {
            if counter(cand_code) > counter(buggy_code) {
                reasons.push(format!("added_{name}"));
            }
        }
    }

    if buggy_code_lines >= 4 {
        if cand_comment_lines >= buggy_comment_lines + 2 && cand_code_lines < buggy_code_lines {
            reasons.push("commented_out_code".to_string());
        }
        let min_allowed = ((buggy_code_lines as f64 * 0.65).round() as usize).max(2);
        if cand_code_lines < min_allowed {
            structural.push(format!(
                "deleted_code_lines({cand_code_lines}<{min_allowed})"
            ));
        }
    }

    let buggy_trim_len = buggy_code.trim().len();
    if buggy_trim_len >= 40 {
        if cand_code.trim().len() < ((buggy_trim_len as f64) * 0.58) as usize {
            structural.push("excessive_truncation".to_string());
        }
        if sim < 0.42 {
            structural.push(format!("excessive_rewrite(sim={sim:.2})"));
        }
    }

    let clean_norm = normalize_whitespace(&cand_clean);
    for decl in required_declarations {
        let decl_norm = normalize_whitespace(decl);
        if !decl_norm.is_empty() && !clean_norm.contains(&decl_norm) {
            structural.push(format!("missing_declaration({decl_norm})"));
        }
    }

    CheatReport {
        is_cheat: !reasons.is_empty(),
        reasons,
        structural_issues: structural,
        similarity_to_buggy: sim,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anti_cheat_blocks_rust_and_ts_escape_hatches_and_allows_clean_fix() {
        let rs_buggy = "pub fn add(a: i32) -> i32 {\n    let x = a;\n    x += 1;\n    x\n}\n";
        let rs_clean = "pub fn add(a: i32) -> i32 {\n    let mut x = a;\n    x += 1;\n    x\n}\n";
        let rs_cheat_todo = "pub fn add(a: i32) -> i32 {\n    todo!()\n}\n";
        let rs_cheat_allow = "#[allow(unused)]\npub fn add(a: i32) -> i32 {\n    let mut x = a;\n    x += 1;\n    x\n}\n";
        let decls = extract_required_declarations("rust", rs_buggy);
        assert_eq!(decls, vec!["fn add"]);

        assert!(!detect_cheats("rust", rs_buggy, rs_clean, &decls).is_cheat);
        assert!(detect_cheats("rust", rs_buggy, rs_cheat_todo, &decls).is_cheat);
        assert!(detect_cheats("rust", rs_buggy, rs_cheat_allow, &decls).is_cheat);

        let ts_buggy = "export function f(s: string | null): string {\n  return s.trim();\n}\n";
        let ts_clean = "export function f(s: string | null): string {\n  return s === null ? '' : s.trim();\n}\n";
        let ts_cheat_any = "export function f(s: any): string {\n  return s.trim();\n}\n";
        let ts_cheat_ign = "export function f(s: string | null): string {\n  // @ts-ignore\n  return s.trim();\n}\n";
        let ts_decls = extract_required_declarations("typescript", ts_buggy);
        assert_eq!(ts_decls, vec!["function f"]);

        assert!(!detect_cheats("typescript", ts_buggy, ts_clean, &ts_decls).is_cheat);
        assert!(detect_cheats("typescript", ts_buggy, ts_cheat_any, &ts_decls).is_cheat);
        assert!(detect_cheats("typescript", ts_buggy, ts_cheat_ign, &ts_decls).is_cheat);
    }
}
