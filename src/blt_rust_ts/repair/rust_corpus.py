"""Curated standalone Rust 2021 code-repair clusters for Train and Held-out Eval.

Design guarantees:
- Train clusters (16) and Held-out Eval clusters (8) are strictly disjoint by domain,
  cluster_id, file_path, and public symbol names (0 overlap).
- Every clean reference compiles with 0 errors and 0 warnings under
  `rustc --edition=2021 --crate-type=lib -D warnings` and passes its hidden
  behavioral `fn main()` test harness.
- Mutations cover all 8 categories:
    `missing_mut`, `type_mismatch`, `result_option`, `borrow_ownership`,
    `missing_import_trait`, `return_semicolon`, `lint_warning`, `multi_bug`.
"""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class MutationSpec:
    """Deterministic single- or multi-replacement bug injection on a clean snippet."""

    bug_category: str
    replacements: tuple[tuple[str, str], ...]
    require_zero_warnings: bool = False


@dataclasses.dataclass(frozen=True)
class CodeCluster:
    """One self-contained domain module with clean code, tests, and bug mutations."""

    cluster_id: str
    split: str  # "train" | "eval"
    language: str  # "rust" | "typescript"
    file_path: str
    clean_code: str
    required_declarations: tuple[str, ...]
    test_snippet: str
    mutations: tuple[MutationSpec, ...]
    train_renames: tuple[tuple[str, dict[str, str]], ...] = ()


RUST_TRAIN_CLUSTERS: tuple[CodeCluster, ...] = (
    CodeCluster(
        cluster_id="rs_train_running_sum",
        split="train",
        language="rust",
        file_path="src/running_sum.rs",
        clean_code="""\
pub fn running_sum(values: &[i32]) -> Vec<i32> {
    let mut acc: i32 = 0;
    let mut out = Vec::with_capacity(values.len());
    for &v in values {
        acc += v;
        out.push(acc);
    }
    out
}
""",
        required_declarations=("pub fn running_sum(",),
        test_snippet="""\
fn main() {
    assert_eq!(running_sum(&[1, 2, 3, -1]), vec![1, 3, 6, 5]);
    assert_eq!(running_sum(&[]), Vec::<i32>::new());
}
""",
        mutations=(
            MutationSpec("missing_mut", (("let mut acc: i32 = 0;", "let acc: i32 = 0;"),)),
            MutationSpec("missing_mut", (("let mut out = Vec::with_capacity", "let out = Vec::with_capacity"),)),
            MutationSpec("type_mismatch", (("let mut acc: i32 = 0;", "let mut acc: usize = 0;"),)),
            MutationSpec("return_semicolon", (("    out\n}", "    out;\n}"),),),
            MutationSpec("lint_warning", (("for &v in values {", "let unused_flag = 0;\n    for &v in values {"),), require_zero_warnings=True),
            MutationSpec("multi_bug", (("let mut acc: i32 = 0;", "let acc: i32 = 0;"), ("    out\n}", "    out;\n}"))),
        ),
        train_renames=(
            ("prefix_acc", {"running_sum": "prefix_totals", "values": "nums", "acc": "total", "out": "series"}),
            ("cum_delta", {"running_sum": "cumulative_deltas", "values": "deltas", "acc": "sum_val", "out": "result"}),
        ),
    ),
    CodeCluster(
        cluster_id="rs_train_word_freq",
        split="train",
        language="rust",
        file_path="src/word_freq.rs",
        clean_code="""\
use std::collections::HashMap;

pub fn count_words(text: &str) -> HashMap<String, usize> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for word in text.split_whitespace() {
        let key = word.to_lowercase();
        *counts.entry(key).or_insert(0) += 1;
    }
    counts
}
""",
        required_declarations=("pub fn count_words(",),
        test_snippet="""\
fn main() {
    let m = count_words("Rust rust TS");
    assert_eq!(m.get("rust"), Some(&2));
    assert_eq!(m.get("ts"), Some(&1));
}
""",
        mutations=(
            MutationSpec("missing_import_trait", (("use std::collections::HashMap;\n\n", ""),)),
            MutationSpec("missing_mut", (("let mut counts:", "let counts:"),)),
            MutationSpec("type_mismatch", (("-> HashMap<String, usize>", "-> HashMap<String, u32>"),)),
            MutationSpec("return_semicolon", (("    counts\n}", "    counts;\n}"),),),
            MutationSpec("borrow_ownership", (("*counts.entry(key).or_insert(0) += 1;", "*counts.entry(key).or_insert(0) += 1;\n        let _ = key.len();"),)),
            MutationSpec("multi_bug", (("use std::collections::HashMap;\n\n", ""), ("let mut counts:", "let counts:"))),
        ),
        train_renames=(
            ("token_hist", {"count_words": "tally_tokens", "text": "input", "counts": "freq", "word": "tok"}),
            ("term_map", {"count_words": "term_histogram", "text": "doc", "counts": "table", "word": "term"}),
        ),
    ),
    CodeCluster(
        cluster_id="rs_train_parse_port",
        split="train",
        language="rust",
        file_path="src/parse_port.rs",
        clean_code="""\
pub fn parse_port(raw: &str) -> Result<u16, String> {
    let trimmed = raw.trim();
    let port: u16 = trimmed.parse().map_err(|_| format!("bad port: {trimmed}"))?;
    if port == 0 {
        return Err("port must be non-zero".to_string());
    }
    Ok(port)
}
""",
        required_declarations=("pub fn parse_port(",),
        test_snippet="""\
fn main() {
    assert_eq!(parse_port(" 8080 "), Ok(8080));
    assert!(parse_port("0").is_err());
    assert!(parse_port("abc").is_err());
}
""",
        mutations=(
            MutationSpec("result_option", ((".map_err(|_| format!(\"bad port: {trimmed}\"))?;", ".map_err(|_| format!(\"bad port: {trimmed}\"));"),)),
            MutationSpec("type_mismatch", (("return Err(\"port must be non-zero\".to_string());", "return Err(\"port must be non-zero\");"),)),
            MutationSpec("return_semicolon", (("    Ok(port)\n}", "    Ok(port);\n}"),),),
            MutationSpec("result_option", (("    Ok(port)\n}", "    port\n}"),),),
            MutationSpec("multi_bug", (("return Err(\"port must be non-zero\".to_string());", "return Err(\"port must be non-zero\");"), ("    Ok(port)\n}", "    Ok(port);\n}"))),
        ),
        train_renames=(
            ("listen_port", {"parse_port": "decode_port", "raw": "spec", "trimmed": "clean", "port": "num"}),
            ("svc_port", {"parse_port": "read_tcp_port", "raw": "text", "trimmed": "stripped", "port": "p"}),
        ),
    ),
    CodeCluster(
        cluster_id="rs_train_kv_lookup",
        split="train",
        language="rust",
        file_path="src/kv_lookup.rs",
        clean_code="""\
pub fn find_env_value(lines: &[&str], key: &str) -> Option<String> {
    for &line in lines {
        if let Some((k, v)) = line.split_once('=') {
            if k.trim() == key {
                return Some(v.trim().to_string());
            }
        }
    }
    None
}
""",
        required_declarations=("pub fn find_env_value(",),
        test_snippet="""\
fn main() {
    let ls = ["HOST=localhost", "PORT = 5432"];
    assert_eq!(find_env_value(&ls, "PORT"), Some("5432".to_string()));
    assert_eq!(find_env_value(&ls, "DB"), None);
}
""",
        mutations=(
            MutationSpec("result_option", (("if let Some((k, v)) = line.split_once('=') {", "let (k, v) = line.split_once('='); {"),),),
            MutationSpec("type_mismatch", (("return Some(v.trim().to_string());", "return Some(v.trim());"),)),
            MutationSpec("result_option", (("return Some(v.trim().to_string());", "return v.trim().to_string();"),)),
            MutationSpec("return_semicolon", (("    None\n}", "    None;\n}"),),),
            MutationSpec("multi_bug", (("return Some(v.trim().to_string());", "return Some(v.trim());"), ("    None\n}", "    None;\n}"))),
        ),
        train_renames=(
            ("cfg_get", {"find_env_value": "lookup_setting", "lines": "entries", "key": "target"}),
            ("ini_get", {"find_env_value": "extract_kv", "lines": "rows", "key": "name"}),
        ),
    ),
    CodeCluster(
        cluster_id="rs_train_unique_order",
        split="train",
        language="rust",
        file_path="src/unique_order.rs",
        clean_code="""\
use std::collections::HashSet;

pub fn dedup_keep_order(items: &[String]) -> Vec<String> {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut result = Vec::new();
    for item in items {
        if seen.insert(item.as_str()) {
            result.push(item.clone());
        }
    }
    result
}
""",
        required_declarations=("pub fn dedup_keep_order(",),
        test_snippet="""\
fn main() {
    let xs: Vec<String> = ["b", "a", "b", "c", "a"].iter().map(|s| s.to_string()).collect();
    assert_eq!(dedup_keep_order(&xs), vec!["b", "a", "c"]);
}
""",
        mutations=(
            MutationSpec("missing_import_trait", (("use std::collections::HashSet;\n\n", ""),)),
            MutationSpec("missing_mut", (("let mut seen: HashSet<&str>", "let seen: HashSet<&str>"),)),
            MutationSpec("borrow_ownership", (("result.push(item.clone());", "result.push(*item);"),)),
            MutationSpec("type_mismatch", (("result.push(item.clone());", "result.push(item.as_str());"),)),
            MutationSpec("return_semicolon", (("    result\n}", "    result;\n}"),),),
            MutationSpec("multi_bug", (("use std::collections::HashSet;\n\n", ""), ("    result\n}", "    result;\n}"))),
        ),
        train_renames=(
            ("uniq_tags", {"dedup_keep_order": "unique_tags", "items": "tags", "seen": "visited", "result": "ordered"}),
            ("uniq_keys", {"dedup_keep_order": "compact_keys", "items": "keys", "seen": "known", "result": "kept"}),
        ),
    ),
    CodeCluster(
        cluster_id="rs_train_point_rect",
        split="train",
        language="rust",
        file_path="src/point_rect.rs",
        clean_code="""\
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rect {
    pub width: u32,
    pub height: u32,
}

pub fn duplicate_and_area(r: Rect) -> (Rect, u32) {
    let copy = r.clone();
    let area = r.width * r.height;
    (copy, area)
}
""",
        required_declarations=("pub struct Rect", "pub fn duplicate_and_area("),
        test_snippet="""\
fn main() {
    let (c, a) = duplicate_and_area(Rect { width: 4, height: 5 });
    assert_eq!(a, 20);
    assert_eq!(c, Rect { width: 4, height: 5 });
}
""",
        mutations=(
            MutationSpec("missing_import_trait", (("#[derive(Debug, Clone, PartialEq, Eq)]\n", "#[derive(Debug, PartialEq, Eq)]\n"),)),
            MutationSpec("borrow_ownership", (("let copy = r.clone();", "let copy = r;"),)),
            MutationSpec("type_mismatch", (("-> (Rect, u32)", "-> (Rect, i32)"),)),
            MutationSpec("return_semicolon", (("    (copy, area)\n}", "    (copy, area);\n}"),),),
            MutationSpec("multi_bug", (("#[derive(Debug, Clone, PartialEq, Eq)]\n", "#[derive(Debug, PartialEq, Eq)]\n"), ("    (copy, area)\n}", "    (copy, area);\n}"))),
        ),
        train_renames=(
            ("box_dims", {"Rect": "BoxSize", "duplicate_and_area": "clone_with_area", "copy": "cloned"}),
            ("tile_dims", {"Rect": "TileDim", "duplicate_and_area": "measure_tile", "copy": "dup"}),
        ),
    ),
    CodeCluster(
        cluster_id="rs_train_clamp_stats",
        split="train",
        language="rust",
        file_path="src/clamp_stats.rs",
        clean_code="""\
pub fn clamp_all(xs: &mut [i32], lo: i32, hi: i32) -> usize {
    let mut changed: usize = 0;
    for x in xs.iter_mut() {
        let clamped = (*x).clamp(lo, hi);
        if clamped != *x {
            *x = clamped;
            changed += 1;
        }
    }
    changed
}
""",
        required_declarations=("pub fn clamp_all(",),
        test_snippet="""\
fn main() {
    let mut a = [-5, 2, 15, 7];
    assert_eq!(clamp_all(&mut a, 0, 10), 2);
    assert_eq!(a, [0, 2, 10, 7]);
}
""",
        mutations=(
            MutationSpec("missing_mut", (("xs: &mut [i32]", "xs: &[i32]"),)),
            MutationSpec("missing_mut", (("let mut changed: usize = 0;", "let changed: usize = 0;"),)),
            MutationSpec("type_mismatch", (("let mut changed: usize = 0;", "let mut changed: i32 = 0;"),)),
            MutationSpec("return_semicolon", (("    changed\n}", "    changed;\n}"),),),
            MutationSpec("lint_warning", (("let clamped = (*x).clamp(lo, hi);", "let mut clamped = (*x).clamp(lo, hi);"),), require_zero_warnings=True),
            MutationSpec("multi_bug", (("let mut changed: usize = 0;", "let changed: usize = 0;"), ("    changed\n}", "    changed;\n}"))),
        ),
        train_renames=(
            ("bound_vals", {"clamp_all": "bound_slice", "xs": "buf", "changed": "modified"}),
            ("limit_nums", {"clamp_all": "clip_samples", "xs": "samples", "changed": "edits"}),
        ),
    ),
    CodeCluster(
        cluster_id="rs_train_stack_eval",
        split="train",
        language="rust",
        file_path="src/stack_eval.rs",
        clean_code="""\
pub fn pop_two_sum(stack: &mut Vec<i64>) -> Option<i64> {
    let a = stack.pop()?;
    let b = stack.pop()?;
    Some(a + b)
}
""",
        required_declarations=("pub fn pop_two_sum(",),
        test_snippet="""\
fn main() {
    let mut s = vec![10, 20, 5];
    assert_eq!(pop_two_sum(&mut s), Some(25));
    assert_eq!(pop_two_sum(&mut s), None);
}
""",
        mutations=(
            MutationSpec("result_option", (("let a = stack.pop()?;", "let a = stack.pop();"),)),
            MutationSpec("missing_mut", (("stack: &mut Vec<i64>", "stack: &Vec<i64>"),)),
            MutationSpec("type_mismatch", (("-> Option<i64>", "-> Option<i32>"),)),
            MutationSpec("return_semicolon", (("    Some(a + b)\n}", "    Some(a + b);\n}"),),),
            MutationSpec("multi_bug", (("stack: &mut Vec<i64>", "stack: &Vec<i64>"), ("let a = stack.pop()?;", "let a = stack.pop();"))),
        ),
        train_renames=(
            ("pair_add", {"pop_two_sum": "take_pair_sum", "stack": "pile"}),
            ("top_sum", {"pop_two_sum": "add_top_two", "stack": "items"}),
        ),
    ),
    CodeCluster(
        cluster_id="rs_train_csv_row",
        split="train",
        language="rust",
        file_path="src/csv_row.rs",
        clean_code="""\
pub fn sum_csv_ints(row: &str) -> Result<i64, String> {
    let mut total: i64 = 0;
    for part in row.split(',') {
        let n: i64 = part.trim().parse().map_err(|e| format!("{e}"))?;
        total += n;
    }
    Ok(total)
}
""",
        required_declarations=("pub fn sum_csv_ints(",),
        test_snippet="""\
fn main() {
    assert_eq!(sum_csv_ints("3, 4, -2"), Ok(5));
    assert!(sum_csv_ints("3, nope").is_err());
}
""",
        mutations=(
            MutationSpec("missing_mut", (("let mut total: i64 = 0;", "let total: i64 = 0;"),)),
            MutationSpec("result_option", ((".map_err(|e| format!(\"{e}\"))?;", ".map_err(|e| format!(\"{e}\"));"),)),
            MutationSpec("type_mismatch", (("let n: i64 =", "let n: i32 ="),)),
            MutationSpec("return_semicolon", (("    Ok(total)\n}", "    Ok(total);\n}"),),),
            MutationSpec("multi_bug", (("let mut total: i64 = 0;", "let total: i64 = 0;"), ("let n: i64 =", "let n: i32 ="))),
        ),
        train_renames=(
            ("csv_total", {"sum_csv_ints": "total_csv_line", "row": "line", "total": "acc"}),
            ("parse_sum", {"sum_csv_ints": "add_comma_values", "row": "csv", "total": "sum"}),
        ),
    ),
    CodeCluster(
        cluster_id="rs_train_string_join",
        split="train",
        language="rust",
        file_path="src/string_join.rs",
        clean_code="""\
pub fn format_label(prefix: String, body: &str) -> String {
    let len = prefix.len();
    let mut out = prefix;
    if len > 0 {
        out.push_str(": ");
    }
    out.push_str(body);
    out
}
""",
        required_declarations=("pub fn format_label(",),
        test_snippet="""\
fn main() {
    assert_eq!(format_label("INFO".to_string(), "ok"), "INFO: ok");
    assert_eq!(format_label(String::new(), "ok"), "ok");
}
""",
        mutations=(
            MutationSpec("borrow_ownership", (("let len = prefix.len();\n    let mut out = prefix;", "let mut out = prefix;\n    let len = prefix.len();"),)),
            MutationSpec("missing_mut", (("let mut out = prefix;", "let out = prefix;"),)),
            MutationSpec("type_mismatch", (("-> String", "-> &str"),)),
            MutationSpec("return_semicolon", (("    out\n}", "    out;\n}"),),),
            MutationSpec("multi_bug", (("let mut out = prefix;", "let out = prefix;"), ("    out\n}", "    out;\n}"))),
        ),
        train_renames=(
            ("tag_msg", {"format_label": "build_tag", "prefix": "head", "body": "msg", "out": "buf"}),
            ("log_line", {"format_label": "join_log", "prefix": "level", "body": "detail", "out": "line"}),
        ),
    ),
    CodeCluster(
        cluster_id="rs_train_btree_group",
        split="train",
        language="rust",
        file_path="src/btree_group.rs",
        clean_code="""\
use std::collections::BTreeMap;

pub fn group_by_len(words: &[&str]) -> BTreeMap<usize, Vec<String>> {
    let mut groups: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for &w in words {
        groups.entry(w.len()).or_default().push(w.to_string());
    }
    groups
}
""",
        required_declarations=("pub fn group_by_len(",),
        test_snippet="""\
fn main() {
    let g = group_by_len(&["go", "rs", "zig"]);
    assert_eq!(g.get(&2), Some(&vec!["go".to_string(), "rs".to_string()]));
    assert_eq!(g.get(&3), Some(&vec!["zig".to_string()]));
}
""",
        mutations=(
            MutationSpec("missing_import_trait", (("use std::collections::BTreeMap;\n\n", ""),)),
            MutationSpec("missing_mut", (("let mut groups:", "let groups:"),)),
            MutationSpec("type_mismatch", ((".push(w.to_string())", ".push(w)"),)),
            MutationSpec("return_semicolon", (("    groups\n}", "    groups;\n}"),),),
            MutationSpec("multi_bug", (("use std::collections::BTreeMap;\n\n", ""), (".push(w.to_string())", ".push(w)"))),
        ),
        train_renames=(
            ("bucket_len", {"group_by_len": "bucket_by_size", "words": "items", "groups": "buckets"}),
            ("index_len", {"group_by_len": "index_by_length", "words": "names", "groups": "index"}),
        ),
    ),
    CodeCluster(
        cluster_id="rs_train_ring_next",
        split="train",
        language="rust",
        file_path="src/ring_next.rs",
        clean_code="""\
pub struct Cursor {
    pub index: usize,
    pub len: usize,
}

impl Cursor {
    pub fn advance(&mut self, step: usize) -> usize {
        if self.len == 0 {
            return 0;
        }
        self.index = (self.index + step) % self.len;
        self.index
    }
}
""",
        required_declarations=("pub struct Cursor", "pub fn advance("),
        test_snippet="""\
fn main() {
    let mut c = Cursor { index: 1, len: 4 };
    assert_eq!(c.advance(2), 3);
    assert_eq!(c.advance(2), 1);
}
""",
        mutations=(
            MutationSpec("missing_mut", (("pub fn advance(&mut self,", "pub fn advance(&self,"),)),
            MutationSpec("type_mismatch", (("step: usize", "step: u32"),)),
            MutationSpec("return_semicolon", (("        self.index\n    }", "        self.index;\n    }"),),),
            MutationSpec("lint_warning", (("if self.len == 0 {", "let unused_step = step + 1;\n        if self.len == 0 {"),), require_zero_warnings=True),
            MutationSpec("multi_bug", (("pub fn advance(&mut self,", "pub fn advance(&self,"), ("        self.index\n    }", "        self.index;\n    }"))),
        ),
        train_renames=(
            ("wheel_pos", {"Cursor": "WheelPos", "advance": "step_forward", "index": "pos", "len": "cap"}),
            ("ring_idx", {"Cursor": "RingIndex", "advance": "rotate", "index": "slot", "len": "size"}),
        ),
    ),
    CodeCluster(
        cluster_id="rs_train_first_match",
        split="train",
        language="rust",
        file_path="src/first_match.rs",
        clean_code="""\
pub fn first_above(nums: &[i32], limit: i32) -> Option<usize> {
    for (idx, &val) in nums.iter().enumerate() {
        if val > limit {
            return Some(idx);
        }
    }
    None
}
""",
        required_declarations=("pub fn first_above(",),
        test_snippet="""\
fn main() {
    assert_eq!(first_above(&[1, 5, 9], 4), Some(1));
    assert_eq!(first_above(&[1, 2], 10), None);
}
""",
        mutations=(
            MutationSpec("result_option", (("return Some(idx);", "return idx;"),)),
            MutationSpec("type_mismatch", (("-> Option<usize>", "-> Option<i32>"),)),
            MutationSpec("return_semicolon", (("    None\n}", "    None;\n}"),),),
            MutationSpec("lint_warning", (("for (idx, &val) in nums.iter().enumerate() {", "let unused_tmp = limit;\n    for (idx, &val) in nums.iter().enumerate() {"),), require_zero_warnings=True),
            MutationSpec("multi_bug", (("return Some(idx);", "return idx;"), ("    None\n}", "    None;\n}"))),
        ),
        train_renames=(
            ("find_over", {"first_above": "index_exceeding", "nums": "scores", "limit": "cutoff"}),
            ("seek_high", {"first_above": "seek_greater", "nums": "data", "limit": "bound"}),
        ),
    ),
    CodeCluster(
        cluster_id="rs_train_slice_split",
        split="train",
        language="rust",
        file_path="src/slice_split.rs",
        clean_code="""\
pub fn head_and_tail(items: &[i32]) -> Option<(i32, usize)> {
    let first = *items.first()?;
    let rest_len = items.len() - 1;
    Some((first, rest_len))
}
""",
        required_declarations=("pub fn head_and_tail(",),
        test_snippet="""\
fn main() {
    assert_eq!(head_and_tail(&[7, 8, 9]), Some((7, 2)));
    assert_eq!(head_and_tail(&[]), None);
}
""",
        mutations=(
            MutationSpec("result_option", (("let first = *items.first()?;", "let first = *items.first();"),)),
            MutationSpec("type_mismatch", (("let first = *items.first()?;", "let first = items.first()?;"),)),
            MutationSpec("return_semicolon", (("    Some((first, rest_len))\n}", "    Some((first, rest_len));\n}"),),),
            MutationSpec("multi_bug", (("let first = *items.first()?;", "let first = items.first()?;"), ("    Some((first, rest_len))\n}", "    Some((first, rest_len));\n}"))),
        ),
        train_renames=(
            ("front_rest", {"head_and_tail": "peek_and_count", "items": "vals", "rest_len": "rem"}),
            ("lead_rem", {"head_and_tail": "lead_and_rest", "items": "slice", "rest_len": "tail_n"}),
        ),
    ),
    CodeCluster(
        cluster_id="rs_train_vec_append",
        split="train",
        language="rust",
        file_path="src/vec_append.rs",
        clean_code="""\
pub fn append_scaled(dst: &mut Vec<i32>, src: &[i32], factor: i32) -> usize {
    for &v in src {
        dst.push(v * factor);
    }
    dst.len()
}
""",
        required_declarations=("pub fn append_scaled(",),
        test_snippet="""\
fn main() {
    let mut d = vec![1];
    assert_eq!(append_scaled(&mut d, &[2, 3], 10), 3);
    assert_eq!(d, vec![1, 20, 30]);
}
""",
        mutations=(
            MutationSpec("missing_mut", (("dst: &mut Vec<i32>", "dst: &Vec<i32>"),)),
            MutationSpec("type_mismatch", (("factor: i32", "factor: u32"),)),
            MutationSpec("return_semicolon", (("    dst.len()\n}", "    dst.len();\n}"),),),
            MutationSpec("borrow_ownership", (("    for &v in src {\n        dst.push(v * factor);\n    }", "    let snapshot = &dst[..];\n    for &v in src {\n        dst.push(v * factor);\n    }\n    let _ = snapshot.len();"),)),
            MutationSpec("multi_bug", (("dst: &mut Vec<i32>", "dst: &Vec<i32>"), ("    dst.len()\n}", "    dst.len();\n}"))),
        ),
        train_renames=(
            ("push_mul", {"append_scaled": "extend_multiplied", "dst": "target", "src": "extra", "factor": "mult"}),
            ("scale_into", {"append_scaled": "push_scaled_items", "dst": "out", "src": "input", "factor": "gain"}),
        ),
    ),
    CodeCluster(
        cluster_id="rs_train_enum_status",
        split="train",
        language="rust",
        file_path="src/enum_status.rs",
        clean_code="""\
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobState {
    Pending,
    Running,
    Done,
}

pub fn is_terminal(state: JobState) -> bool {
    state == JobState::Done
}
""",
        required_declarations=("pub enum JobState", "pub fn is_terminal("),
        test_snippet="""\
fn main() {
    assert!(!is_terminal(JobState::Pending));
    assert!(is_terminal(JobState::Done));
}
""",
        mutations=(
            MutationSpec("missing_import_trait", (("#[derive(Debug, Clone, Copy, PartialEq, Eq)]\n", "#[derive(Debug, Clone, Copy)]\n"),)),
            MutationSpec("type_mismatch", (("-> bool", "-> i32"),)),
            MutationSpec("return_semicolon", (("    state == JobState::Done\n}", "    state == JobState::Done;\n}"),),),
            MutationSpec("multi_bug", (("#[derive(Debug, Clone, Copy, PartialEq, Eq)]\n", "#[derive(Debug, Clone, Copy)]\n"), ("    state == JobState::Done\n}", "    state == JobState::Done;\n}"))),
        ),
        train_renames=(
            ("task_phase", {"JobState": "TaskPhase", "is_terminal": "is_finished"}),
            ("run_mode", {"JobState": "RunPhase", "is_terminal": "has_completed"}),
        ),
    ),
)


# Completely unseen domains, file paths, and symbols for Held-out Eval (32 tasks total: 4 per category).
RUST_EVAL_CLUSTERS: tuple[CodeCluster, ...] = (
    CodeCluster(
        cluster_id="rs_eval_backoff",
        split="eval",
        language="rust",
        file_path="src/backoff_sched.rs",
        clean_code="""\
pub fn compute_backoff_ms(attempt: u32, base_ms: u64, cap_ms: u64) -> u64 {
    let mut delay = base_ms;
    for _ in 0..attempt {
        delay = delay.saturating_mul(2).min(cap_ms);
    }
    delay
}
""",
        required_declarations=("pub fn compute_backoff_ms(",),
        test_snippet="""\
fn main() {
    assert_eq!(compute_backoff_ms(0, 100, 1000), 100);
    assert_eq!(compute_backoff_ms(3, 100, 500), 500);
}
""",
        mutations=(
            MutationSpec("missing_mut", (("let mut delay = base_ms;", "let delay = base_ms;"),)),
            MutationSpec("type_mismatch", (("-> u64", "-> u32"),)),
            MutationSpec("return_semicolon", (("    delay\n}", "    delay;\n}"),),),
            MutationSpec("multi_bug", (("let mut delay = base_ms;", "let delay = base_ms;"), ("    delay\n}", "    delay;\n}"))),
        ),
    ),
    CodeCluster(
        cluster_id="rs_eval_semver",
        split="eval",
        language="rust",
        file_path="src/semver_cmp.rs",
        clean_code="""\
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct SemVer {
    pub major: u16,
    pub minor: u16,
    pub patch: u16,
}

pub fn newest_version(a: SemVer, b: SemVer) -> SemVer {
    if a >= b { a } else { b }
}
""",
        required_declarations=("pub struct SemVer", "pub fn newest_version("),
        test_snippet="""\
fn main() {
    let v1 = SemVer { major: 1, minor: 2, patch: 0 };
    let v2 = SemVer { major: 1, minor: 3, patch: 0 };
    assert_eq!(newest_version(v1, v2), v2);
}
""",
        mutations=(
            MutationSpec("missing_import_trait", (("#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]\n", "#[derive(Debug, Clone, Copy, PartialEq, Eq)]\n"),)),
            MutationSpec("return_semicolon", (("    if a >= b { a } else { b }\n}", "    if a >= b { a } else { b };\n}"),),),
            MutationSpec("lint_warning", (("if a >= b { a } else { b }", "let unused_ver = a.major;\n    if a >= b { a } else { b }"),), require_zero_warnings=True),
            MutationSpec("multi_bug", (("#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]\n", "#[derive(Debug, Clone, Copy, PartialEq, Eq)]\n"), ("    if a >= b { a } else { b }\n}", "    if a >= b { a } else { b };\n}"))),
        ),
    ),
    CodeCluster(
        cluster_id="rs_eval_histogram",
        split="eval",
        language="rust",
        file_path="src/byte_hist.rs",
        clean_code="""\
use std::collections::BTreeMap;

pub fn char_tally(src: &str) -> BTreeMap<char, usize> {
    let mut map: BTreeMap<char, usize> = BTreeMap::new();
    for ch in src.chars() {
        *map.entry(ch).or_insert(0) += 1;
    }
    map
}
""",
        required_declarations=("pub fn char_tally(",),
        test_snippet="""\
fn main() {
    let m = char_tally("aba");
    assert_eq!(m.get(&'a'), Some(&2));
    assert_eq!(m.get(&'b'), Some(&1));
}
""",
        mutations=(
            MutationSpec("missing_import_trait", (("use std::collections::BTreeMap;\n\n", ""),)),
            MutationSpec("missing_mut", (("let mut map:", "let map:"),)),
            MutationSpec("type_mismatch", (("-> BTreeMap<char, usize>", "-> BTreeMap<char, u32>"),)),
            MutationSpec("multi_bug", (("use std::collections::BTreeMap;\n\n", ""), ("let mut map:", "let map:"))),
        ),
    ),
    CodeCluster(
        cluster_id="rs_eval_ratio",
        split="eval",
        language="rust",
        file_path="src/safe_ratio.rs",
        clean_code="""\
pub fn parse_ratio(num_s: &str, den_s: &str) -> Result<f64, String> {
    let num: f64 = num_s.trim().parse().map_err(|_| "bad num".to_string())?;
    let den: f64 = den_s.trim().parse().map_err(|_| "bad den".to_string())?;
    if den == 0.0 {
        return Err("zero denominator".to_string());
    }
    Ok(num / den)
}
""",
        required_declarations=("pub fn parse_ratio(",),
        test_snippet="""\
fn main() {
    assert_eq!(parse_ratio("9", "2"), Ok(4.5));
    assert!(parse_ratio("9", "0").is_err());
}
""",
        mutations=(
            MutationSpec("result_option", ((".map_err(|_| \"bad num\".to_string())?;", ".map_err(|_| \"bad num\".to_string());"),)),
            MutationSpec("type_mismatch", (("return Err(\"zero denominator\".to_string());", "return Err(\"zero denominator\");"),)),
            MutationSpec("return_semicolon", (("    Ok(num / den)\n}", "    Ok(num / den);\n}"),),),
            MutationSpec("multi_bug", (("return Err(\"zero denominator\".to_string());", "return Err(\"zero denominator\");"), ("    Ok(num / den)\n}", "    Ok(num / den);\n}"))),
        ),
    ),
    CodeCluster(
        cluster_id="rs_eval_ownership_note",
        split="eval",
        language="rust",
        file_path="src/note_banner.rs",
        clean_code="""\
pub fn wrap_banner(title: String) -> (usize, String) {
    let width = title.len();
    let banner = format!("[{title}]");
    (width, banner)
}
""",
        required_declarations=("pub fn wrap_banner(",),
        test_snippet="""\
fn main() {
    assert_eq!(wrap_banner("ok".to_string()), (2, "[ok]".to_string()));
}
""",
        mutations=(
            MutationSpec("borrow_ownership", (("let width = title.len();\n    let banner = format!(\"[{title}]\");", "let moved = title;\n    let width = title.len();\n    let banner = format!(\"[{moved}]\");"),)),
            MutationSpec("type_mismatch", (("-> (usize, String)", "-> (i32, String)"),)),
            MutationSpec("return_semicolon", (("    (width, banner)\n}", "    (width, banner);\n}"),),),
            MutationSpec("lint_warning", (("let width = title.len();", "let mut width = title.len();"),), require_zero_warnings=True),
        ),
    ),
    CodeCluster(
        cluster_id="rs_eval_dedup_ids",
        split="eval",
        language="rust",
        file_path="src/id_filter.rs",
        clean_code="""\
use std::collections::HashSet;

pub fn unique_positive_ids(ids: &[i32]) -> Vec<i32> {
    let mut seen: HashSet<i32> = HashSet::new();
    let mut out = Vec::new();
    for &id in ids {
        if id > 0 && seen.insert(id) {
            out.push(id);
        }
    }
    out
}
""",
        required_declarations=("pub fn unique_positive_ids(",),
        test_snippet="""\
fn main() {
    assert_eq!(unique_positive_ids(&[-1, 3, 2, 3, 0, 5]), vec![3, 2, 5]);
}
""",
        mutations=(
            MutationSpec("missing_import_trait", (("use std::collections::HashSet;\n\n", ""),)),
            MutationSpec("missing_mut", (("let mut out = Vec::new();", "let out = Vec::new();"),)),
            MutationSpec("borrow_ownership", (("    for &id in ids {\n        if id > 0 && seen.insert(id) {\n            out.push(id);\n        }\n    }", "    let borrow_out = &out;\n    for &id in ids {\n        if id > 0 && seen.insert(id) {\n            out.push(id);\n        }\n    }\n    let _ = borrow_out.len();"),)),
            MutationSpec("lint_warning", (("let mut out = Vec::new();", "let mut out = Vec::new();\n    let unused_zero = 0;"),), require_zero_warnings=True),
        ),
    ),
    CodeCluster(
        cluster_id="rs_eval_median_pair",
        split="eval",
        language="rust",
        file_path="src/pair_bounds.rs",
        clean_code="""\
pub fn span_of_slice(xs: &[i32]) -> Option<i32> {
    let lo = *xs.iter().min()?;
    let hi = *xs.iter().max()?;
    Some(hi - lo)
}
""",
        required_declarations=("pub fn span_of_slice(",),
        test_snippet="""\
fn main() {
    assert_eq!(span_of_slice(&[4, 1, 9, 2]), Some(8));
    assert_eq!(span_of_slice(&[]), None);
}
""",
        mutations=(
            MutationSpec("result_option", (("let lo = *xs.iter().min()?;", "let lo = *xs.iter().min();"),)),
            MutationSpec("result_option", (("    Some(hi - lo)\n}", "    hi - lo\n}"),),),
            MutationSpec("borrow_ownership", (("    Some(hi - lo)\n}", "    let v = vec![lo, hi];\n    let moved = v;\n    Some(v[1] - moved[0])\n}"),),),
            MutationSpec("lint_warning", (("let lo = *xs.iter().min()?;", "let mut lo = *xs.iter().min()?;"),), require_zero_warnings=True),
        ),
    ),
    CodeCluster(
        cluster_id="rs_eval_deque_drain",
        split="eval",
        language="rust",
        file_path="src/queue_drain.rs",
        clean_code="""\
use std::collections::VecDeque;

pub fn pop_front_or_zero(q: &mut VecDeque<i32>) -> i32 {
    if q.is_empty() {
        return 0;
    }
    q.pop_front().unwrap_or(0)
}
""",
        required_declarations=("pub fn pop_front_or_zero(",),
        test_snippet="""\
fn main() {
    let mut q = VecDeque::from([11, 22]);
    assert_eq!(pop_front_or_zero(&mut q), 11);
    assert_eq!(pop_front_or_zero(&mut q), 22);
    assert_eq!(pop_front_or_zero(&mut q), 0);
}
""",
        mutations=(
            MutationSpec("missing_import_trait", (("use std::collections::VecDeque;\n\n", ""),)),
            MutationSpec("missing_mut", (("q: &mut VecDeque<i32>", "q: &VecDeque<i32>"),)),
            MutationSpec("result_option", (("q.pop_front().unwrap_or(0)", "q.pop_front()"),)),
            MutationSpec("borrow_ownership", (("    q.pop_front().unwrap_or(0)\n}", "    let peek = q.front();\n    let val = q.pop_front().unwrap_or(0);\n    let _ = peek;\n    val\n}"),),),
        ),
    ),
)
