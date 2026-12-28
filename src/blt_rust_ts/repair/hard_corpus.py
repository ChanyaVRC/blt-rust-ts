"""High-difficulty real-repo-derived Rust & TypeScript repair corpus, Hard Held-out, and Double Zero-Leak audit.

Design goals for Phase 3B (500M Hard-RLVR):
- Realistic standalone Rust 2021 & strict TypeScript (ES2022) modules modeled after
  permissive OSS code patterns (parsers, buffers, reducers, async pipelines, lifetime
  slices, trait-bounded generics, exhaustive enums, strict narrowing, readonly state).
- Covers hard single-hunk AND 2-3 hunk compound bugs targeting 500M's observed weak
  spots (`noop_span`, `compile_fail`, `span_not_unique`, multi-hunk coupled bugs).
- Strict 3-way zero-leak separation:
    1. `HARD_TRAIN` (curated + procedural fresh-identifier hard clusters)
    2. `HARD_VAL_SELECT` (32 completely unseen tasks for best-checkpoint selection)
    3. `HARD_EVAL_HELDOUT` (64 completely unseen tasks: 32 Rust + 32 TS)
  all verified to have 0 overlap with each other AND 0 overlap with Phase 2/3 Train &
  the existing 64-task Held-out benchmark (`audit_double_zero_leak`).
"""

from __future__ import annotations

import concurrent.futures
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from blt_rust_ts.repair.dataset import (
    _extract_symbols,
    _synthesize_single_cluster,
    pack_tasks_to_bltshard,
    verify_hunk_roundtrip_all,
    verify_zero_leak,
)
from blt_rust_ts.repair.protocol import (
    RepairTask,
    load_repair_tasks,
    save_repair_tasks,
)
from blt_rust_ts.repair.rust_corpus import (
    RUST_EVAL_CLUSTERS,
    RUST_TRAIN_CLUSTERS,
    CodeCluster,
    MutationSpec,
)
from blt_rust_ts.repair.ts_corpus import TS_EVAL_CLUSTERS, TS_TRAIN_CLUSTERS

# ---------------------------------------------------------------------------
# 1. Hard Unseen Held-out Eval Clusters (8 Rust x 4 = 32, 8 TS x 4 = 32 -> 64)
#    Strictly disjoint paths (`src/hard_eval/...`), domains, and symbols.
# ---------------------------------------------------------------------------

HARD_RUST_EVAL_CLUSTERS: tuple[CodeCluster, ...] = (
    CodeCluster(
        cluster_id="hr_eval_ring_cursor",
        split="eval",
        language="rust",
        file_path="src/hard_eval/ring_cursor.rs",
        clean_code="""\
use std::collections::VecDeque;

pub fn push_bounded_ring(ring: &mut VecDeque<u32>, cap: usize, val: u32) -> Option<u32> {
    if cap == 0 {
        return None;
    }
    let evicted = if ring.len() >= cap { ring.pop_front() } else { None };
    ring.push_back(val);
    evicted
}
""",
        required_declarations=("pub fn push_bounded_ring(",),
        test_snippet="""\
fn main() {
    let mut r = VecDeque::from([10, 20]);
    assert_eq!(push_bounded_ring(&mut r, 2, 30), Some(10));
    assert_eq!(r.into_iter().collect::<Vec<_>>(), vec![20, 30]);
}
""",
        mutations=(
            MutationSpec("missing_import_trait", (("use std::collections::VecDeque;\n\n", ""),)),
            MutationSpec("missing_mut", (("ring: &mut VecDeque<u32>", "ring: &VecDeque<u32>"),)),
            MutationSpec(
                "borrow_ownership",
                (
                    (
                        "    ring.push_back(val);\n    evicted",
                        "    let head = ring.front();\n    ring.push_back(val);\n    let _ = head;\n    evicted",
                    ),
                ),
            ),
            MutationSpec(
                "multi_hunk_2",
                (
                    ("ring: &mut VecDeque<u32>", "ring: &VecDeque<u32>"),
                    ("    evicted\n}", "    evicted;\n}"),
                ),
            ),
        ),
    ),
    CodeCluster(
        cluster_id="hr_eval_slice_prefix",
        split="eval",
        language="rust",
        file_path="src/hard_eval/slice_prefix.rs",
        clean_code="""\
pub fn trim_matching_prefix<'a>(text: &'a str, marker: &str) -> Option<&'a str> {
    if marker.is_empty() {
        return Some(text);
    }
    text.strip_prefix(marker)
}
""",
        required_declarations=("pub fn trim_matching_prefix<",),
        test_snippet="""\
fn main() {
    assert_eq!(trim_matching_prefix("v1/api", "v1/"), Some("api"));
    assert_eq!(trim_matching_prefix("v2/api", "v1/"), None);
}
""",
        mutations=(
            MutationSpec(
                "lifetime_spec",
                (("pub fn trim_matching_prefix<'a>(text: &'a str, marker: &str) -> Option<&'a str>", "pub fn trim_matching_prefix(text: &str, marker: &str) -> Option<&str>"),),
            ),
            MutationSpec("result_option", (("return Some(text);", "return text;"),)),
            MutationSpec("return_semicolon", (("    text.strip_prefix(marker)\n}", "    text.strip_prefix(marker);\n}"),)),
            MutationSpec(
                "multi_hunk_2",
                (
                    ("pub fn trim_matching_prefix<'a>(text: &'a str, marker: &str) -> Option<&'a str>", "pub fn trim_matching_prefix(text: &str, marker: &str) -> Option<&str>"),
                    ("return Some(text);", "return text;"),
                ),
            ),
        ),
    ),
    CodeCluster(
        cluster_id="hr_eval_priority_job",
        split="eval",
        language="rust",
        file_path="src/hard_eval/priority_job.rs",
        clean_code="""\
use std::collections::BinaryHeap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct QueuedJob {
    pub weight: u32,
    pub job_id: u32,
}

pub fn pick_heaviest_job(jobs: &[QueuedJob]) -> Option<QueuedJob> {
    let mut heap: BinaryHeap<QueuedJob> = BinaryHeap::new();
    for &job in jobs {
        heap.push(job);
    }
    heap.pop()
}
""",
        required_declarations=("pub struct QueuedJob", "pub fn pick_heaviest_job("),
        test_snippet="""\
fn main() {
    let js = [QueuedJob { weight: 2, job_id: 1 }, QueuedJob { weight: 9, job_id: 2 }];
    assert_eq!(pick_heaviest_job(&js).map(|j| j.job_id), Some(2));
}
""",
        mutations=(
            MutationSpec(
                "trait_bound",
                (("#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]", "#[derive(Debug, Clone, Copy, PartialEq, Eq)]"),),
            ),
            MutationSpec("missing_import_trait", (("use std::collections::BinaryHeap;\n\n", ""),)),
            MutationSpec("missing_mut", (("let mut heap:", "let heap:"),)),
            MutationSpec(
                "multi_hunk_3",
                (
                    ("use std::collections::BinaryHeap;\n\n", ""),
                    ("let mut heap:", "let heap:"),
                    ("    heap.pop()\n}", "    heap.pop();\n}"),
                ),
            ),
        ),
    ),
    CodeCluster(
        cluster_id="hr_eval_route_match",
        split="eval",
        language="rust",
        file_path="src/hard_eval/route_match.rs",
        clean_code="""\
pub enum RouteReply {
    Ready(u16),
    Redirect(u16),
    Missing,
}

pub fn reply_status_code(reply: RouteReply) -> u16 {
    match reply {
        RouteReply::Ready(code) => code,
        RouteReply::Redirect(code) => code,
        RouteReply::Missing => 404,
    }
}
""",
        required_declarations=("pub enum RouteReply", "pub fn reply_status_code("),
        test_snippet="""\
fn main() {
    assert_eq!(reply_status_code(RouteReply::Ready(200)), 200);
    assert_eq!(reply_status_code(RouteReply::Redirect(302)), 302);
    assert_eq!(reply_status_code(RouteReply::Missing), 404);
}
""",
        mutations=(
            MutationSpec("match_exhaustive", (("        RouteReply::Missing => 404,\n", ""),)),
            MutationSpec("coupled_type_mismatch", ((") -> u16 {", ") -> u32 {"),)),
            MutationSpec(
                "lint_warning",
                (("    match reply {", "    let stale_code = 0u16;\n    match reply {"),),
                require_zero_warnings=True,
            ),
            MutationSpec(
                "multi_hunk_2",
                (
                    (") -> u16 {", ") -> i32 {"),
                    ("        RouteReply::Missing => 404,\n", ""),
                ),
            ),
        ),
    ),
    CodeCluster(
        cluster_id="hr_eval_generic_dedup",
        split="eval",
        language="rust",
        file_path="src/hard_eval/generic_dedup.rs",
        clean_code="""\
pub fn compact_sorted_keys<T: Ord + Clone>(items: &[T]) -> Vec<T> {
    let mut out: Vec<T> = items.to_vec();
    out.sort();
    out.dedup();
    out
}
""",
        required_declarations=("pub fn compact_sorted_keys<",),
        test_snippet="""\
fn main() {
    assert_eq!(compact_sorted_keys(&[3, 1, 3, 2]), vec![1, 2, 3]);
}
""",
        mutations=(
            MutationSpec("trait_bound", (("<T: Ord + Clone>", "<T: Clone>"),)),
            MutationSpec("trait_bound", (("<T: Ord + Clone>", "<T: Ord>"),)),
            MutationSpec("missing_mut", (("let mut out: Vec<T>", "let out: Vec<T>"),)),
            MutationSpec(
                "multi_hunk_2",
                (
                    ("<T: Ord + Clone>", "<T: Clone>"),
                    ("let mut out: Vec<T>", "let out: Vec<T>"),
                ),
            ),
        ),
    ),
    CodeCluster(
        cluster_id="hr_eval_config_parse",
        split="eval",
        language="rust",
        file_path="src/hard_eval/config_parse.rs",
        clean_code="""\
pub fn parse_retry_window(raw: &str, max_ms: u64) -> Result<u64, String> {
    let val: u64 = raw.trim().parse().map_err(|_| "bad number".to_string())?;
    let mut clamped = val;
    if clamped > max_ms {
        clamped = max_ms;
    }
    Ok(clamped)
}
""",
        required_declarations=("pub fn parse_retry_window(",),
        test_snippet="""\
fn main() {
    assert_eq!(parse_retry_window(" 250 ", 500), Ok(250));
    assert_eq!(parse_retry_window("900", 500), Ok(500));
    assert!(parse_retry_window("xyz", 500).is_err());
}
""",
        mutations=(
            MutationSpec("result_option", (('.map_err(|_| "bad number".to_string())?;', '.map_err(|_| "bad number".to_string());'),)),
            MutationSpec("coupled_type_mismatch", (("raw: &str, max_ms: u64) -> Result<u64, String>", "raw: &str, max_ms: u64) -> Result<u32, String>"),)),
            MutationSpec("missing_mut", (("let mut clamped = val;", "let clamped = val;"),)),
            MutationSpec(
                "multi_hunk_3",
                (
                    ('.map_err(|_| "bad number".to_string())?;', '.map_err(|_| "bad number".to_string());'),
                    ("let mut clamped = val;", "let clamped = val;"),
                    ("    Ok(clamped)\n}", "    Ok(clamped);\n}"),
                ),
            ),
        ),
    ),
    CodeCluster(
        cluster_id="hr_eval_frame_header",
        split="eval",
        language="rust",
        file_path="src/hard_eval/frame_header.rs",
        clean_code="""\
use std::collections::BTreeMap;

pub fn merge_header_tags(base: &[(String, String)], over: &[(String, String)]) -> BTreeMap<String, String> {
    let mut table: BTreeMap<String, String> = BTreeMap::new();
    for (k, v) in base.iter().chain(over.iter()) {
        table.insert(k.clone(), v.clone());
    }
    table
}
""",
        required_declarations=("pub fn merge_header_tags(",),
        test_snippet="""\
fn main() {
    let a = vec![("k".to_string(), "1".to_string())];
    let b = vec![("k".to_string(), "2".to_string())];
    let m = merge_header_tags(&a, &b);
    assert_eq!(m.get("k").map(String::as_str), Some("2"));
}
""",
        mutations=(
            MutationSpec("missing_import_trait", (("use std::collections::BTreeMap;\n\n", ""),)),
            MutationSpec("borrow_ownership", (("table.insert(k.clone(), v.clone());", "table.insert(*k, *v);"),)),
            MutationSpec(
                "lint_warning",
                (("    let mut table:", "    let unused_len = base.len();\n    let mut table:"),),
                require_zero_warnings=True,
            ),
            MutationSpec(
                "multi_hunk_2",
                (
                    ("use std::collections::BTreeMap;\n\n", ""),
                    ("let mut table:", "let table:"),
                ),
            ),
        ),
    ),
    CodeCluster(
        cluster_id="hr_eval_span_extract",
        split="eval",
        language="rust",
        file_path="src/hard_eval/span_extract.rs",
        clean_code="""\
pub struct TextSpan<'a> {
    pub slice: &'a str,
    pub start: usize,
}

pub fn extract_trimmed_span<'a>(src: &'a str, offset: usize) -> Option<TextSpan<'a>> {
    let tail = src.get(offset..)?.trim();
    Some(TextSpan { slice: tail, start: offset })
}
""",
        required_declarations=("pub struct TextSpan<", "pub fn extract_trimmed_span<"),
        test_snippet="""\
fn main() {
    let sp = extract_trimmed_span("  hello  ", 1).unwrap();
    assert_eq!(sp.slice, "hello");
    assert_eq!(sp.start, 1);
}
""",
        mutations=(
            MutationSpec("result_option", (("let tail = src.get(offset..)?.trim();", "let tail = src.get(offset..).trim();"),)),
            MutationSpec("coupled_type_mismatch", (("pub start: usize,", "pub start: u32,"),)),
            MutationSpec("return_semicolon", (("    Some(TextSpan { slice: tail, start: offset })\n}", "    Some(TextSpan { slice: tail, start: offset });\n}"),)),
            MutationSpec(
                "multi_hunk_2",
                (
                    ("let tail = src.get(offset..)?.trim();", "let tail = src.get(offset..).trim();"),
                    ("    Some(TextSpan { slice: tail, start: offset })\n}", "    Some(TextSpan { slice: tail, start: offset });\n}"),
                ),
            ),
        ),
    ),
)

HARD_TS_EVAL_CLUSTERS: tuple[CodeCluster, ...] = (
    CodeCluster(
        cluster_id="ht_eval_task_reducer",
        split="eval",
        language="typescript",
        file_path="src/hard_eval/taskReducer.ts",
        clean_code="""\
export type TaskEvent =
  | { readonly kind: "start"; readonly workers: number }
  | { readonly kind: "finish"; readonly ms: number }
  | { readonly kind: "fail"; readonly reason: string };

export function formatTaskEvent(ev: TaskEvent): string {
  switch (ev.kind) {
    case "start": return `w:${ev.workers}`;
    case "finish": return `ms:${ev.ms}`;
    case "fail": return `err:${ev.reason}`;
  }
}
""",
        required_declarations=("export type TaskEvent", "export function formatTaskEvent("),
        test_snippet="""\
if (formatTaskEvent({ kind: "start", workers: 4 }) !== "w:4") throw new Error("start");
if (formatTaskEvent({ kind: "finish", ms: 12 }) !== "ms:12") throw new Error("finish");
if (formatTaskEvent({ kind: "fail", reason: "oom" }) !== "err:oom") throw new Error("fail");
""",
        mutations=(
            MutationSpec("ts_discriminated_union", (('    case "fail": return `err:${ev.reason}`;\n', ""),)),
            MutationSpec("ts_readonly_interface", (("return `ms:${ev.ms}`;", "return `ms:${ev.msec}`;"),)),
            MutationSpec("ts_nullish_optional", (("): string {", "): number {"),)),
            MutationSpec(
                "ts_multi_hunk_2",
                (
                    ("): string {", "): number {"),
                    ("return `ms:${ev.ms}`;", "return `ms:${ev.msec}`;"),
                ),
            ),
        ),
    ),
    CodeCluster(
        cluster_id="ht_eval_async_fetch",
        split="eval",
        language="typescript",
        file_path="src/hard_eval/asyncFetch.ts",
        clean_code="""\
export interface RemoteMetric {
  readonly latencyMs: number | null;
}

export async function loadRemoteLatency(
  fetcher: () => Promise<RemoteMetric>,
  fallbackMs: number,
): Promise<number> {
  const metric = await fetcher();
  return metric.latencyMs ?? fallbackMs;
}
""",
        required_declarations=("export interface RemoteMetric", "export async function loadRemoteLatency("),
        test_snippet="""\
(async () => {
  const a = await loadRemoteLatency(async () => ({ latencyMs: 45 }), 10);
  const b = await loadRemoteLatency(async () => ({ latencyMs: null }), 10);
  if (a !== 45 || b !== 10) throw new Error(`bad: ${a},${b}`);
})();
""",
        mutations=(
            MutationSpec("ts_async_promise", (("): Promise<number> {", "): number {"),)),
            MutationSpec("ts_async_promise", (("const metric = await fetcher();", "const metric = fetcher();"),)),
            MutationSpec("ts_nullish_optional", (("return metric.latencyMs ?? fallbackMs;", "return metric.latencyMs;"),)),
            MutationSpec(
                "ts_multi_hunk_2",
                (
                    ("const metric = await fetcher();", "const metric = fetcher();"),
                    ("return metric.latencyMs ?? fallbackMs;", "return metric.latencyMs;"),
                ),
            ),
        ),
    ),
    CodeCluster(
        cluster_id="ht_eval_generic_index",
        split="eval",
        language="typescript",
        file_path="src/hard_eval/genericIndex.ts",
        clean_code="""\
export function indexByField<T, K extends keyof T>(
  rows: readonly T[],
  key: K,
): Map<T[K], T> {
  const table = new Map<T[K], T>();
  for (const row of rows) {
    table.set(row[key], row);
  }
  return table;
}
""",
        required_declarations=("export function indexByField<",),
        test_snippet="""\
const m = indexByField([{ id: "x", n: 1 }, { id: "y", n: 2 }], "id");
if (m.get("y")?.n !== 2) throw new Error("bad map");
""",
        mutations=(
            MutationSpec("ts_generic_constraint", (("K extends keyof T", "K"),)),
            MutationSpec("ts_readonly_interface", (("  for (const row of rows) {", "  rows.pop();\n  for (const row of rows) {"),)),
            MutationSpec("ts_generic_constraint", (("): Map<T[K], T> {", "): Map<string, T> {"),)),
            MutationSpec(
                "ts_multi_hunk_2",
                (
                    ("K extends keyof T", "K"),
                    ("  for (const row of rows) {", "  rows.pop();\n  for (const row of rows) {"),
                ),
            ),
        ),
    ),
    CodeCluster(
        cluster_id="ht_eval_cache_entry",
        split="eval",
        language="typescript",
        file_path="src/hard_eval/cacheEntry.ts",
        clean_code="""\
export interface CacheSlot {
  readonly expiresAt: number;
  readonly value?: string;
}

export function readActiveSlot(slot: CacheSlot | undefined, nowMs: number): string | null {
  if (!slot || slot.expiresAt <= nowMs || slot.value === undefined) {
    return null;
  }
  return slot.value.trim();
}
""",
        required_declarations=("export interface CacheSlot", "export function readActiveSlot("),
        test_snippet="""\
if (readActiveSlot({ expiresAt: 100, value: " ok " }, 50) !== "ok") throw new Error("active");
if (readActiveSlot({ expiresAt: 10, value: "old" }, 50) !== null) throw new Error("expired");
if (readActiveSlot(undefined, 50) !== null) throw new Error("undef");
""",
        mutations=(
            MutationSpec("ts_narrowing", (("  if (!slot || slot.expiresAt <= nowMs || slot.value === undefined) {\n    return null;\n  }\n", ""),)),
            MutationSpec("ts_nullish_optional", (("): string | null {", "): string {"),)),
            MutationSpec("ts_readonly_interface", (("return slot.value.trim();", "slot.expiresAt = nowMs;\n  return slot.value.trim();"),)),
            MutationSpec(
                "ts_multi_hunk_3",
                (
                    ("): string | null {", "): string {"),
                    ("slot.expiresAt <= nowMs", "slot.expireAt <= nowMs"),
                    ("return slot.value.trim();", "return slot.value.trm();"),
                ),
            ),
        ),
    ),
    CodeCluster(
        cluster_id="ht_eval_union_format",
        split="eval",
        language="typescript",
        file_path="src/hard_eval/unionFormat.ts",
        clean_code="""\
export type DiagInput = string | { readonly code: number; readonly detail: string };

export function formatDiagInput(input: DiagInput): string {
  if (typeof input === "string") {
    return input.trim();
  }
  return `[${input.code}] ${input.detail.trim()}`;
}
""",
        required_declarations=("export type DiagInput", "export function formatDiagInput("),
        test_snippet="""\
if (formatDiagInput(" warn ") !== "warn") throw new Error("str");
if (formatDiagInput({ code: 7, detail: " bad " }) !== "[7] bad") throw new Error("obj");
""",
        mutations=(
            MutationSpec("ts_narrowing", (("  if (typeof input === \"string\") {\n    return input.trim();\n  }\n", ""),)),
            MutationSpec("ts_readonly_interface", (("input.detail.trim()", "input.details.trim()"),)),
            MutationSpec("ts_nullish_optional", (("): string {", "): number {"),)),
            MutationSpec(
                "ts_multi_hunk_2",
                (
                    ("): string {", "): number {"),
                    ("input.detail.trim()", "input.details.trim()"),
                ),
            ),
        ),
    ),
    CodeCluster(
        cluster_id="ht_eval_async_batch",
        split="eval",
        language="typescript",
        file_path="src/hard_eval/asyncBatch.ts",
        clean_code="""\
export interface BatchOutcome {
  readonly accepted: number;
  readonly rejected: number;
}

export async function runAsyncBatch(
  checks: readonly (() => Promise<boolean>)[],
): Promise<BatchOutcome> {
  let accepted = 0;
  let rejected = 0;
  for (const fn of checks) {
    if (await fn()) {
      accepted += 1;
    } else {
      rejected += 1;
    }
  }
  return { accepted, rejected };
}
""",
        required_declarations=("export interface BatchOutcome", "export async function runAsyncBatch("),
        test_snippet="""\
(async () => {
  const out = await runAsyncBatch([async () => true, async () => false, async () => true]);
  if (out.accepted !== 2 || out.rejected !== 1) throw new Error("bad batch");
})();
""",
        mutations=(
            MutationSpec("ts_async_promise", (("): Promise<BatchOutcome> {", "): BatchOutcome {"),)),
            MutationSpec("ts_readonly_interface", (("  for (const fn of checks) {", "  checks.push(async () => true);\n  for (const fn of checks) {"),)),
            MutationSpec("ts_nullish_optional", (("let accepted = 0;", 'let accepted: string = "0";'),)),
            MutationSpec(
                "ts_multi_hunk_2",
                (
                    ("): Promise<BatchOutcome> {", "): BatchOutcome {"),
                    ("let accepted = 0;", 'let accepted: string = "0";'),
                ),
            ),
        ),
    ),
    CodeCluster(
        cluster_id="ht_eval_optional_path",
        split="eval",
        language="typescript",
        file_path="src/hard_eval/optionalPath.ts",
        clean_code="""\
export interface EndpointSpec {
  readonly host: string;
  readonly basePath?: string;
}

export function buildEndpointUrl(spec: EndpointSpec, leaf: string): string {
  const prefix = spec.basePath ? spec.basePath.replace(/\\/+$/, "") : "";
  const cleanLeaf = leaf.replace(/^\\/+/, "");
  return `${spec.host}${prefix}/${cleanLeaf}`;
}
""",
        required_declarations=("export interface EndpointSpec", "export function buildEndpointUrl("),
        test_snippet="""\
if (buildEndpointUrl({ host: "https://a.io", basePath: "/v1/" }, "/users") !== "https://a.io/v1/users") throw new Error("v1");
if (buildEndpointUrl({ host: "https://a.io" }, "health") !== "https://a.io/health") throw new Error("root");
""",
        mutations=(
            MutationSpec("ts_narrowing", (("spec.basePath ? spec.basePath.replace(/\\/+$/, \"\") : \"\"", "spec.basePath.replace(/\\/+$/, \"\")"),)),
            MutationSpec("ts_readonly_interface", (("spec.host", "spec.hosts"),)),
            MutationSpec("ts_nullish_optional", (("): string {", "): number {"),)),
            MutationSpec(
                "ts_multi_hunk_2",
                (
                    ("spec.basePath ? spec.basePath.replace(/\\/+$/, \"\") : \"\"", "spec.basePath.replace(/\\/+$/, \"\")"),
                    ("spec.host", "spec.hosts"),
                ),
            ),
        ),
    ),
    CodeCluster(
        cluster_id="ht_eval_schema_guard",
        split="eval",
        language="typescript",
        file_path="src/hard_eval/schemaGuard.ts",
        clean_code="""\
export interface FieldRule {
  readonly minLen: number;
  readonly optional?: boolean;
}

export function checkFieldRule<T extends FieldRule>(rule: T, value: string | undefined): boolean {
  if (value === undefined) {
    return Boolean(rule.optional);
  }
  return value.trim().length >= rule.minLen;
}
""",
        required_declarations=("export interface FieldRule", "export function checkFieldRule<"),
        test_snippet="""\
if (!checkFieldRule({ minLen: 2 }, " ok ")) throw new Error("ok");
if (checkFieldRule({ minLen: 2 }, undefined)) throw new Error("req");
if (!checkFieldRule({ minLen: 2, optional: true }, undefined)) throw new Error("opt");
""",
        mutations=(
            MutationSpec("ts_generic_constraint", (("T extends FieldRule", "T"),)),
            MutationSpec("ts_narrowing", (("  if (value === undefined) {\n    return Boolean(rule.optional);\n  }\n", ""),)),
            MutationSpec("ts_readonly_interface", (("rule.minLen", "rule.minLength"),)),
            MutationSpec(
                "ts_multi_hunk_3",
                (
                    ("T extends FieldRule", "T"),
                    ("): boolean {", "): string {"),
                    ("rule.minLen", "rule.minLength"),
                ),
            ),
        ),
    ),
)

# ---------------------------------------------------------------------------
# 2. Dedicated Unseen Val-Selection Clusters (4 Rust x 4 = 16, 4 TS x 4 = 16 -> 32)
#    Strictly disjoint from Train, Existing 64 Eval, AND Hard 64 Eval.
# ---------------------------------------------------------------------------

HARD_RUST_VAL_CLUSTERS: tuple[CodeCluster, ...] = (
    CodeCluster(
        cluster_id="hr_val_token_bucket",
        split="eval",
        language="rust",
        file_path="src/hard_val/token_bucket.rs",
        clean_code="""\
pub struct TokenBucket {
    pub tokens: u32,
    pub capacity: u32,
}

pub fn refill_and_take(bucket: &mut TokenBucket, add: u32, cost: u32) -> bool {
    let next = bucket.tokens.saturating_add(add).min(bucket.capacity);
    if next < cost {
        bucket.tokens = next;
        return false;
    }
    bucket.tokens = next - cost;
    true
}
""",
        required_declarations=("pub struct TokenBucket", "pub fn refill_and_take("),
        test_snippet="""\
fn main() {
    let mut b = TokenBucket { tokens: 2, capacity: 5 };
    assert!(refill_and_take(&mut b, 4, 3));
    assert_eq!(b.tokens, 2);
}
""",
        mutations=(
            MutationSpec("missing_mut", (("bucket: &mut TokenBucket", "bucket: &TokenBucket"),)),
            MutationSpec("return_semicolon", (("    true\n}", "    true;\n}"),)),
            MutationSpec("coupled_type_mismatch", ((") -> bool {", ") -> u32 {"),)),
            MutationSpec(
                "multi_hunk_2",
                (
                    ("bucket: &mut TokenBucket", "bucket: &TokenBucket"),
                    ("    true\n}", "    true;\n}"),
                ),
            ),
        ),
    ),
    CodeCluster(
        cluster_id="hr_val_enum_level",
        split="eval",
        language="rust",
        file_path="src/hard_val/enum_level.rs",
        clean_code="""\
pub enum AlertTier {
    Info,
    Warn,
    Fatal,
}

pub fn alert_severity_rank(tier: AlertTier) -> u8 {
    match tier {
        AlertTier::Info => 1,
        AlertTier::Warn => 2,
        AlertTier::Fatal => 3,
    }
}
""",
        required_declarations=("pub enum AlertTier", "pub fn alert_severity_rank("),
        test_snippet="""\
fn main() {
    assert_eq!(alert_severity_rank(AlertTier::Fatal), 3);
    assert_eq!(alert_severity_rank(AlertTier::Info), 1);
}
""",
        mutations=(
            MutationSpec("match_exhaustive", (("        AlertTier::Fatal => 3,\n", ""),)),
            MutationSpec("coupled_type_mismatch", ((") -> u8 {", ") -> bool {"),)),
            MutationSpec(
                "lint_warning",
                (("    match tier {", "    let unused_rank = 0u8;\n    match tier {"),),
                require_zero_warnings=True,
            ),
            MutationSpec(
                "multi_hunk_2",
                (
                    (") -> u8 {", ") -> bool {"),
                    ("        AlertTier::Fatal => 3,\n", ""),
                ),
            ),
        ),
    ),
    CodeCluster(
        cluster_id="hr_val_slice_tail",
        split="eval",
        language="rust",
        file_path="src/hard_val/slice_tail.rs",
        clean_code="""\
pub fn split_tail_after<'a>(line: &'a str, sep: &str) -> Option<&'a str> {
    let (_, rhs) = line.split_once(sep)?;
    let trimmed = rhs.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(trimmed)
}
""",
        required_declarations=("pub fn split_tail_after<",),
        test_snippet="""\
fn main() {
    assert_eq!(split_tail_after("key:: val ", "::"), Some("val"));
    assert_eq!(split_tail_after("key::  ", "::"), None);
}
""",
        mutations=(
            MutationSpec(
                "lifetime_spec",
                (("pub fn split_tail_after<'a>(line: &'a str, sep: &str) -> Option<&'a str>", "pub fn split_tail_after(line: &str, sep: &str) -> Option<&str>"),),
            ),
            MutationSpec("result_option", (("line.split_once(sep)?;", "line.split_once(sep);"),)),
            MutationSpec("return_semicolon", (("    Some(trimmed)\n}", "    Some(trimmed);\n}"),)),
            MutationSpec(
                "multi_hunk_2",
                (
                    ("line.split_once(sep)?;", "line.split_once(sep);"),
                    ("    Some(trimmed)\n}", "    Some(trimmed);\n}"),
                ),
            ),
        ),
    ),
    CodeCluster(
        cluster_id="hr_val_generic_max",
        split="eval",
        language="rust",
        file_path="src/hard_val/generic_max.rs",
        clean_code="""\
pub fn select_peak_value<T: Ord + Copy>(vals: &[T]) -> Option<T> {
    let mut best = *vals.first()?;
    for &item in &vals[1..] {
        if item > best {
            best = item;
        }
    }
    Some(best)
}
""",
        required_declarations=("pub fn select_peak_value<",),
        test_snippet="""\
fn main() {
    assert_eq!(select_peak_value(&[4, 9, 2]), Some(9));
    assert_eq!(select_peak_value::<i32>(&[]), None);
}
""",
        mutations=(
            MutationSpec("trait_bound", (("<T: Ord + Copy>", "<T: Copy>"),)),
            MutationSpec("missing_mut", (("let mut best = *vals.first()?;", "let best = *vals.first()?;"),)),
            MutationSpec("result_option", (("let mut best = *vals.first()?;", "let mut best = *vals.first();"),)),
            MutationSpec(
                "multi_hunk_2",
                (
                    ("<T: Ord + Copy>", "<T: Copy>"),
                    ("let mut best = *vals.first()?;", "let best = *vals.first()?;"),
                ),
            ),
        ),
    ),
)

HARD_TS_VAL_CLUSTERS: tuple[CodeCluster, ...] = (
    CodeCluster(
        cluster_id="ht_val_job_union",
        split="eval",
        language="typescript",
        file_path="src/hard_val/jobUnion.ts",
        clean_code="""\
export type WorkerSignal =
  | { readonly type: "tick"; readonly seq: number }
  | { readonly type: "stop"; readonly code: number };

export function formatWorkerSignal(sig: WorkerSignal): string {
  if (sig.type === "tick") {
    return `tick#${sig.seq}`;
  }
  return `stop#${sig.code}`;
}
""",
        required_declarations=("export type WorkerSignal", "export function formatWorkerSignal("),
        test_snippet="""\
if (formatWorkerSignal({ type: "tick", seq: 3 }) !== "tick#3") throw new Error("tick");
if (formatWorkerSignal({ type: "stop", code: 0 }) !== "stop#0") throw new Error("stop");
""",
        mutations=(
            MutationSpec("ts_discriminated_union", (("  if (sig.type === \"tick\") {\n    return `tick#${sig.seq}`;\n  }\n", ""),)),
            MutationSpec("ts_readonly_interface", (("sig.code", "sig.codes"),)),
            MutationSpec("ts_nullish_optional", (("): string {", "): number {"),)),
            MutationSpec(
                "ts_multi_hunk_2",
                (
                    ("): string {", "): number {"),
                    ("sig.code", "sig.codes"),
                ),
            ),
        ),
    ),
    CodeCluster(
        cluster_id="ht_val_async_sum",
        split="eval",
        language="typescript",
        file_path="src/hard_val/asyncSum.ts",
        clean_code="""\
export async function resolveWeightedTotal(
  loadWeight: () => Promise<number>,
  count: number,
): Promise<number> {
  const unit = await loadWeight();
  return unit * count;
}
""",
        required_declarations=("export async function resolveWeightedTotal(",),
        test_snippet="""\
(async () => {
  const res = await resolveWeightedTotal(async () => 7, 3);
  if (res !== 21) throw new Error(`bad: ${res}`);
})();
""",
        mutations=(
            MutationSpec("ts_async_promise", (("): Promise<number> {", "): number {"),)),
            MutationSpec("ts_async_promise", (("const unit = await loadWeight();", "const unit = loadWeight();"),)),
            MutationSpec("ts_nullish_optional", (("count: number,", "count: string,"),)),
            MutationSpec(
                "ts_multi_hunk_2",
                (
                    ("): Promise<number> {", "): number {"),
                    ("const unit = await loadWeight();", "const unit = loadWeight();"),
                ),
            ),
        ),
    ),
    CodeCluster(
        cluster_id="ht_val_key_pluck",
        split="eval",
        language="typescript",
        file_path="src/hard_val/keyPluck.ts",
        clean_code="""\
export function collectKeyValues<T, K extends keyof T>(
  items: readonly T[],
  field: K,
): T[K][] {
  const res: T[K][] = [];
  for (const it of items) {
    res.push(it[field]);
  }
  return res;
}
""",
        required_declarations=("export function collectKeyValues<",),
        test_snippet="""\
const out = collectKeyValues([{ k: 1 }, { k: 2 }], "k");
if (out.join(",") !== "1,2") throw new Error("bad pluck");
""",
        mutations=(
            MutationSpec("ts_generic_constraint", (("K extends keyof T", "K"),)),
            MutationSpec("ts_readonly_interface", (("  for (const it of items) {", "  items.pop();\n  for (const it of items) {"),)),
            MutationSpec("ts_generic_constraint", (("): T[K][] {", "): string[] {"),)),
            MutationSpec(
                "ts_multi_hunk_2",
                (
                    ("K extends keyof T", "K"),
                    ("  for (const it of items) {", "  items.pop();\n  for (const it of items) {"),
                ),
            ),
        ),
    ),
    CodeCluster(
        cluster_id="ht_val_opt_range",
        split="eval",
        language="typescript",
        file_path="src/hard_val/optRange.ts",
        clean_code="""\
export interface ClampBounds {
  readonly low: number;
  readonly high?: number;
}

export function clampOptionalWindow(val: number, bounds: ClampBounds): number {
  const upper = bounds.high ?? Number.MAX_SAFE_INTEGER;
  if (val < bounds.low) {
    return bounds.low;
  }
  return val > upper ? upper : val;
}
""",
        required_declarations=("export interface ClampBounds", "export function clampOptionalWindow("),
        test_snippet="""\
if (clampOptionalWindow(15, { low: 0, high: 10 }) !== 10) throw new Error("hi");
if (clampOptionalWindow(15, { low: 0 }) !== 15) throw new Error("open");
if (clampOptionalWindow(-2, { low: 0, high: 10 }) !== 0) throw new Error("lo");
""",
        mutations=(
            MutationSpec("ts_narrowing", (("const upper = bounds.high ?? Number.MAX_SAFE_INTEGER;", "const upper: number = bounds.high;"),)),
            MutationSpec("ts_readonly_interface", (("bounds.low", "bounds.lower"),)),
            MutationSpec("ts_nullish_optional", (("): number {", "): string {"),)),
            MutationSpec(
                "ts_multi_hunk_2",
                (
                    ("const upper = bounds.high ?? Number.MAX_SAFE_INTEGER;", "const upper: number = bounds.high;"),
                    ("): number {", "): string {"),
                ),
            ),
        ),
    ),
)

# ---------------------------------------------------------------------------
# 3. Hard Train Procedural Real-Repo-Style Generator
#    Generates diverse, multi-word-identifier, 1-to-3 hunk Rust & TS clusters
#    covering EVERY hard category, guaranteed disjoint from all Eval/Val sets.
# ---------------------------------------------------------------------------

_HARD_VERBS = (
    "decode", "encode", "verify", "digest", "filter", "commit", "replay", "ingest",
    "sample", "buffer", "stream", "handle", "render", "notify", "revoke", "expire",
    "attach", "detach", "upsert", "lookup", "rewind", "append", "export", "import",
    "shrink", "expand", "rotate", "invert", "gather", "spread", "reject", "accept",
    "squash", "bridge", "tunnel", "mirror", "shadow", "signal", "switch", "toggle",
)
_HARD_NOUNS = (
    "ledger", "socket", "broker", "cursor", "window", "packet", "metric", "budget",
    "beacon", "anchor", "parcel", "ticket", "record", "vector", "matrix", "stream",
    "schema", "router", "driver", "client", "server", "worker", "runner", "parser",
    "loader", "mapper", "filter", "buffer", "signal", "policy", "target", "handle",
    "cipher", "digest", "marker", "header", "footer", "prefix", "suffix", "offset",
)
_HARD_RS_VARS = (
    "retry_cap", "flush_lim", "frame_seq", "chunk_off", "lease_sec", "quota_max",
    "drift_num", "burst_len", "probe_idx", "stage_cnt", "epoch_num", "batch_top",
    "shard_key", "slot_mark", "queue_end", "width_val", "depth_lim", "trace_pos",
    "pulse_min", "grade_sum", "pivot_row", "route_idx", "event_ttl", "field_gap",
    "label_crc", "block_age", "meter_cur", "slice_cap", "table_top", "index_off",
    "delta_lim", "ratio_top", "clamp_min", "guard_seq", "token_age", "entry_max",
)
_HARD_TS_VARS = (
    "retryCap", "flushLim", "frameSeq", "chunkOff", "leaseSec", "quotaMax",
    "driftNum", "burstLen", "probeIdx", "stageCnt", "epochNum", "batchTop",
    "shardKey", "slotMark", "queueEnd", "widthVal", "depthLim", "tracePos",
    "pulseMin", "gradeSum", "pivotRow", "routeIdx", "eventTtl", "fieldGap",
    "labelCrc", "blockAge", "meterCur", "sliceCap", "tableTop", "indexOff",
    "deltaLim", "ratioTop", "clampMin", "guardSeq", "tokenAge", "entryMax",
)


def _fresh_ident(
    rng: np.random.Generator,
    used: set[str],
    *,
    style: str,
) -> str:
    for _ in range(128):
        v = _HARD_VERBS[int(rng.integers(0, len(_HARD_VERBS)))]
        n = _HARD_NOUNS[int(rng.integers(0, len(_HARD_NOUNS)))]
        if style == "snake":
            cand = f"{v}_{n}"
        elif style == "camel":
            cand = f"{v}{n.capitalize()}"
        else:
            cand = f"{v.capitalize()}{n.capitalize()}"
        if cand not in used:
            used.add(cand)
            return cand
    k = len(used)
    cand = f"hard_op_{k}" if style == "snake" else (f"hardOp{k}" if style == "camel" else f"HardObj{k}")
    used.add(cand)
    return cand


def _pick_vars(
    rng: np.random.Generator,
    pool: tuple[str, ...],
    k: int,
    forbidden: set[str],
) -> list[str]:
    avail = [x for x in pool if x not in forbidden]
    if len(avail) < k:
        avail = list(pool)
    idxs = rng.choice(len(avail), size=k, replace=False)
    return [avail[int(i)] for i in idxs]


def generate_hard_rust_train_clusters(
    count: int = 80,
    *,
    seed: int = 3107,
    forbidden_symbols: set[str] | None = None,
) -> list[CodeCluster]:
    """Generate `count` hard real-repo-style Rust 2021 Train clusters across 10 archetypes."""
    rng = np.random.default_rng(seed)
    used: set[str] = set(forbidden_symbols or ())
    clusters: list[CodeCluster] = []

    for i in range(count):
        arch = i % 10
        fn_name = _fresh_ident(rng, used, style="snake")
        ty_name = _fresh_ident(rng, used, style="pascal")
        v1, v2, v3 = _pick_vars(rng, _HARD_RS_VARS, 3, used)
        c1 = int(rng.integers(2, 24))
        c2 = int(rng.integers(3, 15))
        fpath = f"src/hard_rs/{fn_name}.rs"

        if arch == 0:
            # Explicit lifetime `'a` slice extraction + Option + return_semicolon + 2-hunk.
            clean = (
                f"pub fn {fn_name}<'a>({v1}: &'a str, {v2}: &str) -> Option<&'a str> {{\n"
                f"    let {v3} = {v1}.strip_prefix({v2})?.trim();\n"
                f"    if {v3}.is_empty() {{\n"
                f"        return None;\n"
                f"    }}\n"
                f"    Some({v3})\n"
                f"}}\n"
            )
            test = f'fn main() {{ assert_eq!({fn_name}("pre: ok ", "pre:"), Some("ok")); assert_eq!({fn_name}("x", "pre:"), None); }}\n'
            muts = (
                MutationSpec("lifetime_spec", ((f"pub fn {fn_name}<'a>({v1}: &'a str, {v2}: &str) -> Option<&'a str>", f"pub fn {fn_name}({v1}: &str, {v2}: &str) -> Option<&str>"),)),
                MutationSpec("result_option", ((f"let {v3} = {v1}.strip_prefix({v2})?.trim();", f"let {v3} = {v1}.strip_prefix({v2}).trim();"),)),
                MutationSpec("result_option", ((f"    Some({v3})\n}}", f"    {v3}\n}}"),)),
                MutationSpec("multi_hunk_2", ((f"pub fn {fn_name}<'a>({v1}: &'a str, {v2}: &str) -> Option<&'a str>", f"pub fn {fn_name}({v1}: &str, {v2}: &str) -> Option<&str>"), (f"    Some({v3})\n}}", f"    Some({v3});\n}}"))),
            )
            decls = (f"pub fn {fn_name}<",)
        elif arch == 1:
            # Enum + exhaustive match (E0004) + coupled type mismatch + lint + 2-hunk.
            clean = (
                f"pub enum {ty_name} {{\n"
                f"    Open(u32),\n"
                f"    Paused(u32),\n"
                f"    Closed,\n"
                f"}}\n\n"
                f"pub fn {fn_name}({v1}: {ty_name}) -> u32 {{\n"
                f"    match {v1} {{\n"
                f"        {ty_name}::Open(n) => n + {c1},\n"
                f"        {ty_name}::Paused(n) => n,\n"
                f"        {ty_name}::Closed => 0,\n"
                f"    }}\n"
                f"}}\n"
            )
            test = f"fn main() {{ assert_eq!({fn_name}({ty_name}::Open(5)), {5 + c1}); assert_eq!({fn_name}({ty_name}::Closed), 0); }}\n"
            muts = (
                MutationSpec("match_exhaustive", ((f"        {ty_name}::Closed => 0,\n", ""),)),
                MutationSpec("coupled_type_mismatch", ((") -> u32 {", ") -> u64 {"),)),
                MutationSpec("lint_warning", ((f"    match {v1} {{", f"    let {v2} = {c2}u32;\n    match {v1} {{"),), require_zero_warnings=True),
                MutationSpec("multi_hunk_2", ((") -> u32 {", ") -> i64 {"), (f"        {ty_name}::Closed => 0,\n", ""))),
            )
            decls = (f"pub enum {ty_name}", f"pub fn {fn_name}(")
        elif arch == 2:
            # Struct derive PartialOrd/Ord + BinaryHeap import + mut + 3-hunk.
            clean = (
                f"use std::collections::BinaryHeap;\n\n"
                f"#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]\n"
                f"pub struct {ty_name} {{\n"
                f"    pub {v1}: u32,\n"
                f"    pub {v2}: u16,\n"
                f"}}\n\n"
                f"pub fn {fn_name}(rows: &[{ty_name}]) -> Option<{ty_name}> {{\n"
                f"    let mut {v3}: BinaryHeap<{ty_name}> = BinaryHeap::new();\n"
                f"    for &row in rows {{\n"
                f"        {v3}.push(row);\n"
                f"    }}\n"
                f"    {v3}.pop()\n"
                f"}}\n"
            )
            test = f"fn main() {{ let a = {ty_name} {{ {v1}: 1, {v2}: 1 }}; let b = {ty_name} {{ {v1}: 8, {v2}: 2 }}; assert_eq!({fn_name}(&[a, b]), Some(b)); }}\n"
            muts = (
                MutationSpec("trait_bound", (("#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]", "#[derive(Debug, Clone, Copy, PartialEq, Eq)]"),)),
                MutationSpec("missing_import_trait", (("use std::collections::BinaryHeap;\n\n", ""),)),
                MutationSpec("missing_mut", ((f"let mut {v3}:", f"let {v3}:"),)),
                MutationSpec("multi_hunk_3", (("use std::collections::BinaryHeap;\n\n", ""), (f"let mut {v3}:", f"let {v3}:"), (f"    {v3}.pop()\n}}", f"    {v3}.pop();\n}}"))),
            )
            decls = (f"pub struct {ty_name}", f"pub fn {fn_name}(")
        elif arch == 3:
            # Generic function with trait bounds `<T: Ord + Clone>` + mut + 2-hunk.
            clean = (
                f"pub fn {fn_name}<T: Ord + Clone>({v1}: &[T], {v2}: usize) -> Vec<T> {{\n"
                f"    let mut {v3}: Vec<T> = {v1}.to_vec();\n"
                f"    {v3}.sort();\n"
                f"    {v3}.truncate({v2});\n"
                f"    {v3}\n"
                f"}}\n"
            )
            test = f"fn main() {{ assert_eq!({fn_name}(&[9, 2, 5, 1], 2), vec![1, 2]); }}\n"
            muts = (
                MutationSpec("trait_bound", (("<T: Ord + Clone>", "<T: Clone>"),)),
                MutationSpec("trait_bound", (("<T: Ord + Clone>", "<T: Ord>"),)),
                MutationSpec("missing_mut", ((f"let mut {v3}: Vec<T>", f"let {v3}: Vec<T>"),)),
                MutationSpec("multi_hunk_2", (("<T: Ord + Clone>", "<T: Clone>"), (f"    {v3}\n}}", f"    {v3};\n}}"))),
            )
            decls = (f"pub fn {fn_name}<",)
        elif arch == 4:
            # VecDeque mutable ref + E0502 simultaneous borrow + Option unwrap_or + 2-hunk.
            clean = (
                f"use std::collections::VecDeque;\n\n"
                f"pub fn {fn_name}({v1}: &mut VecDeque<i32>, {v2}: i32) -> i32 {{\n"
                f"    {v1}.push_back({v2} + {c1});\n"
                f"    {v1}.pop_front().unwrap_or(0)\n"
                f"}}\n"
            )
            test = f"fn main() {{ let mut q = VecDeque::from([4]); assert_eq!({fn_name}(&mut q, 3), 4); assert_eq!({fn_name}(&mut q, 1), {3 + c1}); }}\n"
            muts = (
                MutationSpec("missing_mut", ((f"{v1}: &mut VecDeque<i32>", f"{v1}: &VecDeque<i32>"),)),
                MutationSpec("result_option", ((f"{v1}.pop_front().unwrap_or(0)", f"{v1}.pop_front()"),)),
                MutationSpec("borrow_ownership", ((f"    {v1}.pop_front().unwrap_or(0)\n}}", f"    let peek = {v1}.front();\n    let out = {v1}.pop_front().unwrap_or(0);\n    let _ = peek;\n    out\n}}"),)),
                MutationSpec("multi_hunk_2", (("use std::collections::VecDeque;\n\n", ""), (f"{v1}: &mut VecDeque<i32>", f"{v1}: &VecDeque<i32>"))),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 5:
            # Result `?` parsing + Err String + mutable accumulator + 3-hunk (repeated types on L1!).
            clean = (
                f"pub fn {fn_name}({v1}: &str, {v2}: u64, {v3}: u64) -> Result<u64, String> {{\n"
                f"    let parsed: u64 = {v1}.trim().parse().map_err(|_| \"bad int\".to_string())?;\n"
                f"    let mut res = parsed;\n"
                f"    if res < {v2} {{\n"
                f"        res = {v2};\n"
                f"    }}\n"
                f"    if res > {v3} {{\n"
                f"        return Err(\"over limit\".to_string());\n"
                f"    }}\n"
                f"    Ok(res)\n"
                f"}}\n"
            )
            test = f'fn main() {{ assert_eq!({fn_name}(" 12 ", 5, 50), Ok(12)); assert!({fn_name}("99", 5, 50).is_err()); }}\n'
            muts = (
                MutationSpec("coupled_type_mismatch", (("-> Result<u64, String>", "-> Result<u32, String>"),)),
                MutationSpec("result_option", (('.map_err(|_| "bad int".to_string())?;', '.map_err(|_| "bad int".to_string());'),)),
                MutationSpec("coupled_type_mismatch", (('return Err("over limit".to_string());', 'return Err("over limit");'),)),
                MutationSpec("multi_hunk_3", (("let mut res = parsed;", "let res = parsed;"), ('return Err("over limit".to_string());', 'return Err("over limit");'), ("    Ok(res)\n}", "    Ok(res);\n}"))),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 6:
            # BTreeMap/HashMap borrow & move (E0382 / E0507) + import + lint + 2-hunk.
            map_ty = "BTreeMap" if (i // 10) % 2 == 0 else "HashMap"
            clean = (
                f"use std::collections::{map_ty};\n\n"
                f"pub fn {fn_name}({v1}: &[(String, u32)]) -> {map_ty}<String, u32> {{\n"
                f"    let mut {v2}: {map_ty}<String, u32> = {map_ty}::new();\n"
                f"    for (k, v) in {v1} {{\n"
                f"        *{v2}.entry(k.clone()).or_insert(0) += *v;\n"
                f"    }}\n"
                f"    {v2}\n"
                f"}}\n"
            )
            test = f'fn main() {{ let xs = vec![("a".to_string(), 2), ("a".to_string(), 3)]; assert_eq!({fn_name}(&xs).get("a"), Some(&5)); }}\n'
            muts = (
                MutationSpec("borrow_ownership", (("entry(k.clone())", "entry(*k)"),)),
                MutationSpec("missing_import_trait", ((f"use std::collections::{map_ty};\n\n", ""),)),
                MutationSpec("coupled_type_mismatch", ((f"-> {map_ty}<String, u32>", f"-> {map_ty}<String, usize>"),)),
                MutationSpec("multi_hunk_2", ((f"use std::collections::{map_ty};\n\n", ""), (f"let mut {v2}:", f"let {v2}:"))),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 7:
            # Struct with lifetime `'a` + Option `?` + return_semicolon + 2-hunk.
            clean = (
                f"pub struct {ty_name}<'a> {{\n"
                f"    pub head: &'a str,\n"
                f"    pub count: usize,\n"
                f"}}\n\n"
                f"pub fn {fn_name}<'a>({v1}: &'a [&'a str]) -> Option<{ty_name}<'a>> {{\n"
                f"    let first = *{v1}.first()?;\n"
                f"    Some({ty_name} {{ head: first, count: {v1}.len() }})\n"
                f"}}\n"
            )
            test = f'fn main() {{ let s = {fn_name}(&["a", "b"]).unwrap(); assert_eq!(s.head, "a"); assert_eq!(s.count, 2); }}\n'
            muts = (
                MutationSpec("result_option", ((f"let first = *{v1}.first()?;", f"let first = *{v1}.first();"),)),
                MutationSpec("coupled_type_mismatch", (("pub count: usize,", "pub count: i32,"),)),
                MutationSpec("return_semicolon", ((f"    Some({ty_name} {{ head: first, count: {v1}.len() }})\n}}", f"    Some({ty_name} {{ head: first, count: {v1}.len() }});\n}}"),)),
                MutationSpec("multi_hunk_2", ((f"let first = *{v1}.first()?;", f"let first = *{v1}.first();"), (f"    Some({ty_name} {{ head: first, count: {v1}.len() }})\n}}", f"    Some({ty_name} {{ head: first, count: {v1}.len() }});\n}}"))),
            )
            decls = (f"pub struct {ty_name}<", f"pub fn {fn_name}<")
        elif arch == 8:
            # HashSet borrow E0502 + unused var lint + missing_mut + 2-hunk.
            clean = (
                f"use std::collections::HashSet;\n\n"
                f"pub fn {fn_name}({v1}: &[i32], {v2}: i32) -> Vec<i32> {{\n"
                f"    let mut seen: HashSet<i32> = HashSet::new();\n"
                f"    let mut {v3}: Vec<i32> = Vec::new();\n"
                f"    for &x in {v1} {{\n"
                f"        if x >= {v2} && seen.insert(x) {{\n"
                f"            {v3}.push(x);\n"
                f"        }}\n"
                f"    }}\n"
                f"    {v3}\n"
                f"}}\n"
            )
            test = f"fn main() {{ assert_eq!({fn_name}(&[1, 5, 5, 8], 4), vec![5, 8]); }}\n"
            muts = (
                MutationSpec("missing_mut", ((f"let mut {v3}: Vec<i32> = Vec::new();", f"let {v3}: Vec<i32> = Vec::new();"),)),
                MutationSpec("borrow_ownership", ((f"    for &x in {v1} {{\n        if x >= {v2} && seen.insert(x) {{\n            {v3}.push(x);\n        }}\n    }}", f"    let snap = &{v3};\n    for &x in {v1} {{\n        if x >= {v2} && seen.insert(x) {{\n            {v3}.push(x);\n        }}\n    }}\n    let _ = snap.len();"),)),
                MutationSpec("lint_warning", ((f"    let mut {v3}: Vec<i32> = Vec::new();", f"    let mut {v3}: Vec<i32> = Vec::new();\n    let unused_gap = {c1};"),), require_zero_warnings=True),
                MutationSpec("multi_hunk_2", (("use std::collections::HashSet;\n\n", ""), (f"let mut {v3}: Vec<i32> = Vec::new();", f"let {v3}: Vec<i32> = Vec::new();"))),
            )
            decls = (f"pub fn {fn_name}(",)
        else:
            # String ownership move-before-use + coupled tuple return type + unused mut lint + 2-hunk.
            clean = (
                f"pub fn {fn_name}({v1}: String, {v2}: &str) -> (usize, String) {{\n"
                f"    let {v3} = {v1}.len();\n"
                f"    let tagged = format!(\"{{{v1}}}:{{{v2}}}\");\n"
                f"    ({v3}, tagged)\n"
                f"}}\n"
            )
            test = f'fn main() {{ assert_eq!({fn_name}("ab".to_string(), "ok"), (2, "ab:ok".to_string())); }}\n'
            muts = (
                MutationSpec("borrow_ownership", ((f"    let {v3} = {v1}.len();\n    let tagged = format!(\"{{{v1}}}:{{{v2}}}\");", f"    let moved = {v1};\n    let {v3} = {v1}.len();\n    let tagged = format!(\"{{moved}}:{{{v2}}}\");"),)),
                MutationSpec("coupled_type_mismatch", (("-> (usize, String)", "-> (i32, String)"),)),
                MutationSpec("lint_warning", ((f"    let {v3} = {v1}.len();", f"    let mut {v3} = {v1}.len();"),), require_zero_warnings=True),
                MutationSpec("multi_hunk_2", (("-> (usize, String)", "-> (u32, String)"), (f"    ({v3}, tagged)\n}}", f"    ({v3}, tagged);\n}}"))),
            )
            decls = (f"pub fn {fn_name}(",)

        clusters.append(
            CodeCluster(
                cluster_id=f"hr_tr_{i:03d}_{fn_name}",
                split="train",
                language="rust",
                file_path=fpath,
                clean_code=clean,
                required_declarations=decls,
                test_snippet=test,
                mutations=muts,
            )
        )
    return clusters


def generate_hard_ts_train_clusters(
    count: int = 80,
    *,
    seed: int = 4219,
    forbidden_symbols: set[str] | None = None,
) -> list[CodeCluster]:
    """Generate `count` hard real-repo-style strict TypeScript Train clusters across 9 archetypes."""
    rng = np.random.default_rng(seed)
    used: set[str] = set(forbidden_symbols or ())
    clusters: list[CodeCluster] = []

    for i in range(count):
        arch = i % 9
        fn_name = _fresh_ident(rng, used, style="camel")
        ty_name = _fresh_ident(rng, used, style="pascal")
        v1, v2, v3 = _pick_vars(rng, _HARD_TS_VARS, 3, used)
        c1 = int(rng.integers(2, 24))
        c2 = int(rng.integers(2, 12))
        fpath = f"src/hard_ts/{fn_name}.ts"

        if arch == 0:
            # Discriminated union switch + exhaustiveness + property typo + 2-hunk.
            clean = (
                f"export type {ty_name} =\n"
                f'  | {{ kind: "ok"; {v1}: number }}\n'
                f'  | {{ kind: "skip"; {v2}: string }}\n'
                f'  | {{ kind: "err"; code: number }};\n\n'
                f"export function {fn_name}(ev: {ty_name}): string {{\n"
                f"  switch (ev.kind) {{\n"
                f'    case "ok": return `ok:${{ev.{v1}}}`;\n'
                f'    case "skip": return `skip:${{ev.{v2}}}`;\n'
                f'    case "err": return `err:${{ev.code}}`;\n'
                f"  }}\n"
                f"}}\n"
            )
            test = f'if ({fn_name}({{ kind: "ok", {v1}: 4 }}) !== "ok:4" || {fn_name}({{ kind: "err", code: 9 }}) !== "err:9") throw new Error("fail");\n'
            muts = (
                MutationSpec("ts_discriminated_union", (('    case "err": return `err:${ev.code}`;\n', ""),)),
                MutationSpec("ts_readonly_interface", ((f"ev.{v2}", f"ev.{v2}s"),)),
                MutationSpec("ts_nullish_optional", (("): string {", "): number {"),)),
                MutationSpec("ts_multi_hunk_2", (("): string {", "): number {"), (f"ev.{v2}", f"ev.{v2}s"))),
            )
            decls = (f"export type {ty_name}", f"export function {fn_name}(")
        elif arch == 1:
            # Async / Promise<T> + missing await + nullish fallback + 2-hunk.
            clean = (
                f"export interface {ty_name} {{\n"
                f"  readonly {v1}: number | null;\n"
                f"}}\n\n"
                f"export async function {fn_name}(\n"
                f"  load: () => Promise<{ty_name}>,\n"
                f"  {v2}: number,\n"
                f"): Promise<number> {{\n"
                f"  const {v3} = await load();\n"
                f"  return ({v3}.{v1} ?? {v2}) + {c1};\n"
                f"}}\n"
            )
            test = (
                f"(async () => {{\n"
                f"  const a = await {fn_name}(async () => ({{ {v1}: 10 }}), 3);\n"
                f"  const b = await {fn_name}(async () => ({{ {v1}: null }}), 3);\n"
                f"  if (a !== {10 + c1} || b !== {3 + c1}) throw new Error('fail');\n"
                f"}})();\n"
            )
            muts = (
                MutationSpec("ts_async_promise", (("): Promise<number> {", "): number {"),)),
                MutationSpec("ts_async_promise", ((f"const {v3} = await load();", f"const {v3} = load();"),)),
                MutationSpec("ts_nullish_optional", ((f"({v3}.{v1} ?? {v2}) + {c1}", f"{v3}.{v1} + {c1}"),)),
                MutationSpec("ts_multi_hunk_2", (("): Promise<number> {", "): number {"), (f"const {v3} = await load();", f"const {v3} = load();"))),
            )
            decls = (f"export interface {ty_name}", f"export async function {fn_name}(")
        elif arch == 2:
            # Generic keyof constraint + Map return type + readonly array + 2-hunk.
            clean = (
                f"export function {fn_name}<T, K extends keyof T>(\n"
                f"  rows: readonly T[],\n"
                f"  {v1}: K,\n"
                f"): Map<T[K], T> {{\n"
                f"  const {v2} = new Map<T[K], T>();\n"
                f"  for (const row of rows) {{\n"
                f"    {v2}.set(row[{v1}], row);\n"
                f"  }}\n"
                f"  return {v2};\n"
                f"}}\n"
            )
            test = f'const m = {fn_name}([{{ id: "a", n: 1 }}], "id"); if (m.get("a")?.n !== 1) throw new Error("fail");\n'
            muts = (
                MutationSpec("ts_generic_constraint", (("K extends keyof T", "K"),)),
                MutationSpec("ts_generic_constraint", (("): Map<T[K], T> {", "): Map<string, T> {"),)),
                MutationSpec("ts_readonly_interface", (("  for (const row of rows) {", "  rows.pop();\n  for (const row of rows) {"),)),
                MutationSpec("ts_multi_hunk_2", (("K extends keyof T", "K"), ("  for (const row of rows) {", "  rows.pop();\n  for (const row of rows) {"))),
            )
            decls = (f"export function {fn_name}<",)
        elif arch == 3:
            # Strict undefined + optional field narrowing + return `string | null` + 3-hunk.
            clean = (
                f"export interface {ty_name} {{\n"
                f"  readonly {v1}: number;\n"
                f"  readonly {v2}?: string;\n"
                f"}}\n\n"
                f"export function {fn_name}(entry: {ty_name} | undefined, limit: number): string | null {{\n"
                f"  if (!entry || entry.{v1} > limit || entry.{v2} === undefined) {{\n"
                f"    return null;\n"
                f"  }}\n"
                f"  return entry.{v2}.trim();\n"
                f"}}\n"
            )
            test = f'if ({fn_name}({{ {v1}: 2, {v2}: " hi " }}, 5) !== "hi" || {fn_name}(undefined, 5) !== null) throw new Error("fail");\n'
            muts = (
                MutationSpec("ts_narrowing", ((f"  if (!entry || entry.{v1} > limit || entry.{v2} === undefined) {{\n    return null;\n  }}\n", ""),)),
                MutationSpec("ts_nullish_optional", (("): string | null {", "): string {"),)),
                MutationSpec("ts_readonly_interface", ((f"return entry.{v2}.trim();", f"entry.{v1} = 0;\n  return entry.{v2}.trim();"),)),
                MutationSpec("ts_multi_hunk_3", (("): string | null {", "): string {"), (f"entry.{v1} > limit", f"entry.{v1}s > limit"), (f"entry.{v2}.trim()", f"entry.{v2}.trm()"))),
            )
            decls = (f"export interface {ty_name}", f"export function {fn_name}(")
        elif arch == 4:
            # typeof / union narrowing + property typo + return type + 2-hunk.
            clean = (
                f"export type {ty_name} = number | {{ readonly {v1}: number; readonly {v2}: number }};\n\n"
                f"export function {fn_name}(val: {ty_name}): number {{\n"
                f'  if (typeof val === "number") {{\n'
                f"    return val + {c1};\n"
                f"  }}\n"
                f"  return val.{v1} * {c2} + val.{v2};\n"
                f"}}\n"
            )
            test = f"if ({fn_name}(5) !== {5 + c1} || {fn_name}({{ {v1}: 2, {v2}: 3 }}) !== {2 * c2 + 3}) throw new Error('fail');\n"
            muts = (
                MutationSpec("ts_narrowing", (('  if (typeof val === "number") {\n' + f"    return val + {c1};\n  }}\n", ""),)),
                MutationSpec("ts_readonly_interface", ((f"val.{v2}", f"val.{v2}s"),)),
                MutationSpec("ts_nullish_optional", (("): number {", "): string {"),)),
                MutationSpec("ts_multi_hunk_2", (("): number {", "): string {"), (f"val.{v2}", f"val.{v2}s"))),
            )
            decls = (f"export type {ty_name}", f"export function {fn_name}(")
        elif arch == 5:
            # Async batch loop returning Promise<struct> + readonly array + type mismatch + 2-hunk.
            clean = (
                f"export interface {ty_name} {{\n"
                f"  readonly {v1}: number;\n"
                f"  readonly {v2}: number;\n"
                f"}}\n\n"
                f"export async function {fn_name}(\n"
                f"  tasks: readonly (() => Promise<number>)[],\n"
                f"): Promise<{ty_name}> {{\n"
                f"  let {v1} = 0;\n"
                f"  let {v2} = 0;\n"
                f"  for (const job of tasks) {{\n"
                f"    const v = await job();\n"
                f"    if (v >= {c1}) {{\n"
                f"      {v1} += v;\n"
                f"    }} else {{\n"
                f"      {v2} += 1;\n"
                f"    }}\n"
                f"  }}\n"
                f"  return {{ {v1}, {v2} }};\n"
                f"}}\n"
            )
            test = (
                f"(async () => {{\n"
                f"  const r = await {fn_name}([async () => {c1 + 3}, async () => 0]);\n"
                f"  if (r.{v1} !== {c1 + 3} || r.{v2} !== 1) throw new Error('fail');\n"
                f"}})();\n"
            )
            muts = (
                MutationSpec("ts_async_promise", ((f"): Promise<{ty_name}> {{", f"): {ty_name} {{"),)),
                MutationSpec("ts_async_promise", (("const v = await job();", "const v = job();"),)),
                MutationSpec("ts_readonly_interface", (("  for (const job of tasks) {", "  tasks.pop();\n  for (const job of tasks) {"),)),
                MutationSpec("ts_multi_hunk_2", ((f"): Promise<{ty_name}> {{", f"): {ty_name} {{"), (f"let {v1} = 0;", f'let {v1}: string = "0";'))),
            )
            decls = (f"export interface {ty_name}", f"export async function {fn_name}(")
        elif arch == 6:
            # Generic constraint `T extends Interface` + nullable param narrowing + 3-hunk.
            clean = (
                f"export interface {ty_name} {{\n"
                f"  readonly {v1}: number;\n"
                f"  readonly {v2}?: boolean;\n"
                f"}}\n\n"
                f"export function {fn_name}<T extends {ty_name}>(cfg: T, {v3}: number | null): boolean {{\n"
                f"  if ({v3} === null) {{\n"
                f"    return Boolean(cfg.{v2});\n"
                f"  }}\n"
                f"  return {v3} >= cfg.{v1};\n"
                f"}}\n"
            )
            test = f"if (!{fn_name}({{ {v1}: 5 }}, 6) || {fn_name}({{ {v1}: 5 }}, null)) throw new Error('fail');\n"
            muts = (
                MutationSpec("ts_generic_constraint", ((f"T extends {ty_name}", "T"),)),
                MutationSpec("ts_narrowing", ((f"  if ({v3} === null) {{\n    return Boolean(cfg.{v2});\n  }}\n", ""),)),
                MutationSpec("ts_readonly_interface", ((f"cfg.{v1}", f"cfg.{v1}s"),)),
                MutationSpec("ts_multi_hunk_3", ((f"T extends {ty_name}", "T"), ("): boolean {", "): string {"), (f"cfg.{v1}", f"cfg.{v1}s"))),
            )
            decls = (f"export interface {ty_name}", f"export function {fn_name}<")
        elif arch == 7:
            # Readonly immutable state update (directly addresses retryBudget-style bugs!).
            clean = (
                f"export interface {ty_name} {{\n"
                f"  readonly {v1}: number;\n"
                f"  readonly {v2}: string;\n"
                f"}}\n\n"
                f"export function {fn_name}(state: {ty_name}, step: number): {ty_name} {{\n"
                f"  const next = state.{v1} > step ? state.{v1} - step : 0;\n"
                f"  return {{ {v1}: next, {v2}: state.{v2} }};\n"
                f"}}\n"
            )
            test = f'const s = {fn_name}({{ {v1}: 10, {v2}: "ok" }}, 4); if (s.{v1} !== 6 || s.{v2} !== "ok") throw new Error("fail");\n'
            muts = (
                MutationSpec("ts_readonly_interface", ((f"  const next = state.{v1} > step ? state.{v1} - step : 0;\n  return {{ {v1}: next, {v2}: state.{v2} }};", f"  state.{v1} -= step;\n  return state;"),)),
                MutationSpec("ts_nullish_optional", ((f"): {ty_name} {{", "): number {"),)),
                MutationSpec("ts_nullish_optional", ((f"{{ {v1}: next, {v2}: state.{v2} }}", f"{{ {v1}: String(next), {v2}: state.{v2} }}"),)),
                MutationSpec("ts_multi_hunk_2", ((f"): {ty_name} {{", "): number {"), (f"state.{v2}", f"state.{v2}s"))),
            )
            decls = (f"export interface {ty_name}", f"export function {fn_name}(")
        else:
            # Readonly Record + optional lookup + narrowing + missing return / type mismatch + 2-hunk.
            clean = (
                f"export function {fn_name}(\n"
                f"  table: Readonly<Record<string, string | undefined>>,\n"
                f"  key: string,\n"
                f"  {v1}: number,\n"
                f"): number {{\n"
                f"  const {v2} = table[key];\n"
                f"  if ({v2} === undefined) {{\n"
                f"    return {v1};\n"
                f"  }}\n"
                f"  const {v3} = Number.parseInt({v2}.trim(), 10);\n"
                f"  return Number.isNaN({v3}) ? {v1} : {v3} + {c2};\n"
                f"}}\n"
            )
            test = f'if ({fn_name}({{ a: " 8 " }}, "a", 1) !== {8 + c2} || {fn_name}({{}}, "a", 1) !== 1) throw new Error("fail");\n'
            muts = (
                MutationSpec("ts_narrowing", ((f"  if ({v2} === undefined) {{\n    return {v1};\n  }}\n", ""),)),
                MutationSpec("ts_nullish_optional", ((f"  {v1}: number,", f"  {v1}: string,"),)),
                MutationSpec("ts_readonly_interface", ((f"  const {v2} = table[key];", f'  table[key] = "0";\n  const {v2} = table[key];'),)),
                MutationSpec("ts_multi_hunk_2", ((f"  if ({v2} === undefined) {{\n    return {v1};\n  }}\n", ""), (f"  {v1}: number,", f"  {v1}: string,"))),
            )
            decls = (f"export function {fn_name}(",)

        clusters.append(
            CodeCluster(
                cluster_id=f"ht_tr_{i:03d}_{fn_name}",
                split="train",
                language="typescript",
                file_path=fpath,
                clean_code=clean,
                required_declarations=decls,
                test_snippet=test,
                mutations=muts,
            )
        )
    return clusters


# ---------------------------------------------------------------------------
# 4. Double Zero-Leak Audit & Dataset Builder
# ---------------------------------------------------------------------------

def _collect_all_identifiers(tasks: Sequence[RepairTask]) -> set[str]:
    ident_re = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
    out: set[str] = set()
    for t in tasks:
        out.update(_extract_symbols(t.fixed_code))
        out.update(_extract_symbols(t.buggy_code))
        out.update(ident_re.findall(t.fixed_code))
        out.update(ident_re.findall(t.buggy_code))
    return out


def audit_double_zero_leak(
    *,
    hard_train: Sequence[RepairTask],
    hard_val: Sequence[RepairTask],
    hard_eval: Sequence[RepairTask],
    existing_eval: Sequence[RepairTask],
    existing_train: Sequence[RepairTask] = (),
) -> dict[str, Any]:
    """Audit strict 0-leak across ALL pairs of Train, Val-Selection, Hard Eval, and Existing Eval."""
    checks: dict[str, dict[str, Any]] = {
        "hard_train_vs_existing_eval": verify_zero_leak(hard_train, existing_eval),
        "hard_train_vs_hard_eval": verify_zero_leak(hard_train, hard_eval),
        "hard_train_vs_hard_val": verify_zero_leak(hard_train, hard_val),
        "hard_val_vs_hard_eval": verify_zero_leak(hard_val, hard_eval),
        "hard_val_vs_existing_eval": verify_zero_leak(hard_val, existing_eval),
        "existing_eval_vs_hard_eval": verify_zero_leak(existing_eval, hard_eval),
    }
    if existing_train:
        checks["existing_train_vs_hard_eval"] = verify_zero_leak(existing_train, hard_eval)
        checks["existing_train_vs_hard_val"] = verify_zero_leak(existing_train, hard_val)

    all_passed = all(c["zero_leak_passed"] for c in checks.values())
    return {
        "zero_leak_passed": all_passed,
        "checks": checks,
    }


def _compile_clusters(
    clusters: Sequence[CodeCluster],
    *,
    seq_len: int = 1024,
    verify_tests: bool = True,
    max_workers: int = 8,
    seed: int = 42,
) -> tuple[list[RepairTask], list[str]]:
    tasks: list[RepairTask] = []
    warnings: list[str] = []
    workers = max(1, min(int(max_workers), len(clusters))) if clusters else 1
    if workers == 1:
        for c in clusters:
            t_c, w_c = _synthesize_single_cluster(
                c,
                max_sample_bytes=seq_len - 4,
                verify_tests=verify_tests,
                num_procedural_variants=0,
                repair_format="hunk",
                seed=seed,
            )
            tasks.extend(t_c)
            warnings.extend(w_c)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(
                    _synthesize_single_cluster,
                    c,
                    max_sample_bytes=seq_len - 4,
                    verify_tests=verify_tests,
                    num_procedural_variants=0,
                    repair_format="hunk",
                    seed=seed,
                )
                for c in clusters
            ]
            for fut in futs:
                t_c, w_c = fut.result()
                tasks.extend(t_c)
                warnings.extend(w_c)
    tasks.sort(key=lambda t: t.task_id)
    return tasks, warnings


def build_hard_rlvr_dataset(
    output_dir: str | Path,
    *,
    existing_eval_jsonl: str | Path | None = None,
    existing_train_jsonl: str | Path | None = None,
    train_clusters_per_lang: int = 90,
    seq_len: int = 1024,
    max_patches: int = 256,
    max_workers: int = 8,
    verify_tests: bool = True,
    pack_shards: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Build, real-compiler verify, double-zero-leak audit, and save the Phase 3B Hard dataset."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if existing_eval_jsonl is not None:
        existing_eval = load_repair_tasks(existing_eval_jsonl)
    else:
        existing_eval = [
            RepairTask(
                task_id=c.cluster_id,
                split="eval",
                language=c.language,
                cluster_id=c.cluster_id,
                file_path=c.file_path,
                bug_category="ref",
                buggy_code=c.clean_code,
                fixed_code=c.clean_code,
                compiler_diag="",
            )
            for c in (*RUST_EVAL_CLUSTERS, *TS_EVAL_CLUSTERS)
        ]

    if existing_train_jsonl is not None:
        existing_train = load_repair_tasks(existing_train_jsonl)
    else:
        existing_train = [
            RepairTask(
                task_id=c.cluster_id,
                split="train",
                language=c.language,
                cluster_id=c.cluster_id,
                file_path=c.file_path,
                bug_category="ref",
                buggy_code=c.clean_code,
                fixed_code=c.clean_code,
                compiler_diag="",
            )
            for c in (*RUST_TRAIN_CLUSTERS, *TS_TRAIN_CLUSTERS)
        ]

    # 1. Compile & verify Hard Eval (64 tasks) and Hard Val-Selection (32 tasks) first.
    hard_eval_tasks, eval_warns = _compile_clusters(
        [*HARD_RUST_EVAL_CLUSTERS, *HARD_TS_EVAL_CLUSTERS],
        seq_len=seq_len,
        verify_tests=verify_tests,
        max_workers=max_workers,
        seed=seed,
    )
    hard_val_tasks, val_warns = _compile_clusters(
        [*HARD_RUST_VAL_CLUSTERS, *HARD_TS_VAL_CLUSTERS],
        seq_len=seq_len,
        verify_tests=verify_tests,
        max_workers=max_workers,
        seed=seed + 1,
    )
    if eval_warns:
        raise RuntimeError(f"Hard Eval synthesis warnings ({len(eval_warns)}): {eval_warns[:5]}")
    if val_warns:
        raise RuntimeError(f"Hard Val synthesis warnings ({len(val_warns)}): {val_warns[:5]}")

    # 2. Build forbidden symbol set covering ALL Eval, Val, and Existing symbols.
    forbidden = _collect_all_identifiers([*existing_eval, *hard_eval_tasks, *hard_val_tasks])
    for t in existing_train:
        forbidden.update(_extract_symbols(t.fixed_code))

    # 3. Generate & real-compiler verify Hard Train candidates.
    rs_train_clusters = generate_hard_rust_train_clusters(
        train_clusters_per_lang,
        seed=seed + 3107,
        forbidden_symbols=forbidden,
    )
    for c in rs_train_clusters:
        forbidden.update(_extract_symbols(c.clean_code))
    ts_train_clusters = generate_hard_ts_train_clusters(
        train_clusters_per_lang,
        seed=seed + 4219,
        forbidden_symbols=forbidden,
    )
    hard_train_tasks, train_warns = _compile_clusters(
        [*rs_train_clusters, *ts_train_clusters],
        seq_len=seq_len,
        verify_tests=verify_tests,
        max_workers=max_workers,
        seed=seed + 2,
    )
    if not hard_train_tasks:
        raise RuntimeError(f"Hard Train synthesis produced 0 tasks! warnings={train_warns[:5]}")

    # 4. Strict Double Zero-Leak Audit.
    leak_report = audit_double_zero_leak(
        hard_train=hard_train_tasks,
        hard_val=hard_val_tasks,
        hard_eval=hard_eval_tasks,
        existing_eval=existing_eval,
        existing_train=existing_train,
    )
    if not leak_report["zero_leak_passed"]:
        raise RuntimeError(f"Double zero-leak audit FAILED: {json.dumps(leak_report, indent=2)}")

    # 5. Strict 100% Hunk roundtrip verification & zero truncation check.
    rt_train = verify_hunk_roundtrip_all(hard_train_tasks)
    rt_val = verify_hunk_roundtrip_all(hard_val_tasks)
    rt_eval = verify_hunk_roundtrip_all(hard_eval_tasks)
    if not (rt_train["all_passed"] and rt_val["all_passed"] and rt_eval["all_passed"]):
        raise RuntimeError(
            f"Hunk roundtrip audit FAILED: train={rt_train['failures']} "
            f"val={rt_val['failures']} eval={rt_eval['failures']}"
        )

    save_repair_tasks(hard_train_tasks, out_root / "hard_train_candidates.jsonl")
    save_repair_tasks(hard_val_tasks, out_root / "hard_val_select.jsonl")
    save_repair_tasks(hard_eval_tasks, out_root / "hard_eval_heldout.jsonl")

    shard_meta: dict[str, Any] = {}
    if pack_shards:
        raw_dir = out_root / "shards_raw"
        shard_meta["train"] = pack_tasks_to_bltshard(
            hard_train_tasks,
            raw_dir / "train",
            repair_format="hunk",
            seq_len=seq_len,
            max_patches=max_patches,
            seed=seed,
            shuffle=True,
        )
        shard_meta["val"] = pack_tasks_to_bltshard(
            hard_eval_tasks,
            raw_dir / "val",
            repair_format="hunk",
            seq_len=seq_len,
            max_patches=max_patches,
            seed=seed + 1,
            shuffle=False,
        )

    def _split_info(items: Sequence[RepairTask]) -> dict[str, Any]:
        sample_lens = [len(t.sample_bytes(add_bos_eos=True, repair_format="hunk")) for t in items]
        return {
            "total": len(items),
            "by_language": dict(sorted(Counter(t.language for t in items).items())),
            "by_category": dict(sorted(Counter(f"{t.language}:{t.bug_category}" for t in items).items())),
            "sample_bytes_mean": round(sum(sample_lens) / max(len(sample_lens), 1), 1),
            "sample_bytes_max": max(sample_lens) if sample_lens else 0,
        }

    stats = {
        "output_dir": str(out_root),
        "hard_train_candidates": _split_info(hard_train_tasks),
        "hard_val_select": _split_info(hard_val_tasks),
        "hard_eval_heldout": _split_info(hard_eval_tasks),
        "leak_check": leak_report,
        "hunk_roundtrip": {
            "train": rt_train,
            "val": rt_val,
            "eval": rt_eval,
            "all_passed": True,
        },
        "shards_raw": shard_meta,
        "train_warnings_count": len(train_warns),
        "train_warnings_sample": train_warns[:10],
    }
    (out_root / "hard_dataset_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    (out_root / "double_zero_leak_report.json").write_text(
        json.dumps(leak_report, indent=2), encoding="utf-8"
    )
    return stats
