"""Phase 4 1,000+ non-overlapping cluster Rust & TypeScript RFT corpus generator and Triple Zero-Leak audit.

Generates 1,080+ independent Rust 2021 & strict TypeScript (ES2022) clusters across
28 real-world archetypes (14 Rust + 14 TypeScript), emphasizing observed Phase 3B/3C
weaknesses:
  - TypeScript --strict: null/undefined narrowing, readonly immutable state/array updates,
    discriminated unions, generic keyof/extends constraints, async/Promise<T>,
    strict property/type mismatches (anti-cheat rejects `: any`), 2-3 hunk compound bugs.
  - Rust edition=2021: borrow/ownership (E0382/E0502/E0507), explicit lifetimes ('a),
    trait bounds & trait impls, exhaustive match (E0004), Result/Option/?, collection
    imports, -D warnings lints, 2-3 hunk compound bugs.

Every generated task is verified via real `rustc` / `tsc --noEmit --strict` + hidden
behavioral unit tests + anti-cheat + 100% lossless Hunk roundtrip (`<= max_sample_bytes`,
default 820 B so 30M entropy repacking stays within `max_patches=256` with ~0 truncation)
and audited for 0 overlap against ALL 3 unseen splits (`existing_eval`, `hard_eval`,
`hard_val`).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from blt_rust_ts.repair.dataset import (
    _extract_symbols,
    verify_hunk_roundtrip_all,
    verify_zero_leak,
)
from blt_rust_ts.repair.hard_corpus import (
    HARD_RUST_EVAL_CLUSTERS,
    HARD_RUST_VAL_CLUSTERS,
    HARD_TS_EVAL_CLUSTERS,
    HARD_TS_VAL_CLUSTERS,
    _collect_all_identifiers,
    _compile_clusters,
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

_RFT_DOMAINS = (
    "net", "kv", "auth", "queue", "sched", "codec", "metric", "ledger",
    "parse", "state", "cache", "sync", "graph", "store", "pipe", "guard",
)

_RFT_VERBS = (
    "absorb", "accrue", "adjust", "admit", "allot", "amend", "archive", "assign",
    "audit", "balance", "batch", "blend", "boost", "bound", "branch", "bundle",
    "cancel", "capture", "chain", "charge", "claim", "clear", "coalesce", "collect",
    "combine", "compact", "compile", "compute", "confirm", "convert", "credit", "cycle",
    "debit", "deduct", "defer", "deliver", "derive", "detect", "dispatch", "divide",
    "enforce", "enrich", "enroll", "ensure", "evolve", "extend", "extract", "finalize",
    "format", "forward", "freeze", "funnel", "harvest", "inspect", "invoke", "isolate",
)

_RFT_NOUNS = (
    "account", "action", "adapter", "agent", "alarm", "alias", "asset", "attempt",
    "badge", "balance", "banner", "barrier", "billing", "candle", "canvas", "cargo",
    "catalog", "channel", "circuit", "clause", "clock", "cluster", "codec", "column",
    "command", "context", "cookie", "counter", "coupon", "daemon", "datum", "device",
    "domain", "draft", "element", "envelope", "factor", "faucet", "feature", "folder",
    "format", "gadget", "gateway", "grant", "horizon", "invoice", "journal", "kernel",
    "latter", "library", "license", "manifest", "margin", "member", "message", "module",
)

_RFT_RS_VARS = (
    "alpha_val", "beta_cap", "gamma_lim", "delta_off", "epoch_cnt", "frame_idx",
    "chunk_seq", "lease_max", "quota_min", "drift_gap", "burst_top", "probe_cur",
    "stage_len", "batch_sum", "shard_pos", "slot_age", "queue_end", "width_lim",
    "depth_cur", "trace_num", "pulse_top", "grade_cnt", "pivot_off", "route_seq",
    "event_cap", "field_max", "label_len", "block_idx", "meter_sum", "slice_min",
    "table_gap", "index_cur", "ratio_val", "clamp_top", "guard_cnt", "token_off",
    "entry_seq", "bound_low", "scale_num", "limit_hi", "retry_cnt", "flush_gap",
    "decay_num", "floor_val", "ceiling_v", "step_size", "span_cnt", "weight_v",
)

_RFT_TS_VARS = (
    "alphaVal", "betaCap", "gammaLim", "deltaOff", "epochCnt", "frameIdx",
    "chunkSeq", "leaseMax", "quotaMin", "driftGap", "burstTop", "probeCur",
    "stageLen", "batchSum", "shardPos", "slotAge", "queueEnd", "widthLim",
    "depthCur", "traceNum", "pulseTop", "gradeCnt", "pivotOff", "routeSeq",
    "eventCap", "fieldMax", "labelLen", "blockIdx", "meterSum", "sliceMin",
    "tableGap", "indexCur", "ratioVal", "clampTop", "guardCnt", "tokenOff",
    "entrySeq", "boundLow", "scaleNum", "limitHi", "retryCnt", "flushGap",
    "decayNum", "floorVal", "ceilingV", "stepSize", "spanCnt", "weightV",
)


def _fresh_rft_ident(
    rng: np.random.Generator,
    used: set[str],
    *,
    style: str,
    tag_idx: int,
) -> str:
    for _ in range(192):
        v = _RFT_VERBS[int(rng.integers(0, len(_RFT_VERBS)))]
        n = _RFT_NOUNS[int(rng.integers(0, len(_RFT_NOUNS)))]
        if style == "snake":
            cand = f"{v}_{n}"
        elif style == "camel":
            cand = f"{v}{n.capitalize()}"
        else:
            cand = f"{v.capitalize()}{n.capitalize()}"
        if cand not in used:
            used.add(cand)
            return cand
    for extra in range(10000):
        v = _RFT_VERBS[(tag_idx + extra) % len(_RFT_VERBS)]
        n = _RFT_NOUNS[(tag_idx * 7 + extra) % len(_RFT_NOUNS)]
        if style == "snake":
            cand = f"{v}_{n}_{tag_idx}_{extra}"
        elif style == "camel":
            cand = f"{v}{n.capitalize()}{tag_idx}X{extra}"
        else:
            cand = f"{v.capitalize()}{n.capitalize()}{tag_idx}X{extra}"
        if cand not in used:
            used.add(cand)
            return cand
    raise RuntimeError("Exhausted identifier pool")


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


def _select_two_mutations(all_muts: Sequence[MutationSpec], cycle: int) -> tuple[MutationSpec, ...]:
    """Select 2 complementary mutations (preferring 1 hard single-hunk + 1 multi-hunk/distinct bug)."""
    n = len(all_muts)
    if n <= 2:
        return tuple(all_muts)
    # Last mutation is always multi-hunk; rotate primary single-hunk and occasionally pair two singles.
    if cycle % 3 == 2 and n >= 3:
        i0 = (cycle // 3) % (n - 1)
        i1 = (i0 + 1) % (n - 1)
        return (all_muts[i0], all_muts[i1])
    i0 = cycle % (n - 1)
    return (all_muts[i0], all_muts[-1])


def generate_rft_rust_clusters(
    count: int = 540,
    *,
    seed: int = 4101,
    forbidden_symbols: set[str] | None = None,
    mutations_per_cluster: int = 2,
) -> list[CodeCluster]:
    """Generate `count` distinct Rust 2021 Train clusters across 14 archetypes."""
    rng = np.random.default_rng(seed)
    used: set[str] = set(forbidden_symbols or ())
    clusters: list[CodeCluster] = []

    for i in range(count):
        arch = i % 14
        cycle = i // 14
        domain = _RFT_DOMAINS[(i * 5 + cycle) % len(_RFT_DOMAINS)]
        fn_name = _fresh_rft_ident(rng, used, style="snake", tag_idx=i)
        ty_name = _fresh_rft_ident(rng, used, style="pascal", tag_idx=i + 10000)
        tr_name = _fresh_rft_ident(rng, used, style="pascal", tag_idx=i + 20000)
        v1, v2, v3 = _pick_vars(rng, _RFT_RS_VARS, 3, used)
        c1 = int(rng.integers(2, 29))
        c2 = int(rng.integers(2, 13))
        fpath = f"src/rft_rs/{domain}/{fn_name}.rs"

        if arch == 0:
            # Explicit lifetime 'a + Option ? + trim + return semicolon + 2-hunk.
            clean = (
                f"pub fn {fn_name}<'a>({v1}: &'a str, {v2}: &str) -> Option<&'a str> {{\n"
                f"    let {v3} = {v1}.strip_prefix({v2})?.trim();\n"
                f"    if {v3}.is_empty() {{\n"
                f"        return None;\n"
                f"    }}\n"
                f"    Some({v3})\n"
                f"}}\n"
            )
            test = (
                f'fn main() {{ assert_eq!({fn_name}("tag: ok ", "tag:"), Some("ok")); '
                f'assert_eq!({fn_name}("tag:  ", "tag:"), None); '
                f'assert_eq!({fn_name}("bad", "tag:"), None); }}\n'
            )
            all_muts = (
                MutationSpec(
                    "lifetime_spec",
                    ((f"pub fn {fn_name}<'a>({v1}: &'a str, {v2}: &str) -> Option<&'a str>",
                      f"pub fn {fn_name}({v1}: &str, {v2}: &str) -> Option<&str>"),),
                ),
                MutationSpec(
                    "result_option",
                    ((f"let {v3} = {v1}.strip_prefix({v2})?.trim();",
                      f"let {v3} = {v1}.strip_prefix({v2}).trim();"),),
                ),
                MutationSpec(
                    "return_semicolon",
                    ((f"    Some({v3})\n}}", f"    Some({v3});\n}}"),),
                ),
                MutationSpec(
                    "multi_hunk_2",
                    (
                        (f"pub fn {fn_name}<'a>({v1}: &'a str, {v2}: &str) -> Option<&'a str>",
                         f"pub fn {fn_name}({v1}: &str, {v2}: &str) -> Option<&str>"),
                        (f"    Some({v3})\n}}", f"    Some({v3});\n}}"),
                    ),
                ),
            )
            decls = (f"pub fn {fn_name}<",)
        elif arch == 1:
            # Enum + exhaustive match (E0004) + coupled type mismatch + lint + 2-hunk.
            clean = (
                f"pub enum {ty_name} {{\n"
                f"    Live(u32),\n"
                f"    Hold(u32),\n"
                f"    Stop,\n"
                f"}}\n\n"
                f"pub fn {fn_name}({v1}: {ty_name}) -> u32 {{\n"
                f"    match {v1} {{\n"
                f"        {ty_name}::Live(n) => n + {c1},\n"
                f"        {ty_name}::Hold(n) => n * {c2},\n"
                f"        {ty_name}::Stop => 0,\n"
                f"    }}\n"
                f"}}\n"
            )
            test = (
                f"fn main() {{ assert_eq!({fn_name}({ty_name}::Live(4)), {4 + c1}); "
                f"assert_eq!({fn_name}({ty_name}::Hold(3)), {3 * c2}); "
                f"assert_eq!({fn_name}({ty_name}::Stop), 0); }}\n"
            )
            all_muts = (
                MutationSpec("match_exhaustive", ((f"        {ty_name}::Stop => 0,\n", ""),)),
                MutationSpec("coupled_type_mismatch", ((") -> u32 {", ") -> u64 {"),)),
                MutationSpec(
                    "lint_warning",
                    ((f"    match {v1} {{", f"    let {v2} = {c2}u32;\n    match {v1} {{"),),
                    require_zero_warnings=True,
                ),
                MutationSpec(
                    "multi_hunk_2",
                    ((") -> u32 {", ") -> i64 {"), (f"        {ty_name}::Stop => 0,\n", "")),
                ),
            )
            decls = (f"pub enum {ty_name}", f"pub fn {fn_name}(")
        elif arch == 2:
            # BinaryHeap + Ord derive + missing_import_trait + missing_mut + 3-hunk.
            clean = (
                f"use std::collections::BinaryHeap;\n\n"
                f"#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]\n"
                f"pub struct {ty_name} {{ pub {v1}: u32, pub {v2}: u16 }}\n\n"
                f"pub fn {fn_name}(rows: &[{ty_name}]) -> Option<{ty_name}> {{\n"
                f"    let mut {v3}: BinaryHeap<{ty_name}> = BinaryHeap::new();\n"
                f"    for &r in rows {{ {v3}.push(r); }}\n"
                f"    {v3}.pop()\n"
                f"}}\n"
            )
            test = (
                f"fn main() {{ let a = {ty_name} {{ {v1}: 2, {v2}: 1 }}; "
                f"let b = {ty_name} {{ {v1}: 9, {v2}: 2 }}; "
                f"assert!({fn_name}(&[a, b]) == Some(b) && {fn_name}(&[]).is_none()); }}\n"
            )
            all_muts = (
                MutationSpec(
                    "trait_bound",
                    (("#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]",
                      "#[derive(Clone, Copy, PartialEq, Eq)]"),),
                ),
                MutationSpec("missing_import_trait", (("use std::collections::BinaryHeap;\n\n", ""),)),
                MutationSpec("missing_mut", ((f"let mut {v3}:", f"let {v3}:"),)),
                MutationSpec(
                    "multi_hunk_3",
                    (
                        ("use std::collections::BinaryHeap;\n\n", ""),
                        (f"let mut {v3}:", f"let {v3}:"),
                        (f"    {v3}.pop()\n}}", f"    {v3}.pop();\n}}"),
                    ),
                ),
            )
            decls = (f"pub struct {ty_name}", f"pub fn {fn_name}(")
        elif arch == 3:
            # Generic <T: Ord + Clone> top-k truncate + trait_bound + mut + 2-hunk.
            clean = (
                f"pub fn {fn_name}<T: Ord + Clone>({v1}: &[T], {v2}: usize) -> Vec<T> {{\n"
                f"    let mut {v3}: Vec<T> = {v1}.to_vec();\n"
                f"    {v3}.sort();\n"
                f"    {v3}.truncate({v2});\n"
                f"    {v3}\n"
                f"}}\n"
            )
            test = f"fn main() {{ assert_eq!({fn_name}(&[7, 1, 5, 2], 2), vec![1, 2]); }}\n"
            all_muts = (
                MutationSpec("trait_bound", (("<T: Ord + Clone>", "<T: Clone>"),)),
                MutationSpec("trait_bound", (("<T: Ord + Clone>", "<T: Ord>"),)),
                MutationSpec("missing_mut", ((f"let mut {v3}: Vec<T>", f"let {v3}: Vec<T>"),)),
                MutationSpec(
                    "multi_hunk_2",
                    (("<T: Ord + Clone>", "<T: Clone>"), (f"    {v3}\n}}", f"    {v3};\n}}")),
                ),
            )
            decls = (f"pub fn {fn_name}<",)
        elif arch == 4:
            # VecDeque &mut + E0502 simultaneous borrow + Option unwrap_or + 2-hunk.
            clean = (
                f"use std::collections::VecDeque;\n\n"
                f"pub fn {fn_name}({v1}: &mut VecDeque<i32>, {v2}: i32) -> i32 {{\n"
                f"    {v1}.push_back({v2} + {c1});\n"
                f"    {v1}.pop_front().unwrap_or(0)\n"
                f"}}\n"
            )
            test = (
                f"fn main() {{ let mut q = VecDeque::from([6]); "
                f"assert_eq!({fn_name}(&mut q, 2), 6); "
                f"assert_eq!({fn_name}(&mut q, 1), {2 + c1}); }}\n"
            )
            all_muts = (
                MutationSpec("missing_mut", ((f"{v1}: &mut VecDeque<i32>", f"{v1}: &VecDeque<i32>"),)),
                MutationSpec("result_option", ((f"{v1}.pop_front().unwrap_or(0)", f"{v1}.pop_front()"),)),
                MutationSpec(
                    "borrow_ownership",
                    ((f"    {v1}.pop_front().unwrap_or(0)\n}}",
                      f"    let peek = {v1}.front();\n    let out = {v1}.pop_front().unwrap_or(0);\n    let _ = peek;\n    out\n}}"),),
                ),
                MutationSpec(
                    "multi_hunk_2",
                    (("use std::collections::VecDeque;\n\n", ""),
                     (f"{v1}: &mut VecDeque<i32>", f"{v1}: &VecDeque<i32>")),
                ),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 5:
            # Result<u64, String> + ? + Err String + mut + 3-hunk.
            clean = (
                f"pub fn {fn_name}({v1}: &str, {v2}: u64, {v3}: u64) -> Result<u64, String> {{\n"
                f'    let parsed: u64 = {v1}.trim().parse().map_err(|_| "bad".to_string())?;\n'
                f"    let mut res = parsed;\n"
                f"    if res < {v2} {{\n"
                f"        res = {v2};\n"
                f"    }}\n"
                f"    if res > {v3} {{\n"
                f'        return Err("high".to_string());\n'
                f"    }}\n"
                f"    Ok(res)\n"
                f"}}\n"
            )
            test = (
                f'fn main() {{ assert_eq!({fn_name}(" 14 ", 5, 40), Ok(14)); '
                f'assert_eq!({fn_name}(" 2 ", 5, 40), Ok(5)); '
                f'assert!({fn_name}("80", 5, 40).is_err()); }}\n'
            )
            all_muts = (
                MutationSpec("coupled_type_mismatch", (("-> Result<u64, String>", "-> Result<u32, String>"),)),
                MutationSpec("result_option", (('.map_err(|_| "bad".to_string())?;', '.map_err(|_| "bad".to_string());'),)),
                MutationSpec("coupled_type_mismatch", (('return Err("high".to_string());', 'return Err("high");'),)),
                MutationSpec(
                    "multi_hunk_3",
                    (
                        ("let mut res = parsed;", "let res = parsed;"),
                        ('return Err("high".to_string());', 'return Err("high");'),
                        ("    Ok(res)\n}", "    Ok(res);\n}"),
                    ),
                ),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 6:
            # BTreeMap/HashMap move E0507 + import + return type + 2-hunk.
            map_ty = "BTreeMap" if cycle % 2 == 0 else "HashMap"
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
            test = (
                f'fn main() {{ let xs = vec![("k".to_string(), 3), ("k".to_string(), 4)]; '
                f'assert_eq!({fn_name}(&xs).get("k"), Some(&7)); }}\n'
            )
            all_muts = (
                MutationSpec("borrow_ownership", (("entry(k.clone())", "entry(*k)"),)),
                MutationSpec("missing_import_trait", ((f"use std::collections::{map_ty};\n\n", ""),)),
                MutationSpec("coupled_type_mismatch", ((f"-> {map_ty}<String, u32>", f"-> {map_ty}<String, usize>"),)),
                MutationSpec(
                    "multi_hunk_2",
                    ((f"use std::collections::{map_ty};\n\n", ""), (f"let mut {v2}:", f"let {v2}:")),
                ),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 7:
            # Struct with lifetime 'a + Option ? + field type + 2-hunk.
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
            test = (
                f'fn main() {{ let s = {fn_name}(&["p", "q"]).unwrap(); '
                f'assert_eq!(s.head, "p"); assert_eq!(s.count, 2); '
                f"assert!({fn_name}(&[]).is_none()); }}\n"
            )
            all_muts = (
                MutationSpec("result_option", ((f"let first = *{v1}.first()?;", f"let first = *{v1}.first();"),)),
                MutationSpec("coupled_type_mismatch", (("pub count: usize,", "pub count: i32,"),)),
                MutationSpec(
                    "return_semicolon",
                    ((f"    Some({ty_name} {{ head: first, count: {v1}.len() }})\n}}",
                      f"    Some({ty_name} {{ head: first, count: {v1}.len() }});\n}}"),),
                ),
                MutationSpec(
                    "multi_hunk_2",
                    (
                        (f"let first = *{v1}.first()?;", f"let first = *{v1}.first();"),
                        (f"    Some({ty_name} {{ head: first, count: {v1}.len() }})\n}}",
                         f"    Some({ty_name} {{ head: first, count: {v1}.len() }});\n}}"),
                    ),
                ),
            )
            decls = (f"pub struct {ty_name}<", f"pub fn {fn_name}<")
        elif arch == 8:
            # HashSet dedup + E0502 borrow conflict + lint + 2-hunk.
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
            test = f"fn main() {{ assert_eq!({fn_name}(&[2, 6, 6, 9], 5), vec![6, 9]); }}\n"
            all_muts = (
                MutationSpec("missing_mut", ((f"let mut {v3}: Vec<i32> = Vec::new();", f"let {v3}: Vec<i32> = Vec::new();"),)),
                MutationSpec(
                    "borrow_ownership",
                    ((f"    for &x in {v1} {{\n        if x >= {v2} && seen.insert(x) {{\n            {v3}.push(x);\n        }}\n    }}",
                      f"    let snap = &{v3};\n    for &x in {v1} {{\n        if x >= {v2} && seen.insert(x) {{\n            {v3}.push(x);\n        }}\n    }}\n    let _ = snap.len();"),),
                ),
                MutationSpec(
                    "lint_warning",
                    ((f"    let mut {v3}: Vec<i32> = Vec::new();", f"    let mut {v3}: Vec<i32> = Vec::new();\n    let unused_mark = {c1};"),),
                    require_zero_warnings=True,
                ),
                MutationSpec(
                    "multi_hunk_2",
                    (("use std::collections::HashSet;\n\n", ""),
                     (f"let mut {v3}: Vec<i32> = Vec::new();", f"let {v3}: Vec<i32> = Vec::new();")),
                ),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 9:
            # String move-before-use E0382 + tuple return type + unused mut lint + 2-hunk.
            clean = (
                f"pub fn {fn_name}({v1}: String, {v2}: &str) -> (usize, String) {{\n"
                f"    let {v3} = {v1}.len();\n"
                f'    let tagged = format!("{{{v1}}}:{{{v2}}}");\n'
                f"    ({v3}, tagged)\n"
                f"}}\n"
            )
            test = f'fn main() {{ assert_eq!({fn_name}("hi".to_string(), "ok"), (2, "hi:ok".to_string())); }}\n'
            all_muts = (
                MutationSpec(
                    "borrow_ownership",
                    ((f'    let {v3} = {v1}.len();\n    let tagged = format!("{{{v1}}}:{{{v2}}}");',
                      f'    let moved = {v1};\n    let {v3} = {v1}.len();\n    let tagged = format!("{{moved}}:{{{v2}}}");'),),
                ),
                MutationSpec("coupled_type_mismatch", (("-> (usize, String)", "-> (i32, String)"),)),
                MutationSpec(
                    "lint_warning",
                    ((f"    let {v3} = {v1}.len();", f"    let mut {v3} = {v1}.len();"),),
                    require_zero_warnings=True,
                ),
                MutationSpec(
                    "multi_hunk_2",
                    (("-> (usize, String)", "-> (u32, String)"), (f"    ({v3}, tagged)\n}}", f"    ({v3}, tagged);\n}}")),
                ),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 10:
            # In-place &mut [i32] clamp + usize indexing + return semicolon + 2-hunk.
            clean = (
                f"pub fn {fn_name}({v1}: &mut [i32], {v2}: i32) -> usize {{\n"
                f"    let mut {v3}: usize = 0;\n"
                f"    for idx in 0..{v1}.len() {{\n"
                f"        if {v1}[idx] > {v2} {{\n"
                f"            {v1}[idx] = {v2};\n"
                f"            {v3} += 1;\n"
                f"        }}\n"
                f"    }}\n"
                f"    {v3}\n"
                f"}}\n"
            )
            test = (
                f"fn main() {{ let mut a = [1, 9, 4, 12]; "
                f"assert_eq!({fn_name}(&mut a, 5), 2); assert_eq!(a, [1, 5, 4, 5]); }}\n"
            )
            all_muts = (
                MutationSpec("missing_mut", ((f"{v1}: &mut [i32]", f"{v1}: &[i32]"),)),
                MutationSpec("type_mismatch", (("-> usize {", "-> i32 {"),)),
                MutationSpec("return_semicolon", ((f"    {v3}\n}}", f"    {v3};\n}}"),)),
                MutationSpec(
                    "multi_hunk_2",
                    ((f"{v1}: &mut [i32]", f"{v1}: &[i32]"), (f"let mut {v3}: usize = 0;", f"let {v3}: usize = 0;")),
                ),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 11:
            # Custom Trait + impl Trait for Struct + generic bound + 2-hunk.
            clean = (
                f"pub trait {tr_name} {{\n"
                f"    fn score(&self) -> u32;\n"
                f"}}\n\n"
                f"pub struct {ty_name} {{ pub {v1}: u32 }}\n\n"
                f"impl {tr_name} for {ty_name} {{\n"
                f"    fn score(&self) -> u32 {{ self.{v1} * {c2} }}\n"
                f"}}\n\n"
                f"pub fn {fn_name}<T: {tr_name}>({v2}: &T) -> u32 {{\n"
                f"    {v2}.score() + {c1}\n"
                f"}}\n"
            )
            test = f"fn main() {{ let s = {ty_name} {{ {v1}: 4 }}; assert_eq!({fn_name}(&s), {4 * c2 + c1}); }}\n"
            all_muts = (
                MutationSpec("trait_bound", ((f"<T: {tr_name}>", "<T>"),)),
                MutationSpec("coupled_type_mismatch", ((f"fn score(&self) -> u32 {{ self.{v1} * {c2} }}", f"fn score(&self) -> i32 {{ self.{v1} * {c2} }}"),)),
                MutationSpec("return_semicolon", ((f"    {v2}.score() + {c1}\n}}", f"    {v2}.score() + {c1};\n}}"),)),
                MutationSpec(
                    "multi_hunk_2",
                    ((f"<T: {tr_name}>", "<T>"), (f"    {v2}.score() + {c1}\n}}", f"    {v2}.score() + {c1};\n}}")),
                ),
            )
            decls = (f"pub trait {tr_name}", f"pub struct {ty_name}", f"pub fn {fn_name}<")
        elif arch == 12:
            # BTreeSet iterator .copied().collect() + import + return type + 2-hunk.
            clean = (
                f"use std::collections::BTreeSet;\n\n"
                f"pub fn {fn_name}({v1}: &[i32], {v2}: i32) -> Vec<i32> {{\n"
                f"    let {v3}: BTreeSet<i32> = {v1}.iter().copied().filter(|&x| x >= {v2}).collect();\n"
                f"    {v3}.into_iter().collect()\n"
                f"}}\n"
            )
            test = f"fn main() {{ assert_eq!({fn_name}(&[8, 2, 8, 5, 1], 4), vec![5, 8]); }}\n"
            all_muts = (
                MutationSpec("borrow_ownership", ((".iter().copied().filter(|&x| x >= ", ".iter().filter(|&x| x >= "),)),
                MutationSpec("missing_import_trait", (("use std::collections::BTreeSet;\n\n", ""),)),
                MutationSpec("return_semicolon", ((f"    {v3}.into_iter().collect()\n}}", f"    {v3}.into_iter().collect();\n}}"),)),
                MutationSpec(
                    "multi_hunk_2",
                    (("use std::collections::BTreeSet;\n\n", ""),
                     (f"    {v3}.into_iter().collect()\n}}", f"    {v3}.into_iter().collect();\n}}")),
                ),
            )
            decls = (f"pub fn {fn_name}(",)
        else:
            # Struct impl method with &mut self + Option + lint + 3-hunk.
            clean = (
                f"pub struct {ty_name} {{\n"
                f"    pub {v1}: u32,\n"
                f"}}\n\n"
                f"impl {ty_name} {{\n"
                f"    pub fn {fn_name}(&mut self, {v2}: u32) -> Option<u32> {{\n"
                f"        if self.{v1} < {v2} {{\n"
                f"            return None;\n"
                f"        }}\n"
                f"        self.{v1} -= {v2};\n"
                f"        Some(self.{v1})\n"
                f"    }}\n"
                f"}}\n"
            )
            test = (
                f"fn main() {{ let mut b = {ty_name} {{ {v1}: 10 }}; "
                f"assert_eq!(b.{fn_name}(4), Some(6)); assert_eq!(b.{fn_name}(9), None); }}\n"
            )
            all_muts = (
                MutationSpec("missing_mut", ((f"pub fn {fn_name}(&mut self,", f"pub fn {fn_name}(&self,"),)),
                MutationSpec("result_option", ((f"        Some(self.{v1})\n", f"        self.{v1}\n"),)),
                MutationSpec(
                    "lint_warning",
                    ((f"        self.{v1} -= {v2};", f"        let {v3} = {c1}u32;\n        self.{v1} -= {v2};"),),
                    require_zero_warnings=True,
                ),
                MutationSpec(
                    "multi_hunk_3",
                    (
                        (f"pub fn {fn_name}(&mut self,", f"pub fn {fn_name}(&self,"),
                        ("return None;", "return 0;"),
                        (f"        Some(self.{v1})\n", f"        Some(self.{v1});\n"),
                    ),
                ),
            )
            decls = (f"pub struct {ty_name}", f"pub fn {fn_name}(")

        muts = _select_two_mutations(all_muts, cycle) if mutations_per_cluster == 2 else tuple(all_muts[:mutations_per_cluster])
        clusters.append(
            CodeCluster(
                cluster_id=f"rft_rs_{i:04d}_{fn_name}",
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


def generate_rft_ts_clusters(
    count: int = 540,
    *,
    seed: int = 5201,
    forbidden_symbols: set[str] | None = None,
    mutations_per_cluster: int = 2,
) -> list[CodeCluster]:
    """Generate `count` distinct strict TypeScript Train clusters across 14 archetypes."""
    rng = np.random.default_rng(seed)
    used: set[str] = set(forbidden_symbols or ())
    clusters: list[CodeCluster] = []

    for i in range(count):
        arch = i % 14
        cycle = i // 14
        domain = _RFT_DOMAINS[(i * 7 + cycle) % len(_RFT_DOMAINS)]
        fn_name = _fresh_rft_ident(rng, used, style="camel", tag_idx=i)
        ty_name = _fresh_rft_ident(rng, used, style="pascal", tag_idx=i + 30000)
        v1, v2, v3 = _pick_vars(rng, _RFT_TS_VARS, 3, used)
        c1 = int(rng.integers(2, 27))
        c2 = int(rng.integers(2, 11))
        fpath = f"src/rft_ts/{domain}/{fn_name}.ts"

        if arch == 0:
            # Discriminated union switch exhaustiveness + prop typo + 2-hunk.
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
            test = (
                f'if ({fn_name}({{ kind: "ok", {v1}: 4 }}) !== "ok:4" || '
                f'{fn_name}({{ kind: "skip", {v2}: "z" }}) !== "skip:z" || '
                f'{fn_name}({{ kind: "err", code: 9 }}) !== "err:9") throw new Error("fail");\n'
            )
            all_muts = (
                MutationSpec("ts_discriminated_union", (('    case "err": return `err:${ev.code}`;\n', ""),)),
                MutationSpec("ts_property_typo", ((f"ev.{v2}", f"ev.{v2}s"),)),
                MutationSpec("ts_return_type", (("): string {", "): number {"),)),
                MutationSpec("ts_multi_hunk_2", (("): string {", "): number {"), (f"ev.{v2}", f"ev.{v2}s"))),
            )
            decls = (f"export type {ty_name}", f"export function {fn_name}(")
        elif arch == 1:
            # Discriminated union if-narrowing returning number (strict branch semantics).
            clean = (
                f"export type {ty_name} =\n"
                f'  | {{ readonly tag: "hit"; readonly {v1}: number }}\n'
                f'  | {{ readonly tag: "miss"; readonly {v2}: number }};\n\n'
                f"export function {fn_name}(ev: {ty_name}): number {{\n"
                f'  if (ev.tag === "hit") {{\n'
                f"    return ev.{v1} + {c1};\n"
                f"  }}\n"
                f"  return ev.{v2} * {c2};\n"
                f"}}\n"
            )
            test = (
                f'if ({fn_name}({{ tag: "hit", {v1}: 5 }}) !== {5 + c1} || '
                f'{fn_name}({{ tag: "miss", {v2}: 3 }}) !== {3 * c2}) throw new Error("fail");\n'
            )
            all_muts = (
                MutationSpec("ts_discriminated_union", ((f'  if (ev.tag === "hit") {{\n    return ev.{v1} + {c1};\n  }}\n', ""),)),
                MutationSpec("ts_property_typo", ((f"ev.{v2} * {c2}", f"ev.{v2}x * {c2}"),)),
                MutationSpec("ts_return_type", (("): number {", "): string {"),)),
                MutationSpec("ts_multi_hunk_2", (("): number {", "): string {"), (f"ev.{v2} * {c2}", f"ev.{v2}x * {c2}"))),
            )
            decls = (f"export type {ty_name}", f"export function {fn_name}(")
        elif arch == 2:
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
                f"  const a = await {fn_name}(async () => ({{ {v1}: 8 }}), 3);\n"
                f"  const b = await {fn_name}(async () => ({{ {v1}: null }}), 3);\n"
                f"  if (a !== {8 + c1} || b !== {3 + c1}) throw new Error('fail');\n"
                f"}})();\n"
            )
            all_muts = (
                MutationSpec("ts_async_promise", (("): Promise<number> {", "): number {"),)),
                MutationSpec("ts_async_promise", ((f"const {v3} = await load();", f"const {v3} = load();"),)),
                MutationSpec("ts_null_narrowing", ((f"({v3}.{v1} ?? {v2}) + {c1}", f"{v3}.{v1} + {c1}"),)),
                MutationSpec(
                    "ts_multi_hunk_2",
                    (("): Promise<number> {", "): number {"), (f"const {v3} = await load();", f"const {v3} = load();")),
                ),
            )
            decls = (f"export interface {ty_name}", f"export async function {fn_name}(")
        elif arch == 3:
            # Async batch loop returning Promise<Interface> + readonly array + 2-hunk.
            clean = (
                f"export interface {ty_name} {{ readonly {v1}: number; readonly {v2}: number }}\n\n"
                f"export async function {fn_name}(jobs: readonly (() => Promise<number>)[]): Promise<{ty_name}> {{\n"
                f"  let {v1} = 0;\n"
                f"  let {v2} = 0;\n"
                f"  for (const job of jobs) {{\n"
                f"    const cur = await job();\n"
                f"    if (cur >= {c1}) {{ {v1} += cur; }} else {{ {v2} += 1; }}\n"
                f"  }}\n"
                f"  return {{ {v1}, {v2} }};\n"
                f"}}\n"
            )
            test = (
                f"(async () => {{\n"
                f"  const r = await {fn_name}([async () => {c1 + 2}, async () => 1]);\n"
                f"  if (r.{v1} !== {c1 + 2} || r.{v2} !== 1) throw new Error('fail');\n"
                f"}})();\n"
            )
            all_muts = (
                MutationSpec("ts_async_promise", ((f"): Promise<{ty_name}> {{", f"): {ty_name} {{"),)),
                MutationSpec("ts_async_promise", (("const cur = await job();", "const cur = job();"),)),
                MutationSpec("ts_readonly_interface", (("  for (const job of jobs) {", "  jobs.pop();\n  for (const job of jobs) {"),)),
                MutationSpec(
                    "ts_multi_hunk_2",
                    ((f"): Promise<{ty_name}> {{", f"): {ty_name} {{"), (f"let {v1} = 0;", f'let {v1}: string = "0";')),
                ),
            )
            decls = (f"export interface {ty_name}", f"export async function {fn_name}(")
        elif arch == 4:
            # Generic <T, K extends keyof T> Map builder + readonly array + 2-hunk.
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
            test = f'const m = {fn_name}([{{ id: "a", n: 2 }}], "id"); if (m.get("a")?.n !== 2) throw new Error("fail");\n'
            all_muts = (
                MutationSpec("ts_generic_constraint", (("K extends keyof T", "K"),)),
                MutationSpec("ts_generic_constraint", (("): Map<T[K], T> {", "): Map<string, T> {"),)),
                MutationSpec("ts_readonly_interface", (("  for (const row of rows) {", "  rows.pop();\n  for (const row of rows) {"),)),
                MutationSpec(
                    "ts_multi_hunk_2",
                    (("K extends keyof T", "K"), ("  for (const row of rows) {", "  rows.pop();\n  for (const row of rows) {")),
                ),
            )
            decls = (f"export function {fn_name}<",)
        elif arch == 5:
            # Generic <T extends Interface> + nullable narrowing + 3-hunk.
            clean = (
                f"export interface {ty_name} {{ readonly {v1}: number; readonly {v2}?: boolean }}\n\n"
                f"export function {fn_name}<T extends {ty_name}>(cfg: T, {v3}: number | null): boolean {{\n"
                f"  if ({v3} === null) {{ return Boolean(cfg.{v2}); }}\n"
                f"  return {v3} >= cfg.{v1};\n"
                f"}}\n"
            )
            test = (
                f"if (!{fn_name}({{ {v1}: 5 }}, 6) || {fn_name}({{ {v1}: 5 }}, 2) || "
                f"{fn_name}({{ {v1}: 5 }}, null) || !{fn_name}({{ {v1}: 5, {v2}: true }}, null)) throw new Error('fail');\n"
            )
            all_muts = (
                MutationSpec("ts_generic_constraint", ((f"T extends {ty_name}", "T"),)),
                MutationSpec("ts_null_narrowing", ((f"  if ({v3} === null) {{ return Boolean(cfg.{v2}); }}\n", ""),)),
                MutationSpec("ts_property_typo", ((f"cfg.{v1}", f"cfg.{v1}s"),)),
                MutationSpec(
                    "ts_multi_hunk_2",
                    ((f"T extends {ty_name}", "T"), ("): boolean {", "): string {")),
                ),
            )
            decls = (f"export interface {ty_name}", f"export function {fn_name}<")
        elif arch == 6:
            # Strict undefined + optional field narrowing + readonly + 2-hunk.
            clean = (
                f"export interface {ty_name} {{ readonly {v1}: number; readonly {v2}?: string }}\n\n"
                f"export function {fn_name}(entry: {ty_name} | undefined, cap: number): string | null {{\n"
                f"  if (!entry || entry.{v1} > cap || entry.{v2} === undefined) {{ return null; }}\n"
                f"  return entry.{v2}.trim();\n"
                f"}}\n"
            )
            test = (
                f'if ({fn_name}({{ {v1}: 2, {v2}: " ok " }}, 5) !== "ok" || '
                f'{fn_name}({{ {v1}: 9, {v2}: "no" }}, 5) !== null || '
                f'{fn_name}(undefined, 5) !== null) throw new Error("fail");\n'
            )
            all_muts = (
                MutationSpec("ts_null_narrowing", ((f"  if (!entry || entry.{v1} > cap || entry.{v2} === undefined) {{ return null; }}\n", ""),)),
                MutationSpec("ts_nullish_optional", (("): string | null {", "): string {"),)),
                MutationSpec("ts_readonly_interface", ((f"return entry.{v2}.trim();", f"entry.{v1} = 0;\n  return entry.{v2}.trim();"),)),
                MutationSpec(
                    "ts_multi_hunk_2",
                    (("): string | null {", "): string {"), (f"entry.{v1} > cap", f"entry.{v1}s > cap")),
                ),
            )
            decls = (f"export interface {ty_name}", f"export function {fn_name}(")
        elif arch == 7:
            # Readonly immutable state update (spread/new object vs direct mutation).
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
            test = (
                f'const s = {fn_name}({{ {v1}: 10, {v2}: "run" }}, 4); '
                f'const z = {fn_name}({{ {v1}: 2, {v2}: "run" }}, 5); '
                f'if (s.{v1} !== 6 || s.{v2} !== "run" || z.{v1} !== 0) throw new Error("fail");\n'
            )
            all_muts = (
                MutationSpec(
                    "ts_readonly_interface",
                    ((f"  const next = state.{v1} > step ? state.{v1} - step : 0;\n  return {{ {v1}: next, {v2}: state.{v2} }};",
                      f"  state.{v1} = state.{v1} > step ? state.{v1} - step : 0;\n  return state;"),),
                ),
                MutationSpec("ts_type_mismatch", ((f"{{ {v1}: next, {v2}: state.{v2} }}", f"{{ {v1}: String(next), {v2}: state.{v2} }}"),)),
                MutationSpec("ts_return_type", ((f"): {ty_name} {{", "): number {"),)),
                MutationSpec("ts_multi_hunk_2", ((f"): {ty_name} {{", "): number {"), (f"state.{v2}", f"state.{v2}s"))),
            )
            decls = (f"export interface {ty_name}", f"export function {fn_name}(")
        elif arch == 8:
            # Readonly array immutable append/filter (never mutate readonly array).
            clean = (
                f"export function {fn_name}(\n"
                f"  items: readonly number[],\n"
                f"  {v1}: number,\n"
                f"): number[] {{\n"
                f"  const kept = items.filter((n) => n >= {v1});\n"
                f"  return [...kept, {v1} + {c1}];\n"
                f"}}\n"
            )
            test = (
                f'const out = {fn_name}([1, 5, 8], 4); '
                f'if (out.join(",") !== "5,8,{4 + c1}") throw new Error("fail");\n'
            )
            all_muts = (
                MutationSpec("ts_readonly_interface", ((f"  const kept = items.filter((n) => n >= {v1});\n  return [...kept, {v1} + {c1}];", f"  items.push({v1} + {c1});\n  return items;"),)),
                MutationSpec("ts_return_type", (("): number[] {", "): string[] {"),)),
                MutationSpec("ts_type_mismatch", ((f"  {v1}: number,", f"  {v1}: string,"),)),
                MutationSpec("ts_multi_hunk_2", (("): number[] {", "): string[] {"), (f"  {v1}: number,", f"  {v1}: string,"))),
            )
            decls = (f"export function {fn_name}(",)
        elif arch == 9:
            # typeof union narrowing + property typo + return type + 2-hunk.
            clean = (
                f"export type {ty_name} = number | {{ readonly {v1}: number; readonly {v2}: number }};\n\n"
                f"export function {fn_name}(val: {ty_name}): number {{\n"
                f'  if (typeof val === "number") {{\n'
                f"    return val + {c1};\n"
                f"  }}\n"
                f"  return val.{v1} * {c2} + val.{v2};\n"
                f"}}\n"
            )
            test = (
                f"if ({fn_name}(6) !== {6 + c1} || "
                f"{fn_name}({{ {v1}: 3, {v2}: 2 }}) !== {3 * c2 + 2}) throw new Error('fail');\n"
            )
            all_muts = (
                MutationSpec("ts_narrowing", (('  if (typeof val === "number") {\n' + f"    return val + {c1};\n  }}\n", ""),)),
                MutationSpec("ts_property_typo", ((f"val.{v2}", f"val.{v2}s"),)),
                MutationSpec("ts_return_type", (("): number {", "): string {"),)),
                MutationSpec("ts_multi_hunk_2", (("): number {", "): string {"), (f"val.{v2}", f"val.{v2}s"))),
            )
            decls = (f"export type {ty_name}", f"export function {fn_name}(")
        elif arch == 10:
            # Readonly<Record<string, string | undefined>> lookup + parseInt narrowing + 2-hunk.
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
            test = (
                f'if ({fn_name}({{ a: " 7 " }}, "a", 2) !== {7 + c2} || '
                f'{fn_name}({{}}, "a", 2) !== 2) throw new Error("fail");\n'
            )
            all_muts = (
                MutationSpec("ts_null_narrowing", ((f"  if ({v2} === undefined) {{\n    return {v1};\n  }}\n", ""),)),
                MutationSpec("ts_type_mismatch", ((f"  {v1}: number,", f"  {v1}: string,"),)),
                MutationSpec("ts_readonly_interface", ((f"  const {v2} = table[key];", f'  table[key] = "0";\n  const {v2} = table[key];'),)),
                MutationSpec(
                    "ts_multi_hunk_2",
                    ((f"  if ({v2} === undefined) {{\n    return {v1};\n  }}\n", ""), (f"  {v1}: number,", f"  {v1}: string,")),
                ),
            )
            decls = (f"export function {fn_name}(",)
        elif arch == 11:
            # Strict property typo + param/return type mismatch (anti-cheat rejects `: any`).
            clean = (
                f"export interface {ty_name} {{\n"
                f"  readonly {v1}: number;\n"
                f"  readonly {v2}: number;\n"
                f"}}\n\n"
                f"export function {fn_name}(cfg: {ty_name}, {v3}: number): number {{\n"
                f"  const base = cfg.{v1} + cfg.{v2};\n"
                f"  return base * {v3} + {c1};\n"
                f"}}\n"
            )
            test = (
                f"if ({fn_name}({{ {v1}: 3, {v2}: 4 }}, 2) !== {14 + c1} || "
                f"{fn_name}({{ {v1}: 1, {v2}: 2 }}, 5) !== {15 + c1}) throw new Error('fail');\n"
            )
            all_muts = (
                MutationSpec("ts_property_typo", ((f"cfg.{v2}", f"cfg.{v2}s"),)),
                MutationSpec("ts_type_mismatch", ((f"{v3}: number): number", f"{v3}: string): number"),)),
                MutationSpec("ts_return_type", (("): number {", "): string {"),)),
                MutationSpec("ts_multi_hunk_2", ((f"cfg.{v2}", f"cfg.{v2}s"), ("): number {", "): string {"))),
            )
            decls = (f"export interface {ty_name}", f"export function {fn_name}(")
        elif arch == 12:
            # Result discriminated union `{ ok: true; value } | { ok: false; reason }`.
            clean = (
                f"export type {ty_name} =\n"
                f"  | {{ readonly ok: true; readonly {v1}: number }}\n"
                f"  | {{ readonly ok: false; readonly {v2}: string }};\n\n"
                f"export function {fn_name}(res: {ty_name}, fallback: number): number {{\n"
                f"  if (!res.ok) {{\n"
                f"    return res.{v2}.length + fallback;\n"
                f"  }}\n"
                f"  return res.{v1} + {c1};\n"
                f"}}\n"
            )
            test = (
                f'if ({fn_name}({{ ok: true, {v1}: 5 }}, 1) !== {5 + c1} || '
                f'{fn_name}({{ ok: false, {v2}: "err" }}, 2) !== 5) throw new Error("fail");\n'
            )
            all_muts = (
                MutationSpec("ts_discriminated_union", ((f"  if (!res.ok) {{\n    return res.{v2}.length + fallback;\n  }}\n", ""),)),
                MutationSpec("ts_property_typo", ((f"res.{v1} + {c1}", f"res.{v1}s + {c1}"),)),
                MutationSpec("ts_return_type", (("): number {", "): boolean {"),)),
                MutationSpec("ts_multi_hunk_2", (("fallback: number): number", "fallback: string): number"), (f"res.{v1} + {c1}", f"res.{v1}s + {c1}"))),
            )
            decls = (f"export type {ty_name}", f"export function {fn_name}(")
        else:
            # ReadonlyMap<string, number> generic arg mismatch + undefined narrowing + 3-hunk.
            clean = (
                f"export function {fn_name}(\n"
                f"  cache: ReadonlyMap<string, number>,\n"
                f"  key: string,\n"
                f"  {v1}: number,\n"
                f"): number {{\n"
                f"  const {v2} = cache.get(key);\n"
                f"  if ({v2} === undefined) {{\n"
                f"    return {v1};\n"
                f"  }}\n"
                f"  return {v2} * {c2};\n"
                f"}}\n"
            )
            test = (
                f'const m = new Map<string, number>([["x", 10]]); '
                f'if ({fn_name}(m, "x", 3) !== {10 * c2} || {fn_name}(m, "y", 3) !== 3) throw new Error("fail");\n'
            )
            all_muts = (
                MutationSpec("ts_generic_arg_mismatch", (("ReadonlyMap<string, number>", "ReadonlyMap<string, string>"),)),
                MutationSpec("ts_null_narrowing", ((f"  if ({v2} === undefined) {{\n    return {v1};\n  }}\n", ""),)),
                MutationSpec("ts_return_type", (("): number {", "): string {"),)),
                MutationSpec(
                    "ts_multi_hunk_3",
                    (
                        ("ReadonlyMap<string, number>", "ReadonlyMap<string, string>"),
                        (f"  {v1}: number,", f"  {v1}: string,"),
                        ("): number {", "): string {"),
                    ),
                ),
            )
            decls = (f"export function {fn_name}(",)

        muts = _select_two_mutations(all_muts, cycle) if mutations_per_cluster == 2 else tuple(all_muts[:mutations_per_cluster])
        clusters.append(
            CodeCluster(
                cluster_id=f"rft_ts_{i:04d}_{fn_name}",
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


def audit_triple_zero_leak(
    *,
    rft_train: Sequence[RepairTask],
    existing_eval: Sequence[RepairTask],
    hard_eval: Sequence[RepairTask],
    hard_val: Sequence[RepairTask],
) -> dict[str, Any]:
    """Audit strict 0-leak of `rft_train` against ALL 3 unseen sets (Existing 64, Hard 64, Hard Val 32)."""
    checks: dict[str, dict[str, Any]] = {
        "rft_train_vs_existing_eval": verify_zero_leak(rft_train, existing_eval),
        "rft_train_vs_hard_eval": verify_zero_leak(rft_train, hard_eval),
        "rft_train_vs_hard_val": verify_zero_leak(rft_train, hard_val),
        "existing_eval_vs_hard_eval": verify_zero_leak(existing_eval, hard_eval),
        "existing_eval_vs_hard_val": verify_zero_leak(existing_eval, hard_val),
        "hard_eval_vs_hard_val": verify_zero_leak(hard_eval, hard_val),
    }
    return {
        "zero_leak_passed": all(c["zero_leak_passed"] for c in checks.values()),
        "unique_train_clusters": len({t.cluster_id for t in rft_train}),
        "checks": checks,
    }


def _load_or_ref_tasks(
    jsonl_path: str | Path | None,
    fallback_clusters: Sequence[CodeCluster],
    split: str,
) -> list[RepairTask]:
    if jsonl_path is not None:
        return load_repair_tasks(jsonl_path)
    return [
        RepairTask(
            task_id=c.cluster_id,
            split=split,
            language=c.language,
            cluster_id=c.cluster_id,
            file_path=c.file_path,
            bug_category="ref",
            buggy_code=c.clean_code,
            fixed_code=c.clean_code,
            compiler_diag="",
        )
        for c in fallback_clusters
    ]


def build_rft_corpus_dataset(
    output_dir: str | Path,
    *,
    existing_eval_jsonl: str | Path | None = None,
    hard_eval_jsonl: str | Path | None = None,
    hard_val_jsonl: str | Path | None = None,
    existing_train_jsonl: str | Path | None = None,
    clusters_per_lang: int = 540,
    mutations_per_cluster: int = 2,
    max_sample_bytes: int = 1020,
    max_workers: int = 12,
    verify_tests: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Build, real-compiler verify, triple-zero-leak audit, and save the Phase 4 1,000+ cluster RFT pool."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    existing_eval = _load_or_ref_tasks(existing_eval_jsonl, (*RUST_EVAL_CLUSTERS, *TS_EVAL_CLUSTERS), "eval")
    hard_eval = _load_or_ref_tasks(hard_eval_jsonl, (*HARD_RUST_EVAL_CLUSTERS, *HARD_TS_EVAL_CLUSTERS), "eval")
    hard_val = _load_or_ref_tasks(hard_val_jsonl, (*HARD_RUST_VAL_CLUSTERS, *HARD_TS_VAL_CLUSTERS), "eval")
    existing_train = _load_or_ref_tasks(existing_train_jsonl, (*RUST_TRAIN_CLUSTERS, *TS_TRAIN_CLUSTERS), "train")

    # Build strict forbidden identifier set covering ALL 3 unseen splits + existing train declarations.
    forbidden = _collect_all_identifiers([*existing_eval, *hard_eval, *hard_val])
    for t in existing_train:
        forbidden.update(_extract_symbols(t.fixed_code))

    rs_clusters = generate_rft_rust_clusters(
        clusters_per_lang,
        seed=seed + 4101,
        forbidden_symbols=forbidden,
        mutations_per_cluster=mutations_per_cluster,
    )
    for c in rs_clusters:
        forbidden.update(_extract_symbols(c.clean_code))
    ts_clusters = generate_rft_ts_clusters(
        clusters_per_lang,
        seed=seed + 5201,
        forbidden_symbols=forbidden,
        mutations_per_cluster=mutations_per_cluster,
    )

    rft_tasks, train_warns = _compile_clusters(
        [*rs_clusters, *ts_clusters],
        seq_len=max_sample_bytes + 4,
        verify_tests=verify_tests,
        max_workers=max_workers,
        seed=seed,
    )
    if not rft_tasks:
        raise RuntimeError(f"RFT corpus synthesis produced 0 tasks! warnings={train_warns[:5]}")

    leak_report = audit_triple_zero_leak(
        rft_train=rft_tasks,
        existing_eval=existing_eval,
        hard_eval=hard_eval,
        hard_val=hard_val,
    )
    if not leak_report["zero_leak_passed"]:
        raise RuntimeError(f"Triple zero-leak audit FAILED: {json.dumps(leak_report, indent=2)}")

    rt_audit = verify_hunk_roundtrip_all(rft_tasks)
    if not rt_audit["all_passed"]:
        raise RuntimeError(f"Hunk roundtrip audit FAILED: {rt_audit['failures'][:5]}")

    save_repair_tasks(rft_tasks, out_root / "rft_train_pool.jsonl")

    sample_lens = [len(t.sample_bytes(add_bos_eos=True, repair_format="hunk")) for t in rft_tasks]
    stats = {
        "output_dir": str(out_root),
        "rft_train_pool": {
            "total": len(rft_tasks),
            "unique_clusters": len({t.cluster_id for t in rft_tasks}),
            "by_language": dict(sorted(Counter(t.language for t in rft_tasks).items())),
            "by_category": dict(sorted(Counter(f"{t.language}:{t.bug_category}" for t in rft_tasks).items())),
            "sample_bytes_mean": round(sum(sample_lens) / max(len(sample_lens), 1), 1),
            "sample_bytes_max": max(sample_lens) if sample_lens else 0,
            "max_sample_bytes_limit": max_sample_bytes,
        },
        "leak_check": leak_report,
        "hunk_roundtrip": rt_audit,
        "train_warnings_count": len(train_warns),
        "train_warnings_sample": train_warns[:10],
    }
    (out_root / "rft_dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (out_root / "triple_zero_leak_report.json").write_text(json.dumps(leak_report, indent=2), encoding="utf-8")
    return stats
