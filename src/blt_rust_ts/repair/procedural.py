"""Procedural standalone Rust 2021 & strict TypeScript program generator for Train diversity.

Generates structurally diverse, freshly named, standalone-compilable Rust & TS modules
(strictly tagged `split="train"` and disjoint from Held-out Eval symbols/clusters) so
Mid-training cannot memorize a small template bank and must learn a general byte-level
in-context copy-and-edit circuit from `<|diff_old|>` + `<|diag|>`.
"""

from __future__ import annotations

import numpy as np

from blt_rust_ts.repair.rust_corpus import CodeCluster, MutationSpec

_VERBS = (
    "calc", "scan", "fold", "trim", "pack", "pick", "rank", "wrap", "join", "find",
    "drop", "keep", "pull", "push", "swap", "clip", "step", "mark", "bind", "sort",
    "read", "emit", "load", "save", "diff", "fuse", "mask", "norm", "zoom", "seek",
)
_NOUNS = (
    "rate", "cost", "size", "span", "band", "peak", "tier", "zone", "port", "host",
    "node", "leaf", "edge", "path", "slug", "hash", "salt", "seed", "tick", "slot",
    "ring", "pool", "heap", "page", "line", "word", "char", "byte", "flag", "code",
    "item", "unit", "part", "form", "view", "pane", "card", "chip", "tile", "grid",
)
_TYPES = (
    "Metric", "Record", "Packet", "Header", "Cursor", "Window", "Bucket", "Ledger",
    "Ticket", "Parcel", "Sensor", "Signal", "Anchor", "Beacon", "Filter", "Router",
    "Buffer", "Stream", "Handle", "Config", "Policy", "Target", "Socket", "Worker",
    "Broker", "Loader", "Parser", "Mapper", "Scaler", "Runner",
)
_LOCAL_VARS = (
    "acc", "sum_v", "cur", "val", "res", "out", "cnt", "idx", "lim", "cap",
    "top", "low", "mid", "gap", "dif", "tot", "rem", "len_v", "hit", "num",
)

# High-diversity multi-word identifiers used when `use_diverse_local_vars=True`
# to teach byte-level copying of arbitrary unseen local names inside minimal hunk spans.
_DIVERSE_RUST_VARS = (
    "retry_ms", "batch_lim", "cache_key", "slot_id", "chunk_len", "queue_cap",
    "frame_cnt", "token_buf", "score_sum", "lease_ttl", "packet_sz", "header_val",
    "query_raw", "input_str", "drift_val", "metric_hi", "quota_rem", "gauge_cur",
    "shard_idx", "entry_ref", "burst_cap", "stage_num", "probe_cnt", "trace_seq",
    "pulse_gap", "stamp_ms", "grade_min", "pivot_pos", "width_px", "depth_max",
    "align_pad", "route_tag", "event_age", "field_off", "label_len", "block_crc",
    "worker_id", "epoch_seq", "slice_end", "group_key", "table_row", "meter_avg",
    "range_top", "index_pos", "delta_sum", "ratio_num", "clamp_hi", "guard_cnt",
)

_DIVERSE_TS_VARS = (
    "retryMs", "batchLimit", "cacheKey", "slotId", "chunkLen", "queueCap",
    "frameCount", "tokenBuf", "scoreSum", "leaseTtl", "packetSize", "headerVal",
    "queryRaw", "inputText", "driftVal", "metricHi", "quotaRem", "gaugeCur",
    "shardIdx", "entryRef", "burstCap", "stageNum", "probeCount", "traceSeq",
    "pulseGap", "stampMs", "gradeMin", "pivotPos", "widthPx", "depthMax",
    "alignPad", "routeTag", "eventAge", "fieldOff", "labelLen", "blockCrc",
    "workerId", "epochSeq", "sliceEnd", "groupKey", "tableRow", "meterAvg",
    "rangeTop", "indexPos", "deltaSum", "ratioNum", "clampHi", "guardCount",
)


def _fresh_snake(rng: np.random.Generator, used: set[str]) -> str:
    for _ in range(64):
        v = _VERBS[int(rng.integers(0, len(_VERBS)))]
        n = _NOUNS[int(rng.integers(0, len(_NOUNS)))]
        cand = f"{v}_{n}"
        if cand not in used:
            used.add(cand)
            return cand
    k = len(used)
    cand = f"op_fn_{k}"
    used.add(cand)
    return cand


def _fresh_camel(rng: np.random.Generator, used: set[str]) -> str:
    for _ in range(64):
        v = _VERBS[int(rng.integers(0, len(_VERBS)))]
        n = _NOUNS[int(rng.integers(0, len(_NOUNS)))]
        cand = f"{v}{n.capitalize()}"
        if cand not in used:
            used.add(cand)
            return cand
    k = len(used)
    cand = f"opFn{k}"
    used.add(cand)
    return cand


def _fresh_pascal(rng: np.random.Generator, used: set[str]) -> str:
    for _ in range(64):
        a = _TYPES[int(rng.integers(0, len(_TYPES)))]
        b = _NOUNS[int(rng.integers(0, len(_NOUNS)))].capitalize()
        cand = f"{a}{b}"
        if cand not in used:
            used.add(cand)
            return cand
    k = len(used)
    cand = f"ModelRec{k}"
    used.add(cand)
    return cand


def _pick_distinct_vars(
    rng: np.random.Generator,
    k: int,
    *,
    pool: tuple[str, ...] = _LOCAL_VARS,
    forbidden: set[str] | None = None,
) -> list[str]:
    if forbidden:
        avail = [v for v in pool if v not in forbidden]
        if len(avail) < k:
            avail = list(pool)
    else:
        avail = list(pool)
    idxs = rng.choice(len(avail), size=k, replace=False)
    return [avail[int(i)] for i in idxs]


def generate_procedural_rust_clusters(
    count: int = 80,
    *,
    seed: int = 1009,
    forbidden_symbols: set[str] | None = None,
    use_diverse_local_vars: bool = False,
    cluster_prefix: str = "rs_proc",
) -> list[CodeCluster]:
    """Generate `count` structurally diverse standalone Rust 2021 Train clusters."""
    rng = np.random.default_rng(seed)
    used: set[str] = set(forbidden_symbols or ())
    clusters: list[CodeCluster] = []
    var_pool = _DIVERSE_RUST_VARS if use_diverse_local_vars else _LOCAL_VARS

    for i in range(count):
        arch = i % 8
        fn_name = _fresh_snake(rng, used)
        v1, v2, v3 = _pick_distinct_vars(
            rng, 3, pool=var_pool, forbidden=used if use_diverse_local_vars else None
        )
        c1 = int(rng.integers(1, 25))
        c2 = int(rng.integers(2, 12))
        fpath = f"src/gen_rs/{fn_name}.rs"

        if arch == 0:
            # Accumulator loop with threshold & mut/type/semicolon/lint bugs.
            int_ty, alt_ty = ("i32", "usize") if i % 2 == 0 else ("i64", "u32")
            clean = (
                f"pub fn {fn_name}({v1}: &[{int_ty}], {v2}: {int_ty}) -> {int_ty} {{\n"
                f"    let mut {v3}: {int_ty} = {c1};\n"
                f"    for &x in {v1} {{\n"
                f"        if x >= {v2} {{\n"
                f"            {v3} += x * {c2};\n"
                f"        }}\n"
                f"    }}\n"
                f"    {v3}\n"
                f"}}\n"
            )
            test = f"fn main() {{ let _ = {fn_name}(&[1, 5, 9], 3); }}\n"
            muts = (
                MutationSpec("missing_mut", ((f"let mut {v3}: {int_ty} = {c1};", f"let {v3}: {int_ty} = {c1};"),)),
                MutationSpec("type_mismatch", ((f"-> {int_ty} {{", f"-> {alt_ty} {{"),)),
                MutationSpec("return_semicolon", ((f"    {v3}\n}}", f"    {v3};\n}}"),)),
                MutationSpec("multi_bug", ((f"let mut {v3}: {int_ty} = {c1};", f"let {v3}: {int_ty} = {c1};"), (f"    {v3}\n}}", f"    {v3};\n}}"))),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 1:
            # Option `?` and slice lookup.
            clean = (
                f"pub fn {fn_name}({v1}: &[i32], {v2}: usize) -> Option<i32> {{\n"
                f"    let {v3} = *{v1}.get({v2})?;\n"
                f"    if {v3} < {c1} {{\n"
                f"        return None;\n"
                f"    }}\n"
                f"    Some({v3} + {c2})\n"
                f"}}\n"
            )
            test = f"fn main() {{ assert_eq!({fn_name}(&[50], 0), Some(50 + {c2})); }}\n"
            muts = (
                MutationSpec("result_option", ((f"let {v3} = *{v1}.get({v2})?;", f"let {v3} = *{v1}.get({v2});"),)),
                MutationSpec("result_option", ((f"    Some({v3} + {c2})\n}}", f"    {v3} + {c2}\n}}"),)),
                MutationSpec("type_mismatch", (("-> Option<i32>", "-> Option<usize>"),)),
                MutationSpec("return_semicolon", ((f"    Some({v3} + {c2})\n}}", f"    Some({v3} + {c2});\n}}"),)),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 2:
            # Result parsing with map_err + `?`.
            clean = (
                f"pub fn {fn_name}({v1}: &str) -> Result<i32, String> {{\n"
                f"    let {v2}: i32 = {v1}.trim().parse().map_err(|_| \"invalid\".to_string())?;\n"
                f"    if {v2} > {c1 * 10} {{\n"
                f"        return Err(\"too large\".to_string());\n"
                f"    }}\n"
                f"    Ok({v2} + {c2})\n"
                f"}}\n"
            )
            test = f"fn main() {{ assert_eq!({fn_name}(\"4\"), Ok(4 + {c2})); }}\n"
            muts = (
                MutationSpec("result_option", ((".map_err(|_| \"invalid\".to_string())?;", ".map_err(|_| \"invalid\".to_string());"),)),
                MutationSpec("type_mismatch", (('return Err("too large".to_string());', 'return Err("too large");'),)),
                MutationSpec("return_semicolon", ((f"    Ok({v2} + {c2})\n}}", f"    Ok({v2} + {c2});\n}}"),)),
                MutationSpec("multi_bug", (('return Err("too large".to_string());', 'return Err("too large");'), (f"    Ok({v2} + {c2})\n}}", f"    Ok({v2} + {c2});\n}}"))),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 3:
            # HashMap / BTreeMap import + mut + entry update.
            use_btree = (i // 8) % 2 == 1
            map_ty = "BTreeMap" if use_btree else "HashMap"
            clean = (
                f"use std::collections::{map_ty};\n\n"
                f"pub fn {fn_name}({v1}: &[&str]) -> {map_ty}<String, usize> {{\n"
                f"    let mut {v2}: {map_ty}<String, usize> = {map_ty}::new();\n"
                f"    for &s in {v1} {{\n"
                f"        *{v2}.entry(s.to_string()).or_insert(0) += {c2};\n"
                f"    }}\n"
                f"    {v2}\n"
                f"}}\n"
            )
            test = f"fn main() {{ assert_eq!({fn_name}(&[\"k\"]).get(\"k\"), Some(&{c2})); }}\n"
            muts = (
                MutationSpec("missing_import_trait", ((f"use std::collections::{map_ty};\n\n", ""),)),
                MutationSpec("missing_mut", ((f"let mut {v2}:", f"let {v2}:"),)),
                MutationSpec("type_mismatch", ((f"-> {map_ty}<String, usize>", f"-> {map_ty}<String, u32>"),)),
                MutationSpec("multi_bug", ((f"use std::collections::{map_ty};\n\n", ""), (f"let mut {v2}:", f"let {v2}:"))),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 4:
            # Struct with derive(Clone, PartialEq) + ownership/move bug.
            ty_name = _fresh_pascal(rng, used)
            clean = (
                f"#[derive(Debug, Clone, PartialEq, Eq)]\n"
                f"pub struct {ty_name} {{\n"
                f"    pub {v1}: u32,\n"
                f"    pub {v2}: u32,\n"
                f"}}\n\n"
                f"pub fn {fn_name}(item: {ty_name}) -> ({ty_name}, u32) {{\n"
                f"    let {v3} = item.clone();\n"
                f"    let total = item.{v1} + item.{v2} * {c2};\n"
                f"    ({v3}, total)\n"
                f"}}\n"
            )
            test = f"fn main() {{ let (_, t) = {fn_name}({ty_name} {{ {v1}: 2, {v2}: 3 }}); assert_eq!(t, 2 + 3 * {c2}); }}\n"
            muts = (
                MutationSpec("missing_import_trait", (("#[derive(Debug, Clone, PartialEq, Eq)]\n", "#[derive(Debug, PartialEq, Eq)]\n"),)),
                MutationSpec("borrow_ownership", ((f"let {v3} = item.clone();", f"let {v3} = item;"),)),
                MutationSpec("type_mismatch", ((f"-> ({ty_name}, u32)", f"-> ({ty_name}, i32)"),)),
                MutationSpec("return_semicolon", ((f"    ({v3}, total)\n}}", f"    ({v3}, total);\n}}"),)),
            )
            decls = (f"pub struct {ty_name}", f"pub fn {fn_name}(")
        elif arch == 5:
            # Vec mutable borrow & push + borrow conflict.
            clean = (
                f"pub fn {fn_name}({v1}: &mut Vec<i32>, {v2}: i32) -> usize {{\n"
                f"    {v1}.push({v2} + {c1});\n"
                f"    {v1}.push({v2} * {c2});\n"
                f"    {v1}.len()\n"
                f"}}\n"
            )
            test = f"fn main() {{ let mut b = vec![1]; assert_eq!({fn_name}(&mut b, 2), 3); }}\n"
            muts = (
                MutationSpec("missing_mut", ((f"{v1}: &mut Vec<i32>", f"{v1}: &Vec<i32>"),)),
                MutationSpec("type_mismatch", ((f"{v2}: i32", f"{v2}: u32"),)),
                MutationSpec("borrow_ownership", ((f"    {v1}.push({v2} + {c1});", f"    let r = &{v1}[..];\n    {v1}.push({v2} + {c1});\n    let _ = r.len();"),)),
                MutationSpec("return_semicolon", ((f"    {v1}.len()\n}}", f"    {v1}.len();\n}}"),)),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 6:
            # String move-before-len ownership bug + lint warning.
            clean = (
                f"pub fn {fn_name}({v1}: String, {v2}: &str) -> (usize, String) {{\n"
                f"    let {v3} = {v1}.len();\n"
                f"    let mut buf = {v1};\n"
                f"    buf.push_str({v2});\n"
                f"    ({v3}, buf)\n"
                f"}}\n"
            )
            test = f"fn main() {{ assert_eq!({fn_name}(\"ab\".to_string(), \"c\"), (2, \"abc\".to_string())); }}\n"
            muts = (
                MutationSpec("borrow_ownership", ((f"    let {v3} = {v1}.len();\n    let mut buf = {v1};", f"    let mut buf = {v1};\n    let {v3} = {v1}.len();"),)),
                MutationSpec("missing_mut", (("let mut buf =", "let buf ="),)),
                MutationSpec("lint_warning", ((f"    let {v3} = {v1}.len();", f"    let mut {v3} = {v1}.len();"),), require_zero_warnings=True),
                MutationSpec("return_semicolon", ((f"    ({v3}, buf)\n}}", f"    ({v3}, buf);\n}}"),)),
            )
            decls = (f"pub fn {fn_name}(",)
        else:
            # HashSet unique count + lint warning.
            clean = (
                f"use std::collections::HashSet;\n\n"
                f"pub fn {fn_name}({v1}: &[i32]) -> usize {{\n"
                f"    let mut {v2}: HashSet<i32> = HashSet::new();\n"
                f"    for &x in {v1} {{\n"
                f"        if x > {c1} {{\n"
                f"            {v2}.insert(x);\n"
                f"        }}\n"
                f"    }}\n"
                f"    {v2}.len()\n"
                f"}}\n"
            )
            test = f"fn main() {{ assert_eq!({fn_name}(&[100, 100, 101]), 2); }}\n"
            muts = (
                MutationSpec("missing_import_trait", (("use std::collections::HashSet;\n\n", ""),)),
                MutationSpec("missing_mut", ((f"let mut {v2}:", f"let {v2}:"),)),
                MutationSpec("lint_warning", ((f"    for &x in {v1} {{", f"    let unused_lim = {c1};\n    for &x in {v1} {{"),), require_zero_warnings=True),
                MutationSpec("multi_bug", (("use std::collections::HashSet;\n\n", ""), (f"    {v2}.len()\n}}", f"    {v2}.len();\n}}"))),
            )
            decls = (f"pub fn {fn_name}(",)

        clusters.append(
            CodeCluster(
                cluster_id=f"{cluster_prefix}_{i:03d}_{fn_name}",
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


def generate_procedural_ts_clusters(
    count: int = 80,
    *,
    seed: int = 2027,
    forbidden_symbols: set[str] | None = None,
    use_diverse_local_vars: bool = False,
    cluster_prefix: str = "ts_proc",
) -> list[CodeCluster]:
    """Generate `count` structurally diverse standalone strict TypeScript Train clusters."""
    rng = np.random.default_rng(seed)
    used: set[str] = set(forbidden_symbols or ())
    clusters: list[CodeCluster] = []
    var_pool = _DIVERSE_TS_VARS if use_diverse_local_vars else _LOCAL_VARS

    for i in range(count):
        arch = i % 7
        fn_name = _fresh_camel(rng, used)
        ty_name = _fresh_pascal(rng, used)
        v1, v2, v3 = _pick_distinct_vars(
            rng, 3, pool=var_pool, forbidden=used if use_diverse_local_vars else None
        )
        c1 = int(rng.integers(1, 20))
        c2 = int(rng.integers(2, 10))
        fpath = f"src/gen_ts/{fn_name}.ts"

        if arch == 0:
            # Interface with readonly fields + numeric computation.
            clean = (
                f"export interface {ty_name} {{\n"
                f"  readonly {v1}: number;\n"
                f"  readonly {v2}: number;\n"
                f"}}\n\n"
                f"export function {fn_name}(row: {ty_name}): number {{\n"
                f"  return row.{v1} * {c2} + row.{v2} + {c1};\n"
                f"}}\n"
            )
            test = f"if ({fn_name}({{ {v1}: 2, {v2}: 3 }}) !== 2 * {c2} + 3 + {c1}) throw new Error('fail');\n"
            muts = (
                MutationSpec("ts_property_typo", ((f"row.{v2}", f"row.{v2}s"),)),
                MutationSpec("ts_return_type", (("): number {", "): string {"),)),
                MutationSpec("ts_readonly_violation", (("  return row.", f"  row.{v1} += 1;\n  return row."),)),
                MutationSpec("ts_multi_bug", ((f"row.{v2}", f"row.{v2}s"), ("): number {", "): string {"))),
            )
            decls = (f"export interface {ty_name}", f"export function {fn_name}(")
        elif arch == 1:
            # Strict null/undefined narrowing on optional string.
            clean = (
                f"export function {fn_name}({v1}: string | undefined, {v2}: string): string {{\n"
                f"  if ({v1} === undefined) {{\n"
                f"    return {v2};\n"
                f"  }}\n"
                f"  const {v3} = {v1}.trim();\n"
                f"  return {v3}.length > 0 ? {v3} : {v2};\n"
                f"}}\n"
            )
            test = f"if ({fn_name}(' hi ', 'x') !== 'hi' || {fn_name}(undefined, 'x') !== 'x') throw new Error('fail');\n"
            muts = (
                MutationSpec("ts_null_narrowing", ((f"  if ({v1} === undefined) {{\n    return {v2};\n  }}\n", ""),)),
                MutationSpec("ts_property_typo", ((f"{v3}.length", f"{v3}.lenght"),)),
                MutationSpec("ts_return_type", (("): string {", "): number {"),)),
                MutationSpec("ts_multi_bug", ((f"  if ({v1} === undefined) {{\n    return {v2};\n  }}\n", ""), (f"{v3}.length", f"{v3}.lenght"))),
            )
            decls = (f"export function {fn_name}(",)
        elif arch == 2:
            # Generic constraint `T extends { readonly field: number }`.
            clean = (
                f"export function {fn_name}<T extends {{ readonly {v1}: number }}>(items: readonly T[]): number {{\n"
                f"  let {v2} = {c1};\n"
                f"  for (const item of items) {{\n"
                f"    {v2} += item.{v1};\n"
                f"  }}\n"
                f"  return {v2};\n"
                f"}}\n"
            )
            test = f"if ({fn_name}([{{ {v1}: 4 }}, {{ {v1}: 6 }}]) !== {c1} + 10) throw new Error('fail');\n"
            muts = (
                MutationSpec("ts_generic_arg_mismatch", ((f"T extends {{ readonly {v1}: number }}", "T"),)),
                MutationSpec("ts_type_mismatch", ((f"let {v2} = {c1};", f'let {v2}: string = "{c1}";'),)),
                MutationSpec("ts_readonly_violation", (("  for (const item of items) {", "  items.pop();\n  for (const item of items) {"),)),
                MutationSpec("ts_multi_bug", ((f"T extends {{ readonly {v1}: number }}", "T"), (f"let {v2} = {c1};", f'let {v2}: string = "{c1}";'))),
            )
            decls = (f"export function {fn_name}<",)
        elif arch == 3:
            # Readonly array transform without mutating input.
            clean = (
                f"export function {fn_name}({v1}: readonly number[]): number[] {{\n"
                f"  const {v2}: number[] = [];\n"
                f"  for (const n of {v1}) {{\n"
                f"    {v2}.push(n * {c2} + {c1});\n"
                f"  }}\n"
                f"  return {v2};\n"
                f"}}\n"
            )
            test = f"if ({fn_name}([1, 2]).join(',') !== '{c2 + c1},{2 * c2 + c1}') throw new Error('fail');\n"
            muts = (
                MutationSpec("ts_readonly_violation", ((f"  for (const n of {v1}) {{", f"  {v1}.push(0);\n  for (const n of {v1}) {{"),)),
                MutationSpec("ts_type_mismatch", ((f"const {v2}: number[] = [];", f"const {v2}: string[] = [];"),)),
                MutationSpec("ts_return_type", (("): number[] {", "): string[] {"),)),
                MutationSpec("ts_property_typo", ((f"{v2}.push(", f"{v2}.pus("),)),
            )
            decls = (f"export function {fn_name}(",)
        elif arch == 4:
            # Readonly Record lookup with undefined check.
            clean = (
                f"export function {fn_name}(bag: Readonly<Record<string, number | undefined>>, key: string): number {{\n"
                f"  const {v1} = bag[key];\n"
                f"  if ({v1} === undefined) {{\n"
                f"    return {c1};\n"
                f"  }}\n"
                f"  return {v1} + {c2};\n"
                f"}}\n"
            )
            test = f"if ({fn_name}({{ a: 5 }}, 'a') !== 5 + {c2} || {fn_name}({{}}, 'a') !== {c1}) throw new Error('fail');\n"
            muts = (
                MutationSpec("ts_null_narrowing", ((f"  if ({v1} === undefined) {{\n    return {c1};\n  }}\n", ""),)),
                MutationSpec("ts_readonly_violation", ((f"  const {v1} = bag[key];", f"  bag[key] = 0;\n  const {v1} = bag[key];"),)),
                MutationSpec("ts_return_type", (("): number {", "): boolean {"),)),
                MutationSpec("ts_multi_bug", ((f"  if ({v1} === undefined) {{\n    return {c1};\n  }}\n", ""), ("): number {", "): boolean {"))),
            )
            decls = (f"export function {fn_name}(",)
        elif arch == 5:
            # Generic container interface + mapper.
            clean = (
                f"export interface {ty_name}<T> {{\n"
                f"  readonly {v1}: T;\n"
                f"  readonly tag: string;\n"
                f"}}\n\n"
                f"export function {fn_name}<A, B>(box: {ty_name}<A>, fn: (x: A) => B): {ty_name}<B> {{\n"
                f"  return {{ {v1}: fn(box.{v1}), tag: box.tag }};\n"
                f"}}\n"
            )
            test = f"const r = {fn_name}({{ {v1}: 3, tag: 't' }}, (n) => n + 1); if (r.{v1} !== 4) throw new Error('fail');\n"
            muts = (
                MutationSpec("ts_generic_arg_mismatch", ((f"): {ty_name}<B> {{", f"): {ty_name}<A> {{"),)),
                MutationSpec("ts_generic_arg_mismatch", (("fn: (x: A) => B", "fn: (x: B) => A"),)),
                MutationSpec("ts_property_typo", (("box.tag", "box.tags"),)),
                MutationSpec("ts_readonly_violation", (("  return {", '  box.tag = "";\n  return {'),)),
            )
            decls = (f"export interface {ty_name}<", f"export function {fn_name}<")
        else:
            # Discriminated union / nullable number narrowing.
            clean = (
                f"export interface {ty_name} {{\n"
                f"  readonly {v1}: number;\n"
                f"  readonly {v2}: number | null;\n"
                f"}}\n\n"
                f"export function {fn_name}(item: {ty_name}): number {{\n"
                f"  if (item.{v2} === null) {{\n"
                f"    return item.{v1};\n"
                f"  }}\n"
                f"  return item.{v1} + item.{v2} + {c1};\n"
                f"}}\n"
            )
            test = f"if ({fn_name}({{ {v1}: 2, {v2}: 3 }}) !== 5 + {c1} || {fn_name}({{ {v1}: 2, {v2}: null }}) !== 2) throw new Error('fail');\n"
            muts = (
                MutationSpec("ts_null_narrowing", ((f"  if (item.{v2} === null) {{\n    return item.{v1};\n  }}\n", ""),)),
                MutationSpec("ts_return_type", (("): number {", "): string {"),)),
                MutationSpec("ts_property_typo", ((f"item.{v1} + item.{v2}", f"item.{v1} + item.{v2}Val"),)),
                MutationSpec("ts_multi_bug", ((f"  if (item.{v2} === null) {{\n    return item.{v1};\n  }}\n", ""), ("): number {", "): string {"))),
            )
            decls = (f"export interface {ty_name}", f"export function {fn_name}(")

        clusters.append(
            CodeCluster(
                cluster_id=f"{cluster_prefix}_{i:03d}_{fn_name}",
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
