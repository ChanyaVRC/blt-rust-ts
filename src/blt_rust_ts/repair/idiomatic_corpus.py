"""Phase 10 practical idiomatic repair corpus generator and Quintuple Zero-Leak audit.

Generates 500-800+ (default 600: 300 Rust + 300 TypeScript, 1,200 tasks) independent clusters
targeting real-world idiomatic code repairs while STRICTLY preserving all public API signatures:
  - 100% public API signature preservation (`check_public_api_preserved(...) == True`)
  - 0% unnatural literal stubs (`assess_quality(...).has_unnatural_stub == False`)
  - Real `rustc --edition=2021` / `tsc --noEmit --strict` + strict hidden behavioral unit tests
    (designed so `'null'` stubs or public signature mutations ALWAYS fail compilation or tests)
  - 100% lossless Hunk Diff roundtrip (`<= max_sample_bytes`)
  - Strict Quintuple Zero-Leak Audit (`audit_quintuple_zero_leak`) verifying 0 overlap across ALL 5 sets:
      1. Existing 64 (`existing_eval`)
      2. Hard 64 (`hard_eval`)
      3. Hard Val Select 32 (`hard_val`)
      4. Local Demo 5 (`rate_quota.rs`, `normalize_tag.ts`, `ledger_batch.rs`, `session_token.ts`, `invoice_calc.ts`)
      5. Owner Real-World Demo 4 (`retry_budget.rs`, `find_first_positive.rs`, `format_user_label.ts`, `sum_scores.ts`)
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from blt_rust_ts.repair.api_guard import assess_quality, check_public_api_preserved
from blt_rust_ts.repair.dataset import (
    _extract_symbols,
    _norm_code_hash,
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
from blt_rust_ts.repair.multiline_corpus import (
    DEMO5_AUDIT_SIGNATURES,
    load_demo5_reference_tasks,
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

# Canonical audit signatures of the 4 unseen owner real-world demo files (metadata/hashes/symbols only,
# never demo source code) so Quintuple Zero-Leak Audit runs identically on local & cloud hosts.
OWNER_DEMO4_AUDIT_SIGNATURES: dict[str, dict[str, Any]] = {
    "find_first_positive.rs": {
        "language": "rust",
        "symbols": ("first_positive",),
        "norm_sha256": "f3feb4834dddb5654a2e751bfa12b81745cca132f8b7fe9274175b5bbe40d133",
    },
    "format_user_label.ts": {
        "language": "typescript",
        "symbols": ("formatUserLabel",),
        "norm_sha256": "3736e771921fd5391f80f57ce3603ef8456a1a6e05c058e602765a70ee90d7c5",
    },
    "retry_budget.rs": {
        "language": "rust",
        "symbols": ("count_exceeded",),
        "norm_sha256": "e40b2695789253712f4525dda53b3102533e0efc2146ee41e8e1fccfc0e513fd",
    },
    "sum_scores.ts": {
        "language": "typescript",
        "symbols": ("ScoreEntry", "sumScores"),
        "norm_sha256": "c335270e4829f5909f9f8f059f9452fb652b3a4a562671d99b7767d2ec298089",
    },
}

_ID_DOMAINS = (
    "billing", "catalog", "dispatch", "metrics", "routing", "storage",
    "telemetry", "planner", "ledgerx", "watcher", "courier", "harbor",
    "freight", "archive", "sandbox", "gateway",
)

_ID_VERBS = (
    "accept", "adjust", "anchor", "append", "assess", "assign", "attach", "audit",
    "balance", "bind", "boost", "bridge", "bucket", "bundle", "cancel", "capture",
    "charge", "clear", "clip", "coalesce", "collect", "combine", "compact", "compare",
    "compile", "compose", "confirm", "convert", "credit", "decode", "deduct", "default",
    "deliver", "derive", "detect", "digest", "direct", "encode", "enrich", "ensure",
    "enroll", "evaluate", "expand", "export", "filter", "finalize", "finish", "flatten",
    "fold", "gather", "handle", "harvest", "hydrate", "import", "ingest", "inspect",
    "invoke", "issue", "locate", "lookup", "manage", "map", "measure", "mediate",
    "migrate", "mirror", "modify", "monitor", "narrow", "notify", "obtain", "offset",
    "pack", "parse", "perform", "persist", "pick", "pin", "polish", "prepare",
    "preview", "process", "project", "promote", "publish", "pull", "queue", "rank",
    "read", "reconcile", "record", "recover", "reduce", "refine", "refresh", "register",
    "render", "repair", "replace", "report", "request", "require", "reserve", "resolve",
    "restore", "retain", "review", "revise", "sample", "sanitize", "scan", "schedule",
    "seal", "search", "select", "settle", "shrink", "signal", "smooth", "snap",
    "sort", "stamp", "start", "stitch", "stream", "submit", "summarize", "supply",
    "sync", "tag", "target", "throttle", "tidy", "toggle", "total", "transfer",
    "trim", "truncate", "unpack", "update", "upgrade", "validate", "verify", "wrap",
)

_ID_NOUNS = (
    "account", "action", "address", "agent", "alarm", "alias", "amount", "answer",
    "asset", "attempt", "author", "avatar", "badge", "banner", "batch", "beacon",
    "billing", "block", "border", "branch", "broker", "buffer", "bundle", "buyer",
    "cache", "caller", "campus", "candle", "canvas", "carbon", "career", "cargo",
    "channel", "chapter", "charge", "client", "clock", "cluster", "cohort", "column",
    "commit", "config", "cookie", "coupon", "course", "credit", "cursor", "custom",
    "daemon", "dealer", "debit", "device", "digest", "domain", "driver", "editor",
    "effect", "effort", "engine", "entity", "epoch", "errata", "estate", "event",
    "export", "factor", "faucet", "feeder", "filter", "flight", "folder", "footer",
    "format", "forum", "frame", "funnel", "gadget", "garden", "gender", "glider",
    "handle", "harbor", "header", "health", "height", "helper", "holder", "hourly",
    "impact", "import", "income", "indent", "inform", "ingest", "injury", "inland",
    "input", "insert", "intent", "island", "issuer", "jacket", "kernel", "keypad",
    "ladder", "layout", "leader", "league", "legacy", "legend", "length", "lesson",
    "letter", "locker", "logger", "lookup", "magnet", "mailer", "manual", "margin",
    "marker", "market", "master", "matrix", "matter", "member", "memory", "mentor",
    "method", "metric", "middle", "mirror", "mobile", "module", "moment", "motion",
    "native", "nearby", "needle", "nested", "notice", "number", "object", "office",
    "offset", "option", "oracle", "origin", "outlet", "output", "packet", "paddle",
    "parcel", "parent", "parser", "patent", "patron", "payout", "pencil", "period",
    "permit", "person", "phrase", "picket", "pickup", "pillar", "planet", "player",
    "plugin", "pocket", "policy", "portal", "poster", "prefix", "preset", "primer",
    "profit", "prompt", "proper", "public", "pulley", "quorum", "radius", "random",
    "rating", "reader", "reason", "rebate", "recall", "recipe", "record", "region",
    "reject", "relief", "reload", "remark", "remedy", "remote", "render", "rental",
    "repair", "repeat", "replay", "report", "rescue", "resort", "result", "retail",
    "return", "reveal", "review", "reward", "ribbon", "riddle", "ripple", "rocket",
    "roster", "router", "runner", "saddle", "safety", "salary", "sample", "scalar",
    "schema", "scheme", "school", "screen", "script", "scroll", "search", "season",
    "second", "secret", "sector", "seller", "sender", "sensor", "series", "server",
    "shadow", "shield", "shifter", "signal", "silver", "simple", "singer", "sketch",
    "sleeve", "slider", "socket", "solver", "source", "spacer", "spider", "splice",
    "spline", "sponge", "sprint", "square", "stable", "staple", "status", "steady",
    "stream", "street", "stride", "strike", "string", "stripe", "stroke", "studio",
    "submit", "subset", "suburb", "suffix", "summer", "summit", "supply", "survey",
    "switch", "symbol", "system", "tablet", "tackle", "talent", "target", "tariff",
    "teller", "temple", "tenant", "tender", "tensor", "tester", "tether", "theory",
    "thread", "thrive", "ticket", "timber", "timing", "tinker", "tissue", "toggle",
    "tracer", "trader", "trails", "trains", "treaty", "trench", "tribal", "triage",
    "triple", "tripod", "trophy", "tunnel", "turret", "turtle", "tuxedo", "tycoon",
    "umpire", "unison", "update", "uphold", "upload", "uptime", "upward", "urgent",
    "usable", "utmost", "vacuum", "valley", "valour", "values", "vanish", "vector",
    "velvet", "vendor", "verify", "vertex", "vessel", "viewer", "violet", "virtue",
    "vision", "visual", "volume", "voters", "voyage", "waiver", "walker", "wallet",
    "walnut", "warden", "warmth", "wealth", "weaver", "weekly", "weight", "widget",
    "window", "winner", "winter", "wiring", "wisdom", "wizard", "worker", "wright",
    "writer", "yellow", "zenith", "zephyr", "zipper", "zodiac",
)

_RS_LOCAL_VARS = (
    "acc", "total", "tally", "found", "chosen", "picked", "limit", "floor",
    "delta", "span", "quota", "units", "items", "marks", "ranks", "steps",
    "slack", "bonus", "extra", "guard", "ratio", "level", "scale", "depth",
)

_TS_LOCAL_VARS = (
    "acc", "total", "tally", "found", "chosen", "picked", "limit", "floor",
    "delta", "span", "quota", "units", "items", "marks", "ranks", "steps",
    "slack", "bonus", "extra", "guard", "ratio", "level", "scale", "depth",
)


def _banned_filenames() -> set[str]:
    return set(DEMO5_AUDIT_SIGNATURES.keys()) | set(OWNER_DEMO4_AUDIT_SIGNATURES.keys())


def _fresh_ident(
    rng: np.random.Generator,
    used: set[str],
    *,
    style: str,
    tag_idx: int,
) -> str:
    banned_files = _banned_filenames()
    for _ in range(512):
        v = _ID_VERBS[int(rng.integers(0, len(_ID_VERBS)))]
        n = _ID_NOUNS[int(rng.integers(0, len(_ID_NOUNS)))]
        if style == "snake":
            cand = f"{v}_{n}"
        elif style == "camel":
            cand = f"{v}{n.capitalize()}"
        else:
            cand = f"{v.capitalize()}{n.capitalize()}"
        if cand not in used and f"{cand}.rs" not in banned_files and f"{cand}.ts" not in banned_files:
            used.add(cand)
            return cand
    for extra in range(10000):
        v = _ID_VERBS[(tag_idx + extra) % len(_ID_VERBS)]
        n = _ID_NOUNS[(tag_idx * 13 + extra) % len(_ID_NOUNS)]
        if style == "snake":
            cand = f"{v}_{n}_p10_{tag_idx}_{extra}"
        elif style == "camel":
            cand = f"{v}{n.capitalize()}P10{tag_idx}X{extra}"
        else:
            cand = f"{v.capitalize()}{n.capitalize()}P10{tag_idx}X{extra}"
        if cand not in used:
            used.add(cand)
            return cand
    raise RuntimeError("Exhausted idiomatic identifier pool")


def _pick_vars(rng: np.random.Generator, pool: tuple[str, ...], k: int) -> list[str]:
    idxs = rng.choice(len(pool), size=k, replace=False)
    return [pool[int(i)] for i in idxs]


def load_owner_demo4_reference_tasks(owner_demo_dir: str | Path | None = None) -> list[RepairTask]:
    """Load canonical reference descriptors for the 4 unseen owner real-world demo files."""
    refs: list[RepairTask] = []
    root = Path(owner_demo_dir) if owner_demo_dir is not None else None
    for fname, sig in sorted(OWNER_DEMO4_AUDIT_SIGNATURES.items()):
        lang = str(sig["language"])
        syms = tuple(sig["symbols"])
        expected_hash = str(sig["norm_sha256"])
        if root is not None and (root / fname).is_file():
            raw = (root / fname).read_text(encoding="utf-8")
            live_hash = _norm_code_hash(raw)
            live_syms = _extract_symbols(raw)
            if live_hash != expected_hash:
                raise RuntimeError(f"OwnerDemo4 hash mismatch for {fname}: {live_hash} != {expected_hash}")
            if not set(syms).issubset(live_syms):
                raise RuntimeError(
                    f"OwnerDemo4 symbol mismatch for {fname}: expected {syms}, got {sorted(live_syms)}"
                )
            code_stub = raw
        else:
            lines: list[str] = []
            for s in syms:
                if lang == "rust":
                    lines.append(f"pub struct {s} {{}}" if s[0].isupper() else f"pub fn {s}() {{}}")
                else:
                    lines.append(
                        f"export interface {s} {{}}" if s[0].isupper() else f"export function {s}(): void {{}}"
                    )
            code_stub = "\n".join(lines) + "\n"
        refs.append(
            RepairTask(
                task_id=f"owner_demo4__{Path(fname).stem}",
                split="eval",
                language=lang,
                cluster_id=f"owner_demo4_{Path(fname).stem}",
                file_path=f"owner_demo4/{fname}",
                bug_category="owner_demo4_ref",
                buggy_code=code_stub,
                fixed_code=code_stub,
                compiler_diag="",
                metadata={"demo5_norm_sha256": expected_hash, "demo5_filename": fname},
            )
        )
    return refs


def _audit_against_signature_set(
    train_tasks: Sequence[RepairTask],
    ref_tasks: Sequence[RepairTask],
    signatures: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Audit strict 0-overlap against a canonical holdout set on clusters, paths, basenames, hashes, and symbols."""
    base_check = verify_zero_leak(train_tasks, ref_tasks)

    train_filenames = {Path(t.file_path).name for t in train_tasks}
    ref_filenames = {Path(t.file_path).name for t in ref_tasks} | set(signatures.keys())
    filename_overlap = sorted(train_filenames & ref_filenames)

    ref_hashes = {str(sig["norm_sha256"]) for sig in signatures.values()}
    for rt in ref_tasks:
        h_meta = rt.metadata.get("demo5_norm_sha256")
        if isinstance(h_meta, str) and h_meta:
            ref_hashes.add(h_meta)
    train_hashes = {_norm_code_hash(t.fixed_code) for t in train_tasks} | {
        _norm_code_hash(t.buggy_code) for t in train_tasks
    }
    hash_overlap = sorted(train_hashes & ref_hashes)

    ref_syms: set[str] = set()
    for sig in signatures.values():
        ref_syms.update(sig["symbols"])
    for rt in ref_tasks:
        ref_syms.update(_extract_symbols(rt.fixed_code))
        ref_syms.update(_extract_symbols(rt.buggy_code))

    train_syms: set[str] = set()
    for t in train_tasks:
        train_syms.update(_extract_symbols(t.fixed_code))
        train_syms.update(_extract_symbols(t.buggy_code))
    sym_overlap = sorted(train_syms & ref_syms)

    passed = (
        bool(base_check["zero_leak_passed"])
        and len(filename_overlap) == 0
        and len(hash_overlap) == 0
        and len(sym_overlap) == 0
    )
    return {
        **base_check,
        "zero_leak_passed": passed,
        "filename_overlap": filename_overlap,
        "norm_hash_overlap": hash_overlap,
        "exported_symbol_overlap": sorted(set(base_check["exported_symbol_overlap"]) | set(sym_overlap)),
    }


def audit_quintuple_zero_leak(
    *,
    train_tasks: Sequence[RepairTask],
    existing_eval: Sequence[RepairTask],
    hard_eval: Sequence[RepairTask],
    hard_val: Sequence[RepairTask],
    demo5_tasks: Sequence[RepairTask] | None = None,
    owner_demo4_tasks: Sequence[RepairTask] | None = None,
    demo_dir: str | Path | None = None,
    owner_demo_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Verify ZERO overlap against ALL 5 unseen sets (Existing64, Hard64, HardVal32, Demo5, OwnerDemo4)."""
    d5 = list(demo5_tasks) if demo5_tasks is not None else load_demo5_reference_tasks(demo_dir)
    o4 = list(owner_demo4_tasks) if owner_demo4_tasks is not None else load_owner_demo4_reference_tasks(owner_demo_dir)

    rep_existing = verify_zero_leak(train_tasks, existing_eval)
    rep_hard = verify_zero_leak(train_tasks, hard_eval)
    rep_val = verify_zero_leak(train_tasks, hard_val)
    rep_demo5 = _audit_against_signature_set(train_tasks, d5, DEMO5_AUDIT_SIGNATURES)
    rep_owner4 = _audit_against_signature_set(train_tasks, o4, OWNER_DEMO4_AUDIT_SIGNATURES)

    all_passed = bool(
        rep_existing["zero_leak_passed"]
        and rep_hard["zero_leak_passed"]
        and rep_val["zero_leak_passed"]
        and rep_demo5["zero_leak_passed"]
        and rep_owner4["zero_leak_passed"]
    )
    return {
        "zero_leak_passed": all_passed,
        "train_count": len(train_tasks),
        "vs_existing_eval": rep_existing,
        "vs_hard_eval": rep_hard,
        "vs_hard_val": rep_val,
        "vs_demo5": rep_demo5,
        "vs_owner_demo4": rep_owner4,
    }


def generate_idiomatic_rust_clusters(
    count: int = 300,
    *,
    seed: int = 10101,
    forbidden_symbols: set[str] | None = None,
    mutations_per_cluster: int = 2,
) -> list[CodeCluster]:
    """Generate `count` independent Rust idiomatic body-repair clusters (100% pub API preserved)."""
    rng = np.random.default_rng(seed)
    used = set(forbidden_symbols or ())
    clusters: list[CodeCluster] = []

    for i in range(count):
        arch = i % 12
        dom = _ID_DOMAINS[i % len(_ID_DOMAINS)]
        fn_name = _fresh_ident(rng, used, style="snake", tag_idx=i)
        ty_name = _fresh_ident(rng, used, style="pascal", tag_idx=i + 1000)
        file_stem = _fresh_ident(rng, used, style="snake", tag_idx=i + 2000)
        v1, v2, v3 = _pick_vars(rng, _RS_LOCAL_VARS, 3)
        c1 = int(rng.integers(1, 9))
        c2 = int(rng.integers(2, 12))
        fpath = f"src/{dom}/{file_stem}.rs"

        if arch == 0:
            # Iterator `.find(...)` returning Option<i32> inside `pub fn -> i32`: fix body with `.unwrap_or(...)`!
            clean = (
                f"pub fn {fn_name}(values: &[i32], threshold: i32) -> i32 {{\n"
                f"    let {v1} = values.iter().copied().find(|&x| x > threshold).unwrap_or(0);\n"
                f"    {v1}\n"
                f"}}\n"
            )
            test = (
                f"fn main() {{\n"
                f"    assert_eq!({fn_name}(&[-3, 0, {c1}, {c1 + 5}], 0), {c1});\n"
                f"    assert_eq!({fn_name}(&[-5, -1], 0), 0);\n"
                f"}}\n"
            )
            all_muts = (
                MutationSpec(
                    "rs_id_option_find_unwrap_or",
                    ((".find(|&x| x > threshold).unwrap_or(0);", ".find(|&x| x > threshold);"),),
                ),
                MutationSpec(
                    "rs_id_iter_copied_unwrap",
                    ((".iter().copied().find(|&x| x > threshold).unwrap_or(0);", ".iter().find(|&&x| x > threshold);"),),
                ),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 1:
            # Slice `.first()` / `.get(idx)` Option<&i32> -> i32 via `.copied().unwrap_or(fallback)`
            clean = (
                f"pub fn {fn_name}(items: &[i32], idx: usize, fallback: i32) -> i32 {{\n"
                f"    let {v1}: i32 = items.get(idx).copied().unwrap_or(fallback);\n"
                f"    {v1} + {c1}\n"
                f"}}\n"
            )
            test = (
                f"fn main() {{\n"
                f"    assert_eq!({fn_name}(&[4, 9, 2], 1, 0), {9 + c1});\n"
                f"    assert_eq!({fn_name}(&[4], 5, 3), {3 + c1});\n"
                f"}}\n"
            )
            all_muts = (
                MutationSpec(
                    "rs_id_slice_get_unwrap_or",
                    (("items.get(idx).copied().unwrap_or(fallback);", "items.get(idx);"),),
                ),
                MutationSpec(
                    "rs_id_slice_get_ref_unwrap",
                    (("items.get(idx).copied().unwrap_or(fallback);", "items.get(idx).unwrap_or(&fallback);"),),
                ),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 2:
            # BTreeMap::get Option<&u32> -> u32 inside pub fn
            clean = (
                f"use std::collections::BTreeMap;\n\n"
                f"pub fn {fn_name}(table: &BTreeMap<String, u32>, key: &str, base: u32) -> u32 {{\n"
                f"    let {v1}: u32 = table.get(key).copied().unwrap_or(0);\n"
                f"    base + {v1} + {c1}\n"
                f"}}\n"
            )
            test = (
                f"fn main() {{\n"
                f'    let mut m = std::collections::BTreeMap::new();\n'
                f'    m.insert("k".to_string(), 7);\n'
                f'    assert_eq!({fn_name}(&m, "k", 2), {9 + c1});\n'
                f'    assert_eq!({fn_name}(&m, "missing", 2), {2 + c1});\n'
                f"}}\n"
            )
            all_muts = (
                MutationSpec(
                    "rs_id_map_get_unwrap_or",
                    (("table.get(key).copied().unwrap_or(0);", "table.get(key);"),),
                ),
                MutationSpec(
                    "rs_id_map_get_ref_mismatch",
                    (("table.get(key).copied().unwrap_or(0);", "table.get(key).unwrap_or(&0);"),),
                ),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 3:
            # str::parse::<i32>() Result inside `pub fn -> i32` -> `.unwrap_or(fallback)`
            clean = (
                f"pub fn {fn_name}(raw: &str, fallback: i32) -> i32 {{\n"
                f"    let {v1} = raw.trim().parse::<i32>().unwrap_or(fallback);\n"
                f"    {v1}.max(0) + {c1}\n"
                f"}}\n"
            )
            test = (
                f"fn main() {{\n"
                f'    assert_eq!({fn_name}(" 14 ", 2), {14 + c1});\n'
                f'    assert_eq!({fn_name}("bad", 5), {5 + c1});\n'
                f"}}\n"
            )
            all_muts = (
                MutationSpec(
                    "rs_id_parse_unwrap_or",
                    (("raw.trim().parse::<i32>().unwrap_or(fallback);", "raw.trim().parse::<i32>();"),),
                ),
                MutationSpec(
                    "rs_id_parse_question_in_non_result",
                    (("raw.trim().parse::<i32>().unwrap_or(fallback);", "raw.trim().parse::<i32>()?;"),),
                ),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 4:
            # Result<i32, String> body repair using `.map_err(...)` + `?` (preserving pub fn signature)
            clean = (
                f"pub fn {fn_name}(raw: &str, add: i32) -> Result<i32, String> {{\n"
                f'    let {v1} = raw.trim().parse::<i32>().map_err(|e| e.to_string())?;\n'
                f"    Ok({v1} + add + {c1})\n"
                f"}}\n"
            )
            test = (
                f"fn main() {{\n"
                f'    assert_eq!({fn_name}("10", 3).unwrap(), {13 + c1});\n'
                f'    assert!({fn_name}("xyz", 3).is_err());\n'
                f"}}\n"
            )
            all_muts = (
                MutationSpec(
                    "rs_id_result_map_err_q",
                    (('parse::<i32>().map_err(|e| e.to_string())?;', "parse::<i32>()?;"),),
                ),
                MutationSpec(
                    "rs_id_result_ok_wrap",
                    ((f"Ok({v1} + add + {c1})", f"{v1} + add + {c1}"),),
                ),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 5:
            # Option<&str> inside `pub fn -> String` using `if let Some` / `.unwrap_or("")`
            clean = (
                f"pub fn {fn_name}(label: Option<&str>) -> String {{\n"
                f'    let {v1} = label.unwrap_or("").trim();\n'
                f"    {v1}.to_uppercase()\n"
                f"}}\n"
            )
            test = (
                f"fn main() {{\n"
                f'    assert_eq!({fn_name}(Some("  hello ")), "HELLO");\n'
                f'    assert_eq!({fn_name}(None), "");\n'
                f"}}\n"
            )
            all_muts = (
                MutationSpec(
                    "rs_id_option_str_unwrap_or",
                    (('label.unwrap_or("").trim();', "label.trim();"),),
                ),
                MutationSpec(
                    "rs_id_option_str_missing_unwrap",
                    ((f"    let {v1} = label.unwrap_or(\"\").trim();\n    {v1}.to_uppercase()", "    label.map(|s| s.trim().to_uppercase())"),),
                ),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 6:
            # Missing `mut` on local accumulator / Vec inside preserved pub fn
            clean = (
                f"pub fn {fn_name}(nums: &[u64], cap: u64) -> (usize, u64) {{\n"
                f"    let mut {v1} = 0usize;\n"
                f"    let mut {v2} = 0u64;\n"
                f"    for &n in nums {{\n"
                f"        if n <= cap {{\n"
                f"            {v1} += 1;\n"
                f"            {v2} += n;\n"
                f"        }}\n"
                f"    }}\n"
                f"    ({v1}, {v2})\n"
                f"}}\n"
            )
            test = (
                f"fn main() {{\n"
                f"    assert_eq!({fn_name}(&[2, 9, 4, 1], 5), (3, 7));\n"
                f"    assert_eq!({fn_name}(&[], 5), (0, 0));\n"
                f"}}\n"
            )
            all_muts = (
                MutationSpec("rs_id_missing_mut_count", ((f"let mut {v1} = 0usize;", f"let {v1} = 0usize;"),)),
                MutationSpec("rs_id_missing_mut_sum", ((f"let mut {v2} = 0u64;", f"let {v2} = 0u64;"),)),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 7:
            # Iterator `.copied()` / `.cloned()` ownership fix inside pub fn
            clean = (
                f"pub fn {fn_name}(nums: &[i32], min_val: i32) -> Vec<i32> {{\n"
                f"    let {v1}: Vec<i32> = nums.iter().copied().filter(|&x| x >= min_val).collect();\n"
                f"    {v1}\n"
                f"}}\n"
            )
            test = (
                f"fn main() {{\n"
                f"    assert_eq!({fn_name}(&[-1, 2, 5, 0], 2), vec![2, 5]);\n"
                f"    assert_eq!({fn_name}(&[-4], 0), Vec::<i32>::new());\n"
                f"}}\n"
            )
            all_muts = (
                MutationSpec(
                    "rs_id_iter_copied_collect",
                    (("nums.iter().copied().filter(|&x| x >= min_val).collect();", "nums.iter().filter(|&&x| x >= min_val).collect();"),),
                ),
                MutationSpec(
                    "rs_id_iter_filter_ref_pattern",
                    (("nums.iter().copied().filter(|&x| x >= min_val)", "nums.iter().filter(|&x| x >= min_val)"),),
                ),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 8:
            # Safe numeric width/signedness conversion inside pub fn body (u64 -> i64 / u32 -> u64)
            clean = (
                f"pub struct {ty_name} {{\n"
                f"    pub amount: u64,\n"
                f"    pub credit: bool,\n"
                f"}}\n\n"
                f"pub fn {fn_name}(rows: &[{ty_name}]) -> i64 {{\n"
                f"    let mut {v1}: i64 = 0;\n"
                f"    for row in rows {{\n"
                f"        let {v2} = row.amount as i64;\n"
                f"        if row.credit {{\n"
                f"            {v1} += {v2};\n"
                f"        }} else {{\n"
                f"            {v1} -= {v2};\n"
                f"        }}\n"
                f"    }}\n"
                f"    {v1}\n"
                f"}}\n"
            )
            test = (
                f"fn main() {{\n"
                f"    let xs = vec![{ty_name} {{ amount: 15, credit: true }}, {ty_name} {{ amount: 4, credit: false }}];\n"
                f"    assert_eq!({fn_name}(&xs), 11);\n"
                f"    assert_eq!({fn_name}(&[]), 0);\n"
                f"}}\n"
            )
            all_muts = (
                MutationSpec(
                    "rs_id_u64_to_i64_body",
                    (
                        (
                            f"        let {v2} = row.amount as i64;\n        if row.credit {{\n            {v1} += {v2};\n        }} else {{\n            {v1} -= {v2};\n        }}",
                            f"        if row.credit {{\n            {v1} += row.amount;\n        }} else {{\n            {v1} -= row.amount;\n        }}",
                        ),
                    ),
                ),
                MutationSpec(
                    "rs_id_u64_cast_missing_mut",
                    ((f"let mut {v1}: i64 = 0;", f"let {v1}: i64 = 0;"),),
                ),
            )
            decls = (f"pub struct {ty_name}", f"pub fn {fn_name}(")
        elif arch == 9:
            # Borrow scope isolation (E0502) inside preserved pub fn(&mut Vec<i32>)
            clean = (
                f"pub fn {fn_name}(buf: &mut Vec<i32>, scale: i32) -> i32 {{\n"
                f"    let {v1} = buf.first().copied().unwrap_or(0);\n"
                f"    let {v2} = {v1} * scale + {c1};\n"
                f"    buf.push({v2});\n"
                f"    {v2}\n"
                f"}}\n"
            )
            test = (
                f"fn main() {{\n"
                f"    let mut b = vec![3, 1];\n"
                f"    assert_eq!({fn_name}(&mut b, 2), {6 + c1});\n"
                f"    assert_eq!(b.len(), 3);\n"
                f"    let mut e = Vec::new();\n"
                f"    assert_eq!({fn_name}(&mut e, 2), {c1});\n"
                f"}}\n"
            )
            all_muts = (
                MutationSpec(
                    "rs_id_borrow_scope_push",
                    (
                        (
                            f"    let {v1} = buf.first().copied().unwrap_or(0);\n"
                            f"    let {v2} = {v1} * scale + {c1};\n"
                            f"    buf.push({v2});",
                            f"    let {v1} = buf.first().unwrap_or(&0);\n"
                            f"    buf.push(*{v1} * scale + {c1});\n"
                            f"    let {v2} = *{v1} * scale + {c1};",
                        ),
                    ),
                ),
                MutationSpec(
                    "rs_id_first_unwrap_or_body",
                    (("buf.first().copied().unwrap_or(0);", "buf.first();"),),
                ),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 10:
            # Multi-line `if let Some(v)` / `let Some(v) = ... else` guard inside preserved pub fn
            clean = (
                f"pub fn {fn_name}(nums: &[i32], step: i32) -> i32 {{\n"
                f"    let Some(&{v1}) = nums.iter().max() else {{\n"
                f"        return 0;\n"
                f"    }};\n"
                f"    let {v2}: i32 = {v1};\n"
                f"    {v2} + step * {c2}\n"
                f"}}\n"
            )
            test = (
                f"fn main() {{\n"
                f"    assert_eq!({fn_name}(&[2, 9, 4], 3), {9 + 3 * c2});\n"
                f"    assert_eq!({fn_name}(&[], 3), 0);\n"
                f"}}\n"
            )
            all_muts = (
                MutationSpec(
                    "rs_id_let_else_max",
                    (
                        (
                            f"    let Some(&{v1}) = nums.iter().max() else {{\n"
                            f"        return 0;\n"
                            f"    }};",
                            f"    let {v1} = nums.iter().max();",
                        ),
                    ),
                ),
                MutationSpec(
                    "rs_id_max_ref_deref",
                    ((f"let Some(&{v1}) = nums.iter().max() else {{", f"let Some({v1}) = nums.iter().max() else {{"),),
                ),
            )
            decls = (f"pub fn {fn_name}(",)
        else:
            # Move / borrow fix (E0382) inside preserved pub fn
            clean = (
                f"pub fn {fn_name}(tag: String, repeat: usize) -> (String, usize) {{\n"
                f"    let {v1} = tag.len();\n"
                f"    let {v2} = format!(\"{{}}:{{}}\", tag, repeat);\n"
                f"    ({v2}, {v1} + {c1})\n"
                f"}}\n"
            )
            test = (
                f"fn main() {{\n"
                f'    assert_eq!({fn_name}("ab".to_string(), 3), ("ab:3".to_string(), {2 + c1}));\n'
                f"}}\n"
            )
            all_muts = (
                MutationSpec(
                    "rs_id_move_before_len",
                    (
                        (
                            f"    let {v1} = tag.len();\n"
                            f'    let {v2} = format!("{{}}:{{}}", tag, repeat);\n'
                            f"    ({v2}, {v1} + {c1})",
                            f"    let {v3} = tag;\n"
                            f'    let {v2} = format!("{{}}:{{}}", {v3}, repeat);\n'
                            f"    let {v1} = tag.len();\n"
                            f"    ({v2}, {v1} + {c1})",
                        ),
                    ),
                ),
                MutationSpec(
                    "rs_id_usize_to_i32_mismatch",
                    ((f"({v2}, {v1} + {c1})", f"({v2}, ({v1} as i32) + {c1})"),),
                ),
            )
            decls = (f"pub fn {fn_name}(",)

        muts = tuple(all_muts[:mutations_per_cluster])
        clusters.append(
            CodeCluster(
                cluster_id=f"id_rs_{i:04d}_{fn_name}",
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


def generate_idiomatic_ts_clusters(
    count: int = 300,
    *,
    seed: int = 10201,
    forbidden_symbols: set[str] | None = None,
    mutations_per_cluster: int = 2,
) -> list[CodeCluster]:
    """Generate `count` independent TypeScript idiomatic body-repair clusters (100% export API preserved, 0 stubs)."""
    rng = np.random.default_rng(seed)
    used = set(forbidden_symbols or ())
    clusters: list[CodeCluster] = []

    for i in range(count):
        arch = i % 12
        dom = _ID_DOMAINS[i % len(_ID_DOMAINS)]
        fn_name = _fresh_ident(rng, used, style="camel", tag_idx=i + 5000)
        ty_name = _fresh_ident(rng, used, style="pascal", tag_idx=i + 6000)
        file_stem = _fresh_ident(rng, used, style="camel", tag_idx=i + 7000)
        v1, v2, v3 = _pick_vars(rng, _TS_LOCAL_VARS, 3)
        c1 = int(rng.integers(1, 9))
        c2 = int(rng.integers(2, 11))
        fpath = f"src/{dom}/{file_stem}.ts"

        if arch == 0:
            # Optional numeric property in loop (`entry.weight?: number` -> `acc += entry.weight ?? 0;`)
            clean = (
                f"export interface {ty_name} {{\n"
                f"  label: string;\n"
                f"  {v1}?: number;\n"
                f"}}\n\n"
                f"export function {fn_name}(rows: {ty_name}[]): number {{\n"
                f"  let {v2} = 0;\n"
                f"  for (const row of rows) {{\n"
                f"    {v2} += row.{v1} ?? 0;\n"
                f"  }}\n"
                f"  return {v2};\n"
                f"}}\n"
            )
            test = (
                f'if ({fn_name}([{{ label: "a", {v1}: 4 }}, {{ label: "b" }}, {{ label: "c", {v1}: 6 }}]) !== 10) '
                f'throw new Error("bad sum");\n'
                f'if ({fn_name}([]) !== 0) throw new Error("bad empty");\n'
            )
            all_muts = (
                MutationSpec("ts_id_opt_prop_nullish_zero", ((f"{v2} += row.{v1} ?? 0;", f"{v2} += row.{v1};"),)),
                MutationSpec("ts_id_opt_prop_const_acc", ((f"  let {v2} = 0;", f"  const {v2} = 0;"),)),
            )
            decls = (f"export interface {ty_name}", f"export function {fn_name}(")
        elif arch == 1:
            # Nullable string (`string | null`) -> idiomatic `(raw ?? "").trim().toUpperCase()`, NEVER 'null'!
            clean = (
                f"export function {fn_name}(raw: string | null): string {{\n"
                f'  return (raw ?? "").trim().toUpperCase();\n'
                f"}}\n"
            )
            test = (
                f'if ({fn_name}("  abc ") !== "ABC") throw new Error("bad text");\n'
                f'if ({fn_name}(null) !== "") throw new Error("must return empty string for null");\n'
            )
            all_muts = (
                MutationSpec("ts_id_nullable_str_coalesce", (('return (raw ?? "").trim().toUpperCase();', "return raw.trim().toUpperCase();"),)),
                MutationSpec(
                    "ts_id_nullable_str_guard",
                    (('  return (raw ?? "").trim().toUpperCase();', "  const cleaned = raw.trim();\n  return cleaned.toUpperCase();"),),
                ),
            )
            decls = (f"export function {fn_name}(",)
        elif arch == 2:
            # Nullable/undefined string with explicit fallback parameter (`raw?.trim() || fallback`)
            clean = (
                f"export function {fn_name}(raw: string | null, fallback: string): string {{\n"
                f'  const {v1} = (raw ?? "").trim();\n'
                f"  return {v1}.length > 0 ? {v1}.toLowerCase() : fallback;\n"
                f"}}\n"
            )
            test = (
                f'if ({fn_name}("  TAG ", "none") !== "tag") throw new Error("bad tag");\n'
                f'if ({fn_name}(null, "none") !== "none") throw new Error("bad null fallback");\n'
                f'if ({fn_name}("   ", "none") !== "none") throw new Error("bad blank");\n'
            )
            all_muts = (
                MutationSpec("ts_id_nullable_str_fallback", ((f'const {v1} = (raw ?? "").trim();', f"const {v1} = raw.trim();"),)),
                MutationSpec(
                    "ts_id_optional_chain_missing",
                    ((f'const {v1} = (raw ?? "").trim();', f"const {v1} = raw?.trim();"),),
                ),
            )
            decls = (f"export function {fn_name}(",)
        elif arch == 3:
            # Map.get() undefined guard (`map.get(key) ?? fallback`)
            clean = (
                f"export function {fn_name}(rates: ReadonlyMap<string, number>, key: string, fallback: number): number {{\n"
                f"  const {v1} = rates.get(key) ?? fallback;\n"
                f"  return {v1} * {c2};\n"
                f"}}\n"
            )
            test = (
                f'const m = new Map([["a", 5]]);\n'
                f'if ({fn_name}(m, "a", 1) !== {5 * c2}) throw new Error("hit");\n'
                f'if ({fn_name}(m, "z", 3) !== {3 * c2}) throw new Error("miss");\n'
            )
            all_muts = (
                MutationSpec("ts_id_map_get_nullish", ((f"const {v1} = rates.get(key) ?? fallback;", f"const {v1} = rates.get(key);"),)),
                MutationSpec(
                    "ts_id_map_get_direct_mul",
                    ((f"  const {v1} = rates.get(key) ?? fallback;\n  return {v1} * {c2};", f"  return rates.get(key) * {c2};"),),
                ),
            )
            decls = (f"export function {fn_name}(",)
        elif arch == 4:
            # Record<string, number | undefined> lookup with `?? 0`
            clean = (
                f"export function {fn_name}(counts: Record<string, number | undefined>, keys: readonly string[]): number {{\n"
                f"  let {v1} = 0;\n"
                f"  for (const key of keys) {{\n"
                f"    {v1} += counts[key] ?? 0;\n"
                f"  }}\n"
                f"  return {v1};\n"
                f"}}\n"
            )
            test = (
                f'if ({fn_name}({{ a: 3, b: undefined, c: 7 }}, ["a", "b", "c", "d"]) !== 10) throw new Error("bad");\n'
            )
            all_muts = (
                MutationSpec("ts_id_record_lookup_nullish", ((f"{v1} += counts[key] ?? 0;", f"{v1} += counts[key];"),)),
                MutationSpec("ts_id_record_const_let", ((f"  let {v1} = 0;", f"  const {v1} = 0;"),)),
            )
            decls = (f"export function {fn_name}(",)
        elif arch == 5:
            # Array.find() / .at() undefined guard with optional chaining + `??`
            clean = (
                f"export interface {ty_name} {{\n"
                f"  id: string;\n"
                f"  {v1}: number;\n"
                f"}}\n\n"
                f"export function {fn_name}(rows: readonly {ty_name}[], targetId: string, fallback: number): number {{\n"
                f"  const hit = rows.find((r) => r.id === targetId);\n"
                f"  return hit?.{v1} ?? fallback;\n"
                f"}}\n"
            )
            test = (
                f'if ({fn_name}([{{ id: "x", {v1}: 9 }}], "x", 0) !== 9) throw new Error("hit");\n'
                f'if ({fn_name}([{{ id: "x", {v1}: 9 }}], "y", 4) !== 4) throw new Error("miss");\n'
            )
            all_muts = (
                MutationSpec("ts_id_array_find_optchain", ((f"return hit?.{v1} ?? fallback;", f"return hit.{v1};"),)),
                MutationSpec("ts_id_array_find_no_fallback", ((f"return hit?.{v1} ?? fallback;", f"return hit?.{v1};"),)),
            )
            decls = (f"export interface {ty_name}", f"export function {fn_name}(")
        elif arch == 6:
            # Optional discount/fee property inside formula loop (`line.rate ?? 0`)
            clean = (
                f"export interface {ty_name} {{\n"
                f"  base: number;\n"
                f"  count: number;\n"
                f"  {v1}?: number;\n"
                f"}}\n\n"
                f"export function {fn_name}(rows: readonly {ty_name}[]): number {{\n"
                f"  let {v2} = 0;\n"
                f"  for (const row of rows) {{\n"
                f"    const gross = row.base * row.count;\n"
                f"    const cut = Math.floor((gross * (row.{v1} ?? 0)) / 100);\n"
                f"    {v2} += gross - cut;\n"
                f"  }}\n"
                f"  return {v2};\n"
                f"}}\n"
            )
            test = (
                f"if ({fn_name}([{{ base: 200, count: 2, {v1}: 10 }}, {{ base: 100, count: 1 }}]) !== 460) "
                f'throw new Error("bad calc");\n'
            )
            all_muts = (
                MutationSpec(
                    "ts_id_opt_formula_nullish",
                    ((f"Math.floor((gross * (row.{v1} ?? 0)) / 100);", f"Math.floor((gross * row.{v1}) / 100);"),),
                ),
                MutationSpec(
                    "ts_id_opt_formula_const",
                    ((f"  let {v2} = 0;", f"  const {v2} = 0;"),),
                ),
            )
            decls = (f"export interface {ty_name}", f"export function {fn_name}(")
        elif arch == 7:
            # Nullable object property (`header.token: string | null`) -> clean prefix/fallback (never `'null'`)
            clean = (
                f"export interface {ty_name} {{\n"
                f"  {v1}: string | null;\n"
                f"  scope: string;\n"
                f"}}\n\n"
                f"export function {fn_name}(meta: {ty_name}): string {{\n"
                f'  const {v2} = (meta.{v1} ?? "").trim();\n'
                f"  if ({v2}.length === 0) {{\n"
                f'    return `${{meta.scope}}:empty`;\n'
                f"  }}\n"
                f"  return `${{meta.scope}}:${{{v2}.slice(0, 6)}}`;\n"
                f"}}\n"
            )
            test = (
                f'if ({fn_name}({{ {v1}: "  abcdef99 ", scope: "api" }}) !== "api:abcdef") throw new Error("tok");\n'
                f'if ({fn_name}({{ {v1}: null, scope: "api" }}) !== "api:empty") throw new Error("null");\n'
            )
            all_muts = (
                MutationSpec(
                    "ts_id_nullable_field_trim",
                    ((f'const {v2} = (meta.{v1} ?? "").trim();', f"const {v2} = meta.{v1}.trim();"),),
                ),
                MutationSpec(
                    "ts_id_nullable_field_optchain",
                    ((f'const {v2} = (meta.{v1} ?? "").trim();', f"const {v2} = meta.{v1}?.trim();"),),
                ),
            )
            decls = (f"export interface {ty_name}", f"export function {fn_name}(")
        elif arch == 8:
            # Discriminated union narrowing inside preserved `export function`
            clean = (
                f'export type {ty_name} = {{ kind: "ok"; {v1}: number }} | {{ kind: "err"; reason: string }};\n\n'
                f"export function {fn_name}(res: {ty_name}, fallback: number): number {{\n"
                f'  if (res.kind === "ok") {{\n'
                f"    return res.{v1} + {c1};\n"
                f"  }}\n"
                f"  return fallback;\n"
                f"}}\n"
            )
            test = (
                f'if ({fn_name}({{ kind: "ok", {v1}: 4 }}, 0) !== {4 + c1}) throw new Error("ok");\n'
                f'if ({fn_name}({{ kind: "err", reason: "no" }}, 7) !== 7) throw new Error("err");\n'
            )
            all_muts = (
                MutationSpec(
                    "ts_id_discriminated_union_guard",
                    (
                        (
                            f'  if (res.kind === "ok") {{\n    return res.{v1} + {c1};\n  }}\n  return fallback;',
                            f"  return res.{v1} + {c1};",
                        ),
                    ),
                ),
                MutationSpec(
                    "ts_id_union_wrong_tag",
                    (('if (res.kind === "ok") {', 'if (res.kind === "err") {'),),
                ),
            )
            decls = (f"export type {ty_name}", f"export function {fn_name}(")
        elif arch == 9:
            # Readonly array non-mutating copy (`[...items].sort(...)` / `[...items, extra]`)
            clean = (
                f"export function {fn_name}(items: readonly number[], extra: number): number[] {{\n"
                f"  const {v1} = [...items, extra];\n"
                f"  {v1}.sort((a, b) => a - b);\n"
                f"  return {v1};\n"
                f"}}\n"
            )
            test = (
                f"const r = {fn_name}([5, 1], 3);\n"
                f'if (r.join(",") !== "1,3,5") throw new Error("sort");\n'
            )
            all_muts = (
                MutationSpec(
                    "ts_id_readonly_array_copy",
                    (
                        (
                            f"  const {v1} = [...items, extra];\n  {v1}.sort((a, b) => a - b);\n  return {v1};",
                            "  items.push(extra);\n  items.sort((a, b) => a - b);\n  return items;",
                        ),
                    ),
                ),
                MutationSpec(
                    "ts_id_readonly_sort_inplace",
                    (
                        (
                            f"  const {v1} = [...items, extra];\n  {v1}.sort((a, b) => a - b);\n  return {v1};",
                            "  items.sort((a, b) => a - b);\n  return [...items, extra];",
                        ),
                    ),
                ),
            )
            decls = (f"export function {fn_name}(",)
        elif arch == 10:
            # Async missing await + nullable awaited string (`(await load())?.trim() ?? ""`)
            clean = (
                f"export async function {fn_name}(load: () => Promise<string | null>): Promise<string> {{\n"
                f"  const {v1} = await load();\n"
                f'  return ({v1} ?? "").trim();\n'
                f"}}\n"
            )
            test = (
                f"async function _verify_{i}(): Promise<void> {{\n"
                f'  if ((await {fn_name}(async () => " ok ")) !== "ok") throw new Error("ok");\n'
                f'  if ((await {fn_name}(async () => null)) !== "") throw new Error("null");\n'
                f"}}\n"
                f"_verify_{i}().catch((e) => {{ throw e; }});\n"
            )
            all_muts = (
                MutationSpec("ts_id_async_missing_await", ((f"const {v1} = await load();", f"const {v1} = load();"),)),
                MutationSpec("ts_id_async_null_trim", ((f'return ({v1} ?? "").trim();', f"return {v1}.trim();"),)),
            )
            decls = (f"export async function {fn_name}(",)
        else:
            # `string | number | null` narrowing -> clean `""` for null (never `'null'`)
            clean = (
                f"export function {fn_name}(val: string | number | null): string {{\n"
                f"  if (val === null) {{\n"
                f'    return "";\n'
                f"  }}\n"
                f'  if (typeof val === "number") {{\n'
                f"    return String(val + {c1});\n"
                f"  }}\n"
                f"  return val.trim();\n"
                f"}}\n"
            )
            test = (
                f'if ({fn_name}(null) !== "") throw new Error("null");\n'
                f'if ({fn_name}(5) !== "{5 + c1}") throw new Error("num");\n'
                f'if ({fn_name}(" hi ") !== "hi") throw new Error("str");\n'
            )
            all_muts = (
                MutationSpec(
                    "ts_id_typeof_union_null_guard",
                    (
                        (
                            f'  if (val === null) {{\n    return "";\n  }}\n  if (typeof val === "number") {{\n    return String(val + {c1});\n  }}\n',
                            "",
                        ),
                    ),
                ),
                MutationSpec(
                    "ts_id_typeof_missing_null_branch",
                    (('  if (val === null) {\n    return "";\n  }\n', ""),),
                ),
            )
            decls = (f"export function {fn_name}(",)

        muts = tuple(all_muts[:mutations_per_cluster])
        clusters.append(
            CodeCluster(
                cluster_id=f"id_ts_{i:04d}_{fn_name}",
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


def build_idiomatic_corpus_dataset(
    output_dir: str | Path,
    *,
    existing_eval_jsonl: str | Path | None = None,
    hard_eval_jsonl: str | Path | None = None,
    hard_val_jsonl: str | Path | None = None,
    existing_train_jsonls: Sequence[str | Path] = (),
    demo_dir: str | Path | None = None,
    owner_demo_dir: str | Path | None = None,
    clusters_per_lang: int = 300,
    mutations_per_cluster: int = 2,
    max_sample_bytes: int = 1020,
    max_workers: int = 12,
    verify_tests: bool = True,
    seed: int = 10101,
) -> dict[str, Any]:
    """Build, real-compiler verify, API/stub-check, quintuple-zero-leak audit, and save the Phase 10 corpus."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    existing_eval = _load_or_ref_tasks(existing_eval_jsonl, (*RUST_EVAL_CLUSTERS, *TS_EVAL_CLUSTERS), "eval")
    hard_eval = _load_or_ref_tasks(hard_eval_jsonl, (*HARD_RUST_EVAL_CLUSTERS, *HARD_TS_EVAL_CLUSTERS), "eval")
    hard_val = _load_or_ref_tasks(hard_val_jsonl, (*HARD_RUST_VAL_CLUSTERS, *HARD_TS_VAL_CLUSTERS), "eval")
    demo5_refs = load_demo5_reference_tasks(demo_dir)
    owner4_refs = load_owner_demo4_reference_tasks(owner_demo_dir)

    forbidden = _collect_all_identifiers([*existing_eval, *hard_eval, *hard_val, *demo5_refs, *owner4_refs])
    for sig in (*DEMO5_AUDIT_SIGNATURES.values(), *OWNER_DEMO4_AUDIT_SIGNATURES.values()):
        forbidden.update(sig["symbols"])
    for c in (*RUST_TRAIN_CLUSTERS, *TS_TRAIN_CLUSTERS):
        forbidden.update(_extract_symbols(c.clean_code))
    for p in existing_train_jsonls:
        for t in load_repair_tasks(p):
            forbidden.update(_extract_symbols(t.fixed_code))

    rs_clusters = generate_idiomatic_rust_clusters(
        clusters_per_lang,
        seed=seed,
        forbidden_symbols=forbidden,
        mutations_per_cluster=mutations_per_cluster,
    )
    for c in rs_clusters:
        forbidden.update(_extract_symbols(c.clean_code))
    ts_clusters = generate_idiomatic_ts_clusters(
        clusters_per_lang,
        seed=seed + 100,
        forbidden_symbols=forbidden,
        mutations_per_cluster=mutations_per_cluster,
    )

    tasks, warnings = _compile_clusters(
        [*rs_clusters, *ts_clusters],
        seq_len=max_sample_bytes + 4,
        verify_tests=verify_tests,
        max_workers=max_workers,
        seed=seed,
    )
    if not tasks:
        raise RuntimeError(f"Idiomatic corpus synthesis produced 0 tasks! warnings={warnings[:5]}")

    # Strict Phase 10 invariant: EVERY idiomatic corpus task must preserve public API & have 0 stubs!
    api_breaks = []
    stub_hits = []
    for t in tasks:
        api_rep = check_public_api_preserved(t.language, t.buggy_code, t.fixed_code)
        if not api_rep.api_preserved:
            api_breaks.append({"task_id": t.task_id, "violations": list(api_rep.violations)})
        q_rep = assess_quality(t.language, t.buggy_code, t.fixed_code)
        if q_rep.has_unnatural_stub:
            stub_hits.append({"task_id": t.task_id, "reasons": list(q_rep.stub_reasons)})
    if api_breaks:
        raise RuntimeError(f"Idiomatic corpus violated public API preservation: {api_breaks[:5]}")
    if stub_hits:
        raise RuntimeError(f"Idiomatic corpus contained unnatural stubs: {stub_hits[:5]}")

    leak_report = audit_quintuple_zero_leak(
        train_tasks=tasks,
        existing_eval=existing_eval,
        hard_eval=hard_eval,
        hard_val=hard_val,
        demo5_tasks=demo5_refs,
        owner_demo4_tasks=owner4_refs,
    )
    if not leak_report["zero_leak_passed"]:
        raise RuntimeError(f"Quintuple zero-leak audit FAILED: {json.dumps(leak_report, indent=2)}")

    rt_audit = verify_hunk_roundtrip_all(tasks)
    if not rt_audit["all_passed"]:
        raise RuntimeError(f"Hunk roundtrip audit FAILED: {rt_audit['failures'][:5]}")

    out_jsonl = out_root / "idiomatic_train_pool.jsonl"
    save_repair_tasks(tasks, out_jsonl)

    sample_lens = [len(t.sample_bytes(add_bos_eos=True, repair_format="hunk")) for t in tasks]
    stats = {
        "output_dir": str(out_root),
        "jsonl_path": str(out_jsonl),
        "idiomatic_train_pool": {
            "total": len(tasks),
            "unique_clusters": len({t.cluster_id for t in tasks}),
            "by_language": dict(sorted(Counter(t.language for t in tasks).items())),
            "by_category": dict(sorted(Counter(f"{t.language}:{t.bug_category}" for t in tasks).items())),
            "public_api_preserved_count": len(tasks),
            "unnatural_stub_count": 0,
            "sample_bytes_mean": round(sum(sample_lens) / max(len(sample_lens), 1), 1),
            "sample_bytes_max": max(sample_lens) if sample_lens else 0,
            "max_sample_bytes_limit": max_sample_bytes,
        },
        "quintuple_zero_leak": leak_report,
        "hunk_roundtrip": rt_audit,
        "warnings_count": len(warnings),
        "warnings_sample": warnings[:10],
    }
    (out_root / "idiomatic_dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (out_root / "quintuple_zero_leak_report.json").write_text(json.dumps(leak_report, indent=2), encoding="utf-8")
    return stats
