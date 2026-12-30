"""Phase 9 multiline structural-edit & multi-hunk corpus generator and Quadruple Zero-Leak audit.

Generates 300-500+ (default 400: 200 Rust + 200 TypeScript, 800 tasks) independent clusters
targeting observed multi-line block replacement and coordinated multi-hunk edit weaknesses:
  - Multi-line block replacements (`-` 2-5 lines -> `+` 2-6 lines): control flow, early returns,
    guard clauses, borrow-scope isolation, exhaustive match/switch blocks, multi-branch narrowing.
  - Coordinated multi-hunk edits (2-3 hunks in 1 file): helper signature + call site,
    struct/interface field types + implementation body, lifetime + `&mut`, `async`/`Promise<T>`.
  - Rust edition=2021: ownership/borrow scope separation (E0502), `Result`/`Option` error
    propagation (`let ... else`, `?`, `map_err`), iterator ownership (`.copied()`),
    lifetimes + `&mut`, exhaustive enums, generic trait bounds.
  - TypeScript `--strict` (ES2022): multi-branch `strictNullChecks` guards, exhaustive
    discriminated unions (`switch`), user-defined type guards (`v is T`), `readonly` array
    immutability rewrites, `async`/`Promise<T>` alignment, `typeof`/`in` narrowing, generics.

Every generated task is verified via real `rustc` / `tsc --noEmit --strict` + hidden behavioral
unit tests + anti-cheat (`0%`) + 100% lossless Hunk roundtrip (`<= max_sample_bytes`), and
strictly audited via `audit_quadruple_zero_leak` for 0 overlap against ALL 4 unseen sets:
  1. Existing 64 (`existing_eval`)
  2. Hard 64 (`hard_eval`)
  3. Hard Val Select 32 (`hard_val`)
  4. Local Demo 5 (`rate_quota.rs`, `normalize_tag.ts`, `ledger_batch.rs`,
     `session_token.ts`, `invoice_calc.ts`) — checking cluster IDs, file paths, filenames
     (basenames), normalized code hashes, and public declared symbols.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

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

# Canonical audit signatures of the 5 unseen local demo files (metadata/hashes/symbols only,
# never demo source code) so Quadruple Zero-Leak Audit works identically on local & cloud hosts.
DEMO5_AUDIT_SIGNATURES: dict[str, dict[str, Any]] = {
    "invoice_calc.ts": {
        "language": "typescript",
        "symbols": ("InvoiceLine", "computeInvoiceCents"),
        "norm_sha256": "e73963632c6d2e379c55b6204416cea032a8c7039534d197cadd6e183bea2e5a",
    },
    "ledger_batch.rs": {
        "language": "rust",
        "symbols": ("LedgerEntry", "sum_ledger_entries"),
        "norm_sha256": "306cfa721e1dd4ce2591466147e19458cfcfe34ab9a87e36b601b43782015ce4",
    },
    "normalize_tag.ts": {
        "language": "typescript",
        "symbols": ("formatTagLabel",),
        "norm_sha256": "b81620e7bc0966f2532be31ea936d66562f88d105db91b8c4c98cdd7fc280f5f",
    },
    "rate_quota.rs": {
        "language": "rust",
        "symbols": ("QuotaWindow", "consume_quota_window"),
        "norm_sha256": "ad06b4f9d554fae0e0e9fb67ebf188ac81fc0942dae778416d43dff488ac56fc",
    },
    "session_token.ts": {
        "language": "typescript",
        "symbols": ("SessionHeader", "extractBearerPrefix"),
        "norm_sha256": "fce8f9a7b8dce1c285bb768ef6f8ebc7d479f442ca19b06e7d0789ede922c02b",
    },
}

_ML_DOMAINS = (
    "grid", "mesh", "ring", "pool", "tree", "flux", "wire", "plan",
    "node", "link", "rack", "zone", "port", "beam", "path", "pack",
)

_ML_VERBS = (
    "align", "apply", "blend", "build", "carry", "check", "clamp", "clean",
    "climb", "close", "count", "craft", "cross", "curve", "drain", "drift",
    "drive", "enter", "equip", "fetch", "floor", "focus", "force", "frame",
    "gauge", "glide", "grade", "group", "guide", "hinge", "hover", "index",
    "latch", "layer", "level", "limit", "lodge", "march", "match", "merge",
    "meter", "mount", "nudge", "order", "paint", "patch", "pivot", "place",
    "plate", "plumb", "poise", "press", "prime", "probe", "prune", "pulse",
    "query", "raise", "range", "reach", "relay", "reset", "ridge", "route",
    "scale", "scope", "score", "scrub", "serve", "shape", "share", "shift",
    "shine", "slice", "slide", "slope", "smart", "solve", "spark", "split",
    "stack", "stage", "stamp", "stand", "steer", "store", "strip", "surge",
    "sweep", "swing", "tally", "taper", "trace", "track", "trail", "treat",
    "trend", "twist", "unify", "vault", "verge", "watch", "weave", "weigh",
)

_ML_NOUNS = (
    "anchor", "arbor", "array", "atlas", "basin", "beacon", "bench", "bevel",
    "blade", "board", "bound", "brace", "brick", "brook", "cable", "cairn",
    "canal", "cedar", "chain", "chalk", "chart", "chord", "cliff", "cloud",
    "coast", "comet", "coral", "crest", "crown", "delta", "depot", "diode",
    "drift", "easel", "ember", "facet", "ferry", "fiber", "field", "flint",
    "flora", "flute", "forge", "foyer", "frost", "gable", "gavel", "glade",
    "globe", "grain", "grove", "haven", "hazel", "hearth", "helix", "heron",
    "inlet", "ivory", "jetty", "knoll", "lance", "larch", "ledge", "lever",
    "linen", "lodge", "lotus", "maple", "marsh", "mason", "medal", "mirth",
    "mural", "nexus", "niche", "oasis", "olive", "orbit", "otter", "panel",
    "paver", "pearl", "pedal", "perch", "petal", "pillar", "pivot", "plank",
    "plaza", "plume", "porch", "prism", "pulse", "quail", "quart", "quill",
    "radar", "raven", "reedy", "relic", "ridge", "rivet", "robin", "rotor",
)

_ML_RS_VARS = (
    "k_base", "k_span", "k_step", "m_head", "m_tail", "m_peak", "m_edge", "m_lane",
    "p_rank", "p_band", "p_tier", "p_mark", "r_gain", "r_drop", "r_pace", "r_flux",
    "s_zone", "s_ring", "s_beam", "s_grid", "t_gate", "t_hook", "t_node", "t_port",
    "v_core", "v_side", "v_rail", "v_mesh", "w_bulk", "w_deck", "w_arch", "w_rim",
)

_ML_TS_VARS = (
    "kBase", "kSpan", "kStep", "mHead", "mTail", "mPeak", "mEdge", "mLane",
    "pRank", "pBand", "pTier", "pMark", "rGain", "rDrop", "rPace", "rFlux",
    "sZone", "sRing", "sBeam", "sGrid", "tGate", "tHook", "tNode", "tPort",
    "vCore", "vSide", "vRail", "vMesh", "wBulk", "wDeck", "wArch", "wRim",
)


def _fresh_ml_ident(
    rng: np.random.Generator,
    used: set[str],
    *,
    style: str,
    tag_idx: int,
) -> str:
    for _ in range(256):
        v = _ML_VERBS[int(rng.integers(0, len(_ML_VERBS)))]
        n = _ML_NOUNS[int(rng.integers(0, len(_ML_NOUNS)))]
        if style == "snake":
            cand = f"{v}_{n}"
        elif style == "camel":
            cand = f"{v}{n.capitalize()}"
        else:
            cand = f"{v.capitalize()}{n.capitalize()}"
        if cand not in used and f"{cand}.rs" not in DEMO5_AUDIT_SIGNATURES and f"{cand}.ts" not in DEMO5_AUDIT_SIGNATURES:
            used.add(cand)
            return cand
    for extra in range(10000):
        v = _ML_VERBS[(tag_idx + extra) % len(_ML_VERBS)]
        n = _ML_NOUNS[(tag_idx * 11 + extra) % len(_ML_NOUNS)]
        if style == "snake":
            cand = f"{v}_{n}_m{tag_idx}_{extra}"
        elif style == "camel":
            cand = f"{v}{n.capitalize()}M{tag_idx}X{extra}"
        else:
            cand = f"{v.capitalize()}{n.capitalize()}M{tag_idx}X{extra}"
        if cand not in used:
            used.add(cand)
            return cand
    raise RuntimeError("Exhausted multiline identifier pool")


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


def load_demo5_reference_tasks(demo_dir: str | Path | None = None) -> list[RepairTask]:
    """Load canonical reference descriptors for the 5 unseen local demo files.

    When `demo_dir` exists on disk, verifies live file hashes and symbols against
    `DEMO5_AUDIT_SIGNATURES`; otherwise builds symbol/hash stubs from `DEMO5_AUDIT_SIGNATURES`
    so Quadruple Zero-Leak Audit runs identically on cloud workers without the local data folder.
    """
    refs: list[RepairTask] = []
    root = Path(demo_dir) if demo_dir is not None else None
    for fname, sig in sorted(DEMO5_AUDIT_SIGNATURES.items()):
        lang = str(sig["language"])
        syms = tuple(sig["symbols"])
        expected_hash = str(sig["norm_sha256"])
        if root is not None and (root / fname).is_file():
            raw = (root / fname).read_text(encoding="utf-8")
            live_hash = _norm_code_hash(raw)
            live_syms = _extract_symbols(raw)
            if live_hash != expected_hash:
                raise RuntimeError(f"Demo5 hash mismatch for {fname}: {live_hash} != {expected_hash}")
            if not set(syms).issubset(live_syms):
                raise RuntimeError(f"Demo5 symbol mismatch for {fname}: expected {syms}, got {sorted(live_syms)}")
            code_stub = raw
        else:
            # Minimal declaration stub carrying exact symbols for audit without duplicating demo source.
            lines: list[str] = []
            for s in syms:
                if lang == "rust":
                    if s[0].isupper():
                        lines.append(f"pub struct {s} {{}}")
                    else:
                        lines.append(f"pub fn {s}() {{}}")
                else:
                    if s[0].isupper():
                        lines.append(f"export interface {s} {{}}")
                    else:
                        lines.append(f"export function {s}(): void {{}}")
            code_stub = "\n".join(lines) + "\n"

        refs.append(
            RepairTask(
                task_id=f"demo5__{Path(fname).stem}",
                split="eval",
                language=lang,
                cluster_id=f"demo5_{Path(fname).stem}",
                file_path=f"demo5/{fname}",
                bug_category="demo5_ref",
                buggy_code=code_stub,
                fixed_code=code_stub,
                compiler_diag="",
                metadata={"demo5_norm_sha256": expected_hash, "demo5_filename": fname},
            )
        )
    return refs


def _audit_against_demo5(
    train_tasks: Sequence[RepairTask],
    demo5_tasks: Sequence[RepairTask],
) -> dict[str, Any]:
    """Audit strict 0-overlap against Demo 5 on clusters, paths, basenames, hashes, and public symbols."""
    base_check = verify_zero_leak(train_tasks, demo5_tasks)

    train_filenames = {Path(t.file_path).name for t in train_tasks}
    demo_filenames = {Path(t.file_path).name for t in demo5_tasks} | set(DEMO5_AUDIT_SIGNATURES.keys())
    filename_overlap = sorted(train_filenames & demo_filenames)

    demo_hashes = {sig["norm_sha256"] for sig in DEMO5_AUDIT_SIGNATURES.values()}
    for dt in demo5_tasks:
        h_meta = dt.metadata.get("demo5_norm_sha256")
        if isinstance(h_meta, str) and h_meta:
            demo_hashes.add(h_meta)
    train_hashes = {_norm_code_hash(t.fixed_code) for t in train_tasks} | {
        _norm_code_hash(t.buggy_code) for t in train_tasks
    }
    hash_overlap = sorted(train_hashes & demo_hashes)

    demo_syms: set[str] = set()
    for sig in DEMO5_AUDIT_SIGNATURES.values():
        demo_syms.update(sig["symbols"])
    for dt in demo5_tasks:
        demo_syms.update(_extract_symbols(dt.fixed_code))
        demo_syms.update(_extract_symbols(dt.buggy_code))

    train_syms: set[str] = set()
    for t in train_tasks:
        train_syms.update(_extract_symbols(t.fixed_code))
        train_syms.update(_extract_symbols(t.buggy_code))
    sym_overlap = sorted(train_syms & demo_syms)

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
        "demo5_hash_overlap": hash_overlap,
        "exported_symbol_overlap": sorted(set(base_check["exported_symbol_overlap"]) | set(sym_overlap)),
    }


def audit_quadruple_zero_leak(
    *,
    train_tasks: Sequence[RepairTask],
    existing_eval: Sequence[RepairTask],
    hard_eval: Sequence[RepairTask],
    hard_val: Sequence[RepairTask],
    demo5_tasks: Sequence[RepairTask] | None = None,
    demo_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Audit strict 0-leak against ALL 4 unseen sets: Existing 64, Hard 64, Hard Val 32, and Demo 5."""
    d5 = list(demo5_tasks) if demo5_tasks is not None else load_demo5_reference_tasks(demo_dir)
    checks: dict[str, dict[str, Any]] = {
        "train_vs_existing_eval": verify_zero_leak(train_tasks, existing_eval),
        "train_vs_hard_eval": verify_zero_leak(train_tasks, hard_eval),
        "train_vs_hard_val": verify_zero_leak(train_tasks, hard_val),
        "train_vs_demo5": _audit_against_demo5(train_tasks, d5),
        "existing_eval_vs_hard_eval": verify_zero_leak(existing_eval, hard_eval),
        "existing_eval_vs_hard_val": verify_zero_leak(existing_eval, hard_val),
        "hard_eval_vs_hard_val": verify_zero_leak(hard_eval, hard_val),
    }
    # Also enforce zero filename (basename) overlap of train against all 3 eval splits.
    train_basenames = {Path(t.file_path).name for t in train_tasks}
    eval_basenames = {
        Path(t.file_path).name for t in (*existing_eval, *hard_eval, *hard_val)
    }
    eval_basename_overlap = sorted(train_basenames & eval_basenames)

    passed = all(c["zero_leak_passed"] for c in checks.values()) and len(eval_basename_overlap) == 0
    return {
        "zero_leak_passed": passed,
        "unique_train_clusters": len({t.cluster_id for t in train_tasks}),
        "eval_filename_overlap": eval_basename_overlap,
        "checks": checks,
    }


def generate_multiline_rust_clusters(
    count: int = 200,
    *,
    seed: int = 9101,
    forbidden_symbols: set[str] | None = None,
    mutations_per_cluster: int = 2,
) -> list[CodeCluster]:
    """Generate `count` distinct Rust 2021 multiline/multi-hunk clusters across 10 archetypes."""
    rng = np.random.default_rng(seed)
    used: set[str] = set(forbidden_symbols or ())
    for sig in DEMO5_AUDIT_SIGNATURES.values():
        used.update(sig["symbols"])
    clusters: list[CodeCluster] = []

    for i in range(count):
        arch = i % 10
        cycle = i // 10
        domain = _ML_DOMAINS[(i * 3 + cycle) % len(_ML_DOMAINS)]
        fn_name = _fresh_ml_ident(rng, used, style="snake", tag_idx=i)
        helper_name = _fresh_ml_ident(rng, used, style="snake", tag_idx=i + 30000)
        ty_name = _fresh_ml_ident(rng, used, style="pascal", tag_idx=i + 10000)
        v1, v2, v3 = _pick_vars(rng, _ML_RS_VARS, 3, used)
        c1 = int(rng.integers(2, 19))
        c2 = int(rng.integers(2, 9))
        fpath = f"src/ml_rs/{domain}/{fn_name}.rs"

        if arch == 0:
            # Multi-line borrow scope isolation (E0502) + 2-hunk (&mut + borrow scope)
            clean = (
                f"pub fn {fn_name}({v1}: &mut Vec<i32>, {v2}: i32) -> i32 {{\n"
                f"    if {v1}.is_empty() {{\n"
                f"        {v1}.push({v2});\n"
                f"        return {v2};\n"
                f"    }}\n"
                f"    let first = {v1}[0];\n"
                f"    {v1}.push(first + {v2});\n"
                f"    first + {c1}\n"
                f"}}\n"
            )
            test = (
                f"fn main() {{ let mut xs = vec![4]; "
                f"assert_eq!({fn_name}(&mut xs, 3), {4 + c1}); "
                f"assert_eq!(xs, vec![4, 7]); "
                f"let mut em = Vec::new(); assert_eq!({fn_name}(&mut em, 5), 5); }}\n"
            )
            all_muts = (
                MutationSpec(
                    "ml_borrow_scope_block",
                    (
                        (
                            f"    let first = {v1}[0];\n    {v1}.push(first + {v2});\n    first + {c1}",
                            f"    let first = &{v1}[0];\n    let next = *first + {v2};\n    {v1}.push(next);\n    *first + {c1}",
                        ),
                    ),
                ),
                MutationSpec(
                    "ml_multi_hunk_2",
                    (
                        (f"({v1}: &mut Vec<i32>, {v2}: i32) -> i32", f"({v1}: &Vec<i32>, {v2}: i32) -> u32"),
                        (f"    first + {c1}\n}}", f"    first + {c1};\n}}"),
                    ),
                ),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 1:
            # Multi-line Result/Option early-return guard + 2-hunk error propagation
            clean = (
                f"pub fn {fn_name}({v1}: &str, {v2}: u32) -> Result<u32, String> {{\n"
                f'    let raw: u32 = {v1}.trim().parse().map_err(|_| "nan".to_string())?;\n'
                f"    if raw == 0 || raw > {v2} {{\n"
                f'        return Err("range".to_string());\n'
                f"    }}\n"
                f"    Ok(raw + {c1})\n"
                f"}}\n"
            )
            test = (
                f'fn main() {{ assert_eq!({fn_name}(" 6 ", 20), Ok({6 + c1})); '
                f'assert!({fn_name}("0", 20).is_err()); '
                f'assert!({fn_name}("bad", 20).is_err()); }}\n'
            )
            all_muts = (
                MutationSpec(
                    "ml_result_guard_block",
                    (
                        (
                            f'    let raw: u32 = {v1}.trim().parse().map_err(|_| "nan".to_string())?;\n'
                            f"    if raw == 0 || raw > {v2} {{\n"
                            f'        return Err("range".to_string());\n'
                            f"    }}\n"
                            f"    Ok(raw + {c1})",
                            f"    let raw: u32 = {v1}.trim().parse()?;\n"
                            f"    Ok(raw + {c1})",
                        ),
                    ),
                ),
                MutationSpec(
                    "ml_multi_hunk_2",
                    (
                        ("-> Result<u32, String>", "-> Result<i32, String>"),
                        ('return Err("range".to_string());', 'return Err("range");'),
                    ),
                ),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 2:
            # Iterator ownership (.copied()) multi-line block + 2-hunk
            clean = (
                f"pub fn {fn_name}({v1}: &[i32], {v2}: i32) -> Vec<i32> {{\n"
                f"    let mut {v3}: Vec<i32> = Vec::new();\n"
                f"    for val in {v1}.iter().copied() {{\n"
                f"        if val >= {v2} {{\n"
                f"            {v3}.push(val + {c2});\n"
                f"        }}\n"
                f"    }}\n"
                f"    {v3}\n"
                f"}}\n"
            )
            test = (
                f"fn main() {{ assert_eq!({fn_name}(&[1, 5, 2, 8], 4), vec![{5 + c2}, {8 + c2}]); "
                f"assert_eq!({fn_name}(&[1, 2], 9), Vec::<i32>::new()); }}\n"
            )
            all_muts = (
                MutationSpec(
                    "ml_iter_ownership_block",
                    (
                        (
                            f"    for val in {v1}.iter().copied() {{\n"
                            f"        if val >= {v2} {{\n"
                            f"            {v3}.push(val + {c2});\n"
                            f"        }}\n"
                            f"    }}",
                            f"    for val in {v1}.iter() {{\n"
                            f"        if *val >= {v2} {{ {v3}.push(val); }}\n"
                            f"    }}",
                        ),
                    ),
                ),
                MutationSpec(
                    "ml_multi_hunk_2",
                    (
                        (f"    let mut {v3}: Vec<i32> = Vec::new();", f"    let {v3}: Vec<i32> = Vec::new();"),
                        (f"    {v3}\n}}", f"    {v3};\n}}"),
                    ),
                ),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 3:
            # Lifetime 'a + &mut self struct/impl coupled multi-hunk + multi-line guard
            clean = (
                f"pub struct {ty_name}<'a> {{\n"
                f"    pub items: Vec<&'a str>,\n"
                f"    pub cap: usize,\n"
                f"}}\n\n"
                f"impl<'a> {ty_name}<'a> {{\n"
                f"    pub fn {fn_name}(&mut self, {v1}: &'a str) -> Option<&'a str> {{\n"
                f"        if self.items.len() >= self.cap {{\n"
                f"            return None;\n"
                f"        }}\n"
                f"        self.items.push({v1});\n"
                f"        Some({v1})\n"
                f"    }}\n"
                f"}}\n"
            )
            test = (
                f'fn main() {{ let mut b = {ty_name} {{ items: Vec::new(), cap: 1 }}; '
                f'assert_eq!(b.{fn_name}("ok"), Some("ok")); '
                f'assert_eq!(b.{fn_name}("full"), None); }}\n'
            )
            all_muts = (
                MutationSpec(
                    "ml_lifetime_mut_hunk2",
                    (
                        (f"    pub fn {fn_name}(&mut self, {v1}: &'a str) -> Option<&'a str>",
                         f"    pub fn {fn_name}(&self, {v1}: &str) -> Option<&str>"),
                        (f"        Some({v1})\n    }}", f"        {v1}\n    }}"),
                    ),
                ),
                MutationSpec(
                    "ml_guard_return_block",
                    (
                        (
                            f"        if self.items.len() >= self.cap {{\n"
                            f"            return None;\n"
                            f"        }}\n"
                            f"        self.items.push({v1});\n"
                            f"        Some({v1})",
                            f"        self.items.push({v1});\n"
                            f"        {v1}",
                        ),
                    ),
                ),
            )
            decls = (f"pub struct {ty_name}<", f"pub fn {fn_name}(")
        elif arch == 4:
            # Struct field type + constructor + usage (2-3 hunk coupled)
            clean = (
                f"#[derive(Debug, PartialEq, Eq)]\n"
                f"pub struct {ty_name} {{\n"
                f"    pub {v1}: u32,\n"
                f"    pub {v2}: u32,\n"
                f"}}\n\n"
                f"pub fn {fn_name}(nums: &[u32]) -> {ty_name} {{\n"
                f"    let mut lo: u32 = 0;\n"
                f"    let mut hi: u32 = 0;\n"
                f"    for &n in nums {{\n"
                f"        if n < {c1} {{\n"
                f"            lo += n;\n"
                f"        }} else {{\n"
                f"            hi += n;\n"
                f"        }}\n"
                f"    }}\n"
                f"    {ty_name} {{ {v1}: lo, {v2}: hi }}\n"
                f"}}\n"
            )
            test = (
                f"fn main() {{ assert_eq!({fn_name}(&[1, {c1 + 2}, 2]), "
                f"{ty_name} {{ {v1}: 3, {v2}: {c1 + 2} }}); }}\n"
            )
            all_muts = (
                MutationSpec(
                    "ml_struct_field_hunk2",
                    (
                        (f"    pub {v1}: u32,\n    pub {v2}: u32,", f"    pub {v1}: u64,\n    pub {v2}: u64,"),
                        ("    let mut lo: u32 = 0;\n    let mut hi: u32 = 0;", "    let lo: u32 = 0;\n    let hi: u32 = 0;"),
                    ),
                ),
                MutationSpec(
                    "ml_loop_mut_block",
                    (
                        (
                            "    let mut lo: u32 = 0;\n    let mut hi: u32 = 0;\n    for &n in nums {",
                            "    let lo: u32 = 0;\n    let hi: u32 = 0;\n    for n in nums {",
                        ),
                    ),
                ),
            )
            decls = (f"pub struct {ty_name}", f"pub fn {fn_name}(")
        elif arch == 5:
            # Exhaustive 4-variant enum + multi-line match block replacement
            clean = (
                f"pub enum {ty_name} {{\n"
                f"    Open(i32),\n"
                f"    Wait(i32),\n"
                f"    Done,\n"
                f"    Drop,\n"
                f"}}\n\n"
                f"pub fn {fn_name}({v1}: {ty_name}) -> i32 {{\n"
                f"    match {v1} {{\n"
                f"        {ty_name}::Open(n) => n + {c1},\n"
                f"        {ty_name}::Wait(n) => n * {c2},\n"
                f"        {ty_name}::Done => {c2},\n"
                f"        {ty_name}::Drop => -1,\n"
                f"    }}\n"
                f"}}\n"
            )
            test = (
                f"fn main() {{ assert_eq!({fn_name}({ty_name}::Open(3)), {3 + c1}); "
                f"assert_eq!({fn_name}({ty_name}::Wait(4)), {4 * c2}); "
                f"assert_eq!({fn_name}({ty_name}::Done), {c2}); "
                f"assert_eq!({fn_name}({ty_name}::Drop), -1); }}\n"
            )
            all_muts = (
                MutationSpec(
                    "ml_match_block",
                    (
                        (
                            f"        {ty_name}::Wait(n) => n * {c2},\n"
                            f"        {ty_name}::Done => {c2},\n"
                            f"        {ty_name}::Drop => -1,\n",
                            f"        {ty_name}::Wait(n) => n * {c2},\n",
                        ),
                    ),
                ),
                MutationSpec(
                    "ml_multi_hunk_2",
                    (
                        (f"pub fn {fn_name}({v1}: {ty_name}) -> i32", f"pub fn {fn_name}({v1}: {ty_name}) -> u32"),
                        (f"        {ty_name}::Drop => -1,\n", ""),
                    ),
                ),
            )
            decls = (f"pub enum {ty_name}", f"pub fn {fn_name}(")
        elif arch == 6:
            # BTreeMap E0502 borrow split multi-line block + 2-hunk import/mut
            clean = (
                f"use std::collections::BTreeMap;\n\n"
                f"pub fn {fn_name}({v1}: &mut BTreeMap<String, u32>, key: &str, {v2}: u32) -> u32 {{\n"
                f"    let prev = {v1}.get(key).copied().unwrap_or(0);\n"
                f"    let next = prev + {v2};\n"
                f"    {v1}.insert(key.to_string(), next);\n"
                f"    next\n"
                f"}}\n"
            )
            test = (
                f'fn main() {{ let mut m = BTreeMap::new(); '
                f'assert_eq!({fn_name}(&mut m, "a", 4), 4); '
                f'assert_eq!({fn_name}(&mut m, "a", 3), 7); }}\n'
            )
            all_muts = (
                MutationSpec(
                    "ml_btreemap_borrow_block",
                    (
                        (
                            f"    let prev = {v1}.get(key).copied().unwrap_or(0);\n"
                            f"    let next = prev + {v2};\n"
                            f"    {v1}.insert(key.to_string(), next);\n"
                            f"    next",
                            f"    if let Some(prev) = {v1}.get(key) {{\n"
                            f"        {v1}.insert(key.to_string(), *prev + {v2});\n"
                            f"        return *prev + {v2};\n"
                            f"    }}\n"
                            f"    {v1}.insert(key.to_string(), {v2});\n"
                            f"    {v2}",
                        ),
                    ),
                ),
                MutationSpec(
                    "ml_multi_hunk_2",
                    (
                        ("use std::collections::BTreeMap;\n\n", ""),
                        (f"{v1}: &mut BTreeMap<String, u32>", f"{v1}: &BTreeMap<String, u32>"),
                    ),
                ),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 7:
            # Cooperating helper + public caller (2-hunk signature + call site)
            clean = (
                f"fn {helper_name}(a: i32, b: i32) -> i32 {{\n"
                f"    if a > b {{ a }} else {{ b }}\n"
                f"}}\n\n"
                f"pub fn {fn_name}({v1}: &[i32], {v2}: i32) -> i32 {{\n"
                f"    let mut acc = {v2};\n"
                f"    for &x in {v1} {{\n"
                f"        acc = {helper_name}(acc, x + {c2});\n"
                f"    }}\n"
                f"    acc\n"
                f"}}\n"
            )
            test = (
                f"fn main() {{ assert_eq!({fn_name}(&[2, 9, 4], 5), {9 + c2}); "
                f"assert_eq!({fn_name}(&[], 5), 5); }}\n"
            )
            all_muts = (
                MutationSpec(
                    "ml_sig_callsite_hunk2",
                    (
                        (f"fn {helper_name}(a: i32, b: i32) -> i32", f"fn {helper_name}(a: u32, b: u32) -> u32"),
                        (f"    let mut acc = {v2};", f"    let acc = {v2};"),
                    ),
                ),
                MutationSpec(
                    "ml_loop_acc_block",
                    (
                        (
                            f"    let mut acc = {v2};\n"
                            f"    for &x in {v1} {{\n"
                            f"        acc = {helper_name}(acc, x + {c2});\n"
                            f"    }}\n"
                            f"    acc",
                            f"    let acc = {v2};\n"
                            f"    for x in {v1} {{\n"
                            f"        acc = {helper_name}(acc, x + {c2});\n"
                            f"    }}\n"
                            f"    acc;",
                        ),
                    ),
                ),
            )
            decls = (f"pub fn {fn_name}(",)
        elif arch == 8:
            # Multi-line `let ... else` Option->Result guard + 2-hunk Err/semicolon
            clean = (
                f"pub fn {fn_name}({v1}: &[i32], {v2}: usize) -> Result<i32, String> {{\n"
                f"    let Some(&item) = {v1}.get({v2}) else {{\n"
                f'        return Err("oob".to_string());\n'
                f"    }};\n"
                f"    if item < 0 {{\n"
                f'        return Err("neg".to_string());\n'
                f"    }}\n"
                f"    Ok(item * {c2})\n"
                f"}}\n"
            )
            test = (
                f'fn main() {{ assert_eq!({fn_name}(&[3, 7], 1), Ok({7 * c2})); '
                f'assert!({fn_name}(&[3], 4).is_err()); '
                f'assert!({fn_name}(&[-2], 0).is_err()); }}\n'
            )
            all_muts = (
                MutationSpec(
                    "ml_let_else_block",
                    (
                        (
                            f"    let Some(&item) = {v1}.get({v2}) else {{\n"
                            f'        return Err("oob".to_string());\n'
                            f"    }};\n"
                            f"    if item < 0 {{",
                            f"    let item = {v1}.get({v2});\n"
                            f"    if item < 0 {{",
                        ),
                    ),
                ),
                MutationSpec(
                    "ml_multi_hunk_2",
                    (
                        ('        return Err("neg".to_string());', '        return Err("neg");'),
                        (f"    Ok(item * {c2})\n}}", f"    Ok(item * {c2});\n}}"),
                    ),
                ),
            )
            decls = (f"pub fn {fn_name}(",)
        else:
            # Generic <T: Ord + Clone> + multi-line empty/sort/dedup/truncate + 3-hunk
            clean = (
                f"pub fn {fn_name}<T: Ord + Clone>({v1}: &[T], {v2}: usize) -> Vec<T> {{\n"
                f"    if {v2} == 0 {{\n"
                f"        return Vec::new();\n"
                f"    }}\n"
                f"    let mut {v3} = {v1}.to_vec();\n"
                f"    {v3}.sort();\n"
                f"    {v3}.dedup();\n"
                f"    {v3}.truncate({v2});\n"
                f"    {v3}\n"
                f"}}\n"
            )
            test = (
                f"fn main() {{ assert_eq!({fn_name}(&[5, 2, 5, 1, 2], 2), vec![1, 2]); "
                f"assert_eq!({fn_name}(&[3, 1], 0), Vec::<i32>::new()); }}\n"
            )
            all_muts = (
                MutationSpec(
                    "ml_multi_hunk_3",
                    (
                        ("<T: Ord + Clone>", "<T: Clone>"),
                        (f"    let mut {v3} = {v1}.to_vec();", f"    let {v3} = {v1}.to_vec();"),
                        (f"    {v3}\n}}", f"    {v3};\n}}"),
                    ),
                ),
                MutationSpec(
                    "ml_generic_sort_block",
                    (
                        (
                            f"    let mut {v3} = {v1}.to_vec();\n"
                            f"    {v3}.sort();\n"
                            f"    {v3}.dedup();\n"
                            f"    {v3}.truncate({v2});\n"
                            f"    {v3}",
                            f"    let {v3} = {v1};\n"
                            f"    {v3}.sort();\n"
                            f"    {v3}.to_vec()",
                        ),
                    ),
                ),
            )
            decls = (f"pub fn {fn_name}<",)

        muts = tuple(all_muts[:mutations_per_cluster])
        clusters.append(
            CodeCluster(
                cluster_id=f"ml_rs_{i:04d}_{fn_name}",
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


def generate_multiline_ts_clusters(
    count: int = 200,
    *,
    seed: int = 9201,
    forbidden_symbols: set[str] | None = None,
    mutations_per_cluster: int = 2,
) -> list[CodeCluster]:
    """Generate `count` distinct strict TypeScript multiline/multi-hunk clusters across 10 archetypes."""
    rng = np.random.default_rng(seed)
    used: set[str] = set(forbidden_symbols or ())
    for sig in DEMO5_AUDIT_SIGNATURES.values():
        used.update(sig["symbols"])
    clusters: list[CodeCluster] = []

    for i in range(count):
        arch = i % 10
        cycle = i // 10
        domain = _ML_DOMAINS[(i * 5 + cycle) % len(_ML_DOMAINS)]
        fn_name = _fresh_ml_ident(rng, used, style="camel", tag_idx=i)
        helper_name = _fresh_ml_ident(rng, used, style="camel", tag_idx=i + 40000)
        ty_name = _fresh_ml_ident(rng, used, style="pascal", tag_idx=i + 20000)
        v1, v2, v3 = _pick_vars(rng, _ML_TS_VARS, 3, used)
        c1 = int(rng.integers(2, 19))
        c2 = int(rng.integers(2, 9))
        fpath = f"src/ml_ts/{domain}/{fn_name}.ts"

        if arch == 0:
            # Multi-line strictNullChecks multi-branch guard + 2-hunk
            clean = (
                f"export function {fn_name}(\n"
                f"  {v1}: string | null,\n"
                f"  {v2}: string | undefined,\n"
                f"  {v3}: string,\n"
                f"): string {{\n"
                f"  if ({v1} === null) {{\n"
                f"    return {v3};\n"
                f"  }}\n"
                f"  if ({v2} === undefined) {{\n"
                f"    return {v1}.trim();\n"
                f"  }}\n"
                f'  return `${{{v1}.trim()}}/${{{v2}.trim()}}`;\n'
                f"}}\n"
            )
            test = (
                f'if ({fn_name}(" a ", " b ", "x") !== "a/b" || '
                f'{fn_name}(null, "b", "x") !== "x" || '
                f'{fn_name}(" a ", undefined, "x") !== "a") throw new Error("fail");\n'
            )
            all_muts = (
                MutationSpec(
                    "ts_ml_null_guard_block",
                    (
                        (
                            f"  if ({v1} === null) {{\n"
                            f"    return {v3};\n"
                            f"  }}\n"
                            f"  if ({v2} === undefined) {{\n"
                            f"    return {v1}.trim();\n"
                            f"  }}\n",
                            "",
                        ),
                    ),
                ),
                MutationSpec(
                    "ts_ml_multi_hunk_2",
                    (
                        (f"  {v3}: string,", f"  {v3}: number,"),
                        (f"  if ({v2} === undefined) {{\n    return {v1}.trim();\n  }}\n", ""),
                    ),
                ),
            )
            decls = (f"export function {fn_name}(",)
        elif arch == 1:
            # Exhaustive discriminated union switch block + 2-hunk
            clean = (
                f"export type {ty_name} =\n"
                f'  | {{ readonly kind: "hit"; readonly {v1}: number }}\n'
                f'  | {{ readonly kind: "miss"; readonly {v2}: number }}\n'
                f'  | {{ readonly kind: "skip" }};\n\n'
                f"export function {fn_name}(ev: {ty_name}): number {{\n"
                f"  switch (ev.kind) {{\n"
                f'    case "hit":\n'
                f"      return ev.{v1} + {c1};\n"
                f'    case "miss":\n'
                f"      return ev.{v2} * {c2};\n"
                f'    case "skip":\n'
                f"      return 0;\n"
                f"  }}\n"
                f"}}\n"
            )
            test = (
                f'if ({fn_name}({{ kind: "hit", {v1}: 4 }}) !== {4 + c1} || '
                f'{fn_name}({{ kind: "miss", {v2}: 3 }}) !== {3 * c2} || '
                f'{fn_name}({{ kind: "skip" }}) !== 0) throw new Error("fail");\n'
            )
            all_muts = (
                MutationSpec(
                    "ts_ml_switch_block",
                    (
                        (
                            f'    case "miss":\n'
                            f"      return ev.{v2} * {c2};\n"
                            f'    case "skip":\n'
                            f"      return 0;\n",
                            "",
                        ),
                    ),
                ),
                MutationSpec(
                    "ts_ml_multi_hunk_2",
                    (
                        (f"export function {fn_name}(ev: {ty_name}): number", f"export function {fn_name}(ev: {ty_name}): string"),
                        (f"return ev.{v1} + {c1};", f"return ev.{v1}s + {c1};"),
                    ),
                ),
            )
            decls = (f"export type {ty_name}", f"export function {fn_name}(")
        elif arch == 2:
            # User-defined type guard (`v is Ty`) + caller (2-hunk)
            clean = (
                f"export interface {ty_name} {{\n"
                f"  readonly {v1}: number;\n"
                f"}}\n\n"
                f"function {helper_name}(v: number | {ty_name}): v is {ty_name} {{\n"
                f'  return typeof v === "object" && v !== null;\n'
                f"}}\n\n"
                f"export function {fn_name}(xs: readonly (number | {ty_name})[]): number {{\n"
                f"  let sum = 0;\n"
                f"  for (const x of xs) {{\n"
                f"    if ({helper_name}(x)) {{\n"
                f"      sum += x.{v1};\n"
                f"    }} else {{\n"
                f"      sum += x + {c2};\n"
                f"    }}\n"
                f"  }}\n"
                f"  return sum;\n"
                f"}}\n"
            )
            test = (
                f"if ({fn_name}([2, {{ {v1}: 7 }}, 3]) !== {2 + c2 + 7 + 3 + c2}) "
                f'throw new Error("fail");\n'
            )
            all_muts = (
                MutationSpec(
                    "ts_ml_type_guard_hunk2",
                    (
                        (f"): v is {ty_name} {{", "): boolean {"),
                        (f"export function {fn_name}(xs: readonly (number | {ty_name})[]): number",
                         f"export function {fn_name}(xs: readonly (number | {ty_name})[]): string"),
                    ),
                ),
                MutationSpec(
                    "ts_ml_type_guard_block",
                    (
                        (
                            f"    if ({helper_name}(x)) {{\n"
                            f"      sum += x.{v1};\n"
                            f"    }} else {{\n"
                            f"      sum += x + {c2};\n"
                            f"    }}",
                            f"    sum += x.{v1};\n"
                            f"    sum += {c2};",
                        ),
                    ),
                ),
            )
            decls = (f"export interface {ty_name}", f"export function {fn_name}(")
        elif arch == 3:
            # readonly array immutability multi-line block rewrite + 2-hunk
            clean = (
                f"export function {fn_name}(\n"
                f"  {v1}: readonly number[],\n"
                f"  {v2}: number,\n"
                f"): number[] {{\n"
                f"  const copy = [...{v1}, {v2}];\n"
                f"  copy.sort((a, b) => a - b);\n"
                f"  return copy;\n"
                f"}}\n"
            )
            test = (
                f"const r = {fn_name}([5, 1], 3); "
                f'if (r.join(",") !== "1,3,5") throw new Error("fail");\n'
            )
            all_muts = (
                MutationSpec(
                    "ts_ml_readonly_block",
                    (
                        (
                            f"  const copy = [...{v1}, {v2}];\n"
                            f"  copy.sort((a, b) => a - b);\n"
                            f"  return copy;",
                            f"  {v1}.push({v2});\n"
                            f"  {v1}.sort((a, b) => a - b);\n"
                            f"  return {v1};",
                        ),
                    ),
                ),
                MutationSpec(
                    "ts_ml_multi_hunk_2",
                    (
                        ("): number[] {", "): string[] {"),
                        (f"  const copy = [...{v1}, {v2}];\n  copy.sort((a, b) => a - b);\n  return copy;",
                         f"  {v1}.push({v2});\n  return {v1};"),
                    ),
                ),
            )
            decls = (f"export function {fn_name}(",)
        elif arch == 4:
            # async / Promise<number> + await + null guard multi-line & multi-hunk
            clean = (
                f"export async function {fn_name}(\n"
                f"  load: () => Promise<number | null>,\n"
                f"  {v1}: number,\n"
                f"): Promise<number> {{\n"
                f"  const {v2} = await load();\n"
                f"  if ({v2} === null) {{\n"
                f"    return {v1};\n"
                f"  }}\n"
                f"  return {v2} + {c1};\n"
                f"}}\n"
            )
            test = (
                f"(async () => {{\n"
                f"  const a = await {fn_name}(async () => 4, 9);\n"
                f"  const b = await {fn_name}(async () => null, 9);\n"
                f'  if (a !== {4 + c1} || b !== 9) throw new Error("fail");\n'
                f"}})();\n"
            )
            all_muts = (
                MutationSpec(
                    "ts_ml_async_block",
                    (
                        (
                            f"  const {v2} = await load();\n"
                            f"  if ({v2} === null) {{\n"
                            f"    return {v1};\n"
                            f"  }}\n"
                            f"  return {v2} + {c1};",
                            f"  const {v2} = load();\n"
                            f"  return {v2} + {c1};",
                        ),
                    ),
                ),
                MutationSpec(
                    "ts_ml_async_hunk2",
                    (
                        (f"export async function {fn_name}(", f"export function {fn_name}("),
                        ("): Promise<number> {", "): number {"),
                    ),
                ),
            )
            decls = (f"export async function {fn_name}(",)
        elif arch == 5:
            # Interface optional field + multi-line guard + 2-hunk alignment
            clean = (
                f"export interface {ty_name} {{\n"
                f"  readonly {v1}: number;\n"
                f"  readonly {v2}?: number;\n"
                f"}}\n\n"
                f"export function {fn_name}(cfg: {ty_name}): number {{\n"
                f"  if (cfg.{v2} === undefined) {{\n"
                f"    return cfg.{v1} + {c1};\n"
                f"  }}\n"
                f"  return cfg.{v1} + cfg.{v2} * {c2};\n"
                f"}}\n"
            )
            test = (
                f"if ({fn_name}({{ {v1}: 5 }}) !== {5 + c1} || "
                f"{fn_name}({{ {v1}: 5, {v2}: 3 }}) !== {5 + 3 * c2}) "
                f'throw new Error("fail");\n'
            )
            all_muts = (
                MutationSpec(
                    "ts_ml_optional_guard_block",
                    (
                        (
                            f"  if (cfg.{v2} === undefined) {{\n"
                            f"    return cfg.{v1} + {c1};\n"
                            f"  }}\n",
                            "",
                        ),
                    ),
                ),
                MutationSpec(
                    "ts_ml_multi_hunk_2",
                    (
                        (f"export function {fn_name}(cfg: {ty_name}): number", f"export function {fn_name}(cfg: {ty_name}): string"),
                        (f"  if (cfg.{v2} === undefined) {{\n    return cfg.{v1} + {c1};\n  }}\n", ""),
                    ),
                ),
            )
            decls = (f"export interface {ty_name}", f"export function {fn_name}(")
        elif arch == 6:
            # ReadonlyMap<string, Interface> lookup + multi-line fallback block + 2-hunk
            clean = (
                f"export interface {ty_name} {{\n"
                f"  readonly {v1}: number;\n"
                f"  readonly {v2}: number;\n"
                f"}}\n\n"
                f"export function {fn_name}(\n"
                f"  store: ReadonlyMap<string, {ty_name}>,\n"
                f"  key: string,\n"
                f"  {v3}: number,\n"
                f"): number {{\n"
                f"  const hit = store.get(key);\n"
                f"  if (hit === undefined) {{\n"
                f"    return {v3};\n"
                f"  }}\n"
                f"  return hit.{v1} + hit.{v2} * {c2};\n"
                f"}}\n"
            )
            test = (
                f'const m = new Map<string, {ty_name}>([["k", {{ {v1}: 2, {v2}: 3 }}]]); '
                f'if ({fn_name}(m, "k", 9) !== {2 + 3 * c2} || {fn_name}(m, "z", 9) !== 9) '
                f'throw new Error("fail");\n'
            )
            all_muts = (
                MutationSpec(
                    "ts_ml_map_guard_block",
                    (
                        (
                            f"  const hit = store.get(key);\n"
                            f"  if (hit === undefined) {{\n"
                            f"    return {v3};\n"
                            f"  }}\n",
                            "  const hit = store.get(key);\n",
                        ),
                    ),
                ),
                MutationSpec(
                    "ts_ml_multi_hunk_2",
                    (
                        (f"store: ReadonlyMap<string, {ty_name}>,", "store: ReadonlyMap<string, number>,"),
                        (f"  {v3}: number,", f"  {v3}: string,"),
                    ),
                ),
            )
            decls = (f"export interface {ty_name}", f"export function {fn_name}(")
        elif arch == 7:
            # Cooperating helper + exported caller (2-hunk signature + call site)
            clean = (
                f"function {helper_name}(a: number, b: number): number {{\n"
                f"  return a > b ? a : b;\n"
                f"}}\n\n"
                f"export function {fn_name}(\n"
                f"  {v1}: readonly number[],\n"
                f"  {v2}: number,\n"
                f"): number {{\n"
                f"  let best = {v2};\n"
                f"  for (const n of {v1}) {{\n"
                f"    best = {helper_name}(best, n + {c2});\n"
                f"  }}\n"
                f"  return best;\n"
                f"}}\n"
            )
            test = (
                f"if ({fn_name}([1, 8, 3], 4) !== {8 + c2} || "
                f'{fn_name}([], 4) !== 4) throw new Error("fail");\n'
            )
            all_muts = (
                MutationSpec(
                    "ts_ml_sig_callsite_hunk2",
                    (
                        (f"function {helper_name}(a: number, b: number): number",
                         f"function {helper_name}(a: string, b: number): string"),
                        ("): number {", "): string {"),
                    ),
                ),
                MutationSpec(
                    "ts_ml_loop_block",
                    (
                        (
                            f"  let best = {v2};\n"
                            f"  for (const n of {v1}) {{\n"
                            f"    best = {helper_name}(best, n + {c2});\n"
                            f"  }}",
                            f"  const best = {v2};\n"
                            f"  for (const n of {v1}) {{ best = {helper_name}(best, n + {c2}); }}",
                        ),
                    ),
                ),
            )
            decls = (f"export function {fn_name}(",)
        elif arch == 8:
            # Multi-line typeof narrowing block (3-way union) + 2-hunk
            clean = (
                f"export type {ty_name} = number | string | {{ readonly {v1}: number }};\n\n"
                f"export function {fn_name}(val: {ty_name}): number {{\n"
                f'  if (typeof val === "number") {{\n'
                f"    return val + {c1};\n"
                f"  }}\n"
                f'  if (typeof val === "string") {{\n'
                f"    return val.length * {c2};\n"
                f"  }}\n"
                f"  return val.{v1};\n"
                f"}}\n"
            )
            test = (
                f'if ({fn_name}(5) !== {5 + c1} || '
                f'{fn_name}("abc") !== {3 * c2} || '
                f'{fn_name}({{ {v1}: 9 }}) !== 9) throw new Error("fail");\n'
            )
            all_muts = (
                MutationSpec(
                    "ts_ml_typeof_block",
                    (
                        (
                            f'  if (typeof val === "number") {{\n'
                            f"    return val + {c1};\n"
                            f"  }}\n"
                            f'  if (typeof val === "string") {{\n'
                            f"    return val.length * {c2};\n"
                            f"  }}\n",
                            "",
                        ),
                    ),
                ),
                MutationSpec(
                    "ts_ml_multi_hunk_2",
                    (
                        (f"export function {fn_name}(val: {ty_name}): number", f"export function {fn_name}(val: {ty_name}): boolean"),
                        (f'  if (typeof val === "string") {{\n    return val.length * {c2};\n  }}\n', ""),
                    ),
                ),
            )
            decls = (f"export type {ty_name}", f"export function {fn_name}(")
        else:
            # Generic <T extends Record<string, number>, K extends keyof T> + rows.at(0) undefined guard
            clean = (
                f"export function {fn_name}<\n"
                f"  T extends Record<string, number>,\n"
                f"  K extends keyof T,\n"
                f">(rows: readonly T[], key: K, {v1}: number): number {{\n"
                f"  const head = rows.at(0);\n"
                f"  if (head === undefined) {{\n"
                f"    return {v1};\n"
                f"  }}\n"
                f"  return head[key] + {c1};\n"
                f"}}\n"
            )
            test = (
                f'if ({fn_name}([( {{ a: 6 }} )], "a", 2) !== {6 + c1} || '
                f'{fn_name}([] as readonly {{ a: number }}[], "a", 2) !== 2) throw new Error("fail");\n'
            )
            all_muts = (
                MutationSpec(
                    "ts_ml_generic_guard_block",
                    (
                        (
                            f"  const head = rows.at(0);\n"
                            f"  if (head === undefined) {{\n"
                            f"    return {v1};\n"
                            f"  }}\n",
                            "  const head = rows.at(0);\n",
                        ),
                    ),
                ),
                MutationSpec(
                    "ts_ml_generic_hunk2",
                    (
                        ("  T extends Record<string, number>,", "  T,"),
                        ("): number {", "): string {"),
                    ),
                ),
            )
            decls = (f"export function {fn_name}<",)

        muts = tuple(all_muts[:mutations_per_cluster])
        clusters.append(
            CodeCluster(
                cluster_id=f"ml_ts_{i:04d}_{fn_name}",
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


def build_multiline_corpus_dataset(
    output_dir: str | Path,
    *,
    existing_eval_jsonl: str | Path | None = None,
    hard_eval_jsonl: str | Path | None = None,
    hard_val_jsonl: str | Path | None = None,
    existing_train_jsonls: Sequence[str | Path] = (),
    demo_dir: str | Path | None = None,
    clusters_per_lang: int = 200,
    mutations_per_cluster: int = 2,
    max_sample_bytes: int = 1020,
    max_workers: int = 12,
    verify_tests: bool = True,
    seed: int = 9101,
) -> dict[str, Any]:
    """Build, real-compiler verify, quadruple-zero-leak audit, and save the Phase 9 multiline corpus."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    existing_eval = _load_or_ref_tasks(existing_eval_jsonl, (*RUST_EVAL_CLUSTERS, *TS_EVAL_CLUSTERS), "eval")
    hard_eval = _load_or_ref_tasks(hard_eval_jsonl, (*HARD_RUST_EVAL_CLUSTERS, *HARD_TS_EVAL_CLUSTERS), "eval")
    hard_val = _load_or_ref_tasks(hard_val_jsonl, (*HARD_RUST_VAL_CLUSTERS, *HARD_TS_VAL_CLUSTERS), "eval")
    demo5_refs = load_demo5_reference_tasks(demo_dir)

    forbidden = _collect_all_identifiers([*existing_eval, *hard_eval, *hard_val, *demo5_refs])
    for sig in DEMO5_AUDIT_SIGNATURES.values():
        forbidden.update(sig["symbols"])
    for c in (*RUST_TRAIN_CLUSTERS, *TS_TRAIN_CLUSTERS):
        forbidden.update(_extract_symbols(c.clean_code))
    for p in existing_train_jsonls:
        for t in load_repair_tasks(p):
            forbidden.update(_extract_symbols(t.fixed_code))

    rs_clusters = generate_multiline_rust_clusters(
        clusters_per_lang,
        seed=seed,
        forbidden_symbols=forbidden,
        mutations_per_cluster=mutations_per_cluster,
    )
    for c in rs_clusters:
        forbidden.update(_extract_symbols(c.clean_code))
    ts_clusters = generate_multiline_ts_clusters(
        clusters_per_lang,
        seed=seed + 100,
        forbidden_symbols=forbidden,
        mutations_per_cluster=mutations_per_cluster,
    )

    ml_tasks, warnings = _compile_clusters(
        [*rs_clusters, *ts_clusters],
        seq_len=max_sample_bytes + 4,
        verify_tests=verify_tests,
        max_workers=max_workers,
        seed=seed,
    )
    if not ml_tasks:
        raise RuntimeError(f"Multiline corpus synthesis produced 0 tasks! warnings={warnings[:5]}")

    leak_report = audit_quadruple_zero_leak(
        train_tasks=ml_tasks,
        existing_eval=existing_eval,
        hard_eval=hard_eval,
        hard_val=hard_val,
        demo5_tasks=demo5_refs,
    )
    if not leak_report["zero_leak_passed"]:
        raise RuntimeError(f"Quadruple zero-leak audit FAILED: {json.dumps(leak_report, indent=2)}")

    rt_audit = verify_hunk_roundtrip_all(ml_tasks)
    if not rt_audit["all_passed"]:
        raise RuntimeError(f"Hunk roundtrip audit FAILED: {rt_audit['failures'][:5]}")

    out_jsonl = out_root / "multiline_train_pool.jsonl"
    save_repair_tasks(ml_tasks, out_jsonl)

    sample_lens = [len(t.sample_bytes(add_bos_eos=True, repair_format="hunk")) for t in ml_tasks]
    stats = {
        "output_dir": str(out_root),
        "jsonl_path": str(out_jsonl),
        "multiline_train_pool": {
            "total": len(ml_tasks),
            "unique_clusters": len({t.cluster_id for t in ml_tasks}),
            "by_language": dict(sorted(Counter(t.language for t in ml_tasks).items())),
            "by_category": dict(sorted(Counter(f"{t.language}:{t.bug_category}" for t in ml_tasks).items())),
            "sample_bytes_mean": round(sum(sample_lens) / max(len(sample_lens), 1), 1),
            "sample_bytes_max": max(sample_lens) if sample_lens else 0,
            "max_sample_bytes_limit": max_sample_bytes,
        },
        "quadruple_zero_leak": leak_report,
        "hunk_roundtrip": rt_audit,
        "warnings_count": len(warnings),
        "warnings_sample": warnings[:10],
    }
    (out_root / "multiline_dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (out_root / "quadruple_zero_leak_report.json").write_text(json.dumps(leak_report, indent=2), encoding="utf-8")
    return stats
