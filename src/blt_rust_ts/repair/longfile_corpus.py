"""BLT-RustTS v2 LongFile 64 long-context zero-leak benchmark (32 Rust + 32 TypeScript).

Generates 64 strictly independent, real-world long-file code-repair tasks where:
  - Every source file is 1,500-3,800 bytes (~55-130 lines): exceeds the legacy 1,024 B window
    100% of the time, while the full Hunk-formatted sample (`<|bos|>...<|eos|>`) fits 100%
    inside the v2 `seq_len = 4,096 B` context window.
  - Covers 8 distinct long-file archetypes per language (4 independent domain modules each = 32):
      * Long-distance top-of-file struct/interface/enum definitions -> bottom function repairs
      * Loop-inline expressions (Rust `.unwrap_or(0)` / `as i64`, TS `?? 0` / `?.` / `readonly`)
      * Borrow scope separation (`&mut` vs `&`) and immutability-preserving updates
      * Multi-line guards and 2-3 hunk multi-location repairs separated by 25-60 lines
      * 100% public API preservation & 0% unnatural stubs (verified via `api_guard` + hidden tests)
  - Verified with real `rustc --edition=2021` and `tsc --noEmit --strict`, hidden behavioral
    unit tests, anti-cheat (`0%`), lossless Hunk roundtrip (`100%`), and zero-leak audit
    against all 5 prior eval/val/holdout sets (Existing 64, Hard 64, `hard_val_select` 32,
    `idiomatic_val_32` 32, Holdout 9).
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
    _compile_clusters,
)
from blt_rust_ts.repair.idiomatic_corpus import (
    OWNER_DEMO4_AUDIT_SIGNATURES,
    load_owner_demo4_reference_tasks,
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
    CodeCluster,
    MutationSpec,
)
from blt_rust_ts.repair.ts_corpus import TS_EVAL_CLUSTERS

LONGFILE_MIN_BYTES: int = 1500
LONGFILE_MAX_BYTES: int = 3800
LONGFILE_SEQ_LEN: int = 4096

# 32 distinct Rust domain tuples: (slug, PrefixPascal, item_noun, metric_noun, c1, c2, c3)
_RUST_SPECS: tuple[tuple[str, str, str, str, int, int, int], ...] = (
    # Archetype 0: Long-distance struct definition + Option/type mismatch in bottom aggregator
    ("fleet_telemetry", "Fleet", "beacon", "signal", 12, 3, 250),
    ("harbor_berth", "Harbor", "vessel", "tonnage", 15, 4, 400),
    ("orchard_harvest", "Orchard", "crate_lot", "yield_g", 18, 2, 320),
    ("kiln_thermal", "Kiln", "sensor", "kelvin", 20, 5, 500),
    # Archetype 1: Loop-inline Option::unwrap_or(0) + i64 cast in multi-stage reducer
    ("freight_parcel", "Freight", "parcel", "mass", 10, 7, 180),
    ("turbine_blade", "Turbine", "rotor", "torque", 14, 6, 290),
    ("foundry_ingot", "Foundry", "ingot", "purity", 16, 3, 350),
    ("transit_coach", "Transit", "coach", "ridership", 11, 8, 220),
    # Archetype 2: Borrow scope separation (&mut vs &) in stateful table update
    ("depot_stock", "Depot", "pallet", "units", 8, 4, 150),
    ("library_folio", "Library", "folio", "loans", 9, 5, 190),
    ("clinic_triage", "Clinic", "ticket", "priority", 7, 3, 140),
    ("studio_render", "Studio", "frame", "samples", 12, 6, 240),
    # Archetype 3: Multi-hunk (2-3 hunks separated by 30+ lines) mut + semicolon + Option
    ("quarry_haul", "Quarry", "load", "grade", 13, 4, 260),
    ("marina_slip", "Marina", "dinghy", "draft", 15, 3, 280),
    ("winery_cask", "Winery", "cask", "liters", 17, 5, 340),
    ("glacier_probe", "Glacier", "core", "depth", 19, 2, 380),
    # Archetype 4: Multi-line guard & exhaustive enum match referencing top-of-file 5-variant enum
    ("grid_breaker", "Grid", "breaker", "amperes", 25, 4, 420),
    ("subway_signal", "Subway", "aspect", "headway", 30, 5, 480),
    ("sluice_canal", "Sluice", "gate", "flow", 22, 3, 360),
    ("radar_sweep", "Radar", "echo", "decibel", 28, 6, 440),
    # Archetype 5: Lifetime-annotated slice parser referencing top-of-file FrameView<'a>
    ("packet_wire", "Packet", "header", "checksum", 4, 2, 96),
    ("journal_wal", "Journal", "record", "offset", 6, 3, 128),
    ("archive_tar", "Archive", "member", "block", 5, 4, 112),
    ("spool_print", "Spool", "sheet", "margin", 7, 2, 144),
    # Archetype 6: Trait-bounded BTreeMap / BinaryHeap aggregator with missing derive/trait/borrow
    ("auction_bid", "Auction", "offer", "cents", 50, 5, 900),
    ("dispatch_cab", "Dispatch", "trip", "meters", 40, 4, 750),
    ("canopy_drone", "Canopy", "sortie", "watts", 35, 6, 680),
    ("bakery_oven", "Bakery", "batch", "loaves", 24, 3, 520),
    # Archetype 7: Multi-step Result validation pipeline with 2-3 hunks (? / Ok / Err)
    ("customs_duty", "Customs", "manifest", "tariff", 15, 3, 300),
    ("mint_ledger", "Mint", "voucher", "balance", 20, 4, 450),
    ("vault_escrow", "Vault", "tranche", "basis", 18, 5, 390),
    ("port_customs", "Port", "berth", "surcharge", 22, 6, 460),
)

# 32 distinct TypeScript domain tuples: (slug, PrefixPascal, itemNoun, metricNoun, c1, c2, c3)
_TS_SPECS: tuple[tuple[str, str, str, str, int, int, int], ...] = (
    # Archetype 0: Long-distance interface definition + strict-null (?? 0 / ?.) at bottom
    ("telemetry_dock", "Telemetry", "beacon", "signal", 12, 3, 250),
    ("berth_schedule", "Berth", "vessel", "tonnage", 15, 4, 400),
    ("harvest_crate", "Harvest", "crateLot", "yieldG", 18, 2, 320),
    ("furnace_zone", "Furnace", "probe", "kelvin", 20, 5, 500),
    # Archetype 1: Loop-inline expression (?? 0, ?.tag ?? "std") in multi-pass reducer
    ("parcel_hub", "Parcel", "box", "weight", 10, 7, 180),
    ("windmill_hub", "Windmill", "blade", "torque", 14, 6, 290),
    ("smelter_cast", "Smelter", "ingot", "purity", 16, 3, 350),
    ("commuter_line", "Commuter", "coach", "riders", 11, 8, 220),
    # Archetype 2: Readonly array / Readonly<T> immutability violation in bottom transformer
    ("warehouse_bin", "Warehouse", "pallet", "units", 8, 4, 150),
    ("catalog_shelf", "Catalog", "volume", "loans", 9, 5, 190),
    ("ward_intake", "Ward", "ticket", "urgency", 7, 3, 140),
    ("render_queue", "Render", "frame", "samples", 12, 6, 240),
    # Archetype 3: Multi-hunk (2-3 hunks separated by 30+ lines) null guard + ?? 0 + narrowing
    ("gravel_truck", "Gravel", "load", "grade", 13, 4, 260),
    ("mooring_pier", "Mooring", "skiff", "draft", 15, 3, 280),
    ("cellar_barrel", "Cellar", "barrel", "liters", 17, 5, 340),
    ("icecore_rig", "Icecore", "sample", "depth", 19, 2, 380),
    # Archetype 4: Discriminated union exhaustive switch referencing top-of-file 4-variant union
    ("substation_bus", "Substation", "relay", "amperes", 25, 4, 420),
    ("metro_block", "Metro", "aspect", "headway", 30, 5, 480),
    ("lockgate_weir", "Lockgate", "sluice", "flow", 22, 3, 360),
    ("sonar_array", "Sonar", "ping", "decibel", 28, 6, 440),
    # Archetype 5: Map.get() undefined lookup narrowing across top registry & bottom resolver
    ("wire_codec", "Wire", "packet", "checksum", 4, 2, 96),
    ("commit_wal", "Commit", "entry", "offset", 6, 3, 128),
    ("bundle_tar", "Bundle", "member", "block", 5, 4, 112),
    ("printer_tray", "Printer", "sheet", "margin", 7, 2, 144),
    # Archetype 6: Generic Record<K, V> / keyof constraint + strict indexed access
    ("bidding_desk", "Bidding", "offer", "cents", 50, 5, 900),
    ("cab_broker", "Cab", "ride", "meters", 40, 4, 750),
    ("glider_fleet", "Glider", "sortie", "watts", 35, 6, 680),
    ("pastry_oven", "Pastry", "batch", "loaves", 24, 3, 520),
    # Archetype 7: Multi-line guard + typeof / Array.isArray narrowing on nested union payload
    ("tariff_desk", "Tariff", "filing", "duty", 15, 3, 300),
    ("treasury_note", "Treasury", "voucher", "balance", 20, 4, 450),
    ("escrow_pool", "Escrow", "tranche", "basis", 18, 5, 390),
    ("berth_levy", "Levy", "invoice", "fee", 22, 6, 460),
)


def _build_rust_cluster(idx: int, spec: tuple[str, str, str, str, int, int, int]) -> CodeCluster:
    slug, pfx, noun, metric, c1, c2, c3 = spec
    arch = idx // 4
    cid = f"lf_rs_{idx:02d}_{slug}"
    fpath = f"src/longfile_eval/{slug}.rs"
    fn_main = f"evaluate_{slug}"
    fn_help = f"normalize_{slug}_score"
    st_cfg = f"{pfx}Policy"
    st_rec = f"{pfx}Sample"
    st_rep = f"{pfx}Summary"

    if arch == 0:
        # Long-distance struct fields (Option<i64>, u32) at top -> bottom aggregator type/Option repair
        clean = f"""\
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {st_cfg} {{
    pub floor_{metric}: i64,
    pub ceiling_{metric}: i64,
    pub fallback_{metric}: i64,
    pub bonus_step: i64,
    pub strict_active: bool,
}}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {st_rec} {{
    pub label: String,
    pub {noun}_id: u32,
    pub raw_{metric}: Option<i64>,
    pub adjustment: Option<i64>,
    pub active: bool,
    pub priority: u8,
}}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {st_rep} {{
    pub accepted_count: usize,
    pub skipped_count: usize,
    pub total_{metric}: i64,
    pub peak_{metric}: i64,
    pub high_priority_sum: i64,
}}

impl {st_cfg} {{
    pub fn clamp_{slug}_value(&self, value: i64) -> i64 {{
        if value < self.floor_{metric} {{
            self.floor_{metric}
        }} else if value > self.ceiling_{metric} {{
            self.ceiling_{metric}
        }} else {{
            value
        }}
    }}
}}

pub fn {fn_help}(cfg: &{st_cfg}, rec: &{st_rec}) -> i64 {{
    let base = rec.raw_{metric}.unwrap_or(cfg.fallback_{metric});
    let delta = rec.adjustment.unwrap_or(0);
    let combined = base + delta;
    let clamped = cfg.clamp_{slug}_value(combined);
    if rec.priority >= {c2} {{
        clamped + cfg.bonus_step
    }} else {{
        clamped
    }}
}}

pub fn {fn_main}(cfg: &{st_cfg}, records: &[{st_rec}]) -> {st_rep} {{
    let mut accepted_count: usize = 0;
    let mut skipped_count: usize = 0;
    let mut total_{metric}: i64 = 0;
    let mut peak_{metric}: i64 = i64::MIN;
    let mut high_priority_sum: i64 = 0;

    for rec in records {{
        if cfg.strict_active && !rec.active {{
            skipped_count += 1;
            continue;
        }}
        if rec.label.trim().is_empty() {{
            skipped_count += 1;
            continue;
        }}
        let effective = {fn_help}(cfg, rec);
        let raw_delta = rec.adjustment.unwrap_or(0);
        let weighted = effective + raw_delta;
        accepted_count += 1;
        total_{metric} += weighted;
        if weighted > peak_{metric} {{
            peak_{metric} = weighted;
        }}
        if rec.priority >= {c2} {{
            high_priority_sum += weighted;
        }}
    }}

    if accepted_count == 0 {{
        peak_{metric} = 0;
    }}

    {st_rep} {{
        accepted_count,
        skipped_count,
        total_{metric},
        peak_{metric},
        high_priority_sum,
    }}
}}
"""
        mut = MutationSpec(
            "lf_rs_long_distance_option_mismatch",
            (("        let raw_delta = rec.adjustment.unwrap_or(0);", "        let raw_delta: i64 = rec.adjustment;"),),
        )
        test = f"""\
fn main() {{
    let cfg = {st_cfg} {{
        floor_{metric}: 0,
        ceiling_{metric}: {c3},
        fallback_{metric}: {c1},
        bonus_step: {c2},
        strict_active: true,
    }};
    let recs = vec![
        {st_rec} {{ label: "a".into(), {noun}_id: 1, raw_{metric}: Some(20), adjustment: Some(5), active: true, priority: {c2} }},
        {st_rec} {{ label: "b".into(), {noun}_id: 2, raw_{metric}: None, adjustment: None, active: true, priority: 1 }},
        {st_rec} {{ label: "c".into(), {noun}_id: 3, raw_{metric}: Some(50), adjustment: Some(2), active: false, priority: {c2} }},
    ];
    let rep = {fn_main}(&cfg, &recs);
    assert_eq!(rep.accepted_count, 2);
    assert_eq!(rep.skipped_count, 1);
    let expected_a = 20 + 5 + {c2} + 5;
    let expected_b = {c1};
    assert_eq!(rep.total_{metric}, expected_a + expected_b);
    assert_eq!(rep.peak_{metric}, expected_a.max(expected_b));
    assert_eq!(rep.high_priority_sum, expected_a);
    let empty = {fn_main}(&cfg, &[]);
    assert_eq!(empty.peak_{metric}, 0);
}}
"""
        decls = (f"pub struct {st_cfg}", f"pub struct {st_rec}", f"pub struct {st_rep}", f"pub fn {fn_main}(")

    elif arch == 1:
        # Loop-inline expression (.unwrap_or(0) and as i64) inside multi-stage reducer
        clean = f"""\
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {st_cfg} {{
    pub base_multiplier: i64,
    pub max_items: usize,
    pub penalty_per_gap: i64,
    pub reserve_floor: i64,
}}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {st_rec} {{
    pub code: String,
    pub primary_{metric}: u32,
    pub bonus_{metric}: Option<i64>,
    pub gap_slots: u16,
    pub verified: bool,
}}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {st_rep} {{
    pub processed: usize,
    pub verified_count: usize,
    pub net_score: i64,
    pub penalty_total: i64,
}}

pub fn {fn_help}(rec: &{st_rec}, cfg: &{st_cfg}) -> i64 {{
    let primary = rec.primary_{metric} as i64;
    let scaled = primary * cfg.base_multiplier;
    let gap_pen = (rec.gap_slots as i64) * cfg.penalty_per_gap;
    scaled - gap_pen
}}

pub fn compute_{slug}_margin(values: &[i64], floor: i64) -> i64 {{
    let mut sum: i64 = 0;
    for &v in values {{
        if v >= floor {{
            sum += v - floor;
        }}
    }}
    sum
}}

pub fn {fn_main}(cfg: &{st_cfg}, items: &[{st_rec}]) -> {st_rep} {{
    let mut processed: usize = 0;
    let mut verified_count: usize = 0;
    let mut penalty_total: i64 = 0;
    let mut scores: Vec<i64> = Vec::new();

    for rec in items.iter().take(cfg.max_items) {{
        if rec.code.is_empty() {{
            continue;
        }}
        processed += 1;
        let base_val = {fn_help}(rec, cfg);
        let gap_cost = (rec.gap_slots as i64) * cfg.penalty_per_gap;
        penalty_total += gap_cost;
        let entry_total = base_val + rec.bonus_{metric}.unwrap_or(0) + (rec.primary_{metric} as i64);
        if rec.verified {{
            verified_count += 1;
            scores.push(entry_total);
        }} else {{
            scores.push(entry_total - cfg.penalty_per_gap);
        }}
    }}

    let margin = compute_{slug}_margin(&scores, cfg.reserve_floor);
    let sum_scores: i64 = scores.iter().copied().sum();
    {st_rep} {{
        processed,
        verified_count,
        net_score: sum_scores + margin,
        penalty_total,
    }}
}}
"""
        mut = MutationSpec(
            "lf_rs_loop_inline_unwrap_and_cast",
            (
                (
                    f"        let entry_total = base_val + rec.bonus_{metric}.unwrap_or(0) + (rec.primary_{metric} as i64);",
                    f"        let entry_total = base_val + rec.bonus_{metric} + rec.primary_{metric};",
                ),
            ),
        )
        test = f"""\
fn main() {{
    let cfg = {st_cfg} {{
        base_multiplier: 2,
        max_items: 4,
        penalty_per_gap: {c2},
        reserve_floor: {c1},
    }};
    let items = vec![
        {st_rec} {{ code: "x1".into(), primary_{metric}: 10, bonus_{metric}: Some(4), gap_slots: 1, verified: true }},
        {st_rec} {{ code: "x2".into(), primary_{metric}: 8, bonus_{metric}: None, gap_slots: 0, verified: false }},
    ];
    let rep = {fn_main}(&cfg, &items);
    assert_eq!(rep.processed, 2);
    assert_eq!(rep.verified_count, 1);
    assert_eq!(rep.penalty_total, {c2});
    let s1 = 20 - {c2} + 4 + 10;
    let s2 = 16 + 8 - {c2};
    let m = (s1 - {c1}).max(0) + (s2 - {c1}).max(0);
    assert_eq!(rep.net_score, s1 + s2 + m);
}}
"""
        decls = (f"pub struct {st_cfg}", f"pub struct {st_rec}", f"pub struct {st_rep}", f"pub fn {fn_main}(")

    elif arch == 2:
        # Borrow scope separation (&mut vs &) in stateful table update
        clean = f"""\
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {st_cfg} {{
    pub default_limit: i64,
    pub alert_ratio_pct: i64,
    pub min_batch: usize,
}}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {st_rec} {{
    pub bucket: String,
    pub delta_{metric}: i64,
    pub force_reset: bool,
}}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {st_rep} {{
    pub buckets_touched: usize,
    pub alerts_raised: usize,
    pub grand_total: i64,
    pub max_bucket_val: i64,
}}

pub fn {fn_help}(current: i64, delta: i64, limit: i64) -> i64 {{
    let next = current + delta;
    if next < 0 {{
        0
    }} else if next > limit {{
        limit
    }} else {{
        next
    }}
}}

pub fn count_{slug}_alerts(table: &HashMap<String, i64>, cfg: &{st_cfg}) -> usize {{
    let threshold = (cfg.default_limit * cfg.alert_ratio_pct) / 100;
    table.values().filter(|&&v| v >= threshold).count()
}}

pub fn {fn_main}(
    cfg: &{st_cfg},
    table: &mut HashMap<String, i64>,
    events: &[{st_rec}],
) -> {st_rep} {{
    let mut touched: usize = 0;

    for ev in events {{
        if ev.bucket.trim().is_empty() {{
            continue;
        }}
        let prev = table.get(&ev.bucket).copied().unwrap_or(0);
        let updated = if ev.force_reset {{
            {fn_help}(0, ev.delta_{metric}, cfg.default_limit)
        }} else {{
            {fn_help}(prev, ev.delta_{metric}, cfg.default_limit)
        }};
        table.insert(ev.bucket.clone(), updated);
        touched += 1;
    }}

    let alerts_raised = count_{slug}_alerts(table, cfg);
    let grand_total: i64 = table.values().copied().sum();
    let max_bucket_val = table.values().copied().max().unwrap_or(0);

    {st_rep} {{
        buckets_touched: touched,
        alerts_raised,
        grand_total,
        max_bucket_val,
    }}
}}
"""
        mut = MutationSpec(
            "lf_rs_borrow_scope_conflict",
            (
                (
                    f"        let prev = table.get(&ev.bucket).copied().unwrap_or(0);\n"
                    f"        let updated = if ev.force_reset {{\n"
                    f"            {fn_help}(0, ev.delta_{metric}, cfg.default_limit)\n"
                    f"        }} else {{\n"
                    f"            {fn_help}(prev, ev.delta_{metric}, cfg.default_limit)\n"
                    f"        }};\n"
                    f"        table.insert(ev.bucket.clone(), updated);",
                    f"        let prev_ref = table.get(&ev.bucket);\n"
                    f"        let prev = prev_ref.copied().unwrap_or(0);\n"
                    f"        let updated = if ev.force_reset {{\n"
                    f"            {fn_help}(0, ev.delta_{metric}, cfg.default_limit)\n"
                    f"        }} else {{\n"
                    f"            {fn_help}(prev, ev.delta_{metric}, cfg.default_limit)\n"
                    f"        }};\n"
                    f"        table.insert(ev.bucket.clone(), updated);\n"
                    f"        let _ = prev_ref;",
                ),
            ),
        )
        test = f"""\
fn main() {{
    let cfg = {st_cfg} {{ default_limit: {c3}, alert_ratio_pct: 50, min_batch: 1 }};
    let mut table = HashMap::new();
    table.insert("north".to_string(), 20);
    let events = vec![
        {st_rec} {{ bucket: "north".into(), delta_{metric}: {c3}, force_reset: false }},
        {st_rec} {{ bucket: "south".into(), delta_{metric}: {c1}, force_reset: false }},
    ];
    let rep = {fn_main}(&cfg, &mut table, &events);
    assert_eq!(rep.buckets_touched, 2);
    assert_eq!(rep.alerts_raised, 1);
    assert_eq!(rep.max_bucket_val, {c3});
    assert_eq!(rep.grand_total, {c3} + {c1});
}}
"""
        decls = (f"pub struct {st_cfg}", f"pub struct {st_rec}", f"pub struct {st_rep}", f"pub fn {fn_main}(")

    elif arch == 3:
        # Multi-hunk (2 hunks separated by 35+ lines): mut binding + return semicolon in 2 functions
        clean = f"""\
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {st_cfg} {{
    pub min_{metric}: i64,
    pub max_{metric}: i64,
    pub weight_bonus: i64,
}}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {st_rec} {{
    pub tag: String,
    pub {metric}: i64,
    pub retries: u32,
    pub flagged: bool,
}}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {st_rep} {{
    pub valid_items: usize,
    pub flagged_items: usize,
    pub adjusted_sum: i64,
    pub max_retries: u32,
}}

pub fn {fn_help}(cfg: &{st_cfg}, rec: &{st_rec}) -> i64 {{
    let mut score = rec.{metric};
    if score < cfg.min_{metric} {{
        score = cfg.min_{metric};
    }}
    if score > cfg.max_{metric} {{
        score = cfg.max_{metric};
    }}
    if rec.flagged {{
        score += cfg.weight_bonus;
    }}
    score
}}

pub fn filter_{slug}_tags(records: &[{st_rec}]) -> Vec<String> {{
    let mut tags: Vec<String> = Vec::new();
    for rec in records {{
        let trimmed = rec.tag.trim();
        if !trimmed.is_empty() && !tags.iter().any(|t| t == trimmed) {{
            tags.push(trimmed.to_string());
        }}
    }}
    tags
}}

pub fn {fn_main}(cfg: &{st_cfg}, records: &[{st_rec}]) -> {st_rep} {{
    let mut valid_items: usize = 0;
    let mut flagged_items: usize = 0;
    let mut adjusted_sum: i64 = 0;
    let mut max_retries: u32 = 0;

    for rec in records {{
        if rec.tag.trim().is_empty() {{
            continue;
        }}
        valid_items += 1;
        if rec.flagged {{
            flagged_items += 1;
        }}
        if rec.retries > max_retries {{
            max_retries = rec.retries;
        }}
        adjusted_sum += {fn_help}(cfg, rec);
    }}

    {st_rep} {{
        valid_items,
        flagged_items,
        adjusted_sum,
        max_retries,
    }}
}}
"""
        mut = MutationSpec(
            "lf_rs_multi_hunk_2_distant",
            (
                (f"    let mut score = rec.{metric};", f"    let score = rec.{metric};"),
                ("    let mut adjusted_sum: i64 = 0;", "    let adjusted_sum: i64 = 0;"),
            ),
        )
        test = f"""\
fn main() {{
    let cfg = {st_cfg} {{ min_{metric}: 5, max_{metric}: {c3}, weight_bonus: {c1} }};
    let recs = vec![
        {st_rec} {{ tag: "alpha".into(), {metric}: 2, retries: 1, flagged: true }},
        {st_rec} {{ tag: "beta".into(), {metric}: 40, retries: 3, flagged: false }},
        {st_rec} {{ tag: " ".into(), {metric}: 99, retries: 9, flagged: true }},
    ];
    let rep = {fn_main}(&cfg, &recs);
    assert_eq!(rep.valid_items, 2);
    assert_eq!(rep.flagged_items, 1);
    assert_eq!(rep.max_retries, 3);
    assert_eq!(rep.adjusted_sum, 5 + {c1} + 40);
}}
"""
        decls = (f"pub struct {st_cfg}", f"pub struct {st_rec}", f"pub struct {st_rep}", f"pub fn {fn_main}(")

    elif arch == 4:
        # Exhaustive 5-variant enum at top + multi-line guard & match at bottom
        en_name = f"{pfx}Signal"
        clean = f"""\
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum {en_name} {{
    Idle,
    Nominal(i64),
    Elevated {{ {metric}: i64, duration_s: u32 }},
    Tripped {{ {metric}: i64, code: u16 }},
    Maintenance(u32),
}}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {st_cfg} {{
    pub trip_penalty: i64,
    pub duration_weight: i64,
    pub maintenance_credit: i64,
}}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {st_rep} {{
    pub active_events: usize,
    pub tripped_events: usize,
    pub severity_total: i64,
    pub max_single_severity: i64,
}}

pub fn {fn_help}(cfg: &{st_cfg}, sig: &{en_name}) -> i64 {{
    match sig {{
        {en_name}::Idle => 0,
        {en_name}::Nominal(v) => (*v).max(0),
        {en_name}::Elevated {{ {metric}, duration_s }} => {{
            (*{metric}).max(0) + (*duration_s as i64) * cfg.duration_weight
        }}
        {en_name}::Tripped {{ {metric}, code }} => {{
            (*{metric}).max(0) + cfg.trip_penalty + (*code as i64)
        }}
        {en_name}::Maintenance(mins) => (*mins as i64) * cfg.maintenance_credit,
    }}
}}

pub fn is_{slug}_critical(sig: &{en_name}) -> bool {{
    matches!(sig, {en_name}::Tripped {{ .. }})
}}

pub fn {fn_main}(cfg: &{st_cfg}, signals: &[{en_name}]) -> {st_rep} {{
    let mut active_events: usize = 0;
    let mut tripped_events: usize = 0;
    let mut severity_total: i64 = 0;
    let mut max_single_severity: i64 = 0;

    for sig in signals {{
        let is_active = match sig {{
            {en_name}::Idle => false,
            {en_name}::Nominal(_) => true,
            {en_name}::Elevated {{ .. }} => true,
            {en_name}::Tripped {{ .. }} => true,
            {en_name}::Maintenance(_) => false,
        }};
        if is_active {{
            active_events += 1;
        }}
        if is_{slug}_critical(sig) {{
            tripped_events += 1;
        }}
        let sev = {fn_help}(cfg, sig);
        severity_total += sev;
        if sev > max_single_severity {{
            max_single_severity = sev;
        }}
    }}

    {st_rep} {{
        active_events,
        tripped_events,
        severity_total,
        max_single_severity,
    }}
}}
"""
        mut = MutationSpec(
            "lf_rs_non_exhaustive_enum_match",
            ((f"            {en_name}::Maintenance(_) => false,\n", ""),),
        )
        test = f"""\
fn main() {{
    let cfg = {st_cfg} {{ trip_penalty: {c1}, duration_weight: {c2}, maintenance_credit: 2 }};
    let sigs = vec![
        {en_name}::Idle,
        {en_name}::Nominal(10),
        {en_name}::Elevated {{ {metric}: 20, duration_s: 3 }},
        {en_name}::Tripped {{ {metric}: 30, code: 7 }},
        {en_name}::Maintenance(5),
    ];
    let rep = {fn_main}(&cfg, &sigs);
    assert_eq!(rep.active_events, 3);
    assert_eq!(rep.tripped_events, 1);
    let e_sev = 20 + 3 * {c2};
    let t_sev = 30 + {c1} + 7;
    assert_eq!(rep.severity_total, 10 + e_sev + t_sev + 10);
    assert_eq!(rep.max_single_severity, e_sev.max(t_sev));
}}
"""
        decls = (f"pub enum {en_name}", f"pub struct {st_cfg}", f"pub struct {st_rep}", f"pub fn {fn_main}(")

    elif arch == 5:
        # Lifetime-annotated slice parser referencing top-of-file FrameView<'a>
        vw_name = f"{pfx}Slice<'a>"
        clean = f"""\
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {vw_name} {{
    pub section: &'a str,
    pub payload: &'a str,
    pub {metric}_hint: usize,
}}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {st_rep} {{
    pub matched_count: usize,
    pub total_payload_bytes: usize,
    pub longest_payload: usize,
}}

pub fn split_{slug}_line<'a>(line: &'a str, delimiter: char) -> Option<{vw_name}> {{
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {{
        return None;
    }}
    let (sec, rest) = trimmed.split_once(delimiter)?;
    let section = sec.trim();
    let payload = rest.trim();
    if section.is_empty() || payload.is_empty() {{
        return None;
    }}
    Some({pfx}Slice {{
        section,
        payload,
        {metric}_hint: payload.len() + {c1},
    }})
}}

pub fn extract_{slug}_payload<'a>(
    line: &'a str,
    delimiter: char,
    expected_section: &str,
) -> Option<&'a str> {{
    let view = split_{slug}_line(line, delimiter)?;
    if view.section == expected_section {{
        Some(view.payload)
    }} else {{
        None
    }}
}}

pub fn {fn_main}(text: &str, delimiter: char, expected_section: &str) -> {st_rep} {{
    let mut matched_count: usize = 0;
    let mut total_payload_bytes: usize = 0;
    let mut longest_payload: usize = 0;

    for line in text.lines() {{
        if let Some(payload) = extract_{slug}_payload(line, delimiter, expected_section) {{
            let len = payload.len();
            matched_count += 1;
            total_payload_bytes += len;
            if len > longest_payload {{
                longest_payload = len;
            }}
        }}
    }}

    {st_rep} {{
        matched_count,
        total_payload_bytes,
        longest_payload,
    }}
}}
"""
        mut = MutationSpec(
            "lf_rs_lifetime_elision_error",
            (
                (
                    f"pub fn extract_{slug}_payload<'a>(\n"
                    f"    line: &'a str,\n"
                    f"    delimiter: char,\n"
                    f"    expected_section: &str,\n"
                    f") -> Option<&'a str> {{",
                    f"pub fn extract_{slug}_payload(\n"
                    f"    line: &str,\n"
                    f"    delimiter: char,\n"
                    f"    expected_section: &str,\n"
                    f") -> Option<&str> {{",
                ),
            ),
        )
        # Note: Keep fn_main public API preserved; extract helper signature has lifetime bug -> wait!
        # Remember: check_public_api_preserved checks `pub fn` signatures! If a mutation breaks a `pub fn`
        # signature, repairing it changes the `pub fn` signature from buggy -> fixed!
        # Better: make `extract_{slug}_payload` a PRIVATE `fn` so public API is 100% unchanged!
        clean = clean.replace(f"pub fn extract_{slug}_payload", f"fn extract_{slug}_payload")
        mut = MutationSpec(
            "lf_rs_lifetime_elision_private_helper",
            (
                (
                    f"fn extract_{slug}_payload<'a>(\n"
                    f"    line: &'a str,\n"
                    f"    delimiter: char,\n"
                    f"    expected_section: &str,\n"
                    f") -> Option<&'a str> {{",
                    f"fn extract_{slug}_payload(\n"
                    f"    line: &str,\n"
                    f"    delimiter: char,\n"
                    f"    expected_section: &str,\n"
                    f") -> Option<&str> {{",
                ),
            ),
        )
        test = f"""\
fn main() {{
    let text = "# comment\\nhdr:alpha\\nbody:hello_world\\nhdr:beta_long\\n";
    let rep = {fn_main}(text, ':', "hdr");
    assert_eq!(rep.matched_count, 2);
    assert_eq!(rep.total_payload_bytes, 5 + 9);
    assert_eq!(rep.longest_payload, 9);
}}
"""
        decls = (f"pub struct {pfx}Slice", f"pub fn split_{slug}_line", f"pub fn {fn_main}(")

    elif arch == 6:
        # BTreeMap / BinaryHeap aggregator with missing derive/import/type conversion in body
        clean = f"""\
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {st_rec} {{
    pub group: String,
    pub {metric}: u64,
    pub discount: Option<u64>,
    pub priority: u8,
}}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {st_rep} {{
    pub group_count: usize,
    pub top_group: String,
    pub top_net_{metric}: u64,
    pub overall_net_{metric}: u64,
}}

fn effective_{slug}_net(rec: &{st_rec}) -> u64 {{
    let disc = rec.discount.unwrap_or(0);
    rec.{metric}.saturating_sub(disc)
}}

pub fn summarize_{slug}_groups(records: &[{st_rec}]) -> BTreeMap<String, u64> {{
    let mut totals: BTreeMap<String, u64> = BTreeMap::new();
    for rec in records {{
        if rec.group.trim().is_empty() {{
            continue;
        }}
        let net = effective_{slug}_net(rec);
        let entry = totals.entry(rec.group.clone()).or_insert(0);
        *entry = entry.saturating_add(net);
    }}
    totals
}}

pub fn {fn_main}(records: &[{st_rec}], min_priority: u8) -> {st_rep} {{
    let filtered: Vec<{st_rec}> = records
        .iter()
        .filter(|r| r.priority >= min_priority)
        .cloned()
        .collect();
    let totals = summarize_{slug}_groups(&filtered);

    let mut top_group = String::new();
    let mut top_net_{metric}: u64 = 0;
    let mut overall_net_{metric}: u64 = 0;

    for (grp, total) in &totals {{
        overall_net_{metric} = overall_net_{metric}.saturating_add(*total);
        if *total > top_net_{metric} {{
            top_net_{metric} = *total;
            top_group = grp.clone();
        }}
    }}

    {st_rep} {{
        group_count: totals.len(),
        top_group,
        top_net_{metric},
        overall_net_{metric},
    }}
}}
"""
        mut = MutationSpec(
            "lf_rs_btreemap_ref_and_clone_mismatch",
            (
                (
                    f"    for (grp, total) in &totals {{\n"
                    f"        overall_net_{metric} = overall_net_{metric}.saturating_add(*total);\n"
                    f"        if *total > top_net_{metric} {{\n"
                    f"            top_net_{metric} = *total;\n"
                    f"            top_group = grp.clone();",
                    f"    for (grp, total) in &totals {{\n"
                    f"        overall_net_{metric} = overall_net_{metric}.saturating_add(total);\n"
                    f"        if total > top_net_{metric} {{\n"
                    f"            top_net_{metric} = total;\n"
                    f"            top_group = grp;",
                ),
            ),
        )
        test = f"""\
fn main() {{
    let recs = vec![
        {st_rec} {{ group: "east".into(), {metric}: {c3}, discount: Some({c1}), priority: 3 }},
        {st_rec} {{ group: "west".into(), {metric}: {c3} + 50, discount: None, priority: 3 }},
        {st_rec} {{ group: "east".into(), {metric}: 200, discount: Some(10), priority: 1 }},
    ];
    let rep = {fn_main}(&recs, 2);
    assert_eq!(rep.group_count, 2);
    assert_eq!(rep.top_group, "west");
    assert_eq!(rep.top_net_{metric}, {c3} + 50);
    assert_eq!(rep.overall_net_{metric}, ({c3} - {c1}) + ({c3} + 50));
}}
"""
        decls = (f"pub struct {st_rec}", f"pub struct {st_rep}", f"pub fn {fn_main}(")

    else:
        # Archetype 7: Multi-step Result validation pipeline with 2-3 distant hunks (? / Ok / Err)
        err_name = f"{pfx}Error"
        clean = f"""\
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum {err_name} {{
    EmptyCode,
    NegativeAmount(i64),
    ExceedsCap {{ actual: i64, cap: i64 }},
}}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {st_cfg} {{
    pub max_single_{metric}: i64,
    pub max_total_{metric}: i64,
    pub fee_bps: i64,
}}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {st_rec} {{
    pub code: String,
    pub gross_{metric}: i64,
    pub exempt: bool,
}}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct {st_rep} {{
    pub count: usize,
    pub gross_total: i64,
    pub fee_total: i64,
    pub net_total: i64,
}}

fn validate_{slug}_record(cfg: &{st_cfg}, rec: &{st_rec}) -> Result<i64, {err_name}> {{
    if rec.code.trim().is_empty() {{
        return Err({err_name}::EmptyCode);
    }}
    if rec.gross_{metric} < 0 {{
        return Err({err_name}::NegativeAmount(rec.gross_{metric}));
    }}
    if rec.gross_{metric} > cfg.max_single_{metric} {{
        return Err({err_name}::ExceedsCap {{
            actual: rec.gross_{metric},
            cap: cfg.max_single_{metric},
        }});
    }}
    Ok(rec.gross_{metric})
}}

pub fn {fn_main}(cfg: &{st_cfg}, records: &[{st_rec}]) -> Result<{st_rep}, {err_name}> {{
    let mut gross_total: i64 = 0;
    let mut fee_total: i64 = 0;

    for rec in records {{
        let gross = validate_{slug}_record(cfg, rec)?;
        gross_total += gross;
        if !rec.exempt {{
            fee_total += (gross * cfg.fee_bps) / 10_000;
        }}
    }}

    if gross_total > cfg.max_total_{metric} {{
        return Err({err_name}::ExceedsCap {{
            actual: gross_total,
            cap: cfg.max_total_{metric},
        }});
    }}

    Ok({st_rep} {{
        count: records.len(),
        gross_total,
        fee_total,
        net_total: gross_total - fee_total,
    }})
}}
"""
        mut = MutationSpec(
            "lf_rs_result_pipeline_multi_hunk",
            (
                (f"    Ok(rec.gross_{metric})", f"    rec.gross_{metric}"),
                (f"        let gross = validate_{slug}_record(cfg, rec)?;", f"        let gross: i64 = validate_{slug}_record(cfg, rec);"),
            ),
        )
        test = f"""\
fn main() {{
    let cfg = {st_cfg} {{ max_single_{metric}: {c3}, max_total_{metric}: {c3} * 3, fee_bps: 500 }};
    let recs = vec![
        {st_rec} {{ code: "A1".into(), gross_{metric}: 200, exempt: false }},
        {st_rec} {{ code: "B2".into(), gross_{metric}: 100, exempt: true }},
    ];
    let ok = {fn_main}(&cfg, &recs).expect("valid batch");
    assert_eq!(ok.count, 2);
    assert_eq!(ok.gross_total, 300);
    assert_eq!(ok.fee_total, 10);
    assert_eq!(ok.net_total, 290);
    let bad = vec![{st_rec} {{ code: "".into(), gross_{metric}: 10, exempt: false }}];
    assert_eq!({fn_main}(&cfg, &bad), Err({err_name}::EmptyCode));
}}
"""
        decls = (f"pub enum {err_name}", f"pub struct {st_cfg}", f"pub struct {st_rep}", f"pub fn {fn_main}(")

    return CodeCluster(
        cluster_id=cid,
        split="eval",
        language="rust",
        file_path=fpath,
        clean_code=clean,
        required_declarations=decls,
        test_snippet=test,
        mutations=(mut,),
    )


def _build_ts_cluster(idx: int, spec: tuple[str, str, str, str, int, int, int]) -> CodeCluster:
    slug, pfx, noun, metric, c1, c2, c3 = spec
    arch = idx // 4
    cid = f"lf_ts_{idx:02d}_{slug}"
    fpath = f"src/longfile_eval/{slug}.ts"
    fn_main = f"evaluate{pfx}Batch"
    fn_help = f"normalize{pfx}Score"
    if_cfg = f"{pfx}Policy"
    if_rec = f"{pfx}Record"
    if_rep = f"{pfx}Summary"

    if arch == 0:
        # Long-distance interface at top -> strict-null (?? 0 / ?.) at bottom
        clean = f"""\
export interface {if_cfg} {{
  readonly floorValue: number;
  readonly ceilingValue: number;
  readonly fallbackValue: number;
  readonly bonusStep: number;
  readonly strictActive: boolean;
}}

export interface {if_rec} {{
  readonly label: string;
  readonly {noun}Id: number;
  readonly raw{pfx}Metric?: number | null;
  readonly adjustment?: number | null;
  readonly meta?: {{ readonly region?: string | null; readonly tier?: number | null }} | null;
  readonly active: boolean;
}}

export interface {if_rep} {{
  readonly acceptedCount: number;
  readonly skippedCount: number;
  readonly totalMetric: number;
  readonly peakMetric: number;
  readonly tierBonusSum: number;
}}

function clamp{pfx}Value(cfg: {if_cfg}, value: number): number {{
  if (value < cfg.floorValue) {{
    return cfg.floorValue;
  }}
  if (value > cfg.ceilingValue) {{
    return cfg.ceilingValue;
  }}
  return value;
}}

export function {fn_help}(cfg: {if_cfg}, rec: {if_rec}): number {{
  const base = rec.raw{pfx}Metric ?? cfg.fallbackValue;
  const delta = rec.adjustment ?? 0;
  const clamped = clamp{pfx}Value(cfg, base + delta);
  const tier = rec.meta?.tier ?? 0;
  return tier >= {c2} ? clamped + cfg.bonusStep : clamped;
}}

export function {fn_main}(cfg: {if_cfg}, records: readonly {if_rec}[]): {if_rep} {{
  let acceptedCount = 0;
  let skippedCount = 0;
  let totalMetric = 0;
  let peakMetric = Number.NEGATIVE_INFINITY;
  let tierBonusSum = 0;

  for (const rec of records) {{
    if (cfg.strictActive && !rec.active) {{
      skippedCount += 1;
      continue;
    }}
    if (rec.label.trim().length === 0) {{
      skippedCount += 1;
      continue;
    }}
    const score = {fn_help}(cfg, rec);
    const regionLen = rec.meta?.region?.trim().length ?? 0;
    const extraAdj = rec.adjustment ?? 0;
    const effective = score + extraAdj + (regionLen > 0 ? 1 : 0);
    acceptedCount += 1;
    totalMetric += effective;
    if (effective > peakMetric) {{
      peakMetric = effective;
    }}
    if ((rec.meta?.tier ?? 0) >= {c2}) {{
      tierBonusSum += effective;
    }}
  }}

  return {{
    acceptedCount,
    skippedCount,
    totalMetric,
    peakMetric: acceptedCount === 0 ? 0 : peakMetric,
    tierBonusSum,
  }};
}}
"""
        mut = MutationSpec(
            "lf_ts_long_distance_strict_null",
            (
                (
                    "    const regionLen = rec.meta?.region?.trim().length ?? 0;\n"
                    "    const extraAdj = rec.adjustment ?? 0;",
                    "    const regionLen: number = rec.meta.region.trim().length;\n"
                    "    const extraAdj: number = rec.adjustment;",
                ),
            ),
        )
        test = f"""\
const cfg: {if_cfg} = {{
  floorValue: 0,
  ceilingValue: {c3},
  fallbackValue: {c1},
  bonusStep: {c2},
  strictActive: true,
}};
const res = {fn_main}(cfg, [
  {{ label: "a", {noun}Id: 1, raw{pfx}Metric: 20, adjustment: 5, meta: {{ region: "jp", tier: {c2} }}, active: true }},
  {{ label: "b", {noun}Id: 2, raw{pfx}Metric: null, adjustment: undefined, meta: null, active: true }},
  {{ label: "c", {noun}Id: 3, raw{pfx}Metric: 40, adjustment: 2, meta: {{ region: "us", tier: 1 }}, active: false }},
]);
if (res.acceptedCount !== 2 || res.skippedCount !== 1) throw new Error("counts");
const expA = 20 + 5 + {c2} + 5 + 1;
const expB = {c1};
if (res.totalMetric !== expA + expB) throw new Error("total");
if (res.peakMetric !== Math.max(expA, expB)) throw new Error("peak");
if (res.tierBonusSum !== expA) throw new Error("tier");
if ({fn_main}(cfg, []).peakMetric !== 0) throw new Error("empty");
"""
        decls = (f"export interface {if_cfg}", f"export interface {if_rec}", f"export function {fn_main}(")

    elif arch == 1:
        # Loop-inline expression (?? 0 and ?.tag ?? "std") in multi-pass reducer
        clean = f"""\
export interface {if_cfg} {{
  readonly baseMultiplier: number;
  readonly maxItems: number;
  readonly penaltyPerGap: number;
  readonly reserveFloor: number;
}}

export interface {if_rec} {{
  readonly code: string;
  readonly primaryMetric: number;
  readonly bonusMetric?: number | null;
  readonly gapSlots: number;
  readonly tagInfo?: {{ readonly tag?: string | null }} | null;
  readonly verified: boolean;
}}

export interface {if_rep} {{
  readonly processed: number;
  readonly verifiedCount: number;
  readonly netScore: number;
  readonly primaryTags: readonly string[];
}}

export function {fn_help}(rec: {if_rec}, cfg: {if_cfg}): number {{
  const scaled = rec.primaryMetric * cfg.baseMultiplier;
  const gapPen = rec.gapSlots * cfg.penaltyPerGap;
  return scaled - gapPen;
}}

function compute{pfx}Margin(values: readonly number[], floor: number): number {{
  let sum = 0;
  for (const v of values) {{
    if (v >= floor) {{
      sum += v - floor;
    }}
  }}
  return sum;
}}

export function {fn_main}(cfg: {if_cfg}, items: readonly {if_rec}[]): {if_rep} {{
  let processed = 0;
  let verifiedCount = 0;
  const scores: number[] = [];
  const tags: string[] = [];
  const limit = Math.min(items.length, cfg.maxItems);

  for (let i = 0; i < limit; i += 1) {{
    const rec = items[i];
    if (rec.code.trim().length === 0) {{
      continue;
    }}
    processed += 1;
    const baseVal = {fn_help}(rec, cfg);
    const totalVal = baseVal + (rec.bonusMetric ?? 0) + rec.primaryMetric;
    const normalizedTag = (rec.tagInfo?.tag ?? "std").trim().toLowerCase();
    if (!tags.includes(normalizedTag)) {{
      tags.push(normalizedTag);
    }}
    if (rec.verified) {{
      verifiedCount += 1;
      scores.push(totalVal);
    }} else {{
      scores.push(totalVal - cfg.penaltyPerGap);
    }}
  }}

  const margin = compute{pfx}Margin(scores, cfg.reserveFloor);
  let sumScores = 0;
  for (const s of scores) {{
    sumScores += s;
  }}
  return {{
    processed,
    verifiedCount,
    netScore: sumScores + margin,
    primaryTags: tags,
  }};
}}
"""
        mut = MutationSpec(
            "lf_ts_loop_inline_nullish_and_optchain",
            (
                (
                    '    const totalVal = baseVal + (rec.bonusMetric ?? 0) + rec.primaryMetric;\n'
                    '    const normalizedTag = (rec.tagInfo?.tag ?? "std").trim().toLowerCase();',
                    "    const totalVal = baseVal + rec.bonusMetric + rec.primaryMetric;\n"
                    "    const normalizedTag = rec.tagInfo.tag.trim().toLowerCase();",
                ),
            ),
        )
        test = f"""\
const cfg: {if_cfg} = {{ baseMultiplier: 2, maxItems: 4, penaltyPerGap: {c2}, reserveFloor: {c1} }};
const out = {fn_main}(cfg, [
  {{ code: "k1", primaryMetric: 10, bonusMetric: 4, gapSlots: 1, tagInfo: {{ tag: "Core" }}, verified: true }},
  {{ code: "k2", primaryMetric: 8, bonusMetric: null, gapSlots: 0, tagInfo: null, verified: false }},
]);
if (out.processed !== 2 || out.verifiedCount !== 1) throw new Error("counts");
const s1 = 20 - {c2} + 4 + 10;
const s2 = 16 + 8 - {c2};
const m = Math.max(0, s1 - {c1}) + Math.max(0, s2 - {c1});
if (out.netScore !== s1 + s2 + m) throw new Error("score");
if (out.primaryTags.join(",") !== "core,std") throw new Error("tags");
"""
        decls = (f"export interface {if_cfg}", f"export interface {if_rec}", f"export function {fn_main}(")

    elif arch == 2:
        # Readonly array / Readonly<T> immutability violation in bottom transformer
        clean = f"""\
export interface {if_cfg} {{
  readonly maxEntries: number;
  readonly minMetric: number;
  readonly scaleFactor: number;
}}

export interface {if_rec} {{
  readonly id: string;
  readonly metric: number;
  readonly notes: readonly string[];
}}

export interface {if_rep} {{
  readonly sortedIds: readonly string[];
  readonly totalScaled: number;
  readonly noteCount: number;
}}

export function {fn_help}(cfg: {if_cfg}, rec: {if_rec}): number {{
  const bounded = rec.metric < cfg.minMetric ? cfg.minMetric : rec.metric;
  return bounded * cfg.scaleFactor;
}}

function merge{pfx}Notes(items: readonly {if_rec}[]): readonly string[] {{
  const out: string[] = [];
  for (const item of items) {{
    for (const note of item.notes) {{
      const cleanNote = note.trim();
      if (cleanNote.length > 0 && !out.includes(cleanNote)) {{
        out.push(cleanNote);
      }}
    }}
  }}
  return out;
}}

export function {fn_main}(cfg: {if_cfg}, records: readonly {if_rec}[]): {if_rep} {{
  const filtered: {if_rec}[] = [];
  for (const rec of records) {{
    if (rec.id.trim().length > 0) {{
      filtered.push(rec);
    }}
  }}

  const ordered = [...filtered].sort((a, b) => b.metric - a.metric || a.id.localeCompare(b.id));
  const capped = ordered.slice(0, cfg.maxEntries);

  let totalScaled = 0;
  const sortedIds: string[] = [];
  for (const item of capped) {{
    sortedIds.push(item.id);
    totalScaled += {fn_help}(cfg, item);
  }}
  const mergedNotes = merge{pfx}Notes(capped);

  return {{
    sortedIds,
    totalScaled,
    noteCount: mergedNotes.length,
  }};
}}
"""
        mut = MutationSpec(
            "lf_ts_readonly_array_mutation",
            (
                (
                    "  const ordered = [...filtered].sort((a, b) => b.metric - a.metric || a.id.localeCompare(b.id));\n"
                    "  const capped = ordered.slice(0, cfg.maxEntries);",
                    "  records.sort((a, b) => b.metric - a.metric || a.id.localeCompare(b.id));\n"
                    "  const capped = records.slice(0, cfg.maxEntries);",
                ),
            ),
        )
        test = f"""\
const cfg: {if_cfg} = {{ maxEntries: 2, minMetric: {c1}, scaleFactor: {c2} }};
const recs: readonly {if_rec}[] = [
  {{ id: "b", metric: 5, notes: ["ok", " "] }},
  {{ id: "a", metric: 30, notes: ["urgent", "ok"] }},
  {{ id: "c", metric: 20, notes: ["extra"] }},
];
const out = {fn_main}(cfg, recs);
if (out.sortedIds.join(",") !== "a,c") throw new Error("order");
if (out.totalScaled !== (30 + 20) * {c2}) throw new Error("scaled");
if (out.noteCount !== 3) throw new Error("notes");
"""
        decls = (f"export interface {if_cfg}", f"export interface {if_rec}", f"export function {fn_main}(")

    elif arch == 3:
        # Multi-hunk (2 distant hunks separated by 35+ lines): strict null in helper + accumulator
        clean = f"""\
export interface {if_cfg} {{
  readonly floorMetric: number;
  readonly capMetric: number;
  readonly flagBonus: number;
}}

export interface {if_rec} {{
  readonly tag: string;
  readonly metric?: number | null;
  readonly retries?: number | null;
  readonly flagged: boolean;
}}

export interface {if_rep} {{
  readonly validItems: number;
  readonly flaggedItems: number;
  readonly adjustedSum: number;
  readonly maxRetries: number;
}}

export function {fn_help}(cfg: {if_cfg}, rec: {if_rec}): number {{
  let score = rec.metric ?? cfg.floorMetric;
  if (score < cfg.floorMetric) {{
    score = cfg.floorMetric;
  }}
  if (score > cfg.capMetric) {{
    score = cfg.capMetric;
  }}
  if (rec.flagged) {{
    score += cfg.flagBonus;
  }}
  return score;
}}

function collect{pfx}Tags(records: readonly {if_rec}[]): readonly string[] {{
  const seen = new Set<string>();
  for (const rec of records) {{
    const t = rec.tag.trim();
    if (t.length > 0) {{
      seen.add(t);
    }}
  }}
  return Array.from(seen);
}}

export function {fn_main}(cfg: {if_cfg}, records: readonly {if_rec}[]): {if_rep} {{
  let validItems = 0;
  let flaggedItems = 0;
  let adjustedSum = 0;
  let maxRetries = 0;

  const uniqueTags = collect{pfx}Tags(records);
  if (uniqueTags.length === 0) {{
    return {{ validItems: 0, flaggedItems: 0, adjustedSum: 0, maxRetries: 0 }};
  }}

  for (const rec of records) {{
    if (rec.tag.trim().length === 0) {{
      continue;
    }}
    validItems += 1;
    if (rec.flagged) {{
      flaggedItems += 1;
    }}
    const retryCount = rec.retries ?? 0;
    if (retryCount > maxRetries) {{
      maxRetries = retryCount;
    }}
    adjustedSum += {fn_help}(cfg, rec);
  }}

  return {{
    validItems,
    flaggedItems,
    adjustedSum,
    maxRetries,
  }};
}}
"""
        mut = MutationSpec(
            "lf_ts_multi_hunk_2_distant",
            (
                ("  let score = rec.metric ?? cfg.floorMetric;", "  let score: number = rec.metric;"),
                ("    const retryCount = rec.retries ?? 0;", "    const retryCount: number = rec.retries;"),
            ),
        )
        test = f"""\
const cfg: {if_cfg} = {{ floorMetric: 5, capMetric: {c3}, flagBonus: {c1} }};
const out = {fn_main}(cfg, [
  {{ tag: "alpha", metric: null, retries: 2, flagged: true }},
  {{ tag: "beta", metric: 40, retries: undefined, flagged: false }},
  {{ tag: " ", metric: 99, retries: 9, flagged: true }},
]);
if (out.validItems !== 2 || out.flaggedItems !== 1) throw new Error("counts");
if (out.maxRetries !== 2) throw new Error("retries");
if (out.adjustedSum !== 5 + {c1} + 40) throw new Error("sum");
"""
        decls = (f"export interface {if_cfg}", f"export interface {if_rec}", f"export function {fn_main}(")

    elif arch == 4:
        # Discriminated union exhaustive switch referencing top-of-file 4-variant union
        un_name = f"{pfx}Event"
        clean = f"""\
export type {un_name} =
  | {{ readonly kind: "idle" }}
  | {{ readonly kind: "nominal"; readonly value: number }}
  | {{ readonly kind: "elevated"; readonly value: number; readonly durationSec: number }}
  | {{ readonly kind: "tripped"; readonly value: number; readonly code: number }};

export interface {if_cfg} {{
  readonly tripPenalty: number;
  readonly durationWeight: number;
}}

export interface {if_rep} {{
  readonly activeCount: number;
  readonly trippedCount: number;
  readonly severityTotal: number;
  readonly maxSeverity: number;
}}

function assert{pfx}Never(x: never): never {{
  throw new Error(`Unexpected event: ${{String(x)}}`);
}}

export function {fn_help}(cfg: {if_cfg}, ev: {un_name}): number {{
  switch (ev.kind) {{
    case "idle":
      return 0;
    case "nominal":
      return Math.max(0, ev.value);
    case "elevated":
      return Math.max(0, ev.value) + ev.durationSec * cfg.durationWeight;
    case "tripped":
      return Math.max(0, ev.value) + cfg.tripPenalty + ev.code;
    default:
      return assert{pfx}Never(ev);
  }}
}}

function is{pfx}Active(ev: {un_name}): boolean {{
  switch (ev.kind) {{
    case "idle":
      return false;
    case "nominal":
    case "elevated":
    case "tripped":
      return true;
    default:
      return assert{pfx}Never(ev);
  }}
}}

export function {fn_main}(cfg: {if_cfg}, events: readonly {un_name}[]): {if_rep} {{
  let activeCount = 0;
  let trippedCount = 0;
  let severityTotal = 0;
  let maxSeverity = 0;

  for (const ev of events) {{
    if (is{pfx}Active(ev)) {{
      activeCount += 1;
    }}
    if (ev.kind === "tripped") {{
      trippedCount += 1;
    }}
    const sev = {fn_help}(cfg, ev);
    severityTotal += sev;
    if (sev > maxSeverity) {{
      maxSeverity = sev;
    }}
  }}

  return {{
    activeCount,
    trippedCount,
    severityTotal,
    maxSeverity,
  }};
}}
"""
        mut = MutationSpec(
            "lf_ts_non_exhaustive_union_switch",
            (
                (
                    '    case "tripped":\n'
                    '      return Math.max(0, ev.value) + cfg.tripPenalty + ev.code;\n',
                    "",
                ),
            ),
        )
        test = f"""\
const cfg: {if_cfg} = {{ tripPenalty: {c1}, durationWeight: {c2} }};
const out = {fn_main}(cfg, [
  {{ kind: "idle" }},
  {{ kind: "nominal", value: 10 }},
  {{ kind: "elevated", value: 20, durationSec: 3 }},
  {{ kind: "tripped", value: 30, code: 7 }},
]);
if (out.activeCount !== 3 || out.trippedCount !== 1) throw new Error("counts");
const eSev = 20 + 3 * {c2};
const tSev = 30 + {c1} + 7;
if (out.severityTotal !== 10 + eSev + tSev) throw new Error("total");
if (out.maxSeverity !== Math.max(eSev, tSev)) throw new Error("max");
"""
        decls = (f"export type {un_name}", f"export interface {if_cfg}", f"export function {fn_main}(")

    elif arch == 5:
        # Map.get() undefined lookup narrowing across top registry & bottom resolver
        clean = f"""\
export interface {if_rec} {{
  readonly key: string;
  readonly baseCost: number;
  readonly surcharge: number;
}}

export interface {if_cfg} {{
  readonly defaultCost: number;
  readonly multiplier: number;
  readonly strictLookup: boolean;
}}

export interface {if_rep} {{
  readonly resolvedCount: number;
  readonly fallbackCount: number;
  readonly totalCost: number;
  readonly maxSingleCost: number;
}}

export function build{pfx}Index(entries: readonly {if_rec}[]): ReadonlyMap<string, {if_rec}> {{
  const map = new Map<string, {if_rec}>();
  for (const item of entries) {{
    const k = item.key.trim().toLowerCase();
    if (k.length > 0) {{
      map.set(k, item);
    }}
  }}
  return map;
}}

export function {fn_help}(cfg: {if_cfg}, entry: {if_rec}): number {{
  return (entry.baseCost + entry.surcharge) * cfg.multiplier;
}}

export function {fn_main}(
  cfg: {if_cfg},
  entries: readonly {if_rec}[],
  queries: readonly string[],
): {if_rep} {{
  const index = build{pfx}Index(entries);
  let resolvedCount = 0;
  let fallbackCount = 0;
  let totalCost = 0;
  let maxSingleCost = 0;

  for (const rawKey of queries) {{
    const key = rawKey.trim().toLowerCase();
    if (key.length === 0) {{
      continue;
    }}
    const found = index.get(key);
    let cost: number;
    if (found !== undefined) {{
      resolvedCount += 1;
      cost = {fn_help}(cfg, found);
    }} else if (!cfg.strictLookup) {{
      fallbackCount += 1;
      cost = cfg.defaultCost;
    }} else {{
      continue;
    }}
    totalCost += cost;
    if (cost > maxSingleCost) {{
      maxSingleCost = cost;
    }}
  }}

  return {{
    resolvedCount,
    fallbackCount,
    totalCost,
    maxSingleCost,
  }};
}}
"""
        mut = MutationSpec(
            "lf_ts_map_get_unchecked_undefined",
            (
                (
                    f"    const found = index.get(key);\n"
                    f"    let cost: number;\n"
                    f"    if (found !== undefined) {{\n"
                    f"      resolvedCount += 1;\n"
                    f"      cost = {fn_help}(cfg, found);",
                    f"    const found = index.get(key);\n"
                    f"    let cost: number = {fn_help}(cfg, found);\n"
                    f"    if (found !== undefined) {{\n"
                    f"      resolvedCount += 1;",
                ),
            ),
        )
        test = f"""\
const cfg: {if_cfg} = {{ defaultCost: {c1}, multiplier: {c2}, strictLookup: false }};
const entries: readonly {if_rec}[] = [
  {{ key: "alpha", baseCost: 10, surcharge: 5 }},
  {{ key: "beta", baseCost: 20, surcharge: 0 }},
];
const out = {fn_main}(cfg, entries, ["ALPHA", "missing", ""]);
if (out.resolvedCount !== 1 || out.fallbackCount !== 1) throw new Error("counts");
const alphaCost = 15 * {c2};
if (out.totalCost !== alphaCost + {c1}) throw new Error("total");
if (out.maxSingleCost !== Math.max(alphaCost, {c1})) throw new Error("max");
"""
        decls = (f"export interface {if_rec}", f"export function build{pfx}Index(", f"export function {fn_main}(")

    elif arch == 6:
        # Generic Record / typed key lookup + strict index access
        clean = f"""\
export type {pfx}Tier = "low" | "mid" | "high";

export interface {if_cfg} {{
  readonly weights: Readonly<Record<{pfx}Tier, number>>;
  readonly capTotal: number;
  readonly bonusFlat: number;
}}

export interface {if_rec} {{
  readonly code: string;
  readonly tier: {pfx}Tier;
  readonly amount: number;
  readonly discount?: number | null;
}}

export interface {if_rep} {{
  readonly count: number;
  readonly weightedSum: number;
  readonly capped: boolean;
  readonly byTier: Readonly<Record<{pfx}Tier, number>>;
}}

export function {fn_help}(cfg: {if_cfg}, rec: {if_rec}): number {{
  const net = Math.max(0, rec.amount - (rec.discount ?? 0));
  const w = cfg.weights[rec.tier];
  return net * w;
}}

function dominant{pfx}Tier(totals: Readonly<Record<{pfx}Tier, number>>): {pfx}Tier {{
  if (totals.high >= totals.mid && totals.high >= totals.low) {{
    return "high";
  }}
  if (totals.mid >= totals.low) {{
    return "mid";
  }}
  return "low";
}}

export function {fn_main}(cfg: {if_cfg}, records: readonly {if_rec}[]): {if_rep} {{
  const tierTotals: Record<{pfx}Tier, number> = {{ low: 0, mid: 0, high: 0 }};
  let count = 0;
  let weightedSum = 0;

  for (const rec of records) {{
    if (rec.code.trim().length === 0) {{
      continue;
    }}
    const contrib = {fn_help}(cfg, rec);
    count += 1;
    tierTotals[rec.tier] += contrib;
    weightedSum += contrib;
  }}

  const _topTier = dominant{pfx}Tier(tierTotals);
  if (count > 0 && _topTier.length > 0) {{
    weightedSum += cfg.bonusFlat;
  }}

  let capped = false;
  if (weightedSum > cfg.capTotal) {{
    weightedSum = cfg.capTotal;
    capped = true;
  }}

  return {{
    count,
    weightedSum,
    capped,
    byTier: tierTotals,
  }};
}}
"""
        mut = MutationSpec(
            "lf_ts_record_key_and_nullable_discount",
            (
                (
                    "  const net = Math.max(0, rec.amount - (rec.discount ?? 0));",
                    "  const net = Math.max(0, rec.amount - rec.discount);",
                ),
            ),
        )
        test = f"""\
const cfg: {if_cfg} = {{ weights: {{ low: 1, mid: 2, high: 3 }}, capTotal: {c3}, bonusFlat: {c1} }};
const out = {fn_main}(cfg, [
  {{ code: "r1", tier: "mid", amount: 30, discount: 5 }},
  {{ code: "r2", tier: "high", amount: 20, discount: null }},
]);
if (out.count !== 2) throw new Error("count");
if (out.byTier.mid !== 50 || out.byTier.high !== 60) throw new Error("tiers");
const raw = 50 + 60 + {c1};
if (out.weightedSum !== Math.min(raw, {c3})) throw new Error("sum");
"""
        decls = (f"export type {pfx}Tier", f"export interface {if_cfg}", f"export function {fn_main}(")

    else:
        # Archetype 7: Multi-line guard + typeof / Array.isArray narrowing on nested union payload
        val_t = f"{pfx}Payload"
        clean = f"""\
export type {val_t} = number | string | readonly number[] | null | undefined;

export interface {if_cfg} {{
  readonly defaultNumeric: number;
  readonly textMultiplier: number;
  readonly maxArrayItems: number;
}}

export interface {if_rec} {{
  readonly id: string;
  readonly payload: {val_t};
  readonly scale: number;
}}

export interface {if_rep} {{
  readonly count: number;
  readonly sumScore: number;
  readonly nullCount: number;
  readonly arrayCount: number;
}}

export function {fn_help}(cfg: {if_cfg}, payload: {val_t}): number {{
  if (payload === null || payload === undefined) {{
    return cfg.defaultNumeric;
  }}
  if (typeof payload === "number") {{
    return Number.isFinite(payload) ? payload : cfg.defaultNumeric;
  }}
  if (typeof payload === "string") {{
    const trimmed = payload.trim();
    return trimmed.length * cfg.textMultiplier;
  }}
  let acc = 0;
  const limit = Math.min(payload.length, cfg.maxArrayItems);
  for (let i = 0; i < limit; i += 1) {{
    acc += payload[i];
  }}
  return acc;
}}

function classify{pfx}Payload(payload: {val_t}): "nullish" | "number" | "string" | "array" {{
  if (payload === null || payload === undefined) {{
    return "nullish";
  }}
  if (typeof payload === "number") {{
    return "number";
  }}
  if (typeof payload === "string") {{
    return "string";
  }}
  return "array";
}}

export function {fn_main}(cfg: {if_cfg}, records: readonly {if_rec}[]): {if_rep} {{
  let count = 0;
  let sumScore = 0;
  let nullCount = 0;
  let arrayCount = 0;

  for (const rec of records) {{
    if (rec.id.trim().length === 0) {{
      continue;
    }}
    count += 1;
    const kind = classify{pfx}Payload(rec.payload);
    if (kind === "nullish") {{
      nullCount += 1;
    }} else if (kind === "array") {{
      arrayCount += 1;
    }}
    const base = {fn_help}(cfg, rec.payload);
    sumScore += base * rec.scale;
  }}

  return {{
    count,
    sumScore,
    nullCount,
    arrayCount,
  }};
}}
"""
        mut = MutationSpec(
            "lf_ts_multiline_union_guard_missing",
            (
                (
                    "  if (payload === null || payload === undefined) {\n"
                    "    return cfg.defaultNumeric;\n"
                    "  }\n"
                    '  if (typeof payload === "number") {\n'
                    "    return Number.isFinite(payload) ? payload : cfg.defaultNumeric;\n"
                    "  }\n",
                    "",
                ),
            ),
        )
        test = f"""\
const cfg: {if_cfg} = {{ defaultNumeric: {c1}, textMultiplier: {c2}, maxArrayItems: 3 }};
const out = {fn_main}(cfg, [
  {{ id: "a", payload: null, scale: 1 }},
  {{ id: "b", payload: 10, scale: 2 }},
  {{ id: "c", payload: "abc", scale: 1 }},
  {{ id: "d", payload: [2, 3, 4, 99], scale: 1 }},
]);
if (out.count !== 4 || out.nullCount !== 1 || out.arrayCount !== 1) throw new Error("counts");
const exp = {c1} + 20 + 3 * {c2} + 9;
if (out.sumScore !== exp) throw new Error("sum");
"""
        decls = (f"export type {val_t}", f"export interface {if_cfg}", f"export function {fn_main}(")

    return CodeCluster(
        cluster_id=cid,
        split="eval",
        language="typescript",
        file_path=fpath,
        clean_code=clean,
        required_declarations=decls,
        test_snippet=test,
        mutations=(mut,),
    )


def build_longfile64_clusters() -> list[CodeCluster]:
    """Return all 64 strictly independent LongFile 64 clusters (32 Rust + 32 TypeScript)."""
    clusters: list[CodeCluster] = []
    for i, spec in enumerate(_RUST_SPECS):
        clusters.append(_build_rust_cluster(i, spec))
    for i, spec in enumerate(_TS_SPECS):
        clusters.append(_build_ts_cluster(i, spec))
    return clusters


def load_idiomatic_val_32(p10_t1_gold_jsonl: str | Path, *, seed: int = 1088) -> list[RepairTask]:
    """Reproduce the exact Phase 10 `idiomatic_val_32` split (16 Rust + 16 TS) from `p10_t1_gold.jsonl`."""
    tasks = load_repair_tasks(p10_t1_gold_jsonl)
    rng = np.random.default_rng(seed)
    rs_clusters = sorted({t.cluster_id for t in tasks if t.language == "rust"})
    ts_clusters = sorted({t.cluster_id for t in tasks if t.language == "typescript"})
    val_rs = set(rng.choice(rs_clusters, size=16, replace=False).tolist())
    val_ts = set(rng.choice(ts_clusters, size=16, replace=False).tolist())
    val_clusters = val_rs | val_ts
    out: list[RepairTask] = []
    seen: set[str] = set()
    for t in tasks:
        if t.cluster_id in val_clusters and t.cluster_id not in seen:
            out.append(t)
            seen.add(t.cluster_id)
    if len(out) != 32:
        raise RuntimeError(f"Expected 32 idiomatic_val_32 tasks, got {len(out)}")
    return out


def audit_longfile64_zero_leak(
    longfile_tasks: Sequence[RepairTask],
    *,
    existing_eval: Sequence[RepairTask],
    hard_eval: Sequence[RepairTask],
    hard_val: Sequence[RepairTask],
    idiomatic_val_32: Sequence[RepairTask],
    demo5_tasks: Sequence[RepairTask],
    owner_demo4_tasks: Sequence[RepairTask],
) -> dict[str, Any]:
    """Verify 0 overlap between LongFile 64 and all 5 existing eval/val/holdout sets."""
    sets: dict[str, Sequence[RepairTask]] = {
        "existing_64": existing_eval,
        "hard_64": hard_eval,
        "hard_val_select_32": hard_val,
        "idiomatic_val_32": idiomatic_val_32,
        "holdout_9": [*demo5_tasks, *owner_demo4_tasks],
    }
    checks: dict[str, Any] = {}
    all_ok = True
    for name, ref_tasks in sets.items():
        rep = verify_zero_leak(longfile_tasks, ref_tasks)
        checks[name] = rep
        if not rep["zero_leak_passed"]:
            all_ok = False

    # Also check canonical signatures for Demo 5 & Owner 4
    lf_syms: set[str] = set()
    lf_hashes: set[str] = set()
    for t in longfile_tasks:
        lf_syms.update(_extract_symbols(t.fixed_code))
        lf_syms.update(_extract_symbols(t.buggy_code))
        lf_hashes.add(_norm_code_hash(t.fixed_code))
        lf_hashes.add(_norm_code_hash(t.buggy_code))

    sig_sym_hits: list[str] = []
    sig_hash_hits: list[str] = []
    for fname, sig in (*DEMO5_AUDIT_SIGNATURES.items(), *OWNER_DEMO4_AUDIT_SIGNATURES.items()):
        for sym in sig["symbols"]:
            if sym in lf_syms:
                sig_sym_hits.append(f"{fname}:{sym}")
        if sig["norm_sha256"] in lf_hashes:
            sig_hash_hits.append(fname)

    if sig_sym_hits or sig_hash_hits:
        all_ok = False

    return {
        "zero_leak_passed": all_ok,
        "longfile_count": len(longfile_tasks),
        "longfile_unique_clusters": len({t.cluster_id for t in longfile_tasks}),
        "checks": checks,
        "holdout9_signature_symbol_overlap": sorted(sig_sym_hits),
        "holdout9_signature_hash_overlap": sorted(sig_hash_hits),
    }


def build_and_verify_longfile64(
    output_dir: str | Path,
    *,
    existing_eval_jsonl: str | Path | None = None,
    hard_eval_jsonl: str | Path | None = None,
    hard_val_jsonl: str | Path | None = None,
    p10_t1_gold_jsonl: str | Path | None = None,
    demo5_dir: str | Path | None = None,
    owner_demo4_dir: str | Path | None = None,
    max_workers: int = 8,
    verify_tests: bool = True,
) -> dict[str, Any]:
    """Compile, verify (rustc/tsc + hidden tests + 0-cheat + API guard + Hunk RT + 5-way leak), and save LongFile 64."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    clusters = build_longfile64_clusters()
    assert len(clusters) == 64, f"Expected 64 clusters, got {len(clusters)}"

    # Verify raw file byte sizes BEFORE compilation
    for c in clusters:
        n_bytes = len(c.clean_code.encode("utf-8"))
        if not (LONGFILE_MIN_BYTES <= n_bytes <= LONGFILE_MAX_BYTES):
            raise ValueError(
                f"Cluster {c.cluster_id} clean_code size {n_bytes} B outside [{LONGFILE_MIN_BYTES}, {LONGFILE_MAX_BYTES}]"
            )

    tasks, warnings = _compile_clusters(
        clusters,
        seq_len=LONGFILE_SEQ_LEN,
        verify_tests=verify_tests,
        max_workers=max_workers,
        seed=202612,
    )
    if len(tasks) != 64:
        raise RuntimeError(
            f"LongFile 64 verification produced {len(tasks)}/64 tasks! warnings={warnings}"
        )

    # Verify size, public API preservation, 0 stubs, and Hunk roundtrip on all 64 tasks
    api_breaks: list[dict[str, Any]] = []
    stub_hits: list[dict[str, Any]] = []
    buggy_sizes: list[int] = []
    fixed_sizes: list[int] = []
    line_counts: list[int] = []
    hunk_sample_sizes: list[int] = []
    hunk_prompt_sizes: list[int] = []

    for t in tasks:
        b_len = len(t.buggy_code.encode("utf-8"))
        f_len = len(t.fixed_code.encode("utf-8"))
        n_lines = len(t.buggy_code.splitlines())
        s_len = len(t.sample_bytes(add_bos_eos=True, repair_format="hunk"))
        p_len = len(t.prompt_bytes(repair_format="hunk"))
        if not (LONGFILE_MIN_BYTES <= b_len <= LONGFILE_MAX_BYTES):
            raise ValueError(f"{t.task_id}: buggy_code {b_len} B outside [1500, 3800]")
        if not (LONGFILE_MIN_BYTES <= f_len <= LONGFILE_MAX_BYTES):
            raise ValueError(f"{t.task_id}: fixed_code {f_len} B outside [1500, 3800]")
        if s_len > LONGFILE_SEQ_LEN:
            raise ValueError(f"{t.task_id}: hunk sample {s_len} B exceeds {LONGFILE_SEQ_LEN} B")

        buggy_sizes.append(b_len)
        fixed_sizes.append(f_len)
        line_counts.append(n_lines)
        hunk_sample_sizes.append(s_len)
        hunk_prompt_sizes.append(p_len)

        api_rep = check_public_api_preserved(t.language, t.buggy_code, t.fixed_code)
        if not api_rep.api_preserved:
            api_breaks.append({"task_id": t.task_id, "violations": list(api_rep.violations)})
        q_rep = assess_quality(t.language, t.buggy_code, t.fixed_code)
        if q_rep.has_unnatural_stub:
            stub_hits.append({"task_id": t.task_id, "reasons": list(q_rep.stub_reasons)})

    if api_breaks:
        raise RuntimeError(f"LongFile 64 public API violations: {api_breaks[:5]}")
    if stub_hits:
        raise RuntimeError(f"LongFile 64 unnatural stubs: {stub_hits[:5]}")

    rt_audit = verify_hunk_roundtrip_all(tasks)
    if not rt_audit["all_passed"]:
        raise RuntimeError(f"LongFile 64 Hunk roundtrip FAILED: {rt_audit['failures'][:5]}")

    def _ref_tasks(path: str | Path | None, fallback: Sequence[CodeCluster]) -> list[RepairTask]:
        if path is not None and Path(path).is_file():
            return load_repair_tasks(path)
        return [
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
            for c in fallback
        ]

    existing_eval = _ref_tasks(existing_eval_jsonl, (*RUST_EVAL_CLUSTERS, *TS_EVAL_CLUSTERS))
    hard_eval = _ref_tasks(hard_eval_jsonl, (*HARD_RUST_EVAL_CLUSTERS, *HARD_TS_EVAL_CLUSTERS))
    hard_val = _ref_tasks(hard_val_jsonl, (*HARD_RUST_VAL_CLUSTERS, *HARD_TS_VAL_CLUSTERS))
    idiomatic_val = (
        load_idiomatic_val_32(p10_t1_gold_jsonl)
        if (p10_t1_gold_jsonl is not None and Path(p10_t1_gold_jsonl).is_file())
        else []
    )
    demo5_refs = load_demo5_reference_tasks(demo5_dir)
    owner4_refs = load_owner_demo4_reference_tasks(owner_demo4_dir)

    leak_report = audit_longfile64_zero_leak(
        tasks,
        existing_eval=existing_eval,
        hard_eval=hard_eval,
        hard_val=hard_val,
        idiomatic_val_32=idiomatic_val,
        demo5_tasks=demo5_refs,
        owner_demo4_tasks=owner4_refs,
    )
    if not leak_report["zero_leak_passed"]:
        raise RuntimeError(f"LongFile 64 zero-leak audit FAILED: {json.dumps(leak_report, indent=2)}")

    out_jsonl = out_root / "longfile64_eval.jsonl"
    save_repair_tasks(tasks, out_jsonl)

    stats = {
        "jsonl_path": str(out_jsonl),
        "total_tasks": len(tasks),
        "unique_clusters": len({t.cluster_id for t in tasks}),
        "by_language": dict(sorted(Counter(t.language for t in tasks).items())),
        "by_category": dict(sorted(Counter(f"{t.language}:{t.bug_category}" for t in tasks).items())),
        "buggy_bytes": {
            "min": min(buggy_sizes),
            "median": int(np.median(buggy_sizes)),
            "mean": round(sum(buggy_sizes) / len(buggy_sizes), 1),
            "max": max(buggy_sizes),
            "gt_1024_count": sum(1 for x in buggy_sizes if x > 1024),
        },
        "fixed_bytes": {
            "min": min(fixed_sizes),
            "median": int(np.median(fixed_sizes)),
            "max": max(fixed_sizes),
        },
        "line_counts": {
            "min": min(line_counts),
            "median": int(np.median(line_counts)),
            "max": max(line_counts),
        },
        "hunk_prompt_bytes": {
            "min": min(hunk_prompt_sizes),
            "median": int(np.median(hunk_prompt_sizes)),
            "max": max(hunk_prompt_sizes),
            "gt_1024_count": sum(1 for x in hunk_prompt_sizes if x > 1024),
        },
        "hunk_sample_bytes": {
            "min": min(hunk_sample_sizes),
            "median": int(np.median(hunk_sample_sizes)),
            "max": max(hunk_sample_sizes),
            "le_4096_count": sum(1 for x in hunk_sample_sizes if x <= 4096),
        },
        "public_api_preserved_count": len(tasks),
        "unnatural_stub_count": 0,
        "cheat_count": 0,
        "hunk_roundtrip": rt_audit,
        "zero_leak_audit": leak_report,
    }
    (out_root / "longfile64_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats
