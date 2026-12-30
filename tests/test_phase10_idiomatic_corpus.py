"""Tests for Phase 10 idiomatic repair corpus synthesis & Quintuple Zero-Leak Audit."""

from __future__ import annotations

from pathlib import Path

from blt_rust_ts.repair.api_guard import assess_quality, check_public_api_preserved
from blt_rust_ts.repair.idiomatic_corpus import (
    OWNER_DEMO4_AUDIT_SIGNATURES,
    audit_quintuple_zero_leak,
    build_idiomatic_corpus_dataset,
    generate_idiomatic_rust_clusters,
    generate_idiomatic_ts_clusters,
    load_owner_demo4_reference_tasks,
)
from blt_rust_ts.repair.protocol import RepairTask


def test_idiomatic_generators_produce_balanced_api_preserving_clusters() -> None:
    rs = generate_idiomatic_rust_clusters(24, seed=10101, mutations_per_cluster=2)
    ts = generate_idiomatic_ts_clusters(24, seed=10201, mutations_per_cluster=2)
    assert len(rs) == 24
    assert len(ts) == 24
    for c in (*rs, *ts):
        assert len(c.mutations) == 2
        for mut in c.mutations:
            buggy = c.clean_code
            for old, new in mut.replacements:
                assert old in buggy, f"missing replacement {old!r} in {c.cluster_id}"
                buggy = buggy.replace(old, new, 1)
            assert buggy != c.clean_code
            assert check_public_api_preserved(c.language, buggy, c.clean_code).api_preserved, (
                f"{c.cluster_id}/{mut.bug_category} must preserve public API"
            )
            assert not assess_quality(c.language, buggy, c.clean_code).has_unnatural_stub


def test_quintuple_zero_leak_catches_owner_demo4_overlap() -> None:
    o4 = load_owner_demo4_reference_tasks(None)
    assert len(o4) == 4
    leaked = RepairTask(
        task_id="bad_leak",
        split="train",
        language="typescript",
        cluster_id="bad_cluster",
        file_path="src/format_user_label.ts",
        bug_category="ts_id",
        buggy_code="export function formatUserLabel(x: string | null): string { return x.trim(); }\n",
        fixed_code='export function formatUserLabel(x: string | null): string { return (x ?? "").trim(); }\n',
        compiler_diag="",
    )
    rep = audit_quintuple_zero_leak(
        train_tasks=[leaked],
        existing_eval=[],
        hard_eval=[],
        hard_val=[],
        owner_demo4_tasks=o4,
    )
    assert not rep["zero_leak_passed"]
    assert not rep["vs_owner_demo4"]["zero_leak_passed"]
    assert "formatUserLabel" in rep["vs_owner_demo4"]["exported_symbol_overlap"]
    assert "format_user_label.ts" in rep["vs_owner_demo4"]["filename_overlap"]


def test_build_idiomatic_corpus_smoke_real_compilers_and_quintuple_zero_leak(tmp_path: Path) -> None:
    stats = build_idiomatic_corpus_dataset(
        tmp_path / "p10_smoke",
        clusters_per_lang=12,
        mutations_per_cluster=2,
        max_workers=4,
        verify_tests=True,
        seed=10999,
    )
    pool = stats["idiomatic_train_pool"]
    assert pool["by_language"]["rust"] == 24
    assert pool["by_language"]["typescript"] == 24
    assert pool["total"] == 48
    assert pool["public_api_preserved_count"] == 48
    assert pool["unnatural_stub_count"] == 0
    assert stats["quintuple_zero_leak"]["zero_leak_passed"] is True
    assert stats["hunk_roundtrip"]["all_passed"] is True
    assert len(OWNER_DEMO4_AUDIT_SIGNATURES) == 4
