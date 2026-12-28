"""Tests for Phase 4 1,000+ cluster RFT corpus generator and triple zero-leak audit."""

from __future__ import annotations

from pathlib import Path

from blt_rust_ts.repair.dataset import _extract_symbols
from blt_rust_ts.repair.hard_corpus import (
    HARD_RUST_EVAL_CLUSTERS,
    HARD_RUST_VAL_CLUSTERS,
    HARD_TS_EVAL_CLUSTERS,
    HARD_TS_VAL_CLUSTERS,
)
from blt_rust_ts.repair.protocol import RepairTask
from blt_rust_ts.repair.rft_corpus import (
    audit_triple_zero_leak,
    build_rft_corpus_dataset,
    generate_rft_rust_clusters,
    generate_rft_ts_clusters,
)
from blt_rust_ts.repair.rust_corpus import RUST_EVAL_CLUSTERS
from blt_rust_ts.repair.ts_corpus import TS_EVAL_CLUSTERS


def _eval_ref_tasks(clusters) -> list[RepairTask]:
    return [
        RepairTask(
            task_id=f"{c.cluster_id}__ref",
            split="eval",
            language=c.language,
            cluster_id=c.cluster_id,
            file_path=c.file_path,
            bug_category="ref",
            buggy_code=c.clean_code + "\n// buggy",
            fixed_code=c.clean_code,
            compiler_diag="",
        )
        for c in clusters
    ]


def test_generate_1080_distinct_clusters_disjoint_from_all_unseen() -> None:
    unseen_clusters = (
        *RUST_EVAL_CLUSTERS,
        *TS_EVAL_CLUSTERS,
        *HARD_RUST_EVAL_CLUSTERS,
        *HARD_TS_EVAL_CLUSTERS,
        *HARD_RUST_VAL_CLUSTERS,
        *HARD_TS_VAL_CLUSTERS,
    )
    forbidden: set[str] = set()
    for c in unseen_clusters:
        forbidden.update(_extract_symbols(c.clean_code))

    rs_clusters = generate_rft_rust_clusters(540, seed=4101, forbidden_symbols=forbidden)
    used_after_rs = set(forbidden)
    for c in rs_clusters:
        used_after_rs.update(_extract_symbols(c.clean_code))
    ts_clusters = generate_rft_ts_clusters(540, seed=5201, forbidden_symbols=used_after_rs)

    all_clusters = [*rs_clusters, *ts_clusters]
    assert len(all_clusters) == 1080
    assert len({c.cluster_id for c in all_clusters}) == 1080
    assert len({c.file_path for c in all_clusters}) == 1080
    assert all(c.split == "train" for c in all_clusters)
    assert all(len(c.mutations) >= 2 for c in all_clusters)

    # Confirm zero overlap with all 3 unseen cluster families.
    train_tasks = [
        RepairTask(
            task_id=f"{c.cluster_id}__m{i}",
            split="train",
            language=c.language,
            cluster_id=c.cluster_id,
            file_path=c.file_path,
            bug_category=m.bug_category,
            buggy_code=c.clean_code + f"\n// {i}",
            fixed_code=c.clean_code,
            compiler_diag="",
        )
        for c in all_clusters
        for i, m in enumerate(c.mutations)
    ]
    assert len(train_tasks) >= 2160

    leak = audit_triple_zero_leak(
        rft_train=train_tasks,
        existing_eval=_eval_ref_tasks((*RUST_EVAL_CLUSTERS, *TS_EVAL_CLUSTERS)),
        hard_eval=_eval_ref_tasks((*HARD_RUST_EVAL_CLUSTERS, *HARD_TS_EVAL_CLUSTERS)),
        hard_val=_eval_ref_tasks((*HARD_RUST_VAL_CLUSTERS, *HARD_TS_VAL_CLUSTERS)),
    )
    assert leak["zero_leak_passed"] is True
    assert leak["unique_train_clusters"] == 1080


def test_audit_triple_zero_leak_catches_leak_against_any_unseen_set() -> None:
    existing_eval = _eval_ref_tasks((RUST_EVAL_CLUSTERS[0],))
    hard_eval = _eval_ref_tasks((HARD_RUST_EVAL_CLUSTERS[0],))
    hard_val = _eval_ref_tasks((HARD_TS_VAL_CLUSTERS[0],))

    # Leak an exported symbol from hard_val into rft_train -> MUST fail.
    leaked_train = [
        RepairTask(
            task_id="rft_leak_0",
            split="train",
            language="typescript",
            cluster_id="rft_ts_0000_fake",
            file_path="src/rft_ts/fake.ts",
            bug_category="ts_narrowing",
            buggy_code=hard_val[0].fixed_code + "\n// diff",
            fixed_code=hard_val[0].fixed_code,
            compiler_diag="",
        )
    ]
    leak = audit_triple_zero_leak(
        rft_train=leaked_train,
        existing_eval=existing_eval,
        hard_eval=hard_eval,
        hard_val=hard_val,
    )
    assert leak["zero_leak_passed"] is False
    assert leak["checks"]["rft_train_vs_hard_val"]["zero_leak_passed"] is False


def test_build_rft_corpus_real_compiler_all_archetypes(tmp_path: Path) -> None:
    """Real-compiler verify 1 cluster per archetype (14 Rust + 14 TS = 28 clusters -> 56 tasks)."""
    stats = build_rft_corpus_dataset(
        tmp_path,
        clusters_per_lang=14,
        max_sample_bytes=1020,
        max_workers=2,
        verify_tests=True,
        seed=42,
    )
    assert stats["leak_check"]["zero_leak_passed"] is True
    assert stats["hunk_roundtrip"]["all_passed"] is True
    assert stats["train_warnings_count"] == 0, f"Warnings: {stats['train_warnings_sample']}"
    pool = stats["rft_train_pool"]
    assert pool["unique_clusters"] == 28
    assert pool["total"] >= 56
    assert pool["by_language"]["rust"] >= 28
    assert pool["by_language"]["typescript"] >= 28
    assert pool["sample_bytes_max"] <= 1020
    assert (tmp_path / "rft_train_pool.jsonl").is_file()
    assert (tmp_path / "triple_zero_leak_report.json").is_file()
