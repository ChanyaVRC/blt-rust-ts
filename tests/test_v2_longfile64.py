"""TDD tests for BLT-RustTS v2 LongFile 64 benchmark construction and zero-leak invariants."""

from __future__ import annotations

from pathlib import Path

from blt_rust_ts.repair.api_guard import assess_quality, check_public_api_preserved
from blt_rust_ts.repair.dataset import _extract_symbols
from blt_rust_ts.repair.longfile_corpus import (
    LONGFILE_MAX_BYTES,
    LONGFILE_MIN_BYTES,
    LONGFILE_SEQ_LEN,
    audit_longfile64_zero_leak,
    build_and_verify_longfile64,
    build_longfile64_clusters,
)
from blt_rust_ts.repair.protocol import RepairTask


def test_longfile64_clusters_structure_size_and_uniqueness() -> None:
    clusters = build_longfile64_clusters()
    assert len(clusters) == 64
    rust_clusters = [c for c in clusters if c.language == "rust"]
    ts_clusters = [c for c in clusters if c.language == "typescript"]
    assert len(rust_clusters) == 32
    assert len(ts_clusters) == 32
    assert len({c.cluster_id for c in clusters}) == 64
    assert len({c.file_path for c in clusters}) == 64
    seen_syms: set[str] = set()
    for c in clusters:
        syms = _extract_symbols(c.clean_code)
        assert not (syms & seen_syms), f"{c.cluster_id}: duplicate exported symbols {syms & seen_syms}"
        seen_syms.update(syms)

    for c in clusters:
        n_bytes = len(c.clean_code.encode("utf-8"))
        n_lines = len(c.clean_code.splitlines())
        assert LONGFILE_MIN_BYTES <= n_bytes <= LONGFILE_MAX_BYTES, (
            f"{c.cluster_id}: {n_bytes} B out of [{LONGFILE_MIN_BYTES}, {LONGFILE_MAX_BYTES}]"
        )
        assert 45 <= n_lines <= 145, f"{c.cluster_id}: {n_lines} lines unexpected"
        assert len(c.mutations) == 1
        mutated = c.clean_code
        for src, dst in c.mutations[0].replacements:
            assert src in mutated, f"{c.cluster_id}: replacement source not found: {src!r}"
            mutated = mutated.replace(src, dst, 1)
        assert mutated != c.clean_code
        assert check_public_api_preserved(c.language, mutated, c.clean_code).api_preserved
        assert not assess_quality(c.language, mutated, c.clean_code).has_unnatural_stub


def test_longfile64_zero_leak_audit_catches_overlap() -> None:
    clusters = build_longfile64_clusters()[:2]
    tasks = [
        RepairTask(
            task_id=c.cluster_id,
            split="eval",
            language=c.language,
            cluster_id=c.cluster_id,
            file_path=c.file_path,
            bug_category="test",
            buggy_code=c.clean_code,
            fixed_code=c.clean_code,
            compiler_diag="",
        )
        for c in clusters
    ]
    clean_rep = audit_longfile64_zero_leak(
        tasks[:1],
        existing_eval=tasks[1:],
        hard_eval=[],
        hard_val=[],
        idiomatic_val_32=[],
        demo5_tasks=[],
        owner_demo4_tasks=[],
    )
    assert clean_rep["zero_leak_passed"] is True

    leaked_rep = audit_longfile64_zero_leak(
        tasks[:1],
        existing_eval=tasks[:1],
        hard_eval=[],
        hard_val=[],
        idiomatic_val_32=[],
        demo5_tasks=[],
        owner_demo4_tasks=[],
    )
    assert leaked_rep["zero_leak_passed"] is False


def test_longfile64_build_and_verify_real_compilers(tmp_path: Path) -> None:
    stats = build_and_verify_longfile64(tmp_path, max_workers=6, verify_tests=True)
    assert stats["total_tasks"] == 64
    assert stats["unique_clusters"] == 64
    assert stats["by_language"] == {"rust": 32, "typescript": 32}
    assert stats["buggy_bytes"]["min"] >= LONGFILE_MIN_BYTES
    assert stats["buggy_bytes"]["max"] <= LONGFILE_MAX_BYTES
    assert stats["buggy_bytes"]["gt_1024_count"] == 64
    assert stats["hunk_sample_bytes"]["le_4096_count"] == 64
    assert stats["hunk_sample_bytes"]["max"] <= LONGFILE_SEQ_LEN
    assert stats["public_api_preserved_count"] == 64
    assert stats["unnatural_stub_count"] == 0
    assert stats["cheat_count"] == 0
    assert stats["hunk_roundtrip"]["all_passed"] is True
    assert stats["zero_leak_audit"]["zero_leak_passed"] is True
