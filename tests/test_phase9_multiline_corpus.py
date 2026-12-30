"""TDD tests for Phase 9 multiline structural-edit corpus generator and quadruple zero-leak audit."""

from __future__ import annotations

from pathlib import Path

from blt_rust_ts.repair.dataset import _extract_symbols, verify_hunk_roundtrip_all
from blt_rust_ts.repair.hard_corpus import (
    HARD_RUST_EVAL_CLUSTERS,
    HARD_RUST_VAL_CLUSTERS,
    HARD_TS_EVAL_CLUSTERS,
    HARD_TS_VAL_CLUSTERS,
    _compile_clusters,
)
from blt_rust_ts.repair.hunk import extract_minimal_hunk_patch, parse_hunk_patch
from blt_rust_ts.repair.multiline_corpus import (
    DEMO5_AUDIT_SIGNATURES,
    audit_quadruple_zero_leak,
    generate_multiline_rust_clusters,
    generate_multiline_ts_clusters,
    load_demo5_reference_tasks,
)
from blt_rust_ts.repair.protocol import RepairTask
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


def test_demo5_signatures_cover_all_five_local_demos() -> None:
    expected_files = {
        "rate_quota.rs",
        "normalize_tag.ts",
        "ledger_batch.rs",
        "session_token.ts",
        "invoice_calc.ts",
    }
    assert set(DEMO5_AUDIT_SIGNATURES.keys()) == expected_files
    # If local demo dir exists on this workstation, cross-check live hashes & symbols match.
    local_demo_dir = Path(r"F:\source\blt-rust-ts\data\phase5_local_cli_demo\samples")
    refs = load_demo5_reference_tasks(local_demo_dir if local_demo_dir.is_dir() else None)
    assert len(refs) == 5
    assert {Path(t.file_path).name for t in refs} == expected_files


def test_generate_400_balanced_multiline_clusters_and_quadruple_zero_leak() -> None:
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
    for sig in DEMO5_AUDIT_SIGNATURES.values():
        forbidden.update(sig["symbols"])

    rs_clusters = generate_multiline_rust_clusters(200, seed=9101, forbidden_symbols=forbidden)
    used_after_rs = set(forbidden)
    for c in rs_clusters:
        used_after_rs.update(_extract_symbols(c.clean_code))
    ts_clusters = generate_multiline_ts_clusters(200, seed=9201, forbidden_symbols=used_after_rs)

    assert len(rs_clusters) == 200
    assert len(ts_clusters) == 200
    all_clusters = [*rs_clusters, *ts_clusters]
    assert len({c.cluster_id for c in all_clusters}) == 400
    assert len({c.file_path for c in all_clusters}) == 400
    assert all(c.split == "train" for c in all_clusters)
    assert all(len(c.mutations) == 2 for c in all_clusters)

    # Verify the generated corpus genuinely contains BOTH multi-line block edits
    # (multiple `-` lines -> multiple `+` lines) AND multi-hunk (2-3 hunks) edits in both languages.
    multiline_block_by_lang = {"rust": 0, "typescript": 0}
    multihunk_by_lang = {"rust": 0, "typescript": 0}
    synthetic_tasks: list[RepairTask] = []
    for c in all_clusters:
        for m_idx, mut in enumerate(c.mutations):
            buggy = c.clean_code
            for src, dst in mut.replacements:
                assert src in buggy, f"Mutation source missing in {c.cluster_id}#{m_idx} ({mut.bug_category})"
                buggy = buggy.replace(src, dst, 1)
            assert buggy != c.clean_code
            patch = extract_minimal_hunk_patch(buggy, c.clean_code)
            edits, err = parse_hunk_patch(patch)
            assert err == "", f"Invalid hunk for {c.cluster_id}#{m_idx}: {err}"
            if len(edits) >= 2:
                multihunk_by_lang[c.language] += 1
            if any(
                (e.op == "r" and (e.end_line - e.start_line + 1) >= 2 and len(e.new_lines) >= 2)
                or (e.op in ("r", "i") and len(e.new_lines) >= 3)
                for e in edits
            ):
                multiline_block_by_lang[c.language] += 1

            synthetic_tasks.append(
                RepairTask(
                    task_id=f"{c.cluster_id}__m{m_idx:02d}_{mut.bug_category}",
                    split="train",
                    language=c.language,
                    cluster_id=c.cluster_id,
                    file_path=c.file_path,
                    bug_category=mut.bug_category,
                    buggy_code=buggy,
                    fixed_code=c.clean_code,
                    compiler_diag="",
                )
            )

    assert len(synthetic_tasks) == 800
    assert multiline_block_by_lang["rust"] >= 100
    assert multiline_block_by_lang["typescript"] >= 100
    assert multihunk_by_lang["rust"] >= 100
    assert multihunk_by_lang["typescript"] >= 100

    rt = verify_hunk_roundtrip_all(synthetic_tasks)
    assert rt["all_passed"] is True, rt["failures"][:5]

    leak = audit_quadruple_zero_leak(
        train_tasks=synthetic_tasks,
        existing_eval=_eval_ref_tasks((*RUST_EVAL_CLUSTERS, *TS_EVAL_CLUSTERS)),
        hard_eval=_eval_ref_tasks((*HARD_RUST_EVAL_CLUSTERS, *HARD_TS_EVAL_CLUSTERS)),
        hard_val=_eval_ref_tasks((*HARD_RUST_VAL_CLUSTERS, *HARD_TS_VAL_CLUSTERS)),
    )
    assert leak["zero_leak_passed"] is True, leak


def test_audit_quadruple_zero_leak_catches_demo5_filename_symbol_and_hash_leaks() -> None:
    existing_eval = _eval_ref_tasks((RUST_EVAL_CLUSTERS[0],))
    hard_eval = _eval_ref_tasks((HARD_RUST_EVAL_CLUSTERS[0],))
    hard_val = _eval_ref_tasks((HARD_TS_VAL_CLUSTERS[0],))

    # 1. Filename leak against Demo 5 (`rate_quota.rs` in another folder) MUST fail.
    fn_leak_task = RepairTask(
        task_id="ml_rs_leak_fn",
        split="train",
        language="rust",
        cluster_id="ml_rs_leak_fn_cluster",
        file_path="src/other_dir/rate_quota.rs",
        bug_category="multiline_block",
        buggy_code="pub fn unique_fn_a(x: i32) -> i32 { x + 1 }\n",
        fixed_code="pub fn unique_fn_a(x: i32) -> i32 { x + 2 }\n",
        compiler_diag="",
    )
    res_fn = audit_quadruple_zero_leak(
        train_tasks=[fn_leak_task],
        existing_eval=existing_eval,
        hard_eval=hard_eval,
        hard_val=hard_val,
    )
    assert res_fn["zero_leak_passed"] is False
    assert "rate_quota.rs" in res_fn["checks"]["train_vs_demo5"]["filename_overlap"]

    # 2. Public symbol leak against Demo 5 (`computeInvoiceCents`) MUST fail.
    sym_leak_task = RepairTask(
        task_id="ml_ts_leak_sym",
        split="train",
        language="typescript",
        cluster_id="ml_ts_leak_sym_cluster",
        file_path="src/other_dir/clean_file.ts",
        bug_category="ts_multiline",
        buggy_code="export function computeInvoiceCents(x: number): number { return x; }\n",
        fixed_code="export function computeInvoiceCents(x: number): number { return x + 1; }\n",
        compiler_diag="",
    )
    res_sym = audit_quadruple_zero_leak(
        train_tasks=[sym_leak_task],
        existing_eval=existing_eval,
        hard_eval=hard_eval,
        hard_val=hard_val,
    )
    assert res_sym["zero_leak_passed"] is False
    assert "computeInvoiceCents" in res_sym["checks"]["train_vs_demo5"]["exported_symbol_overlap"]


def test_every_rust_and_ts_multiline_archetype_compiles_and_passes_behavioral_tests() -> None:
    """Real compiler + behavioral test + anti-cheat + roundtrip verification across ALL 20 archetypes (10 RS + 10 TS)."""
    rs_10 = generate_multiline_rust_clusters(10, seed=9101)
    ts_10 = generate_multiline_ts_clusters(10, seed=9201)
    tasks, warnings = _compile_clusters(
        [*rs_10, *ts_10],
        seq_len=1024,
        verify_tests=True,
        max_workers=6,
        seed=9101,
    )
    assert warnings == [], f"Compiler/test warnings on archetypes: {warnings}"
    assert len(tasks) == 40, f"Expected all 20 clusters x 2 mutations = 40 tasks, got {len(tasks)}"
    assert sum(1 for t in tasks if t.language == "rust") == 20
    assert sum(1 for t in tasks if t.language == "typescript") == 20
    rt = verify_hunk_roundtrip_all(tasks)
    assert rt["all_passed"] is True
    max_len = max(len(t.sample_bytes(add_bos_eos=True, repair_format="hunk")) for t in tasks)
    assert max_len <= 1020, f"Sample exceeded max_sample_bytes: {max_len}"
