"""Deterministic Phase 2 code-repair dataset synthesis, 0-leak audit, and shard packing.

Pipeline:
1. Materializes strictly separated Train and Held-out Eval clusters (Rust + TypeScript).
2. Runs real `rustc` and `tsc --noEmit --strict` (+ hidden behavioral unit tests) on
   every clean reference to confirm 0 errors, 0 warnings, and passing tests.
3. Injects targeted single- and multi-bug mutations, verifies each buggy snippet FAILS
   real compilation, captures normalized `<|diag|>` diagnostics, and verifies the clean
   reference achieves a clean non-cheat pass under `verify_repair_candidate`.
4. Runs `verify_zero_leak(train_tasks, eval_tasks)` checking 0 overlap across
   `cluster_id`, `file_path`, normalized code hashes, and extracted declaration symbols.
5. Writes JSONL datasets (`train_repair.jsonl`, `train_rlvr.jsonl`, `eval_heldout.jsonl`),
   statistics & leak reports, and static `.bltshard` v1 files (optionally repacked with
   the 30M `ByteEntropyModel`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from blt_rust_ts.bytes import PAD_BYTE
from blt_rust_ts.patcher import heuristic_byte_entropies
from blt_rust_ts.repack import repack_sequence_from_entropies, write_bltshard
from blt_rust_ts.repair.protocol import RepairTask, save_repair_tasks
from blt_rust_ts.repair.rust_corpus import (
    RUST_EVAL_CLUSTERS,
    RUST_TRAIN_CLUSTERS,
    CodeCluster,
    MutationSpec,
)
from blt_rust_ts.repair.ts_corpus import TS_EVAL_CLUSTERS, TS_TRAIN_CLUSTERS
from blt_rust_ts.repair.verifier import (
    compile_single_snippet,
    run_behavioral_test,
    verify_repair_candidate,
)

_DECL_SYMBOL_RE = re.compile(
    r"\b(?:pub\s+(?:fn|struct|enum|trait)|export\s+(?:function|interface|type|class))\s+([A-Za-z_][A-Za-z0-9_]*)"
)


def _apply_word_renames(text: str, mapping: dict[str, str]) -> str:
    """Apply whole-identifier renames deterministically (longest keys first)."""
    out = text
    for old in sorted(mapping.keys(), key=len, reverse=True):
        new = mapping[old]
        out = re.sub(rf"\b{re.escape(old)}\b", new, out)
    return out


def _expand_cluster_variants(cluster: CodeCluster) -> list[tuple[str, str, str, tuple[str, ...], str, tuple[MutationSpec, ...]]]:
    """Expand a cluster into `(variant_tag, file_path, clean_code, required_decls, test_snippet, mutations)`."""
    variants: list[tuple[str, str, str, tuple[str, ...], str, tuple[MutationSpec, ...]]] = [
        (
            "base",
            cluster.file_path,
            cluster.clean_code,
            cluster.required_declarations,
            cluster.test_snippet,
            cluster.mutations,
        )
    ]
    if cluster.split != "train":
        return variants

    ext = Path(cluster.file_path).suffix
    parent = Path(cluster.file_path).parent.as_posix()
    for tag, rename_map in cluster.train_renames:
        v_path = f"{parent}/{tag}{ext}"
        v_clean = _apply_word_renames(cluster.clean_code, rename_map)
        v_decls = tuple(_apply_word_renames(d, rename_map) for d in cluster.required_declarations)
        v_test = _apply_word_renames(cluster.test_snippet, rename_map)
        v_muts = tuple(
            MutationSpec(
                bug_category=m.bug_category,
                replacements=tuple(
                    (_apply_word_renames(src, rename_map), _apply_word_renames(dst, rename_map))
                    for src, dst in m.replacements
                ),
                require_zero_warnings=m.require_zero_warnings,
            )
            for m in cluster.mutations
        )
        variants.append((tag, v_path, v_clean, v_decls, v_test, v_muts))

    # Add deterministic style/formatting variants (doc comments / helper spacing) on Train only
    # to broaden byte-level diversity without leaving the cluster boundary.
    doc_prefix = "// Verified repair module.\n"
    for idx, (tag, v_path, v_clean, v_decls, v_test, v_muts) in enumerate(list(variants)):
        if idx >= 2:
            break
        stem = Path(v_path).stem
        v2_path = f"{parent}/mod_{stem}{ext}"
        variants.append((f"{tag}_doc", v2_path, doc_prefix + v_clean, v_decls, v_test, v_muts))

    return variants


def _apply_mutation(clean_code: str, spec: MutationSpec) -> str | None:
    mutated = clean_code
    for src, dst in spec.replacements:
        if not src or src not in mutated:
            return None
        mutated = mutated.replace(src, dst, 1)
    if mutated == clean_code:
        return None
    return mutated


def _synthesize_single_cluster(
    cluster: CodeCluster,
    *,
    max_sample_bytes: int = 1020,
    verify_tests: bool = True,
) -> tuple[list[RepairTask], list[str]]:
    """Synthesize and compiler-verify all tasks for one cluster."""
    tasks: list[RepairTask] = []
    warnings: list[str] = []

    variants = _expand_cluster_variants(cluster)
    for var_tag, file_path, clean_code, req_decls, test_snippet, muts in variants:
        # 1. Verify clean reference compiles with 0 errors & 0 warnings and passes tests.
        ok_clean, diags_clean, diag_clean_text, _ = compile_single_snippet(
            cluster.language,
            clean_code,
            file_path,
            deny_warnings=True,
        )
        if not ok_clean:
            warnings.append(
                f"[CLEAN_FAIL] {cluster.cluster_id}:{var_tag} ({file_path}): {diag_clean_text.strip()}"
            )
            continue
        if verify_tests and test_snippet.strip():
            t_ok, t_err = run_behavioral_test(
                cluster.language,
                clean_code,
                test_snippet,
                file_path,
            )
            if not t_ok:
                warnings.append(f"[TEST_FAIL] {cluster.cluster_id}:{var_tag}: {t_err}")
                continue

        # 2. Apply each bug mutation and harvest real compiler diagnostics.
        for m_idx, spec in enumerate(muts):
            buggy_code = _apply_mutation(clean_code, spec)
            if buggy_code is None:
                warnings.append(
                    f"[MUT_NO_MATCH] {cluster.cluster_id}:{var_tag}#{m_idx} ({spec.bug_category})"
                )
                continue

            buggy_ok, buggy_diags, buggy_diag_text, _ = compile_single_snippet(
                cluster.language,
                buggy_code,
                file_path,
                deny_warnings=spec.require_zero_warnings,
            )
            if buggy_ok:
                warnings.append(
                    f"[MUT_COMPILED] {cluster.cluster_id}:{var_tag}#{m_idx} ({spec.bug_category}) unexpectedly compiled!"
                )
                continue

            err_count = sum(1 for d in buggy_diags if d.severity == "error")
            if err_count == 0:
                err_count = 1

            task_id = f"{cluster.cluster_id}__{var_tag}__m{m_idx:02d}_{spec.bug_category}"
            task = RepairTask(
                task_id=task_id,
                split=cluster.split,
                language=cluster.language,
                cluster_id=cluster.cluster_id,
                file_path=file_path,
                bug_category=spec.bug_category,
                buggy_code=buggy_code,
                fixed_code=clean_code,
                compiler_diag=buggy_diag_text,
                required_declarations=req_decls,
                test_snippet=test_snippet,
                require_zero_warnings=spec.require_zero_warnings,
                buggy_error_count=err_count,
                metadata={"variant": var_tag, "mutation_index": m_idx},
            )

            sample_len = len(task.sample_bytes(add_bos_eos=True))
            if sample_len > max_sample_bytes:
                warnings.append(
                    f"[TOO_LONG] {task_id}: {sample_len}B > {max_sample_bytes}B"
                )
                continue

            # Sanity-verify that the reference fix passes anti-cheat + compiler + tests.
            ref_ver = verify_repair_candidate(task, clean_code, run_tests=verify_tests)
            if not ref_ver.passed or ref_ver.is_cheat:
                warnings.append(
                    f"[REF_VERIFY_FAIL] {task_id}: passed={ref_ver.passed} cheat={ref_ver.cheat_reasons} diag={ref_ver.normalized_diag.strip()}"
                )
                continue

            tasks.append(task)

    return tasks, warnings


def _norm_code_hash(code: str) -> str:
    norm = re.sub(r"\s+", " ", code).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _extract_symbols(code: str) -> set[str]:
    return set(_DECL_SYMBOL_RE.findall(code))


def verify_zero_leak(
    train_tasks: Sequence[RepairTask],
    eval_tasks: Sequence[RepairTask],
) -> dict[str, Any]:
    """Audit strict separation between Train and Held-out Eval splits (0-leak guarantee)."""
    train_clusters = {t.cluster_id for t in train_tasks}
    eval_clusters = {t.cluster_id for t in eval_tasks}
    cluster_overlap = sorted(train_clusters & eval_clusters)

    train_paths = {t.file_path for t in train_tasks}
    eval_paths = {t.file_path for t in eval_tasks}
    path_overlap = sorted(train_paths & eval_paths)

    train_fixed_hashes = {_norm_code_hash(t.fixed_code) for t in train_tasks}
    eval_fixed_hashes = {_norm_code_hash(t.fixed_code) for t in eval_tasks}
    fixed_hash_overlap = sorted(train_fixed_hashes & eval_fixed_hashes)

    train_buggy_hashes = {_norm_code_hash(t.buggy_code) for t in train_tasks}
    eval_buggy_hashes = {_norm_code_hash(t.buggy_code) for t in eval_tasks}
    buggy_hash_overlap = sorted(train_buggy_hashes & eval_buggy_hashes)

    train_symbols: set[str] = set()
    for t in train_tasks:
        train_symbols.update(_extract_symbols(t.fixed_code))
    eval_symbols: set[str] = set()
    for t in eval_tasks:
        eval_symbols.update(_extract_symbols(t.fixed_code))
    symbol_overlap = sorted(train_symbols & eval_symbols)

    passed = (
        len(cluster_overlap) == 0
        and len(path_overlap) == 0
        and len(fixed_hash_overlap) == 0
        and len(buggy_hash_overlap) == 0
        and len(symbol_overlap) == 0
    )
    return {
        "zero_leak_passed": passed,
        "train_count": len(train_tasks),
        "eval_count": len(eval_tasks),
        "train_clusters": len(train_clusters),
        "eval_clusters": len(eval_clusters),
        "cluster_overlap": cluster_overlap,
        "file_path_overlap": path_overlap,
        "fixed_code_hash_overlap": fixed_hash_overlap,
        "buggy_code_hash_overlap": buggy_hash_overlap,
        "exported_symbol_overlap": symbol_overlap,
    }


def pack_tasks_to_bltshard(
    tasks: Sequence[RepairTask],
    output_dir: str | Path,
    *,
    seq_len: int = 1024,
    max_patches: int = 256,
    max_patch_len: int = 16,
    tau: float = 2.6,
    delta_tau: float = 1.5,
    seed: int = 42,
    shuffle: bool = True,
    shard_name: str = "shard_00000.bltshard",
) -> dict[str, Any]:
    """Pack repair tasks into a `.bltshard` v1 file (1 task per row, 0 truncation).

    Uses heuristic entropies initially; call `repack_bltshard_dir` with the 30M
    `ByteEntropyModel` (`tau=2.6, delta_tau=1.5`) to produce final entropy-packed shards.
    """
    if not tasks:
        raise ValueError("Cannot pack empty task list")

    order = list(range(len(tasks)))
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(order)

    n = len(order)
    byte_arr = np.full((n, seq_len), PAD_BYTE, dtype=np.uint8)
    patch_arr = np.zeros((n, seq_len), dtype=np.dtype("<u2"))
    mask_arr = np.zeros((n, max_patches), dtype=np.uint8)

    total_valid_bytes = 0
    total_patches = 0
    truncated_rows = 0
    max_sample_len = 0

    for row_i, task_idx in enumerate(order):
        raw = tasks[task_idx].sample_bytes(add_bos_eos=True)
        max_sample_len = max(max_sample_len, len(raw))
        u8 = np.full(seq_len, PAD_BYTE, dtype=np.uint8)
        copy_n = min(len(raw), seq_len)
        u8[:copy_n] = np.frombuffer(raw[:copy_n], dtype=np.uint8)
        ent = np.zeros(seq_len, dtype=np.float32)
        ent[:copy_n] = heuristic_byte_entropies(u8[:copy_n])

        b_out, p_out, m_out, valid_n, num_p, _, trunc = repack_sequence_from_entropies(
            u8,
            ent,
            max_patches=max_patches,
            max_patch_len=max_patch_len,
            tau=tau,
            delta_tau=delta_tau,
        )
        byte_arr[row_i] = b_out
        patch_arr[row_i] = p_out
        mask_arr[row_i] = m_out
        total_valid_bytes += valid_n
        total_patches += num_p
        if trunc or len(raw) > seq_len:
            truncated_rows += 1

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_path = write_bltshard(
        out_dir / shard_name,
        byte_arr,
        patch_arr,
        mask_arr,
        max_patch_len=max_patch_len,
    )
    meta = {
        "num_samples": n,
        "seq_len": seq_len,
        "max_patches": max_patches,
        "max_patch_len": max_patch_len,
        "tau": tau,
        "delta_tau": delta_tau,
        "total_valid_bytes": total_valid_bytes,
        "total_patches": total_patches,
        "mean_patch_len": round(total_valid_bytes / max(total_patches, 1), 3),
        "max_sample_bytes": max_sample_len,
        "truncated_rows": truncated_rows,
    }
    manifest = {"shards": [shard_path.name], "metadata": meta}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return meta


def build_repair_dataset(
    output_dir: str | Path,
    *,
    seq_len: int = 1024,
    max_patches: int = 256,
    max_workers: int = 6,
    verify_tests: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Synthesize, compiler-verify, leak-check, and pack the full Phase 2 repair dataset."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    all_clusters: list[CodeCluster] = [
        *RUST_TRAIN_CLUSTERS,
        *TS_TRAIN_CLUSTERS,
        *RUST_EVAL_CLUSTERS,
        *TS_EVAL_CLUSTERS,
    ]

    train_tasks: list[RepairTask] = []
    eval_tasks: list[RepairTask] = []
    all_warnings: list[str] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = [
            pool.submit(
                _synthesize_single_cluster,
                c,
                max_sample_bytes=seq_len - 4,
                verify_tests=verify_tests,
            )
            for c in all_clusters
        ]
        for c, fut in zip(all_clusters, futs):
            tasks, warns = fut.result()
            all_warnings.extend(warns)
            if c.split == "train":
                train_tasks.extend(tasks)
            else:
                eval_tasks.extend(tasks)

    # Deterministic ordering before saving.
    train_tasks.sort(key=lambda t: t.task_id)
    eval_tasks.sort(key=lambda t: t.task_id)

    leak_report = verify_zero_leak(train_tasks, eval_tasks)
    if not leak_report["zero_leak_passed"]:
        raise RuntimeError(f"Zero-leak audit FAILED: {json.dumps(leak_report, indent=2)}")

    # Save JSONL datasets (RLVR uses all base + renamed train tasks, balanced across languages).
    save_repair_tasks(train_tasks, out_root / "train_repair.jsonl")
    save_repair_tasks(train_tasks, out_root / "train_rlvr.jsonl")
    save_repair_tasks(eval_tasks, out_root / "eval_heldout.jsonl")

    # Pack raw heuristic `.bltshard` files (ready for 30M entropy repacking).
    raw_shards_dir = out_root / "shards_raw"
    train_pack_meta = pack_tasks_to_bltshard(
        train_tasks,
        raw_shards_dir / "train",
        seq_len=seq_len,
        max_patches=max_patches,
        seed=seed,
        shuffle=True,
    )
    eval_pack_meta = pack_tasks_to_bltshard(
        eval_tasks,
        raw_shards_dir / "val",
        seq_len=seq_len,
        max_patches=max_patches,
        seed=seed + 1,
        shuffle=False,
    )

    def _split_stats(items: Sequence[RepairTask]) -> dict[str, Any]:
        by_lang = Counter(t.language for t in items)
        by_cat = Counter(f"{t.language}:{t.bug_category}" for t in items)
        prompt_lens = [len(t.prompt_bytes()) for t in items]
        sample_lens = [len(t.sample_bytes()) for t in items]
        return {
            "total": len(items),
            "by_language": dict(sorted(by_lang.items())),
            "by_category": dict(sorted(by_cat.items())),
            "prompt_bytes_max": max(prompt_lens) if prompt_lens else 0,
            "sample_bytes_mean": round(sum(sample_lens) / max(len(sample_lens), 1), 1),
            "sample_bytes_max": max(sample_lens) if sample_lens else 0,
        }

    stats = {
        "output_dir": str(out_root),
        "train": _split_stats(train_tasks),
        "eval_heldout": _split_stats(eval_tasks),
        "leak_check": leak_report,
        "shards_raw": {"train": train_pack_meta, "val": eval_pack_meta},
        "warnings_count": len(all_warnings),
        "warnings": all_warnings,
    }
    (out_root / "leak_check_report.json").write_text(
        json.dumps(leak_report, indent=2), encoding="utf-8"
    )
    (out_root / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    return stats


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Build compiler-verified Rust+TS code-repair dataset and raw .bltshard files."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="F:/blt-rust-ts-data/phase2_repair_150m/dataset",
        help="Output directory under F:/blt-rust-ts-data.",
    )
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--max-patches", type=int, default=256)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args(argv)

    stats = build_repair_dataset(
        args.output_dir,
        seq_len=args.seq_len,
        max_patches=args.max_patches,
        max_workers=args.max_workers,
        verify_tests=not args.skip_tests,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2), flush=True)
    return stats


if __name__ == "__main__":
    main()
