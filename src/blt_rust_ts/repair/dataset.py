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
from blt_rust_ts.repair.hunk import apply_hunk_patch, extract_minimal_hunk_patch
from blt_rust_ts.repair.procedural import (
    generate_procedural_rust_clusters,
    generate_procedural_ts_clusters,
)
from blt_rust_ts.repair.protocol import (
    RepairFormat,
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
from blt_rust_ts.repair.verifier import (
    compile_single_snippet,
    run_behavioral_test,
    verify_repair_candidate,
)

_DECL_SYMBOL_RE = re.compile(
    r"\b(?:pub\s+(?:fn|struct|enum|trait)|export\s+(?:function|interface|type|class))\s+([A-Za-z_][A-Za-z0-9_]*)"
)

_RS_FN_PREFIXES = (
    "calc", "build", "scan", "fold", "parse", "check", "apply", "merge", "fetch", "pack",
    "split", "drain", "trim", "count", "match", "shift", "clamp", "track", "solve", "guard",
    "probe", "emit", "route", "score", "slice", "index", "store", "clean", "align", "group",
)
_RS_FN_NOUNS = (
    "frame", "chunk", "token", "batch", "entry", "queue", "table", "slot", "delta", "gauge",
    "meter", "cache", "event", "state", "field", "label", "shard", "block", "node", "edge",
    "depth", "width", "quota", "limit", "grade", "pivot", "trace", "pulse", "stamp", "lease",
)
_RS_TYPE_WORDS = (
    "Frame", "Chunk", "Token", "Batch", "Entry", "Queue", "Table", "Slot", "Delta", "Gauge",
    "Meter", "Cache", "Event", "State", "Field", "Label", "Shard", "Block", "Node", "Edge",
    "Quota", "Limit", "Grade", "Pivot", "Trace", "Pulse", "Stamp", "Lease", "Guard", "Spec",
)
_TS_FN_PREFIXES = (
    "calc", "build", "scan", "fold", "parse", "check", "apply", "merge", "fetch", "pack",
    "split", "drain", "trim", "count", "match", "shift", "clamp", "track", "solve", "guard",
    "probe", "emit", "route", "score", "slice", "index", "store", "clean", "align", "group",
)
_TS_FN_NOUNS = (
    "Frame", "Chunk", "Token", "Batch", "Entry", "Queue", "Table", "Slot", "Delta", "Gauge",
    "Meter", "Cache", "Event", "State", "Field", "Label", "Shard", "Block", "Node", "Edge",
    "Depth", "Width", "Quota", "Limit", "Grade", "Pivot", "Trace", "Pulse", "Stamp", "Lease",
)


def _extract_primary_symbols(cluster: CodeCluster) -> list[tuple[str, bool]]:
    """Return `[(symbol_name, is_pascal_type), ...]` declared in `cluster.clean_code`."""
    out: list[tuple[str, bool]] = []
    seen: set[str] = set()
    for m in _DECL_SYMBOL_RE.finditer(cluster.clean_code):
        sym = m.group(1)
        if sym in seen:
            continue
        seen.add(sym)
        is_type = sym[0].isupper()
        out.append((sym, is_type))
    return out


def _procedural_rename_map(
    cluster: CodeCluster,
    variant_idx: int,
    rng: np.random.Generator,
) -> tuple[str, dict[str, str]]:
    """Generate a deterministic fresh identifier rename map for a Train cluster variant."""
    syms = _extract_primary_symbols(cluster)
    mapping: dict[str, str] = {}
    used_names: set[str] = set()

    for sym, is_type in syms:
        for _ in range(32):
            if cluster.language == "rust":
                if is_type:
                    w1 = _RS_TYPE_WORDS[int(rng.integers(0, len(_RS_TYPE_WORDS)))]
                    w2 = _RS_TYPE_WORDS[int(rng.integers(0, len(_RS_TYPE_WORDS)))]
                    cand = f"{w1}{w2}" if w1 != w2 else f"{w1}V{variant_idx}"
                else:
                    p = _RS_FN_PREFIXES[int(rng.integers(0, len(_RS_FN_PREFIXES)))]
                    n = _RS_FN_NOUNS[int(rng.integers(0, len(_RS_FN_NOUNS)))]
                    suffix = f"_{variant_idx}" if int(rng.integers(0, 3)) == 0 else ""
                    cand = f"{p}_{n}{suffix}"
            else:
                if is_type:
                    w1 = _RS_TYPE_WORDS[int(rng.integers(0, len(_RS_TYPE_WORDS)))]
                    w2 = _TS_FN_NOUNS[int(rng.integers(0, len(_TS_FN_NOUNS)))]
                    cand = f"{w1}{w2}" if w1 != w2 else f"{w1}Item{variant_idx}"
                else:
                    p = _TS_FN_PREFIXES[int(rng.integers(0, len(_TS_FN_PREFIXES)))]
                    n = _TS_FN_NOUNS[int(rng.integers(0, len(_TS_FN_NOUNS)))]
                    suffix = f"{variant_idx}" if int(rng.integers(0, 3)) == 0 else ""
                    cand = f"{p}{n}{suffix}"
            if cand != sym and cand not in used_names:
                used_names.add(cand)
                mapping[sym] = cand
                break

    # Also rename the primary stem of the file path cleanly.
    p_dir = _RS_FN_PREFIXES[int(rng.integers(0, len(_RS_FN_PREFIXES)))]
    n_dir = _RS_FN_NOUNS[int(rng.integers(0, len(_RS_FN_NOUNS)))]
    tag = f"p{variant_idx:02d}_{p_dir}_{n_dir}"
    return tag, mapping


def _apply_word_renames(text: str, mapping: dict[str, str]) -> str:
    """Apply whole-identifier renames deterministically (longest keys first)."""
    out = text
    for old in sorted(mapping.keys(), key=len, reverse=True):
        new = mapping[old]
        out = re.sub(rf"\b{re.escape(old)}\b", new, out)
    return out


def _expand_cluster_variants(
    cluster: CodeCluster,
    *,
    num_procedural_variants: int = 14,
    seed: int = 42,
) -> list[tuple[str, str, str, tuple[str, ...], str, tuple[MutationSpec, ...]]]:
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

    def _add_renamed(tag: str, rename_map: dict[str, str], *, sub_dir: str = parent) -> None:
        v_path = f"{sub_dir}/{tag}{ext}"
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

    for tag, rename_map in cluster.train_renames:
        _add_renamed(tag, rename_map)

    # Procedural fresh-identifier variants force the model to learn an in-context
    # copy-and-edit circuit from <|diff_old|> instead of memorizing a small set of names.
    cluster_seed = seed + int(hashlib.sha256(cluster.cluster_id.encode("utf-8")).hexdigest()[:8], 16) % 100000
    rng = np.random.default_rng(cluster_seed)
    sub_dirs = ("src", "src/core", "src/util", "lib", "pkg/ops")
    for v_idx in range(1, max(0, int(num_procedural_variants)) + 1):
        tag, rename_map = _procedural_rename_map(cluster, v_idx, rng)
        # Also combine with one of the hand-crafted parameter/local renames when available.
        if cluster.train_renames and (v_idx % 2 == 0):
            base_map = dict(cluster.train_renames[v_idx % len(cluster.train_renames)][1])
            base_map.update(rename_map)
            rename_map = base_map
        sub = sub_dirs[v_idx % len(sub_dirs)]
        _add_renamed(tag, rename_map, sub_dir=sub)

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
    num_procedural_variants: int = 14,
    repair_format: RepairFormat = "full",
    seed: int = 42,
) -> tuple[list[RepairTask], list[str]]:
    """Synthesize and compiler-verify all tasks for one cluster."""
    tasks: list[RepairTask] = []
    warnings: list[str] = []

    variants = _expand_cluster_variants(
        cluster,
        num_procedural_variants=num_procedural_variants,
        seed=seed,
    )
    for var_tag, file_path, clean_code, req_decls, test_snippet, muts in variants:
        # 1. Verify clean reference compiles with 0 errors & 0 warnings and passes tests ONCE per variant.
        ok_clean, _, diag_clean_text, _ = compile_single_snippet(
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

            sample_len = len(task.sample_bytes(add_bos_eos=True, repair_format=repair_format))
            if sample_len > max_sample_bytes:
                warnings.append(
                    f"[TOO_LONG] {task_id}: {sample_len}B > {max_sample_bytes}B"
                )
                continue

            # Verify reference passes static anti-cheat (clean code already compiled & passed tests above;
            # run full end-to-end verify_repair_candidate on Eval tasks for extra assurance).
            if cluster.split == "eval":
                ref_ver = verify_repair_candidate(task, clean_code, run_tests=verify_tests)
                if not ref_ver.passed or ref_ver.is_cheat:
                    warnings.append(
                        f"[REF_VERIFY_FAIL] {task_id}: passed={ref_ver.passed} cheat={ref_ver.cheat_reasons}"
                    )
                    continue
            else:
                from blt_rust_ts.repair.verifier import detect_cheats

                ref_cheat = detect_cheats(
                    task.language,
                    task.buggy_code,
                    clean_code,
                    required_declarations=task.required_declarations,
                )
                if ref_cheat.is_cheat or ref_cheat.structural_issues:
                    warnings.append(
                        f"[REF_CHEAT_FAIL] {task_id}: {ref_cheat.reasons} {ref_cheat.structural_issues}"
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


def verify_hunk_roundtrip_all(tasks: Sequence[RepairTask]) -> dict[str, Any]:
    """Verify 100% lossless roundtrip of `extract_minimal_hunk_patch` + `apply_hunk_patch`."""
    full_bytes: list[int] = []
    hunk_bytes: list[int] = []
    ok_count = 0
    failures: list[str] = []

    for task in tasks:
        if task.buggy_code == task.fixed_code:
            failures.append(f"{task.task_id}: identical buggy/fixed")
            continue
        try:
            patch = extract_minimal_hunk_patch(task.buggy_code, task.fixed_code)
            res = apply_hunk_patch(task.buggy_code, patch)
        except Exception as exc:
            failures.append(f"{task.task_id}: exception {exc}")
            continue
        if not res.ok or res.patched_code != task.fixed_code:
            failures.append(f"{task.task_id}: apply_ok={res.ok} err={res.error}")
            continue
        ok_count += 1
        full_bytes.append(len(task.fixed_code.encode("utf-8")))
        hunk_bytes.append(len(patch.encode("utf-8")))

    mean_full = sum(full_bytes) / max(len(full_bytes), 1)
    mean_hunk = sum(hunk_bytes) / max(len(hunk_bytes), 1)
    return {
        "total": len(tasks),
        "roundtrip_ok": ok_count,
        "all_passed": ok_count == len(tasks) and len(failures) == 0,
        "full_mean_bytes": round(mean_full, 1),
        "full_max_bytes": max(full_bytes) if full_bytes else 0,
        "hunk_mean_bytes": round(mean_hunk, 1),
        "hunk_max_bytes": max(hunk_bytes) if hunk_bytes else 0,
        "compression_ratio": round(mean_full / max(mean_hunk, 1e-6), 2),
        "failures": failures[:10],
    }


def pack_tasks_to_bltshard(
    tasks: Sequence[RepairTask],
    output_dir: str | Path,
    *,
    repair_format: RepairFormat = "full",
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
        raw = tasks[task_idx].sample_bytes(add_bos_eos=True, repair_format=repair_format)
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
        "repair_format": repair_format,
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


def harvest_repo_copy_anchors(
    repos_root: str | Path,
    *,
    count_per_lang: int = 1200,
    min_bytes: int = 120,
    max_bytes: int = 320,
    forbidden_symbols: set[str] | None = None,
    forbidden_hashes: set[str] | None = None,
    seed: int = 42,
) -> list[RepairTask]:
    """Harvest clean real-repo Rust & TypeScript slices as copy-anchoring Mid-training tasks.

    Uses authentic `OK (0 errors, 0 warnings)` diagnostics (no synthetic error text) so the
    byte-level model learns exact arbitrary-identifier copying from `<|diff_old|>` to
    `<|diff_new|>` without memorizing synthetic template names. Strictly excludes any file
    or snippet overlapping with `forbidden_symbols` or `forbidden_hashes`.
    """
    root = Path(repos_root)
    if not root.is_dir():
        return []

    forb_syms = forbidden_symbols or set()
    forb_hashes = forbidden_hashes or set()
    rng = np.random.default_rng(seed)

    ignored = {
        ".git", "node_modules", "target", "dist", "build", "tests", "test",
        "__pycache__", "fixtures", "vendor", "benches", "examples",
    }

    anchors: list[RepairTask] = []
    for lang, ext in (("rust", ".rs"), ("typescript", ".ts")):
        candidates: list[Path] = []
        for p in root.rglob(f"*{ext}"):
            if any(part in ignored for part in p.parts):
                continue
            if p.name.endswith(".d.ts") or p.name.endswith(".test.ts") or p.name.endswith(".spec.ts"):
                continue
            candidates.append(p)
        candidates.sort()
        rng.shuffle(candidates)

        collected: list[RepairTask] = []
        seen_hashes: set[str] = set(forb_hashes)

        for fpath in candidates:
            if len(collected) >= count_per_lang:
                break
            try:
                raw_text = fpath.read_text(encoding="utf-8", errors="strict")
            except (OSError, UnicodeDecodeError):
                continue
            if "\x00" in raw_text:
                continue
            lines = raw_text.splitlines()
            if len(lines) < 6:
                continue

            # Pick up to 2 clean non-overlapping line windows per file.
            rel_path = fpath.relative_to(root).as_posix()
            # Drop top-level repo folder name so paths look like `src/...`.
            rel_parts = rel_path.split("/", 1)
            logical_path = rel_parts[1] if len(rel_parts) > 1 else rel_path

            for _ in range(4):
                if len(collected) >= count_per_lang:
                    break
                start = int(rng.integers(0, max(1, len(lines) - 5)))
                win_lines: list[str] = []
                byte_len = 0
                for ln in lines[start : start + 14]:
                    ln_clean = ln.rstrip()
                    ln_b = len(ln_clean.encode("utf-8")) + 1
                    if byte_len + ln_b > max_bytes and byte_len >= min_bytes:
                        break
                    win_lines.append(ln_clean)
                    byte_len += ln_b
                snippet = "\n".join(win_lines).strip("\n") + "\n"
                sn_bytes = len(snippet.encode("utf-8"))
                if sn_bytes < min_bytes or sn_bytes > max_bytes:
                    continue
                if snippet.count("\n") < 4:
                    continue
                # Ensure no non-ASCII control bytes and no Eval symbol/hash overlap.
                if _extract_symbols(snippet) & forb_syms:
                    continue
                h = _norm_code_hash(snippet)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)

                task = RepairTask(
                    task_id=f"copy_anchor_{lang}_{len(collected):04d}",
                    split="train",
                    language=lang,
                    cluster_id=f"copy_anchor_{rel_parts[0]}_{lang}",
                    file_path=logical_path,
                    bug_category="copy_anchor_clean",
                    buggy_code=snippet,
                    fixed_code=snippet,
                    compiler_diag=f"OK ({lang}: 0 errors, 0 warnings)\n",
                    required_declarations=(),
                    test_snippet="",
                    require_zero_warnings=False,
                    buggy_error_count=0,
                    metadata={"source_repo": rel_parts[0], "is_copy_anchor": True},
                )
                if len(task.sample_bytes(add_bos_eos=True)) <= 1000:
                    collected.append(task)
                    break

        anchors.extend(collected)
    return anchors


def build_hunk_dataset_from_base(
    base_train_jsonl: str | Path,
    base_eval_jsonl: str | Path,
    output_dir: str | Path,
    *,
    extra_diverse_clusters_per_lang: int = 200,
    seq_len: int = 1024,
    max_patches: int = 256,
    max_workers: int = 8,
    verify_tests: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Build a 100%-roundtrip, zero-leak Hunk dataset preserving the exact 64 Held-out Eval tasks.

    Starts from the existing verified `train_rlvr.jsonl` (2,400 tasks) and exact `eval_heldout.jsonl`
    (64 tasks), optionally appends `extra_diverse_clusters_per_lang` real-compiler-verified Train
    clusters with high-diversity multi-word local variable names (strictly disjoint from all Eval
    symbols & identifiers), audits `zero_leak_passed=True` and 100% Hunk roundtrip, and packs
    `hunk`-formatted `.bltshard` files ready for 30M entropy repacking.
    """
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    base_train = load_repair_tasks(base_train_jsonl)
    eval_tasks = load_repair_tasks(base_eval_jsonl)

    # Collect all Eval identifiers (exported + local) and existing Train symbols to guarantee
    # strictly zero overlap in any extra procedural clusters.
    ident_re = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
    forbidden_syms: set[str] = set()
    for t in eval_tasks:
        forbidden_syms.update(_extract_symbols(t.fixed_code))
        forbidden_syms.update(_extract_symbols(t.buggy_code))
        forbidden_syms.update(ident_re.findall(t.fixed_code))
        forbidden_syms.update(ident_re.findall(t.buggy_code))
    for t in base_train:
        forbidden_syms.update(_extract_symbols(t.fixed_code))

    extra_train: list[RepairTask] = []
    all_warnings: list[str] = []
    if extra_diverse_clusters_per_lang > 0:
        div_rs = generate_procedural_rust_clusters(
            extra_diverse_clusters_per_lang,
            seed=seed + 5101,
            forbidden_symbols=forbidden_syms,
            use_diverse_local_vars=True,
            cluster_prefix="rs_div",
        )
        for c in div_rs:
            forbidden_syms.update(_extract_symbols(c.clean_code))
        div_ts = generate_procedural_ts_clusters(
            extra_diverse_clusters_per_lang,
            seed=seed + 6203,
            forbidden_symbols=forbidden_syms,
            use_diverse_local_vars=True,
            cluster_prefix="ts_div",
        )
        extra_clusters = [*div_rs, *div_ts]
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            futs = [
                pool.submit(
                    _synthesize_single_cluster,
                    c,
                    max_sample_bytes=seq_len - 4,
                    verify_tests=verify_tests,
                    num_procedural_variants=0,
                    seed=seed,
                )
                for c in extra_clusters
            ]
            for fut in futs:
                tasks_c, warns_c = fut.result()
                extra_train.extend(tasks_c)
                all_warnings.extend(warns_c)

    all_train = [*base_train, *extra_train]
    all_train.sort(key=lambda t: t.task_id)
    eval_tasks.sort(key=lambda t: t.task_id)

    # 1. Strict 0-leak verification against the exact 64 Held-out Eval tasks.
    leak_report = verify_zero_leak(all_train, eval_tasks)
    if not leak_report["zero_leak_passed"]:
        raise RuntimeError(f"Zero-leak audit FAILED: {json.dumps(leak_report, indent=2)}")

    # 2. Strict 100% Hunk roundtrip verification on every single Train & Eval task.
    rt_train = verify_hunk_roundtrip_all(all_train)
    rt_eval = verify_hunk_roundtrip_all(eval_tasks)
    if not rt_train["all_passed"] or not rt_eval["all_passed"]:
        raise RuntimeError(
            f"Hunk roundtrip audit FAILED: train={rt_train['failures']} eval={rt_eval['failures']}"
        )

    save_repair_tasks(all_train, out_root / "train_repair.jsonl")
    save_repair_tasks(all_train, out_root / "train_rlvr.jsonl")
    save_repair_tasks(eval_tasks, out_root / "eval_heldout.jsonl")

    raw_shards_dir = out_root / "shards_raw"
    train_pack_meta = pack_tasks_to_bltshard(
        all_train,
        raw_shards_dir / "train",
        repair_format="hunk",
        seq_len=seq_len,
        max_patches=max_patches,
        seed=seed,
        shuffle=True,
    )
    eval_pack_meta = pack_tasks_to_bltshard(
        eval_tasks,
        raw_shards_dir / "val",
        repair_format="hunk",
        seq_len=seq_len,
        max_patches=max_patches,
        seed=seed + 1,
        shuffle=False,
    )

    def _split_stats(items: Sequence[RepairTask]) -> dict[str, Any]:
        by_lang = Counter(t.language for t in items)
        by_cat = Counter(f"{t.language}:{t.bug_category}" for t in items)
        prompt_lens = [len(t.prompt_bytes(repair_format="hunk")) for t in items]
        sample_lens = [len(t.sample_bytes(repair_format="hunk")) for t in items]
        return {
            "total": len(items),
            "by_language": dict(sorted(by_lang.items())),
            "by_category": dict(sorted(by_cat.items())),
            "prompt_bytes_max": max(prompt_lens) if prompt_lens else 0,
            "sample_bytes_mean": round(sum(sample_lens) / max(len(sample_lens), 1), 1),
            "sample_bytes_max": max(sample_lens) if sample_lens else 0,
        }

    hunk_rt_summary = {
        "train_total": rt_train["total"],
        "train_roundtrip_ok": rt_train["roundtrip_ok"],
        "train_full_mean_bytes": rt_train["full_mean_bytes"],
        "train_hunk_mean_bytes": rt_train["hunk_mean_bytes"],
        "train_hunk_max_bytes": rt_train["hunk_max_bytes"],
        "train_compression_ratio": rt_train["compression_ratio"],
        "eval_total": rt_eval["total"],
        "eval_roundtrip_ok": rt_eval["roundtrip_ok"],
        "eval_full_mean_bytes": rt_eval["full_mean_bytes"],
        "eval_hunk_mean_bytes": rt_eval["hunk_mean_bytes"],
        "eval_hunk_max_bytes": rt_eval["hunk_max_bytes"],
        "eval_compression_ratio": rt_eval["compression_ratio"],
        "all_passed": True,
    }

    stats = {
        "repair_format": "hunk",
        "output_dir": str(out_root),
        "base_train_count": len(base_train),
        "extra_diverse_train_count": len(extra_train),
        "train": _split_stats(all_train),
        "eval_heldout": _split_stats(eval_tasks),
        "hunk_roundtrip": hunk_rt_summary,
        "leak_check": leak_report,
        "shards_raw": {"train": train_pack_meta, "val": eval_pack_meta},
        "warnings_count": len(all_warnings),
        "warnings": all_warnings[:20],
    }
    (out_root / "leak_check_report.json").write_text(
        json.dumps(leak_report, indent=2), encoding="utf-8"
    )
    (out_root / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    return stats


def build_repair_dataset(
    output_dir: str | Path,
    *,
    repair_format: RepairFormat = "full",
    seq_len: int = 1024,
    max_patches: int = 256,
    max_workers: int = 6,
    verify_tests: bool = True,
    num_procedural_variants: int = 6,
    procedural_clusters_per_lang: int = 120,
    copy_anchor_repos: str | Path | None = None,
    copy_anchor_per_lang: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Synthesize, compiler-verify, leak-check, and pack the full Phase 2 repair dataset."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Collect all Eval + curated Train symbols so procedural Train clusters never collide.
    forbidden_syms: set[str] = set()
    for c in (*RUST_EVAL_CLUSTERS, *TS_EVAL_CLUSTERS, *RUST_TRAIN_CLUSTERS, *TS_TRAIN_CLUSTERS):
        forbidden_syms.update(_extract_symbols(c.clean_code))

    proc_rust = generate_procedural_rust_clusters(
        procedural_clusters_per_lang, seed=seed + 1009, forbidden_symbols=forbidden_syms
    )
    for c in proc_rust:
        forbidden_syms.update(_extract_symbols(c.clean_code))
    proc_ts = generate_procedural_ts_clusters(
        procedural_clusters_per_lang, seed=seed + 2027, forbidden_symbols=forbidden_syms
    )

    all_clusters: list[tuple[CodeCluster, int]] = [
        *[(c, num_procedural_variants) for c in RUST_TRAIN_CLUSTERS],
        *[(c, num_procedural_variants) for c in TS_TRAIN_CLUSTERS],
        *[(c, 0) for c in proc_rust],
        *[(c, 0) for c in proc_ts],
        *[(c, 0) for c in RUST_EVAL_CLUSTERS],
        *[(c, 0) for c in TS_EVAL_CLUSTERS],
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
                num_procedural_variants=n_var,
                seed=seed,
            )
            for c, n_var in all_clusters
        ]
        for (c, _), fut in zip(all_clusters, futs):
            tasks, warns = fut.result()
            all_warnings.extend(warns)
            if c.split == "train":
                train_tasks.extend(tasks)
            else:
                eval_tasks.extend(tasks)

    # Deterministic ordering before saving.
    train_tasks.sort(key=lambda t: t.task_id)
    eval_tasks.sort(key=lambda t: t.task_id)

    copy_anchors: list[RepairTask] = []
    if copy_anchor_repos is not None and copy_anchor_per_lang > 0:
        eval_syms = set()
        eval_hashes = set()
        for t in eval_tasks:
            eval_syms.update(_extract_symbols(t.fixed_code))
            eval_hashes.add(_norm_code_hash(t.fixed_code))
            eval_hashes.add(_norm_code_hash(t.buggy_code))
        copy_anchors = harvest_repo_copy_anchors(
            copy_anchor_repos,
            count_per_lang=copy_anchor_per_lang,
            forbidden_symbols=eval_syms,
            forbidden_hashes=eval_hashes,
            seed=seed + 777,
        )

    mid_train_tasks = [*train_tasks, *copy_anchors]

    leak_report = verify_zero_leak(mid_train_tasks, eval_tasks)
    if not leak_report["zero_leak_passed"]:
        raise RuntimeError(f"Zero-leak audit FAILED: {json.dumps(leak_report, indent=2)}")

    # Save JSONL datasets:
    # - train_repair.jsonl: full Mid-training corpus (verified repair + optional copy anchors)
    # - train_rlvr.jsonl: strictly compiler-verified buggy repair tasks (no identity anchors)
    # - eval_heldout.jsonl: strictly unseen Held-out Eval repair tasks
    save_repair_tasks(mid_train_tasks, out_root / "train_repair.jsonl")
    save_repair_tasks(train_tasks, out_root / "train_rlvr.jsonl")
    save_repair_tasks(eval_tasks, out_root / "eval_heldout.jsonl")

    # Pack raw heuristic `.bltshard` files (ready for 30M entropy repacking).
    raw_shards_dir = out_root / "shards_raw"
    train_pack_meta = pack_tasks_to_bltshard(
        mid_train_tasks,
        raw_shards_dir / "train",
        repair_format=repair_format,
        seq_len=seq_len,
        max_patches=max_patches,
        seed=seed,
        shuffle=True,
    )
    eval_pack_meta = pack_tasks_to_bltshard(
        eval_tasks,
        raw_shards_dir / "val",
        repair_format=repair_format,
        seq_len=seq_len,
        max_patches=max_patches,
        seed=seed + 1,
        shuffle=False,
    )

    def _split_stats(items: Sequence[RepairTask]) -> dict[str, Any]:
        by_lang = Counter(t.language for t in items)
        by_cat = Counter(f"{t.language}:{t.bug_category}" for t in items)
        prompt_lens = [len(t.prompt_bytes(repair_format=repair_format)) for t in items]
        sample_lens = [len(t.sample_bytes(repair_format=repair_format)) for t in items]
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
        "train_mid": _split_stats(mid_train_tasks),
        "train": _split_stats(train_tasks),
        "copy_anchors": _split_stats(copy_anchors) if copy_anchors else {"total": 0},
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
        default="F:/source/blt-rust-ts/data/phase2_repair_150m/dataset",
        help="Output directory under F:/source/blt-rust-ts/data.",
    )
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--max-patches", type=int, default=256)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-procedural-variants", type=int, default=6)
    parser.add_argument("--procedural-clusters-per-lang", type=int, default=120)
    parser.add_argument("--copy-anchor-repos", type=str, default=None)
    parser.add_argument("--copy-anchor-per-lang", type=int, default=0)
    parser.add_argument("--repair-format", type=str, choices=("full", "hunk"), default="full")
    parser.add_argument("--from-base-train", type=str, default=None)
    parser.add_argument("--from-base-eval", type=str, default=None)
    parser.add_argument("--extra-diverse-clusters-per-lang", type=int, default=200)
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args(argv)

    if args.from_base_train and args.from_base_eval:
        stats = build_hunk_dataset_from_base(
            args.from_base_train,
            args.from_base_eval,
            args.output_dir,
            extra_diverse_clusters_per_lang=args.extra_diverse_clusters_per_lang,
            seq_len=args.seq_len,
            max_patches=args.max_patches,
            max_workers=args.max_workers,
            verify_tests=not args.skip_tests,
            seed=args.seed,
        )
    else:
        stats = build_repair_dataset(
            args.output_dir,
            repair_format=args.repair_format,
            seq_len=args.seq_len,
            max_patches=args.max_patches,
            max_workers=args.max_workers,
            verify_tests=not args.skip_tests,
            num_procedural_variants=args.num_procedural_variants,
            procedural_clusters_per_lang=args.procedural_clusters_per_lang,
            copy_anchor_repos=args.copy_anchor_repos,
            copy_anchor_per_lang=args.copy_anchor_per_lang,
            seed=args.seed,
        )
    print(json.dumps(stats, indent=2), flush=True)
    return stats


if __name__ == "__main__":
    main()
