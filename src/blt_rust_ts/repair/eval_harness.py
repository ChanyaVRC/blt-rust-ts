"""Held-out evaluation harness for Phase 2 code repair (Repair Val BPB + pass@1/pass@k).

Evaluates any 150M BLT checkpoint (`Base`, `Repair Mid-trained`, `RLVR`) under
identical conditions:
1. Repair Val BPB (overall + `<|diff_new|>..<|eos|>` completion-only BPB) on held-out shards.
2. Real compiler (`rustc` / `tsc --noEmit --strict`) + hidden behavioral test + anti-cheat
   `pass@1` (greedy) and `pass@k` (stochastic) metrics via `BatchedByteGenerator`.
3. Rich Markdown + JSON 3-stage comparison report generator.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from blt_rust_ts.bytes import PAD_BYTE
from blt_rust_ts.data_pipeline import create_shard_loader
from blt_rust_ts.eval.bpb import LN2
from blt_rust_ts.generate import BatchedByteGenerator
from blt_rust_ts.model.blt import compute_repair_completion_mask
from blt_rust_ts.model.config import EntropyModelConfig, TrainConfig
from blt_rust_ts.repair.protocol import RepairFormat, RepairTask, extract_repair_completion
from blt_rust_ts.repair.verifier import RepairVerification, verify_repair_batch
from blt_rust_ts.train import build_model


def evaluate_repair_bpb(
    cfg: TrainConfig,
    params_pure: dict[str, Any],
    val_shards: str | Path,
    *,
    batch_size: int | None = None,
    max_batches: int | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate exact next-byte BPB on both full sequence and `<|diff_new|>..<|eos|>` completion span."""
    eval_bs = cfg.batch_size if batch_size is None else int(batch_size)
    model = build_model(cfg)
    graphdef, _, rest_state = nnx.split(model, nnx.Param, ...)

    @jax.jit
    def _eval_batch(
        p_pure: dict[str, Any], batch: dict[str, jax.Array]
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        m = nnx.merge(graphdef, nnx.State(p_pure), rest_state)
        byte_ids = batch["byte_ids"]
        mtp_logits = m(
            byte_ids,
            batch["patch_ids"],
            batch["patch_mask"],
            patch_byte_indices=batch.get("patch_byte_indices"),
            patch_byte_mask=batch.get("patch_byte_mask"),
        )
        logits_next = mtp_logits[:, :-1, 0, :].astype(jnp.float32)
        targets = byte_ids[:, 1:].astype(jnp.int32)
        valid = (targets != PAD_BYTE) & (byte_ids[:, :-1] != PAD_BYTE)
        comp_mask = compute_repair_completion_mask(byte_ids)[:, 1:] & valid

        ce = optax.softmax_cross_entropy_with_integer_labels(logits_next, targets)
        valid_f = valid.astype(jnp.float32)
        comp_f = comp_mask.astype(jnp.float32)
        return (
            jnp.sum(ce * valid_f),
            jnp.sum(valid_f),
            jnp.sum(ce * comp_f),
            jnp.sum(comp_f),
        )

    loader = create_shard_loader(
        val_shards,
        eval_bs,
        shuffle=False,
        seed=cfg.seed,
        cache_dir=cache_dir,
    )
    total_nats = 0.0
    total_bytes = 0
    comp_nats = 0.0
    comp_bytes = 0
    num_batches = 0

    try:
        # Determine natural single-epoch batch count if max_batches is None.
        if max_batches is None:
            total_samples = 0
            if hasattr(loader, "shard_paths"):
                from blt_rust_ts.data_pipeline import BltShardReader

                for sp in loader.shard_paths:
                    with BltShardReader(sp, use_mmap=False, cache_dir=cache_dir) as r:
                        total_samples += r.num_samples
            target_batches = max(1, (total_samples + eval_bs - 1) // eval_bs) if total_samples > 0 else 8
        else:
            target_batches = int(max_batches)

        for _ in range(target_batches):
            batch = loader.next_batch().as_jax()
            bn, bb, cn, cb = _eval_batch(params_pure, batch)
            total_nats += float(bn)
            total_bytes += int(bb)
            comp_nats += float(cn)
            comp_bytes += int(cb)
            num_batches += 1
    finally:
        if hasattr(loader, "close"):
            loader.close()

    overall_nll = total_nats / max(total_bytes, 1)
    comp_nll = comp_nats / max(comp_bytes, 1)
    return {
        "overall_bpb": round(overall_nll / LN2, 5),
        "overall_nll": round(overall_nll, 5),
        "overall_bytes": total_bytes,
        "completion_bpb": round(comp_nll / LN2, 5),
        "completion_nll": round(comp_nll, 5),
        "completion_bytes": comp_bytes,
        "num_batches": num_batches,
    }


def _aggregate_task_metrics(
    tasks: Sequence[RepairTask],
    verifications_per_task: Sequence[list[RepairVerification]],
) -> dict[str, Any]:
    """Compute pass@1 (greedy), pass@k, compile rates, reward, cheat rate, and edit metrics."""
    n = len(tasks)
    if n == 0:
        return {"count": 0}

    pass1 = 0
    passk = 0
    apply1 = 0
    applyk = 0
    compile1 = 0
    compilek = 0
    exact1 = 0
    rewards_1: list[float] = []
    rewards_all: list[float] = []
    cheat_1 = 0
    cheat_all = 0
    total_samples = 0
    min_diff_pass: list[float] = []
    edit_dist_pass: list[float] = []
    min_diff_1: list[float] = []
    edit_dist_1: list[float] = []

    for vers in verifications_per_task:
        v0 = vers[0]
        if v0.passed:
            pass1 += 1
            min_diff_pass.append(v0.minimal_diff_score)
            edit_dist_pass.append(v0.edit_distance_ratio)
        if v0.patch_applied:
            apply1 += 1
        if v0.compile_ok:
            compile1 += 1
        if v0.exact_match_reference:
            exact1 += 1
        if v0.is_cheat:
            cheat_1 += 1
        rewards_1.append(v0.reward)
        min_diff_1.append(v0.minimal_diff_score)
        edit_dist_1.append(v0.edit_distance_ratio)

        if any(v.passed for v in vers):
            passk += 1
        if any(v.patch_applied for v in vers):
            applyk += 1
        if any(v.compile_ok for v in vers):
            compilek += 1
        for v in vers:
            rewards_all.append(v.reward)
            total_samples += 1
            if v.is_cheat:
                cheat_all += 1

    def _mean(xs: list[float]) -> float:
        return round(sum(xs) / max(len(xs), 1), 4) if xs else 0.0

    return {
        "count": n,
        "k": len(verifications_per_task[0]) if verifications_per_task else 1,
        "apply_at_1": round(apply1 / n, 4),
        "apply_at_1_count": apply1,
        "apply_at_k": round(applyk / n, 4),
        "apply_at_k_count": applyk,
        "pass_at_1": round(pass1 / n, 4),
        "pass_at_1_count": pass1,
        "pass_at_k": round(passk / n, 4),
        "pass_at_k_count": passk,
        "compile_at_1": round(compile1 / n, 4),
        "compile_at_k": round(compilek / n, 4),
        "exact_match_at_1": round(exact1 / n, 4),
        "mean_reward_at_1": _mean(rewards_1),
        "mean_reward_all_k": _mean(rewards_all),
        "cheat_rate_at_1": round(cheat_1 / n, 4),
        "cheat_rate_all_k": round(cheat_all / max(total_samples, 1), 4),
        "mean_minimal_diff_at_1": _mean(min_diff_1),
        "mean_edit_distance_at_1": _mean(edit_dist_1),
        "mean_minimal_diff_on_pass": _mean(min_diff_pass),
        "mean_edit_distance_on_pass": _mean(edit_dist_pass),
    }


def evaluate_repair_tasks(
    cfg: TrainConfig,
    params_pure: dict[str, Any],
    tasks: Sequence[RepairTask],
    *,
    stage_name: str,
    repair_format: RepairFormat = "full",
    val_shards: str | Path | None = None,
    entropy_model_cfg: EntropyModelConfig | None = None,
    entropy_params: dict[str, Any] | None = None,
    k: int = 4,
    gen_batch_size: int = 16,
    seq_len: int = 1024,
    max_patches: int = 256,
    max_new_bytes: int = 448,
    sample_temperature: float = 0.65,
    top_p: float = 0.95,
    seed: int = 42,
    verify_workers: int = 8,
    run_tests: bool = True,
    generator: BatchedByteGenerator | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run full held-out repair evaluation for a single model stage."""
    t0 = time.perf_counter()

    bpb_metrics: dict[str, Any] | None = None
    if val_shards is not None:
        bpb_metrics = evaluate_repair_bpb(
            cfg,
            params_pure,
            val_shards,
            batch_size=min(cfg.batch_size, max(1, len(tasks))),
            cache_dir=cache_dir,
        )

    gen = generator or BatchedByteGenerator(
        cfg.model,
        batch_size=gen_batch_size,
        seq_len=seq_len,
        max_patches=max_patches,
        entropy_model_cfg=entropy_model_cfg if entropy_params is not None else None,
    )

    flat_prompts: list[bytes] = []
    flat_temps: list[float] = []
    flat_seeds: list[int] = []
    flat_tasks: list[RepairTask] = []

    for t_idx, task in enumerate(tasks):
        p_bytes = task.prompt_bytes(repair_format=repair_format)
        for sample_i in range(k):
            flat_prompts.append(p_bytes)
            # Sample 0 is greedy for deterministic pass@1; samples 1..k-1 use stochastic sampling.
            flat_temps.append(0.0 if sample_i == 0 else float(sample_temperature))
            flat_seeds.append(seed + t_idx * 97 + sample_i)
            flat_tasks.append(task)

    t_gen0 = time.perf_counter()
    gen_results = gen.generate_batch(
        params_pure,
        flat_prompts,
        max_new_bytes=max_new_bytes,
        temperature=flat_temps,
        top_p=top_p,
        seeds=flat_seeds,
        entropy_params=entropy_params,
        tau=cfg.packer.entropy_threshold,
        delta_tau=cfg.packer.delta_threshold,
        log_prefix=f"[gen:{stage_name}]",
    )
    gen_s = time.perf_counter() - t_gen0

    flat_candidates = [extract_repair_completion(r.generated_bytes) for r in gen_results]
    t_ver0 = time.perf_counter()
    flat_verifications = verify_repair_batch(
        flat_tasks,
        flat_candidates,
        repair_format=repair_format,
        run_tests=run_tests,
        max_workers=verify_workers,
    )
    ver_s = time.perf_counter() - t_ver0

    # Group back per task.
    ver_per_task: list[list[RepairVerification]] = []
    cand_per_task: list[list[str]] = []
    eos_per_task: list[list[bool]] = []
    for t_idx in range(len(tasks)):
        s = t_idx * k
        e = s + k
        ver_per_task.append(flat_verifications[s:e])
        cand_per_task.append(flat_candidates[s:e])
        eos_per_task.append([r.stopped_on_eos for r in gen_results[s:e]])

    overall = _aggregate_task_metrics(tasks, ver_per_task)

    by_lang: dict[str, Any] = {}
    for lang in ("rust", "typescript"):
        idxs = [i for i, t in enumerate(tasks) if t.language == lang]
        by_lang[lang] = _aggregate_task_metrics(
            [tasks[i] for i in idxs],
            [ver_per_task[i] for i in idxs],
        )

    cat_groups: dict[str, list[int]] = defaultdict(list)
    for i, t in enumerate(tasks):
        cat_groups[f"{t.language}:{t.bug_category}"].append(i)
    by_category = {
        cat: _aggregate_task_metrics([tasks[i] for i in idxs], [ver_per_task[i] for i in idxs])
        for cat, idxs in sorted(cat_groups.items())
    }

    # Detailed per-task outcomes (compact, preserving greedy candidate + best candidate).
    task_records: list[dict[str, Any]] = []
    for i, task in enumerate(tasks):
        vers = ver_per_task[i]
        cands = cand_per_task[i]
        best_idx = max(range(len(vers)), key=lambda j: (vers[j].passed, vers[j].reward))
        task_records.append(
            {
                "task_id": task.task_id,
                "language": task.language,
                "cluster_id": task.cluster_id,
                "file_path": task.file_path,
                "bug_category": task.bug_category,
                "greedy_passed": vers[0].passed,
                "greedy_patch_applied": vers[0].patch_applied,
                "greedy_patch_error": vers[0].patch_error,
                "greedy_compile_ok": vers[0].compile_ok,
                "greedy_tests_ok": vers[0].tests_ok,
                "greedy_is_cheat": vers[0].is_cheat,
                "greedy_cheat_reasons": list(vers[0].cheat_reasons),
                "greedy_reward": vers[0].reward,
                "greedy_min_diff": round(vers[0].minimal_diff_score, 4),
                "greedy_stopped_eos": eos_per_task[i][0],
                "pass_at_k": any(v.passed for v in vers),
                "best_reward": vers[best_idx].reward,
                "buggy_code": task.buggy_code,
                "compiler_diag": task.compiler_diag,
                "fixed_code": task.fixed_code,
                "greedy_candidate": cands[0],
                "greedy_patched_code": vers[0].patched_code if repair_format == "hunk" else cands[0],
                "best_candidate": cands[best_idx],
                "best_patched_code": vers[best_idx].patched_code if repair_format == "hunk" else cands[best_idx],
                "greedy_verify_diag": vers[0].normalized_diag,
            }
        )

    total_s = time.perf_counter() - t0
    return {
        "stage": stage_name,
        "repair_format": repair_format,
        "val_bpb": bpb_metrics,
        "overall": overall,
        "by_language": by_lang,
        "by_category": by_category,
        "timing_s": {
            "total_s": round(total_s, 2),
            "generation_s": round(gen_s, 2),
            "verification_s": round(ver_s, 2),
        },
        "tasks": task_records,
    }


def render_three_stage_markdown(
    stages: Sequence[dict[str, Any]],
    *,
    dataset_stats: dict[str, Any] | None = None,
    rlvr_summary: dict[str, Any] | None = None,
    baseline_full_stages: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Render a clean 3-stage comparison Markdown report (Base -> Mid -> RLVR)."""
    is_hunk = any(st.get("repair_format") == "hunk" for st in stages)
    is_500m = any("500M" in str(st.get("stage", "")) for st in stages)
    size_tag = "500M Phase 3" if is_500m else "150M Phase 2"
    lines: list[str] = []
    if is_hunk:
        lines.append(f"# BLT-RustTS {size_tag}: Local Hunk Diff Repair Mid-training & RLVR Evaluation\n")
    else:
        lines.append(f"# BLT-RustTS {size_tag}: Repair Mid-training & Deterministic RLVR Evaluation\n")

    if dataset_stats:
        tr = dataset_stats.get("train", {})
        ev = dataset_stats.get("eval_heldout", {})
        lk = dataset_stats.get("leak_check", {})
        lines.append("## Dataset & Zero-Leak Verification")
        lines.append(
            f"- **Train**: {tr.get('total', 0)} tasks "
            f"(Rust: {tr.get('by_language', {}).get('rust', 0)}, "
            f"TypeScript: {tr.get('by_language', {}).get('typescript', 0)})"
        )
        lines.append(
            f"- **Held-out Eval**: {ev.get('total', 0)} tasks "
            f"(Rust: {ev.get('by_language', {}).get('rust', 0)}, "
            f"TypeScript: {ev.get('by_language', {}).get('typescript', 0)})"
        )
        if "hunk_roundtrip" in dataset_stats:
            hr = dataset_stats["hunk_roundtrip"]
            lines.append(
                f"- **Hunk Roundtrip & Compression**: "
                f"Train `{hr.get('train_roundtrip_ok')}/{hr.get('train_total')}` "
                f"(`{hr.get('train_full_mean_bytes')}B -> {hr.get('train_hunk_mean_bytes')}B`, "
                f"`{hr.get('train_compression_ratio')}x` shorter), "
                f"Eval `{hr.get('eval_roundtrip_ok')}/{hr.get('eval_total')}` "
                f"(`{hr.get('eval_full_mean_bytes')}B -> {hr.get('eval_hunk_mean_bytes')}B`, "
                f"`{hr.get('eval_compression_ratio')}x` shorter)"
            )
        lines.append(
            f"- **Zero-Leak Audit**: `zero_leak_passed={lk.get('zero_leak_passed')}` "
            f"(cluster_overlap={len(lk.get('cluster_overlap', []))}, "
            f"path_overlap={len(lk.get('file_path_overlap', []))}, "
            f"hash_overlap={len(lk.get('fixed_code_hash_overlap', []))}, "
            f"symbol_overlap={len(lk.get('exported_symbol_overlap', []))})\n"
        )

    def _fmt_stage_row(st: dict[str, Any], prefix: str = "") -> str:
        ov = st["overall"]
        bpb = st.get("val_bpb") or {}
        cbpb = bpb.get("completion_bpb", float("nan"))
        obpb = bpb.get("overall_bpb", float("nan"))
        cbpb_s = f"{cbpb:.4f}" if isinstance(cbpb, (int, float)) and math.isfinite(cbpb) else "N/A"
        obpb_s = f"{obpb:.4f}" if isinstance(obpb, (int, float)) and math.isfinite(obpb) else "N/A"
        app1 = ov.get("apply_at_1", 1.0)
        name = f"{prefix}{st['stage']}"
        return (
            f"| {name} | {cbpb_s} | {obpb_s} | "
            f"{app1*100:.1f}% | "
            f"{ov['compile_at_1']*100:.1f}% | "
            f"{ov['pass_at_1']*100:.1f}% ({ov['pass_at_1_count']}/{ov['count']}) | "
            f"{ov['pass_at_k']*100:.1f}% ({ov['pass_at_k_count']}/{ov['count']}) | "
            f"{ov['mean_reward_at_1']:+.3f} | "
            f"{ov['cheat_rate_at_1']*100:.1f}% |"
        )

    lines.append("## 3-Stage Held-out Eval Summary (Overall — Same 64 Unseen Tasks)")
    lines.append(
        "| Stage | Repair Comp BPB | Overall Val BPB | apply@1 | compile@1 | pass@1 | pass@k | Mean Reward@1 | Cheat@1 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    if baseline_full_stages:
        for st in baseline_full_stages:
            lines.append(_fmt_stage_row(st, prefix="[Full-file] "))
    for st in stages:
        lines.append(_fmt_stage_row(st, prefix="[Hunk] " if baseline_full_stages else ""))
    lines.append("")

    for lang_key, lang_label in (("rust", "Rust (`rustc`)"), ("typescript", "TypeScript (`tsc --noEmit --strict`)")):
        lines.append(f"## Held-out Eval Breakdown: {lang_label}")
        lines.append(
            "| Stage | apply@1 | compile@1 | pass@1 | pass@k | Mean Reward@1 | Cheat@1 | Min-Diff (Pass) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        all_rows = (
            [("[Full-file] ", s) for s in (baseline_full_stages or ())]
            + [("[Hunk] " if baseline_full_stages else "", s) for s in stages]
        )
        for pfx, st in all_rows:
            lm = st["by_language"].get(lang_key, {})
            if lm.get("count", 0) == 0:
                continue
            app1 = lm.get("apply_at_1", 1.0)
            lines.append(
                f"| {pfx}{st['stage']} | "
                f"{app1*100:.1f}% | "
                f"{lm['compile_at_1']*100:.1f}% | "
                f"{lm['pass_at_1']*100:.1f}% ({lm['pass_at_1_count']}/{lm['count']}) | "
                f"{lm['pass_at_k']*100:.1f}% ({lm['pass_at_k_count']}/{lm['count']}) | "
                f"{lm['mean_reward_at_1']:+.3f} | "
                f"{lm['cheat_rate_at_1']*100:.1f}% | {lm['mean_minimal_diff_on_pass']:.3f} |"
            )
        lines.append("")

    if rlvr_summary:
        lines.append("## RLVR Training Summary")
        for k_name, v_val in rlvr_summary.items():
            if not isinstance(v_val, (list, dict)):
                lines.append(f"- **{k_name}**: `{v_val}`")
        lines.append("")

    # Representative actual repair examples from the final stage.
    if stages:
        final_st = stages[-1]
        base_map = {t["task_id"]: t for t in stages[0].get("tasks", [])}
        mid_map = {t["task_id"]: t for t in stages[1].get("tasks", [])} if len(stages) >= 2 else {}
        lines.append(f"## Representative Generated Repair Examples ({final_st['stage']})")
        tasks_list = final_st.get("tasks", [])
        examples: list[tuple[str, dict[str, Any]]] = []
        for lang in ("rust", "typescript"):
            passes = [t for t in tasks_list if t["language"] == lang and t["greedy_passed"]]
            fails = [t for t in tasks_list if t["language"] == lang and not t["greedy_passed"]]
            for item in passes[:3]:
                examples.append(("PASS", item))
            for item in fails[:2]:
                examples.append(("FAIL", item))

        for label, item in examples:
            tid = item["task_id"]
            b_ok = base_map.get(tid, {}).get("greedy_passed", False)
            m_ok = mid_map.get(tid, {}).get("greedy_passed", False)
            lines.append(
                f"### [{label}] `{tid}` (`{item['file_path']}`, `{item['bug_category']}`) "
                f"— Base={b_ok}, Mid={m_ok}, Final={item['greedy_passed']} "
                f"(apply={item.get('greedy_patch_applied', True)}, reward={item['greedy_reward']:+.3f})"
            )
            fence = "rust" if item["language"] == "rust" else "typescript"
            lines.append("**Compiler Diagnostic (`<|diag|>`):**")
            lines.append(f"```text\n{item['compiler_diag'].strip()}\n```")
            lines.append("**Buggy Code (`<|diff_old|>`):**")
            lines.append(f"```{fence}\n{item['buggy_code'].strip()}\n```")
            if is_hunk:
                lines.append(f"**Generated Hunk Patch (`{final_st['stage']}`, greedy):**")
                lines.append(f"```diff\n{item['greedy_candidate'].strip()}\n```")
                if item.get("greedy_patch_applied") and item.get("greedy_patched_code"):
                    lines.append("**Patched Code (after deterministic applier):**")
                    lines.append(f"```{fence}\n{item['greedy_patched_code'].strip()}\n```")
            else:
                lines.append(f"**Generated Code (`{final_st['stage']}`, greedy):**")
                lines.append(f"```{fence}\n{item['greedy_candidate'].strip()}\n```")
            lines.append("**Verifier Result:**")
            lines.append(f"```text\n{item['greedy_verify_diag'].strip()}\n```")
            lines.append("")

    return "\n".join(lines)
