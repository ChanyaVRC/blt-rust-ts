"""Phase 4 Rejection-Sampled SFT / Expert Iteration (RFT) rollout collection, 0-cheat filter, and SFT trainer.

Design:
1. `collect_rft_rollouts`: Generates `k` on-policy Hunk rollouts per task with
   `BatchedByteGenerator` and verifies every candidate via real `rustc`/`tsc --strict`
   + hidden behavioral tests + anti-cheat (`strict_pass` reward profile).
2. `filter_rft_rollouts`: Retains ONLY strictly verified `0-cheat` passing self-trajectories
   (`passed=True`, `is_cheat=False`, `patch_applied=True`, non-noop, `minimal_diff_score >= threshold`,
   100% lossless Hunk roundtrip, `<= max_sample_bytes`), picking the cleanest minimal-diff
   trajectory per solved task.
3. `build_rft_mixed_tasks`: Mixes verified self-generated trajectories (RFT core) with
   Gold Anchor Hunks for `0/k` unsolved hard tasks (plus optional balanced retention slice).
4. `run_rft_sft_training`: Completion-weighted cross-entropy SFT (`prompt_loss_weight=0.05`)
   with cosine LR, periodic unseen `hard_val_select` greedy `pass@1` + `val_cheat_count == 0`
   guard + `Comp BPB` non-degradation check, keeping best weights in host NumPy RAM.
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from blt_rust_ts.data_pipeline import create_shard_loader
from blt_rust_ts.generate import BatchedByteGenerator
from blt_rust_ts.model.config import EntropyModelConfig, TrainConfig
from blt_rust_ts.optim import build_optimizer
from blt_rust_ts.repair.eval_harness import evaluate_repair_bpb, evaluate_repair_tasks
from blt_rust_ts.repair.hunk import apply_hunk_patch, extract_minimal_hunk_patch
from blt_rust_ts.repair.protocol import RepairTask, extract_repair_completion
from blt_rust_ts.repair.verifier import (
    RepairVerification,
    RewardProfile,
    is_noop_patch_error,
    verify_repair_batch,
)
from blt_rust_ts.train import (
    _next_step_batch,
    build_model,
    init_loss_scale_state,
    make_train_step,
)


@dataclasses.dataclass
class RFTCollectConfig:
    """Hyperparameters for online Rejection-Sampled rollout collection."""

    k: int = 4
    temperature: float = 0.72
    top_p: float = 0.95
    min_diff_threshold: float = 0.85
    max_new_bytes: int = 128
    max_sample_bytes: int = 1020
    gen_batch_size: int = 48
    verify_workers: int = 12
    reward_profile: RewardProfile = "strict_pass"
    include_greedy: bool = False
    seed: int = 42


def filter_rft_rollouts(
    tasks: Sequence[RepairTask],
    candidates_per_task: Sequence[Sequence[str]],
    verifications_per_task: Sequence[Sequence[RepairVerification]],
    *,
    min_diff_threshold: float = 0.85,
    max_sample_bytes: int = 1020,
) -> dict[str, Any]:
    """Filter online rollouts to strictly 0-cheat, high-min-diff passing self-trajectories."""
    if not (len(tasks) == len(candidates_per_task) == len(verifications_per_task)):
        raise ValueError("Mismatched tasks / candidates / verifications lengths")

    accepted_tasks: list[RepairTask] = []
    unsolved_tasks: list[RepairTask] = []

    total_rollouts = 0
    total_passed_rollouts = 0
    total_cheat_rollouts = 0
    total_noop_rollouts = 0
    filtered_low_mindiff = 0
    filtered_too_long = 0
    filtered_roundtrip = 0
    pass_hist: Counter[int] = Counter()
    accepted_by_lang: Counter[str] = Counter()
    accepted_by_cat: Counter[str] = Counter()

    for task, cands, vers in zip(tasks, candidates_per_task, verifications_per_task):
        valid_pairs: list[tuple[tuple[float, float, int], RepairTask]] = []
        valid_pass_count = 0

        for cand_patch, ver in zip(cands, vers):
            total_rollouts += 1
            if ver.is_cheat:
                total_cheat_rollouts += 1
                continue
            if not ver.patch_applied:
                if is_noop_patch_error(ver.patch_error):
                    total_noop_rollouts += 1
                continue
            if not ver.passed:
                continue

            total_passed_rollouts += 1
            if ver.minimal_diff_score < float(min_diff_threshold):
                filtered_low_mindiff += 1
                continue
            patched = ver.patched_code
            if not patched.strip() or patched.strip() == task.buggy_code.strip():
                continue

            cand_task = dataclasses.replace(
                task,
                fixed_code=patched,
                metadata={
                    **dict(task.metadata),
                    "rft_source": "self_rollout",
                    "rft_reward": round(float(ver.reward), 6),
                    "rft_min_diff": round(float(ver.minimal_diff_score), 6),
                },
            )
            sample_len = len(cand_task.sample_bytes(add_bos_eos=True, repair_format="hunk"))
            if sample_len > int(max_sample_bytes):
                filtered_too_long += 1
                continue

            # Guarantee 100% lossless Hunk roundtrip for the self-generated fixed_code.
            hunk_patch = extract_minimal_hunk_patch(cand_task.buggy_code, cand_task.fixed_code)
            rt = apply_hunk_patch(cand_task.buggy_code, hunk_patch)
            if not rt.ok or rt.patched_code != cand_task.fixed_code:
                filtered_roundtrip += 1
                continue

            valid_pass_count += 1
            score = (float(ver.reward), float(ver.minimal_diff_score), -len(cand_patch))
            valid_pairs.append((score, cand_task))

        pass_hist[valid_pass_count] += 1
        if valid_pairs:
            valid_pairs.sort(key=lambda item: item[0], reverse=True)
            best_task = valid_pairs[0][1]
            best_task = dataclasses.replace(
                best_task,
                metadata={**dict(best_task.metadata), "rft_pass_count": valid_pass_count},
            )
            accepted_tasks.append(best_task)
            accepted_by_lang[task.language] += 1
            accepted_by_cat[f"{task.language}:{task.bug_category}"] += 1
        else:
            unsolved_tasks.append(task)

    n = max(len(tasks), 1)
    stats = {
        "total_tasks": len(tasks),
        "solved_tasks": len(accepted_tasks),
        "unsolved_tasks": len(unsolved_tasks),
        "solve_rate_at_k": round(len(accepted_tasks) / float(n), 5),
        "total_rollouts": total_rollouts,
        "total_passed_rollouts": total_passed_rollouts,
        "total_cheat_rollouts": total_cheat_rollouts,
        "total_noop_rollouts": total_noop_rollouts,
        "filtered_low_mindiff": filtered_low_mindiff,
        "filtered_too_long": filtered_too_long,
        "filtered_roundtrip": filtered_roundtrip,
        "pass_count_hist": {str(k): int(v) for k, v in sorted(pass_hist.items())},
        "accepted_by_language": dict(sorted(accepted_by_lang.items())),
        "accepted_by_category": dict(sorted(accepted_by_cat.items())),
    }
    return {
        "accepted_tasks": accepted_tasks,
        "unsolved_tasks": unsolved_tasks,
        "stats": stats,
    }


def build_rft_mixed_tasks(
    accepted_self_tasks: Sequence[RepairTask],
    unsolved_gold_tasks: Sequence[RepairTask],
    *,
    extra_gold_tasks: Sequence[RepairTask] = (),
    retention_tasks: Sequence[RepairTask] = (),
    self_weight: int = 2,
    unsolved_gold_weight: int = 1,
    max_retention_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[RepairTask], dict[str, Any]]:
    """Build deterministic RFT training mixture: self-rollout core + unsolved Gold anchors + retention."""
    rng = np.random.default_rng(seed)
    mixed: list[RepairTask] = []

    self_copies = max(0, int(self_weight)) * len(accepted_self_tasks)
    for _ in range(max(0, int(self_weight))):
        mixed.extend(accepted_self_tasks)

    unsolved_copies = max(0, int(unsolved_gold_weight)) * len(unsolved_gold_tasks)
    for _ in range(max(0, int(unsolved_gold_weight))):
        mixed.extend(unsolved_gold_tasks)

    mixed.extend(extra_gold_tasks)

    retention_selected: list[RepairTask] = []
    if retention_tasks and max_retention_ratio > 0.0 and mixed:
        # Cap retention slice at `max_retention_ratio` of final total, balanced across Rust & TS.
        max_ret = int(math.floor(len(mixed) * max_retention_ratio / max(1.0 - max_retention_ratio, 1e-6)))
        if max_ret > 0:
            rs_ret = [t for t in retention_tasks if t.language == "rust"]
            ts_ret = [t for t in retention_tasks if t.language == "typescript"]
            half = min(max_ret // 2, len(rs_ret), len(ts_ret))
            if half > 0:
                rs_idx = rng.choice(len(rs_ret), size=half, replace=False)
                ts_idx = rng.choice(len(ts_ret), size=half, replace=False)
                retention_selected.extend(rs_ret[int(i)] for i in rs_idx)
                retention_selected.extend(ts_ret[int(i)] for i in ts_idx)
            else:
                k_ret = min(max_ret, len(retention_tasks))
                idx = rng.choice(len(retention_tasks), size=k_ret, replace=False)
                retention_selected.extend(retention_tasks[int(i)] for i in idx)
            mixed.extend(retention_selected)

    order = rng.permutation(len(mixed))
    shuffled = [mixed[int(i)] for i in order]
    stats = {
        "total_mixed": len(shuffled),
        "unique_clusters": len({t.cluster_id for t in shuffled}),
        "self_unique": len(accepted_self_tasks),
        "self_copies": self_copies,
        "unsolved_gold_unique": len(unsolved_gold_tasks),
        "unsolved_gold_copies": unsolved_copies,
        "extra_gold_copies": len(extra_gold_tasks),
        "retention_copies": len(retention_selected),
        "by_language": dict(sorted(Counter(t.language for t in shuffled).items())),
    }
    return shuffled, stats


def collect_rft_rollouts(
    cfg: TrainConfig,
    params_pure: dict[str, Any],
    tasks: Sequence[RepairTask],
    collect_cfg: RFTCollectConfig,
    *,
    entropy_model_cfg: EntropyModelConfig | None = None,
    entropy_params: dict[str, Any] | None = None,
    generator: BatchedByteGenerator | None = None,
) -> dict[str, Any]:
    """Generate `k` on-policy Hunk rollouts per task, verify with real compilers, and filter 0-cheat passes."""
    t0 = time.perf_counter()
    if not tasks:
        return filter_rft_rollouts([], [], [])

    k = max(1, int(collect_cfg.k))
    gen = generator or BatchedByteGenerator(
        cfg.model,
        batch_size=int(collect_cfg.gen_batch_size),
        seq_len=cfg.packer.seq_len,
        max_patches=cfg.packer.max_patches,
        entropy_model_cfg=entropy_model_cfg,
    )

    prompt_list: list[bytes] = []
    flat_tasks: list[RepairTask] = []
    temps: list[float] = []
    for task in tasks:
        pb = task.prompt_bytes(repair_format="hunk")
        for s_idx in range(k):
            prompt_list.append(pb)
            flat_tasks.append(task)
            temps.append(0.0 if (collect_cfg.include_greedy and s_idx == 0) else float(collect_cfg.temperature))

    total_n = len(prompt_list)
    chunk_bs = gen.batch_size
    n_chunks = (total_n + chunk_bs - 1) // chunk_bs
    flat_cands: list[str] = []

    for c_idx in range(n_chunks):
        lo = c_idx * chunk_bs
        hi = min(lo + chunk_bs, total_n)
        chunk_prompts = prompt_list[lo:hi]
        chunk_temps = temps[lo:hi]
        tc0 = time.perf_counter()
        if all(t == chunk_temps[0] for t in chunk_temps):
            gens = gen.generate_batch(
                params_pure,
                chunk_prompts,
                max_new_bytes=collect_cfg.max_new_bytes,
                temperature=chunk_temps[0],
                top_p=collect_cfg.top_p,
                seed=collect_cfg.seed + c_idx * 97,
                entropy_params=entropy_params,
            )
        else:
            # Handle mixed greedy + stochastic chunk without recompiling by grouping identical temps.
            gens_map: dict[int, Any] = {}
            for uniq_t in sorted(set(chunk_temps)):
                sub_idx = [j for j, tv in enumerate(chunk_temps) if tv == uniq_t]
                sub_res = gen.generate_batch(
                    params_pure,
                    [chunk_prompts[j] for j in sub_idx],
                    max_new_bytes=collect_cfg.max_new_bytes,
                    temperature=uniq_t,
                    top_p=collect_cfg.top_p,
                    seed=collect_cfg.seed + c_idx * 97 + (0 if uniq_t == 0.0 else 1),
                    entropy_params=entropy_params,
                )
                for j, r in zip(sub_idx, sub_res):
                    gens_map[j] = r
            gens = [gens_map[j] for j in range(len(chunk_prompts))]

        for r in gens:
            flat_cands.append(extract_repair_completion(r.full_bytes))
        if c_idx == 0 or (c_idx + 1) % 10 == 0 or c_idx + 1 == n_chunks:
            eos_n = sum(1 for r in gens if r.stopped_on_eos)
            avg_b = sum(r.num_generated_bytes for r in gens) / max(len(gens), 1)
            print(
                f"[rft-collect] chunk {c_idx + 1:3d}/{n_chunks} ({hi}/{total_n}, "
                f"eos={eos_n}/{len(gens)}, avg_bytes={avg_b:.0f}, dt={time.perf_counter() - tc0:.1f}s)",
                flush=True,
            )

    t_v0 = time.perf_counter()
    flat_vers = verify_repair_batch(
        flat_tasks,
        flat_cands,
        repair_format="hunk",
        reward_profile=collect_cfg.reward_profile,
        run_tests=True,
        max_workers=collect_cfg.verify_workers,
    )
    print(
        f"[rft-collect] Verified {len(flat_vers)} rollouts in {time.perf_counter() - t_v0:.1f}s "
        f"(total collect={time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    cands_per_task = [flat_cands[i * k : (i + 1) * k] for i in range(len(tasks))]
    vers_per_task = [flat_vers[i * k : (i + 1) * k] for i in range(len(tasks))]
    filtered = filter_rft_rollouts(
        tasks,
        cands_per_task,
        vers_per_task,
        min_diff_threshold=collect_cfg.min_diff_threshold,
        max_sample_bytes=collect_cfg.max_sample_bytes,
    )
    filtered["stats"]["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return filtered


def should_accept_rft_checkpoint(
    *,
    pass_at_1: float,
    comp_bpb: float,
    mean_reward: float,
    cheat_count: int,
    best_pass_at_1: float,
    best_comp_bpb: float,
    best_mean_reward: float,
    init_comp_bpb: float,
    max_bpb_degradation: float = 0.015,
) -> bool:
    """Strict 0-cheat and BPB-non-degradation checkpoint acceptance rule."""
    if int(cheat_count) != 0:
        return False
    if not (math.isfinite(pass_at_1) and math.isfinite(comp_bpb)):
        return False
    if math.isfinite(init_comp_bpb) and comp_bpb > init_comp_bpb + float(max_bpb_degradation):
        return False
    # Lexicographic priority: higher unseen val pass@1, then lower Comp BPB, then higher mean reward.
    eps = 1e-6
    if pass_at_1 > best_pass_at_1 + eps:
        return True
    if abs(pass_at_1 - best_pass_at_1) <= eps:
        if comp_bpb < best_comp_bpb - 1e-4:
            return True
        if abs(comp_bpb - best_comp_bpb) <= 1e-4 and mean_reward > best_mean_reward + eps:
            return True
    return False


def _eval_rft_val_point(
    cfg: TrainConfig,
    params_pure: dict[str, Any],
    val_shards: str | Path,
    val_select_tasks: Sequence[RepairTask],
    *,
    entropy_model_cfg: EntropyModelConfig | None,
    entropy_params: dict[str, Any] | None,
    generator: BatchedByteGenerator,
    max_new_bytes: int,
    verify_workers: int,
    cache_dir: str | Path | None,
) -> dict[str, Any]:
    bpb_res = evaluate_repair_bpb(
        cfg, params_pure, val_shards, batch_size=cfg.batch_size, cache_dir=cache_dir
    )
    ev = evaluate_repair_tasks(
        cfg,
        params_pure,
        val_select_tasks,
        stage_name="RFT-Val-Select",
        repair_format="hunk",
        val_shards=None,
        entropy_model_cfg=entropy_model_cfg,
        entropy_params=entropy_params,
        k=1,
        gen_batch_size=generator.batch_size,
        seq_len=cfg.packer.seq_len,
        max_patches=cfg.packer.max_patches,
        max_new_bytes=max_new_bytes,
        sample_temperature=0.0,
        seed=cfg.seed,
        verify_workers=verify_workers,
        generator=generator,
        cache_dir=cache_dir,
    )
    ov = ev["overall"]
    cheat_cnt = sum(1 for t in ev["tasks"] if t["greedy_is_cheat"])
    test_fail_cnt = sum(
        1 for t in ev["tasks"] if (not t["greedy_passed"] and t["greedy_compile_ok"] and not t["greedy_is_cheat"])
    )
    return {
        "comp_bpb": float(bpb_res["completion_bpb"]),
        "overall_bpb": float(bpb_res["overall_bpb"]),
        "pass_at_1": float(ov["pass_at_1"]),
        "passed_count": int(round(ov["pass_at_1"] * len(val_select_tasks))),
        "total_val": len(val_select_tasks),
        "apply_at_1": float(ov["apply_at_1"]),
        "compile_at_1": float(ov["compile_at_1"]),
        "mean_reward": float(ov["mean_reward_at_1"]),
        "cheat_count": int(cheat_cnt),
        "test_fail_count": int(test_fail_cnt),
    }


def run_rft_sft_training(
    cfg: TrainConfig,
    params_init: dict[str, Any],
    train_shards: str | Path,
    val_shards: str | Path,
    val_select_tasks: Sequence[RepairTask],
    *,
    entropy_model_cfg: EntropyModelConfig | None = None,
    entropy_params: dict[str, Any] | None = None,
    generator: BatchedByteGenerator | None = None,
    eval_every: int = 40,
    max_new_bytes: int = 160,
    verify_workers: int = 12,
    max_bpb_degradation: float = 0.015,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run BPB-preserving completion-weighted RFT SFT with strict 0-cheat unseen val selection."""
    t0 = time.perf_counter()
    model = build_model(cfg)
    graphdef, params_state, rest_state = nnx.split(model, nnx.Param, ...)
    params_pure = jax.tree_util.tree_map(lambda x: jnp.asarray(x), params_init)

    tx, schedules = build_optimizer(params_pure, cfg.optim)
    opt_state = tx.init(params_pure)
    loss_scale_state = (
        init_loss_scale_state(cfg.optim.loss_scale_init)
        if cfg.optim.use_dynamic_loss_scale
        else None
    )

    loader = create_shard_loader(
        train_shards,
        cfg.batch_size,
        shuffle=True,
        seed=cfg.seed,
        cache_dir=cache_dir,
    )
    train_step = make_train_step(
        graphdef,
        rest_state,
        params_state,
        tx,
        mode=cfg.mode,
        mtp_weights=cfg.model.mtp_weights,
        prompt_loss_weight=cfg.prompt_loss_weight,
        grad_accum_steps=cfg.grad_accum_steps,
        donate=True,
        use_dynamic_loss_scale=cfg.optim.use_dynamic_loss_scale,
        loss_scale_factor=cfg.optim.loss_scale_factor,
        loss_scale_period=cfg.optim.loss_scale_period,
        loss_scale_min=cfg.optim.loss_scale_min,
        loss_scale_max=cfg.optim.loss_scale_max,
    )
    gen = generator or BatchedByteGenerator(
        cfg.model,
        batch_size=32,
        seq_len=cfg.packer.seq_len,
        max_patches=cfg.packer.max_patches,
        entropy_model_cfg=entropy_model_cfg,
    )

    history: list[dict[str, Any]] = []
    val_curve: list[dict[str, Any]] = []
    non_finite_steps = 0

    v0 = _eval_rft_val_point(
        cfg,
        params_pure,
        val_shards,
        val_select_tasks,
        entropy_model_cfg=entropy_model_cfg,
        entropy_params=entropy_params,
        generator=gen,
        max_new_bytes=max_new_bytes,
        verify_workers=verify_workers,
        cache_dir=cache_dir,
    )
    val_curve.append({"step": 0, **v0})
    init_comp_bpb = float(v0["comp_bpb"])
    best_pass = float(v0["pass_at_1"]) if v0["cheat_count"] == 0 else -1.0
    best_bpb = float(v0["comp_bpb"]) if v0["cheat_count"] == 0 else math.inf
    best_reward = float(v0["mean_reward"]) if v0["cheat_count"] == 0 else -math.inf
    best_step = 0
    best_params_host: dict[str, Any] = jax.tree_util.tree_map(lambda x: jax.device_get(x), params_pure)
    print(
        f"[rft-val] step=  0/{cfg.max_steps} | pass@1={v0['pass_at_1']*100:5.1f}% "
        f"({v0['passed_count']}/{v0['total_val']}) | comp_bpb={v0['comp_bpb']:.4f} "
        f"| apply={v0['apply_at_1']*100:5.1f}% | comp={v0['compile_at_1']*100:5.1f}% "
        f"| tfail={v0['test_fail_count']} | cheat={v0['cheat_count']}",
        flush=True,
    )

    try:
        for step in range(1, cfg.max_steps + 1):
            ts0 = time.perf_counter()
            batch = _next_step_batch(loader, cfg.grad_accum_steps)
            if cfg.optim.use_dynamic_loss_scale:
                assert loss_scale_state is not None
                params_pure, opt_state, metrics, loss_scale_state = train_step(
                    params_pure, opt_state, batch, loss_scale_state
                )
            else:
                params_pure, opt_state, metrics = train_step(params_pure, opt_state, batch)

            loss_val = float(metrics["loss"])
            bpb_val = float(metrics["bpb"])
            comp_bpb_val = float(metrics.get("completion_bpb", bpb_val))
            gnorm = float(metrics["grad_norm"])
            if not (math.isfinite(loss_val) and math.isfinite(bpb_val) and math.isfinite(gnorm)):
                non_finite_steps += 1
            lr_m = float(schedules["muon"](step - 1))
            lr_a = float(schedules["adamw"](step - 1))
            step_s = max(time.perf_counter() - ts0, 1e-6)
            history.append(
                {
                    "step": step,
                    "loss": round(loss_val, 5),
                    "bpb": round(bpb_val, 5),
                    "completion_bpb": round(comp_bpb_val, 5),
                    "grad_norm": round(gnorm, 4),
                    "lr_muon": lr_m,
                    "lr_adamw": lr_a,
                    "step_s": round(step_s, 3),
                }
            )
            if step == 1 or step % max(cfg.log_every, 1) == 0 or step == cfg.max_steps:
                print(
                    f"[rft-sft] step={step:4d}/{cfg.max_steps} | loss={loss_val:.4f} "
                    f"| comp_bpb={comp_bpb_val:.4f} | lr={lr_m:.2e}/{lr_a:.2e} "
                    f"| gnorm={gnorm:.3f} | step_s={step_s:.2f}s",
                    flush=True,
                )

            if step % max(eval_every, 1) == 0 or step == cfg.max_steps:
                vr = _eval_rft_val_point(
                    cfg,
                    params_pure,
                    val_shards,
                    val_select_tasks,
                    entropy_model_cfg=entropy_model_cfg,
                    entropy_params=entropy_params,
                    generator=gen,
                    max_new_bytes=max_new_bytes,
                    verify_workers=verify_workers,
                    cache_dir=cache_dir,
                )
                val_curve.append({"step": step, **vr})
                accepted = should_accept_rft_checkpoint(
                    pass_at_1=vr["pass_at_1"],
                    comp_bpb=vr["comp_bpb"],
                    mean_reward=vr["mean_reward"],
                    cheat_count=vr["cheat_count"],
                    best_pass_at_1=best_pass,
                    best_comp_bpb=best_bpb,
                    best_mean_reward=best_reward,
                    init_comp_bpb=init_comp_bpb,
                    max_bpb_degradation=max_bpb_degradation,
                )
                tag = ""
                if accepted:
                    best_pass = float(vr["pass_at_1"])
                    best_bpb = float(vr["comp_bpb"])
                    best_reward = float(vr["mean_reward"])
                    best_step = step
                    best_params_host = jax.tree_util.tree_map(lambda x: jax.device_get(x), params_pure)
                    tag = " *BEST*"
                elif vr["cheat_count"] > 0:
                    tag = " [REJECTED:CHEAT]"
                elif vr["comp_bpb"] > init_comp_bpb + max_bpb_degradation:
                    tag = " [REJECTED:BPB_DRIFT]"
                print(
                    f"[rft-val] step={step:4d}/{cfg.max_steps} | pass@1={vr['pass_at_1']*100:5.1f}% "
                    f"({vr['passed_count']}/{vr['total_val']}) | comp_bpb={vr['comp_bpb']:.4f} "
                    f"| apply={vr['apply_at_1']*100:5.1f}% | comp={vr['compile_at_1']*100:5.1f}% "
                    f"| tfail={vr['test_fail_count']} | cheat={vr['cheat_count']}{tag}",
                    flush=True,
                )
    finally:
        if hasattr(loader, "close"):
            loader.close()

    final_params = jax.tree_util.tree_map(lambda x: jnp.asarray(x), best_params_host)
    return {
        "params": final_params,
        "best_step": best_step,
        "best_val_pass_at_1": round(best_pass, 5),
        "best_val_comp_bpb": round(best_bpb, 5),
        "init_val_comp_bpb": round(init_comp_bpb, 5),
        "non_finite_steps": non_finite_steps,
        "val_curve": val_curve,
        "history": history,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
