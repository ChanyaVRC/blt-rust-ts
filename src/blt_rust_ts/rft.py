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

import base64
import dataclasses
import functools
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from blt_rust_ts.bytes import PAD_BYTE
from blt_rust_ts.data_pipeline import create_shard_loader
from blt_rust_ts.generate import BatchedByteGenerator
from blt_rust_ts.model.blt import compute_mtp_loss, compute_repair_completion_mask
from blt_rust_ts.model.config import EntropyModelConfig, TrainConfig
from blt_rust_ts.optim import build_optimizer
from blt_rust_ts.repack import _as_pure_dict
from blt_rust_ts.repair.eval_harness import (
    evaluate_repair_bpb,
    evaluate_repair_tasks,
    evaluate_repair_tasks_two_turn,
)
from blt_rust_ts.repair.hunk import apply_hunk_patch, extract_minimal_hunk_patch
from blt_rust_ts.repair.protocol import (
    DEFAULT_TURN2_MAX_PROMPT_BYTES,
    RepairTask,
    Turn2Case,
    Turn2PromptSpec,
    build_turn2_repair_prompt,
    extract_repair_completion,
)
from blt_rust_ts.repair.verifier import (
    DEFAULT_EXEC_TIMEOUT,
    RepairVerification,
    RewardProfile,
    detect_cheats,
    is_noop_patch_error,
    verify_hunk_turn2_batch,
    verify_repair_batch,
)
from blt_rust_ts.rlvr import (
    RLVRConfig,
    build_rlvr_optimizer,
    compute_group_advantages,
    make_rlvr_fns,
    pack_rollouts_for_rlvr,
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
    exec_timeout: float = DEFAULT_EXEC_TIMEOUT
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

    gens = gen.generate_batch(
        params_pure,
        prompt_list,
        max_new_bytes=collect_cfg.max_new_bytes,
        temperature=temps,
        top_p=collect_cfg.top_p,
        base_seed=collect_cfg.seed,
        entropy_params=entropy_params,
        log_prefix="rft-collect",
    )
    flat_cands = [extract_repair_completion(r.full_bytes) for r in gens]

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


@dataclasses.dataclass
class Turn2CollectConfig:
    """Hyperparameters for Phase 7 Turn-2 `<|diag|>` failure-recovery rollout collection."""

    k: int = 3
    temperature: float = 0.70
    top_p: float = 0.95
    min_diff_threshold: float = 0.85
    max_new_bytes: int = 128
    max_prompt_bytes: int = DEFAULT_TURN2_MAX_PROMPT_BYTES
    max_sample_bytes: int = 1020
    max_patch_bytes: int = 160
    gen_batch_size: int = 48
    verify_workers: int = 12
    exec_timeout: float = DEFAULT_EXEC_TIMEOUT
    reward_profile: RewardProfile = "strict_pass"
    include_greedy: bool = True
    include_case_b_anchor_hint: bool = True
    allow_unique_offset: bool = False
    k_ts: int | None = None
    seed: int = 742


def _make_verified_turn2_task(
    orig_task: RepairTask,
    spec: Turn2PromptSpec,
    target_code: str,
    *,
    source_tag: str,
    extra_meta: dict[str, Any],
    max_sample_bytes: int,
    max_patch_bytes: int,
) -> tuple[RepairTask | None, str]:
    """Validate lossless Hunk roundtrip, 0-cheat against original, and byte limits for a Turn-2 task."""
    if not target_code.strip() or target_code == spec.base_code:
        return None, "identical_or_empty"

    cheat = detect_cheats(
        orig_task.language,
        orig_task.buggy_code,
        target_code,
        required_declarations=orig_task.required_declarations,
    )
    if cheat.is_cheat or cheat.structural_issues:
        return None, "cheat"

    try:
        hunk_patch = extract_minimal_hunk_patch(spec.base_code, target_code)
    except ValueError:
        return None, "roundtrip"
    if len(hunk_patch.encode("utf-8")) > int(max_patch_bytes):
        return None, "patch_too_long"

    rt = apply_hunk_patch(spec.base_code, hunk_patch)
    if not rt.ok or rt.patched_code != target_code:
        return None, "roundtrip"

    t2_task = dataclasses.replace(
        orig_task,
        task_id=f"{orig_task.task_id}__t2_{spec.case}_{source_tag}",
        buggy_code=spec.base_code,
        fixed_code=target_code,
        compiler_diag=spec.turn2_diag,
        metadata={
            **dict(orig_task.metadata),
            "turn": 2,
            "turn2_case": spec.case,
            "turn2_source": source_tag,
            "turn2_fell_back": bool(spec.fell_back_to_original),
            **extra_meta,
        },
    )
    sample_len = len(t2_task.sample_bytes(add_bos_eos=True, repair_format="hunk"))
    if sample_len > int(max_sample_bytes):
        return None, "sample_too_long"
    return t2_task, ""


def build_turn2_training_tasks_from_failures(
    failing_tasks: Sequence[RepairTask],
    turn1_compile_vers: Sequence[RepairVerification],
    *,
    turn1_patch_texts: Sequence[str] | None = None,
    turn2_verifications_per_task: Sequence[Sequence[RepairVerification]] | None = None,
    include_case_b_anchor_hint: bool = True,
    min_diff_threshold: float = 0.85,
    max_prompt_bytes: int = DEFAULT_TURN2_MAX_PROMPT_BYTES,
    max_sample_bytes: int = 1020,
    max_patch_bytes: int = 160,
) -> dict[str, Any]:
    """Construct strictly 0-cheat, 100%-roundtrip Turn-2 `<|diag|>` training tasks from Turn-1 failures.

    For each Turn-1 failure:
    1. Builds the canonical zero-truncation Turn-2 `<|diag|>` prompt (`Case A` or `Case B`).
    2. If `turn2_verifications_per_task` includes any strictly 0-cheat passing Turn-2 rollout
       (`min_diff >= min_diff_threshold`), selects the cleanest rollout as a `self_turn2` task.
    3. Otherwise constructs the deterministic minimal Hunk recovery target (`base_code -> gold_code`)
       as a `gold_turn2` task (verified lossless roundtrip, 0-cheat against original, `<= max_sample_bytes`).
    """
    if len(failing_tasks) != len(turn1_compile_vers):
        raise ValueError("Mismatched failing_tasks and turn1_compile_vers lengths")
    if turn2_verifications_per_task is not None and len(turn2_verifications_per_task) != len(failing_tasks):
        raise ValueError("Mismatched turn2_verifications_per_task length")

    self_turn2: list[RepairTask] = []
    gold_turn2: list[RepairTask] = []
    specs_out: list[Turn2PromptSpec] = []

    by_case_total: Counter[str] = Counter()
    by_case_self: Counter[str] = Counter()
    by_case_gold: Counter[str] = Counter()
    by_lang_self: Counter[str] = Counter()
    by_lang_gold: Counter[str] = Counter()
    t2_cheat_rejected = 0
    t2_low_mindiff = 0
    dropped_reasons: Counter[str] = Counter()

    for idx, (task, v1c) in enumerate(zip(failing_tasks, turn1_compile_vers)):
        if v1c.compile_ok and v1c.patch_applied and not v1c.is_cheat:
            continue
        t1_patch = turn1_patch_texts[idx] if turn1_patch_texts is not None else ""
        spec = build_turn2_repair_prompt(
            task.file_path,
            task.buggy_code,
            task.compiler_diag,
            turn1_patch_applied=v1c.patch_applied,
            turn1_patched_code=v1c.patched_code,
            turn1_patch_error=v1c.patch_error,
            turn1_patch_text=t1_patch,
            turn1_is_cheat=v1c.is_cheat,
            turn1_cheat_reasons=v1c.cheat_reasons,
            turn1_compile_diag=v1c.normalized_diag,
            include_case_b_anchor_hint=include_case_b_anchor_hint,
            max_prompt_bytes=max_prompt_bytes,
        )
        specs_out.append(spec)
        by_case_total[spec.case] += 1

        accepted_self: RepairTask | None = None
        if turn2_verifications_per_task is not None:
            valid_cands: list[tuple[tuple[float, float, int], RepairTask]] = []
            for v2 in turn2_verifications_per_task[idx]:
                if v2.is_cheat:
                    t2_cheat_rejected += 1
                    continue
                if not v2.patch_applied or not v2.passed:
                    continue
                if v2.minimal_diff_score < float(min_diff_threshold):
                    t2_low_mindiff += 1
                    continue
                cand_t2, err = _make_verified_turn2_task(
                    task,
                    spec,
                    v2.patched_code,
                    source_tag="self_rollout",
                    extra_meta={
                        "rft_reward": round(float(v2.reward), 6),
                        "rft_min_diff": round(float(v2.minimal_diff_score), 6),
                    },
                    max_sample_bytes=max_sample_bytes,
                    max_patch_bytes=max_patch_bytes,
                )
                if cand_t2 is not None:
                    score = (float(v2.reward), float(v2.minimal_diff_score), -len(v2.patched_code))
                    valid_cands.append((score, cand_t2))
                elif err:
                    dropped_reasons[f"self:{err}"] += 1

            if valid_cands:
                valid_cands.sort(key=lambda item: item[0], reverse=True)
                accepted_self = valid_cands[0][1]

        if accepted_self is not None:
            self_turn2.append(accepted_self)
            by_case_self[spec.case] += 1
            by_lang_self[task.language] += 1
        else:
            gold_t2, err = _make_verified_turn2_task(
                task,
                spec,
                task.fixed_code,
                source_tag="gold_recovery",
                extra_meta={},
                max_sample_bytes=max_sample_bytes,
                max_patch_bytes=max_patch_bytes,
            )
            if gold_t2 is not None:
                gold_turn2.append(gold_t2)
                by_case_gold[spec.case] += 1
                by_lang_gold[task.language] += 1
            elif err:
                dropped_reasons[f"gold:{err}"] += 1

    stats = {
        "total_turn1_failures": sum(by_case_total.values()),
        "self_turn2_count": len(self_turn2),
        "gold_turn2_count": len(gold_turn2),
        "total_turn2_tasks": len(self_turn2) + len(gold_turn2),
        "by_case_total": dict(sorted(by_case_total.items())),
        "by_case_self": dict(sorted(by_case_self.items())),
        "by_case_gold": dict(sorted(by_case_gold.items())),
        "by_lang_self": dict(sorted(by_lang_self.items())),
        "by_lang_gold": dict(sorted(by_lang_gold.items())),
        "turn2_cheat_rejected": t2_cheat_rejected,
        "turn2_low_mindiff_rejected": t2_low_mindiff,
        "dropped_reasons": dict(sorted(dropped_reasons.items())),
    }
    return {
        "self_turn2_tasks": self_turn2,
        "gold_turn2_tasks": gold_turn2,
        "specs": specs_out,
        "stats": stats,
    }


def collect_turn2_diag_trajectories(
    cfg: TrainConfig,
    params_pure: dict[str, Any],
    tasks: Sequence[RepairTask],
    collect_cfg: Turn2CollectConfig,
    *,
    entropy_model_cfg: EntropyModelConfig | None = None,
    entropy_params: dict[str, Any] | None = None,
    generator: BatchedByteGenerator | None = None,
    precomputed_t1_vers: Sequence[RepairVerification] | None = None,
    precomputed_t1_patches: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run Turn-1 greedy to harvest authentic failures, then collect verified 0-cheat Turn-2 trajectories."""
    t0 = time.perf_counter()
    if not tasks:
        out = build_turn2_training_tasks_from_failures([], [])
        out["turn2_prompt_records"] = []
        return out

    gen = generator or BatchedByteGenerator(
        cfg.model,
        batch_size=int(collect_cfg.gen_batch_size),
        seq_len=cfg.packer.seq_len,
        max_patches=cfg.packer.max_patches,
        entropy_model_cfg=entropy_model_cfg,
    )

    if precomputed_t1_vers is not None:
        t1_vers = list(precomputed_t1_vers)
        t1_cands = (
            list(precomputed_t1_patches)
            if precomputed_t1_patches is not None
            else ["" for _ in tasks]
        )
    else:
        t1_prompts = [t.prompt_bytes(repair_format="hunk") for t in tasks]
        t1_gens = gen.generate_batch(
            params_pure,
            t1_prompts,
            max_new_bytes=collect_cfg.max_new_bytes,
            temperature=[0.0] * len(tasks),
            top_p=collect_cfg.top_p,
            base_seed=collect_cfg.seed,
            entropy_params=entropy_params,
            log_prefix="t2-harvest-t1",
        )
        t1_cands = [extract_repair_completion(r.full_bytes) for r in t1_gens]
        t1_vers = verify_repair_batch(
            tasks,
            t1_cands,
            repair_format="hunk",
            reward_profile=collect_cfg.reward_profile,
            run_tests=False,
            allow_unique_offset=collect_cfg.allow_unique_offset,
            max_workers=collect_cfg.verify_workers,
            exec_timeout=collect_cfg.exec_timeout,
        )

    failing_tasks: list[RepairTask] = []
    failing_t1_vers: list[RepairVerification] = []
    failing_t1_patches: list[str] = []
    failing_specs: list[Turn2PromptSpec] = []
    prompt_records: list[Turn2PromptRecord] = []
    for task, v1c, p1_txt in zip(tasks, t1_vers, t1_cands):
        if v1c.compile_ok and v1c.patch_applied and not v1c.is_cheat:
            continue
        spec = build_turn2_repair_prompt(
            task.file_path,
            task.buggy_code,
            task.compiler_diag,
            turn1_patch_applied=v1c.patch_applied,
            turn1_patched_code=v1c.patched_code,
            turn1_patch_error=v1c.patch_error,
            turn1_patch_text=p1_txt,
            turn1_is_cheat=v1c.is_cheat,
            turn1_cheat_reasons=v1c.cheat_reasons,
            turn1_compile_diag=v1c.normalized_diag,
            include_case_b_anchor_hint=collect_cfg.include_case_b_anchor_hint,
            max_prompt_bytes=collect_cfg.max_prompt_bytes,
        )
        failing_tasks.append(task)
        failing_t1_vers.append(v1c)
        failing_t1_patches.append(p1_txt)
        failing_specs.append(spec)
        prompt_records.append(
            Turn2PromptRecord(
                task=task,
                case=spec.case,
                base_code=spec.base_code,
                turn2_diag=spec.turn2_diag,
                prompt_bytes=spec.prompt_bytes,
            )
        )

    print(
        f"[t2-collect] Harvested {len(failing_tasks)}/{len(tasks)} Turn-1 failures "
        f"(elapsed={time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    if not failing_tasks:
        out = build_turn2_training_tasks_from_failures([], [])
        out["turn2_prompt_records"] = []
        return out

    k_default = max(1, int(collect_cfg.k))
    k_ts = max(1, int(collect_cfg.k_ts)) if collect_cfg.k_ts is not None else k_default
    flat_t2_prompts: list[bytes] = []
    flat_t2_temps: list[float] = []
    flat_t2_tasks: list[RepairTask] = []
    flat_t2_bases: list[str] = []
    counts_per_task: list[int] = []
    for task, spec in zip(failing_tasks, failing_specs):
        k_i = k_ts if task.language == "typescript" else k_default
        counts_per_task.append(k_i)
        for s_i in range(k_i):
            flat_t2_prompts.append(spec.prompt_bytes)
            flat_t2_temps.append(0.0 if (collect_cfg.include_greedy and s_i == 0) else float(collect_cfg.temperature))
            flat_t2_tasks.append(task)
            flat_t2_bases.append(spec.base_code)

    t2_gens = gen.generate_batch(
        params_pure,
        flat_t2_prompts,
        max_new_bytes=collect_cfg.max_new_bytes,
        temperature=flat_t2_temps,
        top_p=collect_cfg.top_p,
        base_seed=collect_cfg.seed + 5000,
        entropy_params=entropy_params,
        log_prefix="t2-rollout",
    )
    flat_t2_cands = [extract_repair_completion(r.full_bytes) for r in t2_gens]

    t_v0 = time.perf_counter()
    flat_t2_vers = verify_hunk_turn2_batch(
        flat_t2_tasks,
        flat_t2_bases,
        flat_t2_cands,
        reward_profile=collect_cfg.reward_profile,
        run_tests=True,
        allow_unique_offset=collect_cfg.allow_unique_offset,
        max_workers=collect_cfg.verify_workers,
        exec_timeout=collect_cfg.exec_timeout,
    )
    print(
        f"[t2-collect] Verified {len(flat_t2_vers)} Turn-2 rollouts in {time.perf_counter() - t_v0:.1f}s "
        f"(total={time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    t2_cands_per_task: list[list[str]] = []
    t2_vers_per_task: list[list[RepairVerification]] = []
    offset = 0
    for cnt in counts_per_task:
        t2_cands_per_task.append(flat_t2_cands[offset : offset + cnt])
        t2_vers_per_task.append(flat_t2_vers[offset : offset + cnt])
        offset += cnt
    built = build_turn2_training_tasks_from_failures(
        failing_tasks,
        failing_t1_vers,
        turn1_patch_texts=failing_t1_patches,
        turn2_verifications_per_task=t2_vers_per_task,
        include_case_b_anchor_hint=collect_cfg.include_case_b_anchor_hint,
        min_diff_threshold=collect_cfg.min_diff_threshold,
        max_prompt_bytes=collect_cfg.max_prompt_bytes,
        max_sample_bytes=collect_cfg.max_sample_bytes,
        max_patch_bytes=collect_cfg.max_patch_bytes,
    )
    built["stats"]["elapsed_s"] = round(time.perf_counter() - t0, 2)
    built["stats"]["total_rollouts"] = len(flat_t2_vers)
    built["turn2_prompt_records"] = prompt_records
    built["turn2_candidates_per_task"] = t2_cands_per_task
    built["turn2_verifications_per_task"] = t2_vers_per_task
    return built


def build_phase7_joint_tasks(
    *,
    turn1_self_tasks: Sequence[RepairTask],
    turn1_unsolved_gold_tasks: Sequence[RepairTask],
    turn2_self_tasks: Sequence[RepairTask],
    turn2_gold_tasks: Sequence[RepairTask],
    extra_turn1_gold_tasks: Sequence[RepairTask] = (),
    retention_tasks: Sequence[RepairTask] = (),
    turn1_self_weight: int = 2,
    turn1_gold_weight: int = 1,
    turn2_self_weight: int = 2,
    turn2_gold_weight: int = 1,
    max_retention_ratio: float = 0.15,
    seed: int = 742,
) -> tuple[list[RepairTask], dict[str, Any]]:
    """Build deterministic Phase 7 joint RFT Round 3 + 2-turn `<|diag|>` SFT mixture."""
    rng = np.random.default_rng(seed)
    mixed: list[RepairTask] = []

    t1_self_copies = max(0, int(turn1_self_weight)) * len(turn1_self_tasks)
    for _ in range(max(0, int(turn1_self_weight))):
        mixed.extend(turn1_self_tasks)

    t1_gold_copies = max(0, int(turn1_gold_weight)) * len(turn1_unsolved_gold_tasks)
    for _ in range(max(0, int(turn1_gold_weight))):
        mixed.extend(turn1_unsolved_gold_tasks)

    mixed.extend(extra_turn1_gold_tasks)
    t1_total = t1_self_copies + t1_gold_copies + len(extra_turn1_gold_tasks)

    t2_self_copies = max(0, int(turn2_self_weight)) * len(turn2_self_tasks)
    for _ in range(max(0, int(turn2_self_weight))):
        mixed.extend(turn2_self_tasks)

    t2_gold_copies = max(0, int(turn2_gold_weight)) * len(turn2_gold_tasks)
    for _ in range(max(0, int(turn2_gold_weight))):
        mixed.extend(turn2_gold_tasks)
    t2_total = t2_self_copies + t2_gold_copies

    retention_selected: list[RepairTask] = []
    if retention_tasks and max_retention_ratio > 0.0 and mixed:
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
        "turn1_self_unique": len(turn1_self_tasks),
        "turn1_self_copies": t1_self_copies,
        "turn1_gold_copies": t1_gold_copies,
        "turn1_extra_gold_copies": len(extra_turn1_gold_tasks),
        "turn1_total_copies": t1_total,
        "turn2_self_unique": len(turn2_self_tasks),
        "turn2_self_copies": t2_self_copies,
        "turn2_gold_unique": len(turn2_gold_tasks),
        "turn2_gold_copies": t2_gold_copies,
        "turn2_total_copies": t2_total,
        "turn2_ratio": round(t2_total / float(max(len(shuffled), 1)), 4),
        "retention_copies": len(retention_selected),
        "by_language": dict(sorted(Counter(t.language for t in shuffled).items())),
    }
    return shuffled, stats


def should_accept_phase7_checkpoint(
    *,
    turn2_pass_at_1: float,
    turn1_pass_at_1: float,
    comp_bpb: float,
    mean_reward: float,
    turn1_cheat_count: int,
    turn2_cheat_count: int,
    best_turn2_pass_at_1: float,
    best_turn1_pass_at_1: float,
    best_comp_bpb: float,
    best_mean_reward: float,
    init_comp_bpb: float,
    max_bpb_degradation: float = 0.015,
) -> bool:
    """Strict 0-cheat (both turns) and BPB-non-degradation checkpoint selection for Phase 7."""
    if int(turn1_cheat_count) != 0 or int(turn2_cheat_count) != 0:
        return False
    if not (math.isfinite(turn2_pass_at_1) and math.isfinite(turn1_pass_at_1) and math.isfinite(comp_bpb)):
        return False
    if math.isfinite(init_comp_bpb) and comp_bpb > init_comp_bpb + float(max_bpb_degradation):
        return False
    eps = 1e-6
    if turn2_pass_at_1 > best_turn2_pass_at_1 + eps:
        return True
    if abs(turn2_pass_at_1 - best_turn2_pass_at_1) <= eps:
        if turn1_pass_at_1 > best_turn1_pass_at_1 + eps:
            return True
        if abs(turn1_pass_at_1 - best_turn1_pass_at_1) <= eps:
            if comp_bpb < best_comp_bpb - 1e-4:
                return True
            if abs(comp_bpb - best_comp_bpb) <= 1e-4 and mean_reward > best_mean_reward + eps:
                return True
    return False


def _eval_phase7_val_point(
    cfg: TrainConfig,
    params_pure: dict[str, Any],
    val_shards: str | Path,
    val_select_tasks: Sequence[RepairTask],
    *,
    entropy_model_cfg: EntropyModelConfig | None,
    entropy_params: dict[str, Any] | None,
    generator: BatchedByteGenerator,
    max_new_bytes: int,
    max_prompt_bytes: int,
    verify_workers: int,
    include_case_b_anchor_hint: bool = True,
    allow_unique_offset: bool = False,
    exec_timeout: float = DEFAULT_EXEC_TIMEOUT,
    cache_dir: str | Path | None,
) -> dict[str, Any]:
    bpb_res = evaluate_repair_bpb(
        cfg, params_pure, val_shards, batch_size=cfg.batch_size, cache_dir=cache_dir
    )
    ev = evaluate_repair_tasks_two_turn(
        cfg,
        params_pure,
        val_select_tasks,
        stage_name="Phase7-Val-Select",
        val_shards=None,
        entropy_model_cfg=entropy_model_cfg,
        entropy_params=entropy_params,
        k=1,
        gen_batch_size=generator.batch_size,
        seq_len=cfg.packer.seq_len,
        max_patches=cfg.packer.max_patches,
        max_new_bytes=max_new_bytes,
        max_prompt_bytes=max_prompt_bytes,
        seed=cfg.seed,
        verify_workers=verify_workers,
        exec_timeout=exec_timeout,
        include_case_b_anchor_hint=include_case_b_anchor_hint,
        allow_unique_offset=allow_unique_offset,
        generator=generator,
        cache_dir=cache_dir,
    )
    ov2 = ev["overall"]
    ov1 = ev["turn1_overall"]
    bl1 = ev["turn1_by_language"]
    bl2 = ev["by_language"]
    t2s = ev["turn2_stats"]
    return {
        "comp_bpb": float(bpb_res["completion_bpb"]),
        "overall_bpb": float(bpb_res["overall_bpb"]),
        "turn1_pass_at_1": float(ov1["pass_at_1"]),
        "turn1_passed_count": int(ov1["pass_at_1_count"]),
        "turn2_pass_at_1": float(ov2["pass_at_1"]),
        "turn2_passed_count": int(ov2["pass_at_1_count"]),
        "rust_1t_pass_at_1": float(bl1.get("rust", {}).get("pass_at_1", 0.0)),
        "ts_1t_pass_at_1": float(bl1.get("typescript", {}).get("pass_at_1", 0.0)),
        "rust_2t_pass_at_1": float(bl2.get("rust", {}).get("pass_at_1", 0.0)),
        "ts_2t_pass_at_1": float(bl2.get("typescript", {}).get("pass_at_1", 0.0)),
        "pass_at_1": float(ov2["pass_at_1"]),
        "passed_count": int(ov2["pass_at_1_count"]),
        "total_val": len(val_select_tasks),
        "turn1_apply_at_1": float(ov1["apply_at_1"]),
        "turn1_compile_at_1": float(ov1["compile_at_1"]),
        "turn2_compile_at_1": float(ov2["compile_at_1"]),
        "mean_reward": float(ov2["mean_reward_at_1"]),
        "turn1_cheat_count": int(t2s["turn1_cheat_count"]),
        "turn2_cheat_count": int(t2s["turn2_cheat_count"]),
        "cheat_count": int(t2s["turn1_cheat_count"] + t2s["turn2_cheat_count"]),
        "turn2_triggered": int(t2s["triggered_count"]),
        "turn2_recovered": int(t2s["total_recovered"]),
        "case_a_triggered": int(t2s["case_a_compile_fail_triggered"]),
        "case_a_recovered": int(t2s["case_a_recovered"]),
        "case_b_triggered": int(t2s["case_b_apply_fail_triggered"]),
        "case_b_recovered": int(t2s["case_b_recovered"]),
    }


def run_phase7_rft_sft_training(
    cfg: TrainConfig,
    params_init: dict[str, Any],
    train_shards: str | Path,
    val_shards: str | Path,
    val_select_tasks: Sequence[RepairTask],
    *,
    entropy_model_cfg: EntropyModelConfig | None = None,
    entropy_params: dict[str, Any] | None = None,
    generator: BatchedByteGenerator | None = None,
    eval_every: int = 15,
    max_new_bytes: int = 160,
    max_prompt_bytes: int = DEFAULT_TURN2_MAX_PROMPT_BYTES,
    verify_workers: int = 12,
    max_bpb_degradation: float = 0.015,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run Phase 7 completion-weighted RFT3 + 2-turn `<|diag|>` SFT with 0-cheat 1T+2T val selection."""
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

    v0 = _eval_phase7_val_point(
        cfg,
        params_pure,
        val_shards,
        val_select_tasks,
        entropy_model_cfg=entropy_model_cfg,
        entropy_params=entropy_params,
        generator=gen,
        max_new_bytes=max_new_bytes,
        max_prompt_bytes=max_prompt_bytes,
        verify_workers=verify_workers,
        cache_dir=cache_dir,
    )
    val_curve.append({"step": 0, **v0})
    init_comp_bpb = float(v0["comp_bpb"])
    clean_init = v0["turn1_cheat_count"] == 0 and v0["turn2_cheat_count"] == 0
    best_t2 = float(v0["turn2_pass_at_1"]) if clean_init else -1.0
    best_t1 = float(v0["turn1_pass_at_1"]) if clean_init else -1.0
    best_bpb = float(v0["comp_bpb"]) if clean_init else math.inf
    best_reward = float(v0["mean_reward"]) if clean_init else -math.inf
    best_step = 0
    best_params_host: dict[str, Any] = jax.tree_util.tree_map(lambda x: jax.device_get(x), params_pure)
    print(
        f"[p7-val] step=  0/{cfg.max_steps} | 1T={v0['turn1_pass_at_1']*100:5.1f}% ({v0['turn1_passed_count']}/{v0['total_val']}) "
        f"| 2T={v0['turn2_pass_at_1']*100:5.1f}% ({v0['turn2_passed_count']}/{v0['total_val']}, +{v0['turn2_recovered']} rec: A={v0['case_a_recovered']} B={v0['case_b_recovered']}) "
        f"| comp_bpb={v0['comp_bpb']:.4f} | cheat={v0['turn1_cheat_count']}/{v0['turn2_cheat_count']}",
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
                    f"[p7-sft] step={step:4d}/{cfg.max_steps} | loss={loss_val:.4f} "
                    f"| comp_bpb={comp_bpb_val:.4f} | lr={lr_m:.2e}/{lr_a:.2e} "
                    f"| gnorm={gnorm:.3f} | step_s={step_s:.2f}s",
                    flush=True,
                )

            if step % max(eval_every, 1) == 0 or step == cfg.max_steps:
                vr = _eval_phase7_val_point(
                    cfg,
                    params_pure,
                    val_shards,
                    val_select_tasks,
                    entropy_model_cfg=entropy_model_cfg,
                    entropy_params=entropy_params,
                    generator=gen,
                    max_new_bytes=max_new_bytes,
                    max_prompt_bytes=max_prompt_bytes,
                    verify_workers=verify_workers,
                    cache_dir=cache_dir,
                )
                val_curve.append({"step": step, **vr})
                accepted = should_accept_phase7_checkpoint(
                    turn2_pass_at_1=vr["turn2_pass_at_1"],
                    turn1_pass_at_1=vr["turn1_pass_at_1"],
                    comp_bpb=vr["comp_bpb"],
                    mean_reward=vr["mean_reward"],
                    turn1_cheat_count=vr["turn1_cheat_count"],
                    turn2_cheat_count=vr["turn2_cheat_count"],
                    best_turn2_pass_at_1=best_t2,
                    best_turn1_pass_at_1=best_t1,
                    best_comp_bpb=best_bpb,
                    best_mean_reward=best_reward,
                    init_comp_bpb=init_comp_bpb,
                    max_bpb_degradation=max_bpb_degradation,
                )
                tag = ""
                if accepted:
                    best_t2 = float(vr["turn2_pass_at_1"])
                    best_t1 = float(vr["turn1_pass_at_1"])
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
                    f"[p7-val] step={step:4d}/{cfg.max_steps} | 1T={vr['turn1_pass_at_1']*100:5.1f}% ({vr['turn1_passed_count']}/{vr['total_val']}) "
                    f"| 2T={vr['turn2_pass_at_1']*100:5.1f}% ({vr['turn2_passed_count']}/{vr['total_val']}, +{vr['turn2_recovered']} rec: A={vr['case_a_recovered']} B={vr['case_b_recovered']}) "
                    f"| comp_bpb={vr['comp_bpb']:.4f} | cheat={vr['turn1_cheat_count']}/{vr['turn2_cheat_count']}{tag}",
                    flush=True,
                )
    finally:
        if hasattr(loader, "close"):
            loader.close()

    final_params = jax.tree_util.tree_map(lambda x: jnp.asarray(x), best_params_host)
    return {
        "params": final_params,
        "best_step": best_step,
        "best_val_turn1_pass_at_1": round(best_t1, 5),
        "best_val_turn2_pass_at_1": round(best_t2, 5),
        "best_val_comp_bpb": round(best_bpb, 5),
        "init_val_comp_bpb": round(init_comp_bpb, 5),
        "non_finite_steps": non_finite_steps,
        "val_curve": val_curve,
        "history": history,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


@dataclasses.dataclass(frozen=True)
class Turn2PromptRecord:
    """Serializable Turn-2 failure prompt paired with its original `RepairTask` for RLOO."""

    task: RepairTask
    case: Turn2Case
    base_code: str
    turn2_diag: str
    prompt_bytes: bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task.to_dict(),
            "case": str(self.case),
            "base_code": self.base_code,
            "turn2_diag": self.turn2_diag,
            "prompt_bytes_b64": base64.b64encode(self.prompt_bytes).decode("ascii"),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Turn2PromptRecord:
        return cls(
            task=RepairTask.from_dict(data["task"]),
            case=data["case"],
            base_code=str(data["base_code"]),
            turn2_diag=str(data["turn2_diag"]),
            prompt_bytes=base64.b64decode(str(data["prompt_bytes_b64"]).encode("ascii")),
        )


def save_turn2_prompt_records(records: Sequence[Turn2PromptRecord], path: str | Path) -> Path:
    """Write `Turn2PromptRecord` items to a UTF-8 JSONL file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
    return out_path


def load_turn2_prompt_records(path: str | Path) -> list[Turn2PromptRecord]:
    """Load `Turn2PromptRecord` items from a UTF-8 JSONL file."""
    in_path = Path(path)
    out: list[Turn2PromptRecord] = []
    with open(in_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(Turn2PromptRecord.from_dict(json.loads(line)))
    return out


def build_phase7b_balanced_joint_tasks(
    *,
    turn1_self_tasks: Sequence[RepairTask],
    turn1_unsolved_gold_tasks: Sequence[RepairTask],
    turn2_self_tasks: Sequence[RepairTask],
    turn2_gold_tasks: Sequence[RepairTask],
    retention_tasks: Sequence[RepairTask] = (),
    turn1_self_weight: int = 2,
    turn1_gold_weight: int = 1,
    turn2_self_weight: int = 3,
    turn2_gold_weight: int = 1,
    max_turn2_ratio: float = 0.38,
    max_retention_ratio: float = 0.12,
    seed: int = 742,
) -> tuple[list[RepairTask], dict[str, Any]]:
    """Build TS-balanced Phase 7B Joint SFT mixture preserving strong Turn-1 RFT anchor.

    Explicitly balances Rust vs TypeScript inside the Turn-2 slice (upsampling the minority
    language's verified 0-cheat self-Turn-2 trajectories and balancing Gold Turn-2) while
    capping overall Turn-2 share at `max_turn2_ratio` so Turn-1 mastery is never eroded.
    """
    rng = np.random.default_rng(seed)
    t1_list: list[RepairTask] = []
    for _ in range(max(0, int(turn1_self_weight))):
        t1_list.extend(turn1_self_tasks)
    for _ in range(max(0, int(turn1_gold_weight))):
        t1_list.extend(turn1_unsolved_gold_tasks)

    # Language-balance Turn-2 self-rollout copies
    t2_self_rs = [t for t in turn2_self_tasks if t.language == "rust"]
    t2_self_ts = [t for t in turn2_self_tasks if t.language == "typescript"]
    t2_gold_rs = [t for t in turn2_gold_tasks if t.language == "rust"]
    t2_gold_ts = [t for t in turn2_gold_tasks if t.language == "typescript"]

    def _expand_balanced(
        rs_pool: Sequence[RepairTask],
        ts_pool: Sequence[RepairTask],
        base_w: int,
        max_upsample_ratio: float = 3.0,
    ) -> tuple[list[RepairTask], list[RepairTask]]:
        if base_w <= 0:
            return [], []
        rs_out: list[RepairTask] = []
        ts_out: list[RepairTask] = []
        for _ in range(base_w):
            rs_out.extend(rs_pool)
            ts_out.extend(ts_pool)
        if rs_out and ts_out:
            target = max(len(rs_out), len(ts_out))
            if len(ts_out) < target:
                cap = int(math.ceil(len(ts_out) * max_upsample_ratio))
                need = min(target, cap) - len(ts_out)
                if need > 0:
                    idx = rng.choice(len(ts_pool), size=need, replace=True)
                    ts_out.extend(ts_pool[int(i)] for i in idx)
            elif len(rs_out) < target:
                cap = int(math.ceil(len(rs_out) * max_upsample_ratio))
                need = min(target, cap) - len(rs_out)
                if need > 0:
                    idx = rng.choice(len(rs_pool), size=need, replace=True)
                    rs_out.extend(rs_pool[int(i)] for i in idx)
        return rs_out, ts_out

    s_rs, s_ts = _expand_balanced(t2_self_rs, t2_self_ts, turn2_self_weight, max_upsample_ratio=3.0)
    g_rs, g_ts = _expand_balanced(t2_gold_rs, t2_gold_ts, turn2_gold_weight, max_upsample_ratio=2.0)

    # Combine Turn-2 and equalize total Rust vs TS Turn-2 copies.
    t2_rs = [*s_rs, *g_rs]
    t2_ts = [*s_ts, *g_ts]
    if t2_rs and t2_ts:
        min_side = min(len(t2_rs), len(t2_ts))
        max_side = max(len(t2_rs), len(t2_ts))
        # Trim slight excess if > 1.15x minority side so Turn-2 stays closely 50/50.
        limit_side = int(math.ceil(min_side * 1.10))
        if len(t2_rs) > limit_side and max_side == len(t2_rs):
            keep = rng.choice(len(t2_rs), size=limit_side, replace=False)
            t2_rs = [t2_rs[int(i)] for i in keep]
        elif len(t2_ts) > limit_side and max_side == len(t2_ts):
            keep = rng.choice(len(t2_ts), size=limit_side, replace=False)
            t2_ts = [t2_ts[int(i)] for i in keep]

    # Respect max_turn2_ratio relative to Turn-1 anchor.
    t2_combined = [*t2_rs, *t2_ts]
    if t1_list and t2_combined and 0.0 < max_turn2_ratio < 1.0:
        max_t2 = int(math.floor(len(t1_list) * max_turn2_ratio / max(1.0 - max_turn2_ratio, 1e-6)))
        if len(t2_combined) > max_t2 and max_t2 >= 2:
            half = max_t2 // 2
            if t2_rs and t2_ts:
                n_r = min(half, len(t2_rs))
                n_t = min(max_t2 - n_r, len(t2_ts))
                r_idx = rng.choice(len(t2_rs), size=n_r, replace=False)
                t_idx = rng.choice(len(t2_ts), size=n_t, replace=False)
                t2_combined = [t2_rs[int(i)] for i in r_idx] + [t2_ts[int(i)] for i in t_idx]
            else:
                idx = rng.choice(len(t2_combined), size=max_t2, replace=False)
                t2_combined = [t2_combined[int(i)] for i in idx]

    mixed = [*t1_list, *t2_combined]
    retention_selected: list[RepairTask] = []
    if retention_tasks and max_retention_ratio > 0.0 and mixed:
        max_ret = int(math.floor(len(mixed) * max_retention_ratio / max(1.0 - max_retention_ratio, 1e-6)))
        if max_ret > 0:
            rs_ret = [t for t in retention_tasks if t.language == "rust"]
            ts_ret = [t for t in retention_tasks if t.language == "typescript"]
            half = min(max_ret // 2, len(rs_ret), len(ts_ret))
            if half > 0:
                r_idx = rng.choice(len(rs_ret), size=half, replace=False)
                t_idx = rng.choice(len(ts_ret), size=half, replace=False)
                retention_selected.extend(rs_ret[int(i)] for i in r_idx)
                retention_selected.extend(ts_ret[int(i)] for i in t_idx)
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
        "turn1_total_copies": len(t1_list),
        "turn2_total_copies": len(t2_combined),
        "turn2_ratio": round(len(t2_combined) / float(max(len(shuffled), 1)), 4),
        "turn2_by_language": dict(sorted(Counter(t.language for t in t2_combined).items())),
        "turn2_by_case": dict(
            sorted(Counter(str(t.metadata.get("turn2_case", "?")) for t in t2_combined).items())
        ),
        "turn2_by_source": dict(
            sorted(Counter(str(t.metadata.get("turn2_source", "?")) for t in t2_combined).items())
        ),
        "retention_copies": len(retention_selected),
        "by_language": dict(sorted(Counter(t.language for t in shuffled).items())),
    }
    return shuffled, stats


def compute_exact_categorical_kl(
    new_logits: jax.Array,
    ref_logits: jax.Array,
    mask: jax.Array,
) -> jax.Array:
    """Compute exact forward KL `KL(p_ref || p_new)` over the 256-byte vocab on masked positions."""
    ref_lp = jax.nn.log_softmax(ref_logits.astype(jnp.float32), axis=-1)
    new_lp = jax.nn.log_softmax(new_logits.astype(jnp.float32), axis=-1)
    ref_p = jnp.exp(ref_lp)
    kl_tok = jnp.sum(ref_p * (ref_lp - new_lp), axis=-1)
    kl_tok = jnp.maximum(kl_tok, 0.0)
    mask_f = mask.astype(jnp.float32)
    denom = jnp.sum(mask_f)
    return jnp.where(denom > 0.0, jnp.sum(kl_tok * mask_f) / jnp.maximum(denom, 1.0), 0.0)


def make_kl_sft_train_step(
    graphdef: nnx.GraphDef,
    rest_state: nnx.State,
    tx: optax.GradientTransformation,
    *,
    mtp_weights: tuple[float, ...],
    prompt_loss_weight: float = 0.05,
    kl_coef: float = 0.08,
    grad_accum_steps: int = 1,
    donate: bool = True,
):
    """Compile a pure-JAX KL-anchored SFT step (`L_sft + kl_coef * KL(p_ref || p_theta)`).

    Exact categorical forward KL over BLT's 256-byte vocab on horizon-0 completion bytes
    anchors the policy to frozen `rft-r2` without Monte-Carlo variance or VRAM blowup.
    """
    if grad_accum_steps < 1:
        raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}")

    def _micro_loss_fn(
        p_pure: dict[str, Any],
        ref_pure: dict[str, Any],
        micro_batch: dict[str, jax.Array],
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        byte_ids = micro_batch["byte_ids"]
        patch_ids = micro_batch["patch_ids"]
        patch_mask = micro_batch["patch_mask"]
        pbi = micro_batch.get("patch_byte_indices")
        pbm = micro_batch.get("patch_byte_mask")

        model = nnx.merge(graphdef, nnx.State(p_pure), rest_state)
        mtp_logits = model(
            byte_ids,
            patch_ids,
            patch_mask,
            patch_byte_indices=pbi,
            patch_byte_mask=pbm,
        )
        sft_loss, metrics = compute_mtp_loss(
            mtp_logits,
            byte_ids,
            mtp_weights=mtp_weights,
            prompt_loss_weight=prompt_loss_weight,
        )

        ref_model = nnx.merge(graphdef, nnx.State(ref_pure), rest_state)
        ref_mtp_logits = jax.lax.stop_gradient(
            ref_model(
                byte_ids,
                patch_ids,
                patch_mask,
                patch_byte_indices=pbi,
                patch_byte_mask=pbm,
            )
        )
        targets = byte_ids[:, 1:].astype(jnp.int32)
        valid = (targets != PAD_BYTE) & (byte_ids[:, :-1] != PAD_BYTE)
        comp_mask = compute_repair_completion_mask(byte_ids)[:, 1:] & valid
        kl_loss = compute_exact_categorical_kl(
            mtp_logits[:, :-1, 0, :],
            ref_mtp_logits[:, :-1, 0, :],
            comp_mask,
        )
        total_loss = sft_loss + jnp.asarray(float(kl_coef), dtype=jnp.float32) * kl_loss
        out_metrics = dict(metrics)
        out_metrics["sft_loss"] = sft_loss
        out_metrics["kl_loss"] = kl_loss
        out_metrics["loss"] = total_loss
        return total_loss, out_metrics

    donate_argnums = (0, 1) if donate else ()

    @functools.partial(jax.jit, donate_argnums=donate_argnums)
    def train_step(
        params_pure: dict[str, Any],
        opt_state: Any,
        ref_pure: dict[str, Any],
        batch: dict[str, jax.Array],
    ) -> tuple[dict[str, Any], Any, dict[str, jax.Array]]:
        if grad_accum_steps == 1:
            (_, metrics), grads = jax.value_and_grad(_micro_loss_fn, has_aux=True)(
                params_pure, ref_pure, batch
            )
            grads_fp32 = jax.tree_util.tree_map(lambda g: g.astype(jnp.float32), grads)
        else:
            zero_grads = jax.tree_util.tree_map(
                lambda p: jnp.zeros_like(p, dtype=jnp.float32), params_pure
            )

            def _accum_body(
                acc_grads: dict[str, Any], micro_batch: dict[str, jax.Array]
            ) -> tuple[dict[str, Any], dict[str, jax.Array]]:
                (_, micro_metrics), micro_grads = jax.value_and_grad(_micro_loss_fn, has_aux=True)(
                    params_pure, ref_pure, micro_batch
                )
                next_grads = jax.tree_util.tree_map(
                    lambda a, g: a + g.astype(jnp.float32), acc_grads, micro_grads
                )
                return next_grads, micro_metrics

            summed_grads, stacked_metrics = jax.lax.scan(_accum_body, zero_grads, batch)
            inv_g = jnp.asarray(1.0 / float(grad_accum_steps), dtype=jnp.float32)
            grads_fp32 = jax.tree_util.tree_map(lambda g: g * inv_g, summed_grads)
            metrics = {
                k: (jnp.sum(v) if k == "valid_bytes" else jnp.mean(v))
                for k, v in stacked_metrics.items()
            }

        updates, new_opt_state = tx.update(grads_fp32, opt_state, params_pure)
        new_params = optax.apply_updates(params_pure, updates)
        metrics = dict(metrics)
        metrics["grad_norm"] = optax.tree.norm(grads_fp32)
        return new_params, new_opt_state, metrics

    return train_step


def should_accept_phase7b_checkpoint(
    *,
    turn2_pass_at_1: float,
    turn1_pass_at_1: float,
    ts_turn2_pass_at_1: float,
    comp_bpb: float,
    mean_reward: float,
    turn1_cheat_count: int,
    turn2_cheat_count: int,
    best_turn2_pass_at_1: float,
    best_turn1_pass_at_1: float,
    best_comp_bpb: float,
    best_mean_reward: float,
    init_comp_bpb: float,
    max_bpb_degradation: float = 0.015,
    min_ts_turn2_pass_at_1: float = 0.0,
) -> bool:
    """Strict 0-cheat, BPB-non-degradation, and TS-non-regression checkpoint selection."""
    if int(turn1_cheat_count) != 0 or int(turn2_cheat_count) != 0:
        return False
    if not (
        math.isfinite(turn2_pass_at_1)
        and math.isfinite(turn1_pass_at_1)
        and math.isfinite(ts_turn2_pass_at_1)
        and math.isfinite(comp_bpb)
    ):
        return False
    if math.isfinite(init_comp_bpb) and comp_bpb > init_comp_bpb + float(max_bpb_degradation):
        return False
    if ts_turn2_pass_at_1 + 1e-6 < float(min_ts_turn2_pass_at_1):
        return False
    return should_accept_phase7_checkpoint(
        turn2_pass_at_1=turn2_pass_at_1,
        turn1_pass_at_1=turn1_pass_at_1,
        comp_bpb=comp_bpb,
        mean_reward=mean_reward,
        turn1_cheat_count=turn1_cheat_count,
        turn2_cheat_count=turn2_cheat_count,
        best_turn2_pass_at_1=best_turn2_pass_at_1,
        best_turn1_pass_at_1=best_turn1_pass_at_1,
        best_comp_bpb=best_comp_bpb,
        best_mean_reward=best_mean_reward,
        init_comp_bpb=init_comp_bpb,
        max_bpb_degradation=max_bpb_degradation,
    )


def run_phase7b_kl_sft_training(
    cfg: TrainConfig,
    params_init: dict[str, Any],
    train_shards: str | Path,
    val_shards: str | Path,
    val_select_tasks: Sequence[RepairTask],
    *,
    params_ref: dict[str, Any] | None = None,
    kl_coef: float = 0.08,
    entropy_model_cfg: EntropyModelConfig | None = None,
    entropy_params: dict[str, Any] | None = None,
    generator: BatchedByteGenerator | None = None,
    eval_every: int = 15,
    max_new_bytes: int = 160,
    max_prompt_bytes: int = DEFAULT_TURN2_MAX_PROMPT_BYTES,
    verify_workers: int = 12,
    exec_timeout: float = DEFAULT_EXEC_TIMEOUT,
    include_case_b_anchor_hint: bool = True,
    allow_unique_offset: bool = False,
    max_bpb_degradation: float = 0.015,
    max_ts_drop: float = 0.0625,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run Phase 7B KL-anchored Joint SFT from `rft-r2` with strict 0-cheat + TS-balanced Val selection."""
    t0 = time.perf_counter()
    model = build_model(cfg)
    graphdef, _, rest_state = nnx.split(model, nnx.Param, ...)
    params_pure = jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), params_init)
    # Keep frozen reference weights in bf16 on device (~1.0 GB VRAM for 500M) for zero host transfers.
    ref_src = params_ref if params_ref is not None else params_init
    ref_pure_bf16 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.bfloat16), ref_src)

    tx, schedules = build_optimizer(params_pure, cfg.optim)
    opt_state = tx.init(params_pure)

    loader = create_shard_loader(
        train_shards,
        cfg.batch_size,
        shuffle=True,
        seed=cfg.seed,
        cache_dir=cache_dir,
    )
    train_step = make_kl_sft_train_step(
        graphdef,
        rest_state,
        tx,
        mtp_weights=cfg.model.mtp_weights,
        prompt_loss_weight=cfg.prompt_loss_weight,
        kl_coef=kl_coef,
        grad_accum_steps=cfg.grad_accum_steps,
        donate=True,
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

    v0 = _eval_phase7_val_point(
        cfg,
        params_pure,
        val_shards,
        val_select_tasks,
        entropy_model_cfg=entropy_model_cfg,
        entropy_params=entropy_params,
        generator=gen,
        max_new_bytes=max_new_bytes,
        max_prompt_bytes=max_prompt_bytes,
        verify_workers=verify_workers,
        include_case_b_anchor_hint=include_case_b_anchor_hint,
        allow_unique_offset=allow_unique_offset,
        exec_timeout=exec_timeout,
        cache_dir=cache_dir,
    )
    val_curve.append({"step": 0, **v0})
    init_comp_bpb = float(v0["comp_bpb"])
    min_ts_guard = max(0.0, float(v0["ts_2t_pass_at_1"]) - float(max_ts_drop))
    clean_init = v0["turn1_cheat_count"] == 0 and v0["turn2_cheat_count"] == 0
    best_t2 = float(v0["turn2_pass_at_1"]) if clean_init else -1.0
    best_t1 = float(v0["turn1_pass_at_1"]) if clean_init else -1.0
    best_bpb = float(v0["comp_bpb"]) if clean_init else math.inf
    best_reward = float(v0["mean_reward"]) if clean_init else -math.inf
    best_step = 0
    best_params_host: dict[str, Any] = jax.tree_util.tree_map(lambda x: jax.device_get(x), params_pure)
    print(
        f"[p7b-kl-val] step=  0/{cfg.max_steps} | 1T={v0['turn1_pass_at_1']*100:5.1f}% "
        f"(RS={v0['rust_1t_pass_at_1']*100:4.1f}% TS={v0['ts_1t_pass_at_1']*100:4.1f}%) | "
        f"2T={v0['turn2_pass_at_1']*100:5.1f}% ({v0['turn2_passed_count']}/{v0['total_val']}: "
        f"RS={v0['rust_2t_pass_at_1']*100:4.1f}% TS={v0['ts_2t_pass_at_1']*100:4.1f}%, "
        f"+{v0['turn2_recovered']} A={v0['case_a_recovered']} B={v0['case_b_recovered']}) | "
        f"comp_bpb={v0['comp_bpb']:.4f} | cheat={v0['turn1_cheat_count']}/{v0['turn2_cheat_count']}",
        flush=True,
    )

    try:
        for step in range(1, cfg.max_steps + 1):
            ts0 = time.perf_counter()
            batch = _next_step_batch(loader, cfg.grad_accum_steps)
            params_pure, opt_state, metrics = train_step(params_pure, opt_state, ref_pure_bf16, batch)

            loss_val = float(metrics["loss"])
            sft_val = float(metrics["sft_loss"])
            kl_val = float(metrics["kl_loss"])
            bpb_val = float(metrics["bpb"])
            comp_bpb_val = float(metrics.get("completion_bpb", bpb_val))
            gnorm = float(metrics["grad_norm"])
            if not (math.isfinite(loss_val) and math.isfinite(kl_val) and math.isfinite(gnorm)):
                non_finite_steps += 1
            lr_m = float(schedules["muon"](step - 1))
            lr_a = float(schedules["adamw"](step - 1))
            step_s = max(time.perf_counter() - ts0, 1e-6)
            history.append(
                {
                    "step": step,
                    "loss": round(loss_val, 5),
                    "sft_loss": round(sft_val, 5),
                    "kl_loss": round(kl_val, 5),
                    "completion_bpb": round(comp_bpb_val, 5),
                    "grad_norm": round(gnorm, 4),
                    "lr_muon": lr_m,
                    "lr_adamw": lr_a,
                    "step_s": round(step_s, 3),
                }
            )
            if step == 1 or step % max(cfg.log_every, 1) == 0 or step == cfg.max_steps:
                print(
                    f"[p7b-kl-sft] step={step:4d}/{cfg.max_steps} | loss={loss_val:.4f} "
                    f"(sft={sft_val:.4f}, kl={kl_val:.4f}) | comp_bpb={comp_bpb_val:.4f} "
                    f"| lr={lr_m:.2e}/{lr_a:.2e} | gnorm={gnorm:.3f} | step_s={step_s:.2f}s",
                    flush=True,
                )

            if step % max(eval_every, 1) == 0 or step == cfg.max_steps:
                vr = _eval_phase7_val_point(
                    cfg,
                    params_pure,
                    val_shards,
                    val_select_tasks,
                    entropy_model_cfg=entropy_model_cfg,
                    entropy_params=entropy_params,
                    generator=gen,
                    max_new_bytes=max_new_bytes,
                    max_prompt_bytes=max_prompt_bytes,
                    verify_workers=verify_workers,
                    include_case_b_anchor_hint=include_case_b_anchor_hint,
                    allow_unique_offset=allow_unique_offset,
                    exec_timeout=exec_timeout,
                    cache_dir=cache_dir,
                )
                val_curve.append({"step": step, **vr})
                accepted = should_accept_phase7b_checkpoint(
                    turn2_pass_at_1=vr["turn2_pass_at_1"],
                    turn1_pass_at_1=vr["turn1_pass_at_1"],
                    ts_turn2_pass_at_1=vr["ts_2t_pass_at_1"],
                    comp_bpb=vr["comp_bpb"],
                    mean_reward=vr["mean_reward"],
                    turn1_cheat_count=vr["turn1_cheat_count"],
                    turn2_cheat_count=vr["turn2_cheat_count"],
                    best_turn2_pass_at_1=best_t2,
                    best_turn1_pass_at_1=best_t1,
                    best_comp_bpb=best_bpb,
                    best_mean_reward=best_reward,
                    init_comp_bpb=init_comp_bpb,
                    max_bpb_degradation=max_bpb_degradation,
                    min_ts_turn2_pass_at_1=min_ts_guard,
                )
                tag = ""
                if accepted:
                    best_t2 = float(vr["turn2_pass_at_1"])
                    best_t1 = float(vr["turn1_pass_at_1"])
                    best_bpb = float(vr["comp_bpb"])
                    best_reward = float(vr["mean_reward"])
                    best_step = step
                    best_params_host = jax.tree_util.tree_map(lambda x: jax.device_get(x), params_pure)
                    tag = " *BEST*"
                elif vr["cheat_count"] > 0:
                    tag = " [REJECTED:CHEAT]"
                elif vr["ts_2t_pass_at_1"] + 1e-6 < min_ts_guard:
                    tag = " [REJECTED:TS_DROP]"
                elif vr["comp_bpb"] > init_comp_bpb + max_bpb_degradation:
                    tag = " [REJECTED:BPB_DRIFT]"
                print(
                    f"[p7b-kl-val] step={step:4d}/{cfg.max_steps} | 1T={vr['turn1_pass_at_1']*100:5.1f}% "
                    f"(RS={vr['rust_1t_pass_at_1']*100:4.1f}% TS={vr['ts_1t_pass_at_1']*100:4.1f}%) | "
                    f"2T={vr['turn2_pass_at_1']*100:5.1f}% ({vr['turn2_passed_count']}/{vr['total_val']}: "
                    f"RS={vr['rust_2t_pass_at_1']*100:4.1f}% TS={vr['ts_2t_pass_at_1']*100:4.1f}%, "
                    f"+{vr['turn2_recovered']} A={vr['case_a_recovered']} B={vr['case_b_recovered']}) | "
                    f"comp_bpb={vr['comp_bpb']:.4f} | cheat={vr['turn1_cheat_count']}/{vr['turn2_cheat_count']}{tag}",
                    flush=True,
                )
    finally:
        if hasattr(loader, "close"):
            loader.close()

    final_params = jax.tree_util.tree_map(lambda x: jnp.asarray(x), best_params_host)
    return {
        "params": final_params,
        "best_step": best_step,
        "best_val_turn1_pass_at_1": round(best_t1, 5),
        "best_val_turn2_pass_at_1": round(best_t2, 5),
        "best_val_comp_bpb": round(best_bpb, 5),
        "init_val_comp_bpb": round(init_comp_bpb, 5),
        "kl_coef": float(kl_coef),
        "non_finite_steps": non_finite_steps,
        "val_curve": val_curve,
        "history": history,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


@dataclasses.dataclass
class Turn2RLOOConfig:
    """Hyperparameters for On-Policy Turn-2 Case A+B RLOO (`strict_pass` + KL anchor)."""

    num_steps: int = 24
    prompts_per_step: int = 8
    group_size: int = 4
    ppo_epochs: int = 1
    micro_batch_size: int = 4
    clip_eps: float = 0.2
    kl_coef: float = 0.08
    learning_rate: float = 8.0e-6
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    temperature: float = 0.72
    top_p: float = 0.95
    seq_len: int = 1024
    max_patches: int = 384
    max_new_bytes: int = 160
    max_prompt_bytes: int = DEFAULT_TURN2_MAX_PROMPT_BYTES
    verify_workers: int = 12
    exec_timeout: float = DEFAULT_EXEC_TIMEOUT
    include_case_b_anchor_hint: bool = True
    allow_unique_offset: bool = False
    eval_every: int = 6
    max_bpb_degradation: float = 0.015
    max_ts_drop: float = 0.0625
    seed: int = 742


def _sample_balanced_turn2_records(
    records: Sequence[Turn2PromptRecord],
    count: int,
    rng: np.random.Generator,
) -> list[Turn2PromptRecord]:
    """Sample a language-balanced (Rust/TS) and Case A/B-aware mini-batch of Turn-2 prompts."""
    buckets = {
        ("rust", "compile_fail"): [r for r in records if r.task.language == "rust" and r.case == "compile_fail"],
        ("rust", "apply_fail"): [r for r in records if r.task.language == "rust" and r.case != "compile_fail"],
        ("typescript", "compile_fail"): [r for r in records if r.task.language == "typescript" and r.case == "compile_fail"],
        ("typescript", "apply_fail"): [r for r in records if r.task.language == "typescript" and r.case != "compile_fail"],
    }
    rs_all = [r for r in records if r.task.language == "rust"]
    ts_all = [r for r in records if r.task.language == "typescript"]

    out: list[Turn2PromptRecord] = []
    if all(buckets.values()) and count >= 4:
        q = count // 4
        rem = count - 4 * q
        keys = list(buckets.keys())
        for idx, k in enumerate(keys):
            n_k = q + (1 if idx < rem else 0)
            pool = buckets[k]
            picks = rng.choice(len(pool), size=n_k, replace=len(pool) < n_k)
            out.extend(pool[int(i)] for i in picks)
    elif rs_all and ts_all:
        n_r = count // 2
        n_t = count - n_r
        r_idx = rng.choice(len(rs_all), size=n_r, replace=len(rs_all) < n_r)
        t_idx = rng.choice(len(ts_all), size=n_t, replace=len(ts_all) < n_t)
        out.extend(rs_all[int(i)] for i in r_idx)
        out.extend(ts_all[int(i)] for i in t_idx)
    else:
        idx = rng.choice(len(records), size=count, replace=len(records) < count)
        out.extend(records[int(i)] for i in idx)
    rng.shuffle(out)
    return out


def run_turn2_rloo_training(
    cfg: TrainConfig,
    rloo_cfg: Turn2RLOOConfig,
    params_init: dict[str, Any],
    turn2_records: Sequence[Turn2PromptRecord],
    val_shards: str | Path,
    val_select_tasks: Sequence[RepairTask],
    *,
    params_ref: dict[str, Any] | None = None,
    entropy_model_cfg: EntropyModelConfig | None = None,
    entropy_params: dict[str, Any] | None = None,
    generator: BatchedByteGenerator | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run On-Policy Turn-2 Case A+B RLOO (`strict_pass` 0-cheat reward + frozen KL anchor)."""
    t0 = time.perf_counter()
    total_rollouts = rloo_cfg.prompts_per_step * rloo_cfg.group_size
    if total_rollouts % rloo_cfg.micro_batch_size != 0:
        raise ValueError(
            f"prompts_per_step * group_size ({total_rollouts}) must be divisible by micro_batch_size ({rloo_cfg.micro_batch_size})"
        )
    if not turn2_records:
        raise ValueError("turn2_records must be non-empty")

    params_pure = jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), _as_pure_dict(params_init))
    ref_src = _as_pure_dict(params_ref) if params_ref is not None else _as_pure_dict(params_init)
    params_ref_host = jax.tree_util.tree_map(
        lambda x: np.array(jax.device_get(x), dtype=np.float32, copy=True), ref_src
    )

    rlvr_equiv = RLVRConfig(
        num_steps=rloo_cfg.num_steps,
        prompts_per_step=rloo_cfg.prompts_per_step,
        group_size=rloo_cfg.group_size,
        ppo_epochs=rloo_cfg.ppo_epochs,
        micro_batch_size=rloo_cfg.micro_batch_size,
        advantage_mode="rloo",
        length_norm="token",
        clip_eps=rloo_cfg.clip_eps,
        kl_coef=rloo_cfg.kl_coef,
        learning_rate=rloo_cfg.learning_rate,
        weight_decay=rloo_cfg.weight_decay,
        grad_clip_norm=rloo_cfg.grad_clip_norm,
        seq_len=rloo_cfg.seq_len,
        max_patches=rloo_cfg.max_patches,
        max_new_bytes=rloo_cfg.max_new_bytes,
    )
    tx = build_rlvr_optimizer(rlvr_equiv)
    opt_state = tx.init(params_pure)
    compute_logprobs_fn, grpo_update_step = make_rlvr_fns(
        cfg.model,
        tx,
        clip_eps=rloo_cfg.clip_eps,
        kl_coef=rloo_cfg.kl_coef,
        length_norm="token",
        norm_const_bytes=rloo_cfg.max_new_bytes,
        use_dynamic_loss_scale=False,
    )

    gen = generator or BatchedByteGenerator(
        cfg.model,
        batch_size=total_rollouts,
        seq_len=rloo_cfg.seq_len,
        max_patches=rloo_cfg.max_patches,
        entropy_model_cfg=entropy_model_cfg if entropy_params is not None else None,
    )
    ent_batch_fn = gen._entropy_batch_fn if entropy_params is not None else None
    pure_ent = _as_pure_dict(entropy_params) if entropy_params is not None else None
    rng = np.random.default_rng(rloo_cfg.seed)
    num_mb = total_rollouts // rloo_cfg.micro_batch_size

    v0 = _eval_phase7_val_point(
        cfg,
        params_pure,
        val_shards,
        val_select_tasks,
        entropy_model_cfg=entropy_model_cfg,
        entropy_params=entropy_params,
        generator=gen,
        max_new_bytes=rloo_cfg.max_new_bytes,
        max_prompt_bytes=rloo_cfg.max_prompt_bytes,
        verify_workers=rloo_cfg.verify_workers,
        include_case_b_anchor_hint=rloo_cfg.include_case_b_anchor_hint,
        allow_unique_offset=rloo_cfg.allow_unique_offset,
        exec_timeout=rloo_cfg.exec_timeout,
        cache_dir=cache_dir,
    )
    val_curve: list[dict[str, Any]] = [{"step": 0, **v0}]
    history: list[dict[str, Any]] = []
    init_comp_bpb = float(v0["comp_bpb"])
    min_ts_guard = max(0.0, float(v0["ts_2t_pass_at_1"]) - float(rloo_cfg.max_ts_drop))
    clean_init = v0["turn1_cheat_count"] == 0 and v0["turn2_cheat_count"] == 0
    best_t2 = float(v0["turn2_pass_at_1"]) if clean_init else -1.0
    best_t1 = float(v0["turn1_pass_at_1"]) if clean_init else -1.0
    best_bpb = float(v0["comp_bpb"]) if clean_init else math.inf
    best_reward = float(v0["mean_reward"]) if clean_init else -math.inf
    best_step = 0
    best_params_host: dict[str, Any] = jax.tree_util.tree_map(lambda x: jax.device_get(x), params_pure)
    skipped_zero_var = 0

    print(
        f"[p7b-rloo-val] step=  0/{rloo_cfg.num_steps} | 1T={v0['turn1_pass_at_1']*100:5.1f}% "
        f"(RS={v0['rust_1t_pass_at_1']*100:4.1f}% TS={v0['ts_1t_pass_at_1']*100:4.1f}%) | "
        f"2T={v0['turn2_pass_at_1']*100:5.1f}% ({v0['turn2_passed_count']}/{v0['total_val']}: "
        f"RS={v0['rust_2t_pass_at_1']*100:4.1f}% TS={v0['ts_2t_pass_at_1']*100:4.1f}%, "
        f"+{v0['turn2_recovered']} A={v0['case_a_recovered']} B={v0['case_b_recovered']}) | "
        f"comp_bpb={v0['comp_bpb']:.4f} | cheat={v0['turn1_cheat_count']}/{v0['turn2_cheat_count']}",
        flush=True,
    )

    for step in range(1, rloo_cfg.num_steps + 1):
        ts0 = time.perf_counter()
        step_recs = _sample_balanced_turn2_records(turn2_records, rloo_cfg.prompts_per_step, rng)
        exp_tasks: list[RepairTask] = []
        exp_bases: list[str] = []
        exp_prompts: list[bytes] = []
        exp_seeds: list[int] = []
        for p_i, rec in enumerate(step_recs):
            for g_i in range(rloo_cfg.group_size):
                exp_tasks.append(rec.task)
                exp_bases.append(rec.base_code)
                exp_prompts.append(rec.prompt_bytes)
                exp_seeds.append(rloo_cfg.seed * 1000 + step * 100 + p_i * 17 + g_i)

        gen_results = gen.generate_batch(
            params_pure,
            exp_prompts,
            max_new_bytes=rloo_cfg.max_new_bytes,
            temperature=rloo_cfg.temperature,
            top_p=rloo_cfg.top_p,
            seeds=exp_seeds,
            entropy_params=pure_ent,
            tau=cfg.packer.entropy_threshold,
            delta_tau=cfg.packer.delta_threshold,
        )
        cands = [extract_repair_completion(r.generated_bytes) for r in gen_results]
        vers = verify_hunk_turn2_batch(
            exp_tasks,
            exp_bases,
            cands,
            reward_profile="strict_pass",
            run_tests=True,
            allow_unique_offset=rloo_cfg.allow_unique_offset,
            max_workers=rloo_cfg.verify_workers,
            exec_timeout=rloo_cfg.exec_timeout,
        )
        rewards = np.asarray([v.reward for v in vers], dtype=np.float32)
        advantages = compute_group_advantages(rewards, rloo_cfg.group_size, mode="rloo", adv_clip=3.0)

        pass_rate = float(np.mean([1.0 if v.passed else 0.0 for v in vers]))
        apply_rate = float(np.mean([1.0 if v.patch_applied else 0.0 for v in vers]))
        cheat_rate = float(np.mean([1.0 if v.is_cheat else 0.0 for v in vers]))
        mean_reward = float(np.mean(rewards))

        loss_val = 0.0
        kl_val = 0.0
        gnorm = 0.0
        updated = False
        if float(np.max(np.abs(advantages))) > 1e-6:
            packed = pack_rollouts_for_rlvr(
                exp_prompts,
                [r.generated_bytes for r in gen_results],
                [r.stopped_on_eos for r in gen_results],
                seq_len=rloo_cfg.seq_len,
                max_patches=rloo_cfg.max_patches,
                max_patch_len=cfg.packer.max_patch_len,
                tau=cfg.packer.entropy_threshold,
                delta_tau=cfg.packer.delta_threshold,
                entropy_batch_fn=ent_batch_fn,
                entropy_params=pure_ent,
            )
            mb_b = packed["byte_ids"].reshape(num_mb, rloo_cfg.micro_batch_size, rloo_cfg.seq_len)
            mb_p = packed["patch_ids"].reshape(num_mb, rloo_cfg.micro_batch_size, rloo_cfg.seq_len)
            mb_m = packed["patch_mask"].reshape(num_mb, rloo_cfg.micro_batch_size, rloo_cfg.max_patches)
            mb_adv = advantages.reshape(num_mb, rloo_cfg.micro_batch_size)

            old_lps = []
            ref_lps = []
            params_ref_dev = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float32), params_ref_host)
            for m_i in range(num_mb):
                b_j = jnp.asarray(mb_b[m_i], dtype=jnp.int32)
                p_j = jnp.asarray(mb_p[m_i], dtype=jnp.int32)
                m_j = jnp.asarray(mb_m[m_i], dtype=jnp.bool_)
                olp, _ = compute_logprobs_fn(params_pure, b_j, p_j, m_j)
                rlp, _ = compute_logprobs_fn(params_ref_dev, b_j, p_j, m_j)
                old_lps.append(jax.lax.stop_gradient(olp))
                ref_lps.append(jax.lax.stop_gradient(rlp))
            del params_ref_dev

            micro_batches = {
                "byte_ids": jnp.asarray(mb_b, dtype=jnp.int32),
                "patch_ids": jnp.asarray(mb_p, dtype=jnp.int32),
                "patch_mask": jnp.asarray(mb_m, dtype=jnp.bool_),
                "old_logprobs": jnp.stack(old_lps, axis=0),
                "ref_logprobs": jnp.stack(ref_lps, axis=0),
                "advantages": jnp.asarray(mb_adv, dtype=jnp.float32),
            }
            for _ in range(rloo_cfg.ppo_epochs):
                params_pure, opt_state, metrics = grpo_update_step(params_pure, opt_state, micro_batches)
                loss_val = float(metrics["loss"])
                kl_val = float(metrics["kl"])
                gnorm = float(metrics["grad_norm"])
            updated = True
        else:
            skipped_zero_var += 1

        step_s = round(time.perf_counter() - ts0, 2)
        history.append(
            {
                "step": step,
                "updated": updated,
                "pass_rate": round(pass_rate, 4),
                "apply_rate": round(apply_rate, 4),
                "cheat_rate": round(cheat_rate, 4),
                "mean_reward": round(mean_reward, 4),
                "loss": round(loss_val, 5),
                "kl": round(kl_val, 5),
                "grad_norm": round(gnorm, 4),
                "step_s": step_s,
            }
        )
        print(
            f"[p7b-rloo] step={step:3d}/{rloo_cfg.num_steps} | pass={pass_rate*100:5.1f}% "
            f"| apply={apply_rate*100:5.1f}% | rew={mean_reward:+.3f} | cheat={cheat_rate*100:4.1f}% "
            f"| kl={kl_val:.4f} | gnorm={gnorm:.3f} | upd={updated} | {step_s:.1f}s",
            flush=True,
        )

        if step % max(rloo_cfg.eval_every, 1) == 0 or step == rloo_cfg.num_steps:
            vr = _eval_phase7_val_point(
                cfg,
                params_pure,
                val_shards,
                val_select_tasks,
                entropy_model_cfg=entropy_model_cfg,
                entropy_params=entropy_params,
                generator=gen,
                max_new_bytes=rloo_cfg.max_new_bytes,
                max_prompt_bytes=rloo_cfg.max_prompt_bytes,
                verify_workers=rloo_cfg.verify_workers,
                include_case_b_anchor_hint=rloo_cfg.include_case_b_anchor_hint,
                allow_unique_offset=rloo_cfg.allow_unique_offset,
                exec_timeout=rloo_cfg.exec_timeout,
                cache_dir=cache_dir,
            )
            val_curve.append({"step": step, **vr})
            accepted = should_accept_phase7b_checkpoint(
                turn2_pass_at_1=vr["turn2_pass_at_1"],
                turn1_pass_at_1=vr["turn1_pass_at_1"],
                ts_turn2_pass_at_1=vr["ts_2t_pass_at_1"],
                comp_bpb=vr["comp_bpb"],
                mean_reward=vr["mean_reward"],
                turn1_cheat_count=vr["turn1_cheat_count"],
                turn2_cheat_count=vr["turn2_cheat_count"],
                best_turn2_pass_at_1=best_t2,
                best_turn1_pass_at_1=best_t1,
                best_comp_bpb=best_bpb,
                best_mean_reward=best_reward,
                init_comp_bpb=init_comp_bpb,
                max_bpb_degradation=rloo_cfg.max_bpb_degradation,
                min_ts_turn2_pass_at_1=min_ts_guard,
            )
            tag = ""
            if accepted:
                best_t2 = float(vr["turn2_pass_at_1"])
                best_t1 = float(vr["turn1_pass_at_1"])
                best_bpb = float(vr["comp_bpb"])
                best_reward = float(vr["mean_reward"])
                best_step = step
                best_params_host = jax.tree_util.tree_map(lambda x: jax.device_get(x), params_pure)
                tag = " *BEST*"
            elif vr["cheat_count"] > 0:
                tag = " [REJECTED:CHEAT]"
            elif vr["ts_2t_pass_at_1"] + 1e-6 < min_ts_guard:
                tag = " [REJECTED:TS_DROP]"
            elif vr["comp_bpb"] > init_comp_bpb + rloo_cfg.max_bpb_degradation:
                tag = " [REJECTED:BPB_DRIFT]"
            print(
                f"[p7b-rloo-val] step={step:3d}/{rloo_cfg.num_steps} | 1T={vr['turn1_pass_at_1']*100:5.1f}% "
                f"(RS={vr['rust_1t_pass_at_1']*100:4.1f}% TS={vr['ts_1t_pass_at_1']*100:4.1f}%) | "
                f"2T={vr['turn2_pass_at_1']*100:5.1f}% ({vr['turn2_passed_count']}/{vr['total_val']}: "
                f"RS={vr['rust_2t_pass_at_1']*100:4.1f}% TS={vr['ts_2t_pass_at_1']*100:4.1f}%, "
                f"+{vr['turn2_recovered']} A={vr['case_a_recovered']} B={vr['case_b_recovered']}) | "
                f"comp_bpb={vr['comp_bpb']:.4f} | cheat={vr['turn1_cheat_count']}/{vr['turn2_cheat_count']}{tag}",
                flush=True,
            )

    final_params = jax.tree_util.tree_map(lambda x: jnp.asarray(x), best_params_host)
    return {
        "params": final_params,
        "best_step": best_step,
        "best_val_turn1_pass_at_1": round(best_t1, 5),
        "best_val_turn2_pass_at_1": round(best_t2, 5),
        "best_val_comp_bpb": round(best_bpb, 5),
        "init_val_comp_bpb": round(init_comp_bpb, 5),
        "skipped_zero_var_steps": skipped_zero_var,
        "val_curve": val_curve,
        "history": history,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
