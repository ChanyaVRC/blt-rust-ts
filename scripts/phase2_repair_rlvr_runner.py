#!/usr/bin/env python3
"""Colab L4/T4 end-to-end Phase 2 runner: 30M Entropy Repack, Mid-training, RLVR, & 3-Stage Eval.

Subcommands:
  - `mid-stage`: Repack repair shards with 30M ByteEntropyModel -> Stage 0 Base 150M eval
                 -> Repair Mid-training (with periodic val BPB & best checkpoint selection)
                 -> Stage 1 Mid-trained 150M eval -> upload weights & reports to GCS.
  - `rlvr-stage`: Deterministic GRPO RLVR from Mid-trained 150M weights using real rustc/tsc
                  + unit tests + anti-cheat rewards -> Stage 2 RLVR 150M eval
                  -> render full 3-stage comparison JSON & Markdown report -> upload to GCS.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from flax import nnx  # noqa: E402

from blt_rust_ts.data_pipeline import create_shard_loader  # noqa: E402
from blt_rust_ts.gcs_io import (  # noqa: E402
    ensure_local_file,
    is_gcs_uri,
    join_uri,
    read_bytes,
    uri_exists,
    write_bytes,
)
from blt_rust_ts.generate import BatchedByteGenerator  # noqa: E402
from blt_rust_ts.model.config import EntropyModelConfig, TrainConfig, load_train_config  # noqa: E402
from blt_rust_ts.optim import build_optimizer  # noqa: E402
from blt_rust_ts.patcher import ByteEntropyModel  # noqa: E402
from blt_rust_ts.repack import load_params_npz, repack_bltshard_dir, save_params_npz  # noqa: E402
from blt_rust_ts.repair.dataset import pack_tasks_to_bltshard  # noqa: E402
from blt_rust_ts.repair.eval_harness import (  # noqa: E402
    evaluate_repair_bpb,
    evaluate_repair_tasks,
    render_three_stage_markdown,
)
from blt_rust_ts.repair.protocol import load_repair_tasks  # noqa: E402
from blt_rust_ts.rft import (  # noqa: E402
    RFTCollectConfig,
    build_rft_mixed_tasks,
    collect_rft_rollouts,
    run_rft_sft_training,
)
from blt_rust_ts.rlvr import RLVRConfig, run_rlvr_training  # noqa: E402
from blt_rust_ts.train import (  # noqa: E402
    _next_step_batch,
    build_model,
    detect_recommended_dtype,
    init_loss_scale_state,
    make_train_step,
)


def _count_non_finite(params_pure: dict[str, Any]) -> int:
    bad = 0
    for leaf in jax.tree_util.tree_leaves(params_pure):
        arr = jnp.asarray(leaf)
        bad += int(jnp.sum(~jnp.isfinite(arr)))
    return bad


def _apply_dtype_and_attn(cfg: TrainConfig, dtype: str, attention_impl: str) -> str:
    resolved = detect_recommended_dtype() if dtype == "auto" else dtype
    cfg.model.dtype = resolved
    cfg.model.hash_embed.dtype = resolved
    cfg.model.local_codec.dtype = resolved
    cfg.model.global_trunk.dtype = resolved
    cfg.entropy_model.dtype = resolved
    if resolved == "fp16":
        cfg.optim.use_dynamic_loss_scale = True
    cfg.model.local_codec.attention_impl = attention_impl
    cfg.model.global_trunk.attention_impl = attention_impl
    cfg.entropy_model.attention_impl = attention_impl
    return resolved


def _load_entropy_model(
    entropy_config: str | Path,
    entropy_weights: str | Path,
    *,
    dtype: str,
    attention_impl: str,
    cache_dir: str | Path | None,
) -> tuple[EntropyModelConfig, dict[str, Any]]:
    ent_cfg = load_train_config(entropy_config).entropy_model
    ent_cfg.dtype = dtype
    ent_cfg.attention_impl = attention_impl
    abstract_ent = nnx.eval_shape(lambda: ByteEntropyModel(ent_cfg, rngs=nnx.Rngs(0)))
    ent_template = nnx.to_pure_dict(nnx.state(abstract_ent, nnx.Param))
    ent_params = load_params_npz(entropy_weights, ent_template, cache_dir=cache_dir)
    return ent_cfg, ent_params


def _load_blt_params(
    cfg: TrainConfig,
    weights_uri: str | Path,
    *,
    cache_dir: str | Path | None,
) -> dict[str, Any]:
    abstract_m = nnx.eval_shape(lambda: build_model(cfg))
    template = nnx.to_pure_dict(nnx.state(abstract_m, nnx.Param))
    params = load_params_npz(weights_uri, template, cache_dir=cache_dir)
    bad = _count_non_finite(params)
    if bad != 0:
        raise RuntimeError(f"Loaded weights {weights_uri} contain {bad} non-finite values!")
    return params


def _upload_dir_files(local_dir: Path, dst_gcs: str) -> None:
    for f in sorted(local_dir.rglob("*")):
        if f.is_file():
            rel = f.relative_to(local_dir).as_posix()
            write_bytes(join_uri(dst_gcs, rel), f.read_bytes())


def _repack_split_if_needed(
    src_raw_split: str,
    dst_ent_split: str,
    local_out: Path,
    *,
    ent_cfg: EntropyModelConfig,
    ent_params: dict[str, Any],
    tau: float,
    delta_tau: float,
    max_patches: int,
    max_patch_len: int,
    cache_dir: str | Path | None,
    overwrite: bool = False,
) -> dict[str, Any]:
    manifest_uri = join_uri(dst_ent_split, "manifest.json")
    if not overwrite and is_gcs_uri(dst_ent_split) and uri_exists(manifest_uri):
        print(f"[repack] Reusing existing 30M-repacked shards at {dst_ent_split}", flush=True)
        return json.loads(read_bytes(manifest_uri).decode("utf-8"))

    local_out.mkdir(parents=True, exist_ok=True)
    stats = repack_bltshard_dir(
        src_raw_split,
        local_out,
        entropy_model_cfg=ent_cfg,
        params_pure=ent_params,
        tau=tau,
        delta_tau=delta_tau,
        max_patch_len=max_patch_len,
        max_patches=max_patches,
        batch_size=16,
        cache_dir=cache_dir,
    )
    manifest = {
        "shards": list(stats.get("shard_names", [])),
        "metadata": {
            "tau": tau,
            "delta_tau": delta_tau,
            "max_patches": max_patches,
            "max_patch_len": max_patch_len,
            "stats": {k: v for k, v in stats.items() if k != "shard_names"},
        },
    }
    (local_out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if is_gcs_uri(dst_ent_split):
        _upload_dir_files(local_out, dst_ent_split)
    print(f"[repack] Repacked {src_raw_split} -> {dst_ent_split}: {stats}", flush=True)
    return manifest


def run_mid_training_with_val(
    cfg: TrainConfig,
    params_init: dict[str, Any],
    train_shards: str | Path,
    val_shards: str | Path,
    *,
    eval_every: int = 50,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run Repair Mid-training with periodic held-out completion BPB tracking & best-val selection."""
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

    history: list[dict[str, Any]] = []
    val_curve: list[dict[str, Any]] = []
    non_finite_steps = 0

    best_comp_bpb = math.inf
    best_step = 0
    best_params_host: dict[str, Any] | None = None

    # Record initial (step 0) val BPB before any mid-training updates.
    val0 = evaluate_repair_bpb(cfg, params_pure, val_shards, batch_size=cfg.batch_size, cache_dir=cache_dir)
    val_curve.append({"step": 0, **val0})
    print(
        f"[mid-val] step=  0/{cfg.max_steps} | comp_bpb={val0['completion_bpb']:.4f} "
        f"| overall_bpb={val0['overall_bpb']:.4f}",
        flush=True,
    )

    try:
        for step in range(1, cfg.max_steps + 1):
            t0 = time.perf_counter()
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
            step_s = max(time.perf_counter() - t0, 1e-6)
            lr_m = float(schedules["muon"](step - 1))
            lr_a = float(schedules["adamw"](step - 1))

            rec = {
                "step": step,
                "loss": round(loss_val, 5),
                "bpb": round(bpb_val, 5),
                "completion_bpb": round(comp_bpb_val, 5),
                "grad_norm": round(gnorm, 4),
                "lr_muon": lr_m,
                "lr_adamw": lr_a,
                "step_s": round(step_s, 3),
            }
            history.append(rec)

            if step == 1 or step % max(cfg.log_every, 1) == 0 or step == cfg.max_steps:
                print(
                    f"[mid] step={step:4d}/{cfg.max_steps} | loss={loss_val:.4f} "
                    f"| comp_bpb={comp_bpb_val:.4f} | lr={lr_m:.2e}/{lr_a:.2e} "
                    f"| gnorm={gnorm:.3f} | step_s={step_s:.2f}s",
                    flush=True,
                )

            if step % max(eval_every, 1) == 0 or step == cfg.max_steps:
                v_res = evaluate_repair_bpb(
                    cfg, params_pure, val_shards, batch_size=cfg.batch_size, cache_dir=cache_dir
                )
                val_curve.append({"step": step, **v_res})
                cbpb = float(v_res["completion_bpb"])
                improved = ""
                if math.isfinite(cbpb) and cbpb < best_comp_bpb:
                    best_comp_bpb = cbpb
                    best_step = step
                    # Keep best weights in host NumPy RAM so we never duplicate GPU VRAM.
                    best_params_host = jax.tree_util.tree_map(lambda x: jax.device_get(x), params_pure)
                    improved = " *BEST*"
                print(
                    f"[mid-val] step={step:4d}/{cfg.max_steps} | comp_bpb={cbpb:.4f} "
                    f"| overall_bpb={v_res['overall_bpb']:.4f}{improved}",
                    flush=True,
                )
    finally:
        if hasattr(loader, "close"):
            loader.close()

    final_params = (
        jax.tree_util.tree_map(lambda x: jnp.asarray(x), best_params_host)
        if best_params_host is not None
        else params_pure
    )
    return {
        "params": final_params,
        "best_step": best_step,
        "best_completion_bpb": round(best_comp_bpb, 5),
        "non_finite_steps": non_finite_steps,
        "val_curve": val_curve,
        "history": history,
    }


def cmd_mid_stage(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = load_train_config(args.config)
    resolved_dtype = _apply_dtype_and_attn(cfg, args.dtype, args.attention_impl)
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
        cfg.optim.warmup_steps = min(cfg.optim.warmup_steps, max(10, args.max_steps // 12))
        cfg.optim.stable_steps = max(0, args.max_steps // 4)
        cfg.optim.decay_steps = max(1, args.max_steps - cfg.optim.warmup_steps - cfg.optim.stable_steps)
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.grad_accum_steps is not None:
        cfg.grad_accum_steps = args.grad_accum_steps
    if args.prompt_loss_weight is not None:
        cfg.prompt_loss_weight = float(args.prompt_loss_weight)

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    ent_cfg, ent_params = _load_entropy_model(
        args.entropy_config,
        args.entropy_weights,
        dtype=resolved_dtype,
        attention_impl=args.attention_impl,
        cache_dir=cache,
    )

    # 1. Repack raw repair shards with real 30M ByteEntropyModel.
    repack_train = _repack_split_if_needed(
        join_uri(args.raw_shards_dir, "train"),
        join_uri(args.ent_shards_dir, "train"),
        work / "shards_ent" / "train",
        ent_cfg=ent_cfg,
        ent_params=ent_params,
        tau=cfg.packer.entropy_threshold,
        delta_tau=cfg.packer.delta_threshold,
        max_patches=cfg.packer.max_patches,
        max_patch_len=cfg.packer.max_patch_len,
        cache_dir=cache,
        overwrite=args.overwrite_repack,
    )
    repack_val = _repack_split_if_needed(
        join_uri(args.raw_shards_dir, "val"),
        join_uri(args.ent_shards_dir, "val"),
        work / "shards_ent" / "val",
        ent_cfg=ent_cfg,
        ent_params=ent_params,
        tau=cfg.packer.entropy_threshold,
        delta_tau=cfg.packer.delta_threshold,
        max_patches=cfg.packer.max_patches,
        max_patch_len=cfg.packer.max_patch_len,
        cache_dir=cache,
        overwrite=args.overwrite_repack,
    )

    train_shards_uri = join_uri(args.ent_shards_dir, "train")
    val_shards_uri = join_uri(args.ent_shards_dir, "val")

    eval_jsonl = ensure_local_file(args.eval_jsonl, cache_dir=cache)
    eval_tasks = load_repair_tasks(eval_jsonl)
    print(f"[stage0] Loaded {len(eval_tasks)} held-out eval tasks from {args.eval_jsonl}", flush=True)

    # Build reusable BatchedByteGenerator for Stage 0 and Stage 1 eval.
    gen = BatchedByteGenerator(
        cfg.model,
        batch_size=args.eval_batch_size,
        seq_len=cfg.packer.seq_len,
        max_patches=cfg.packer.max_patches,
        entropy_model_cfg=ent_cfg,
    )

    # 2. Stage 0: Base Evaluation (optional skip when already computed & uploaded).
    model_label = args.model_label
    base_params = _load_blt_params(cfg, args.base_weights, cache_dir=cache)
    if args.skip_base_eval:
        print(f"[stage0] Skipping Base {model_label} eval (--skip-base-eval set).", flush=True)
    else:
        stage0_report = evaluate_repair_tasks(
            cfg,
            base_params,
            eval_tasks,
            stage_name=f"Stage 0: Base {model_label}",
            repair_format=args.repair_format,
            val_shards=val_shards_uri,
            entropy_model_cfg=ent_cfg,
            entropy_params=ent_params,
            k=args.eval_k,
            gen_batch_size=args.eval_batch_size,
            seq_len=cfg.packer.seq_len,
            max_patches=cfg.packer.max_patches,
            max_new_bytes=args.max_new_bytes,
            sample_temperature=args.eval_temperature,
            seed=cfg.seed,
            verify_workers=args.verify_workers,
            generator=gen,
            cache_dir=cache,
        )
        print(
            f"[stage0] Base {model_label} ({args.repair_format}): comp_bpb={stage0_report['val_bpb']['completion_bpb']:.4f} "
            f"| apply@1={stage0_report['overall']['apply_at_1']*100:.1f}% "
            f"| compile@1={stage0_report['overall']['compile_at_1']*100:.1f}% "
            f"| pass@1={stage0_report['overall']['pass_at_1']*100:.1f}% "
            f"| pass@{args.eval_k}={stage0_report['overall']['pass_at_k']*100:.1f}% "
            f"| reward@1={stage0_report['overall']['mean_reward_at_1']:+.3f} "
            f"| cheat@1={stage0_report['overall']['cheat_rate_at_1']*100:.1f}%",
            flush=True,
        )
        s0_bytes = json.dumps(stage0_report, indent=2).encode("utf-8")
        write_bytes(work / "stage0_base_eval.json", s0_bytes)
        if args.report_gcs_dir:
            write_bytes(join_uri(args.report_gcs_dir, "stage0_base_eval.json"), s0_bytes)

    # 3. Stage 1: Repair Mid-training.
    mid_res = run_mid_training_with_val(
        cfg,
        base_params,
        train_shards_uri,
        val_shards_uri,
        eval_every=args.eval_every,
        cache_dir=cache,
    )
    mid_params = mid_res["params"]
    bad = _count_non_finite(mid_params)
    if bad != 0:
        raise RuntimeError(f"Mid-trained weights contain {bad} non-finite values!")

    saved_mid = save_params_npz(mid_params, args.export_mid_npz, compress_2d_fp16=True)
    print(
        f"[stage1] Exported Mid-trained weights (best_step={mid_res['best_step']}, "
        f"best_comp_bpb={mid_res['best_completion_bpb']:.4f}, non_finite=0) -> {saved_mid}",
        flush=True,
    )

    # 4. Stage 1: Mid-trained Evaluation.
    stage1_report = evaluate_repair_tasks(
        cfg,
        mid_params,
        eval_tasks,
        stage_name=(
            f"Stage 1: Hunk Mid-trained {model_label}"
            if args.repair_format == "hunk"
            else f"Stage 1: Repair Mid-trained {model_label}"
        ),
        repair_format=args.repair_format,
        val_shards=val_shards_uri,
        entropy_model_cfg=ent_cfg,
        entropy_params=ent_params,
        k=args.eval_k,
        gen_batch_size=args.eval_batch_size,
        seq_len=cfg.packer.seq_len,
        max_patches=cfg.packer.max_patches,
        max_new_bytes=args.max_new_bytes,
        sample_temperature=args.eval_temperature,
        seed=cfg.seed,
        verify_workers=args.verify_workers,
        generator=gen,
        cache_dir=cache,
    )
    print(
        f"[stage1] Mid {model_label} ({args.repair_format}): comp_bpb={stage1_report['val_bpb']['completion_bpb']:.4f} "
        f"| apply@1={stage1_report['overall']['apply_at_1']*100:.1f}% "
        f"| compile@1={stage1_report['overall']['compile_at_1']*100:.1f}% "
        f"| pass@1={stage1_report['overall']['pass_at_1']*100:.1f}% "
        f"| pass@{args.eval_k}={stage1_report['overall']['pass_at_k']*100:.1f}% "
        f"| reward@1={stage1_report['overall']['mean_reward_at_1']:+.3f} "
        f"| cheat@1={stage1_report['overall']['cheat_rate_at_1']*100:.1f}%",
        flush=True,
    )

    mid_summary = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dtype": resolved_dtype,
        "max_steps": cfg.max_steps,
        "best_step": mid_res["best_step"],
        "best_completion_bpb": mid_res["best_completion_bpb"],
        "non_finite_steps": mid_res["non_finite_steps"],
        "val_curve": mid_res["val_curve"],
        "repack_train": repack_train,
        "repack_val": repack_val,
        "export_mid_npz": str(saved_mid),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    s1_bytes = json.dumps(stage1_report, indent=2).encode("utf-8")
    ms_bytes = json.dumps(mid_summary, indent=2).encode("utf-8")
    write_bytes(work / "stage1_mid_eval.json", s1_bytes)
    write_bytes(work / "mid_training_summary.json", ms_bytes)
    if args.report_gcs_dir:
        write_bytes(join_uri(args.report_gcs_dir, "stage1_mid_eval.json"), s1_bytes)
        write_bytes(join_uri(args.report_gcs_dir, "mid_training_summary.json"), ms_bytes)

    print(f"[mid-stage DONE] total elapsed={time.perf_counter() - t0:.1f}s", flush=True)
    return mid_summary


def cmd_rlvr_stage(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = load_train_config(args.config)
    resolved_dtype = _apply_dtype_and_attn(cfg, args.dtype, args.attention_impl)

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    ent_cfg, ent_params = _load_entropy_model(
        args.entropy_config,
        args.entropy_weights,
        dtype=resolved_dtype,
        attention_impl=args.attention_impl,
        cache_dir=cache,
    )

    train_jsonl = ensure_local_file(args.train_rlvr_jsonl, cache_dir=cache)
    eval_jsonl = ensure_local_file(args.eval_jsonl, cache_dir=cache)
    train_tasks = load_repair_tasks(train_jsonl)
    eval_tasks = load_repair_tasks(eval_jsonl)
    val_shards_uri = join_uri(args.ent_shards_dir, "val")

    mid_params = _load_blt_params(cfg, args.mid_weights, cache_dir=cache)

    rlvr_cfg = RLVRConfig(
        num_steps=args.rlvr_steps,
        prompts_per_step=args.prompts_per_step,
        group_size=args.group_size,
        ppo_epochs=args.ppo_epochs,
        micro_batch_size=args.micro_batch_size,
        advantage_mode=args.advantage_mode,
        length_norm=args.length_norm,
        clip_eps=args.clip_eps,
        kl_coef=args.kl_coef,
        learning_rate=args.rlvr_lr,
        temperature=args.rlvr_temperature,
        top_p=args.top_p,
        seq_len=cfg.packer.seq_len,
        max_patches=cfg.packer.max_patches,
        max_new_bytes=args.max_new_bytes,
        verify_workers=args.verify_workers,
        repair_format=args.repair_format,
        reward_profile=args.reward_profile,
        eval_every=args.eval_every,
        select_best_on_val=args.select_best_on_val,
        seed=args.seed,
    )

    val_select_tasks = None
    if args.val_select_jsonl:
        vs_local = ensure_local_file(args.val_select_jsonl, cache_dir=cache)
        val_select_tasks = load_repair_tasks(vs_local)

    gen = BatchedByteGenerator(
        cfg.model,
        batch_size=max(args.eval_batch_size, rlvr_cfg.prompts_per_step * rlvr_cfg.group_size),
        seq_len=cfg.packer.seq_len,
        max_patches=cfg.packer.max_patches,
        entropy_model_cfg=ent_cfg,
    )

    rlvr_log_path = work / "rlvr_history.jsonl"
    rlvr_res = run_rlvr_training(
        cfg,
        rlvr_cfg,
        mid_params,
        train_tasks,
        val_tasks=val_select_tasks,
        entropy_model_cfg=ent_cfg,
        entropy_params=ent_params,
        export_npz=args.export_rlvr_npz,
        export_final_npz=args.export_final_npz,
        log_jsonl_path=rlvr_log_path,
        generator=gen,
    )
    rlvr_params = rlvr_res["params"]
    bad = _count_non_finite(rlvr_params)
    if bad != 0:
        raise RuntimeError(f"RLVR weights contain {bad} non-finite values!")

    # Stage 2: RLVR Held-out Eval.
    model_label = args.model_label
    stage2_report = evaluate_repair_tasks(
        cfg,
        rlvr_params,
        eval_tasks,
        stage_name=(
            f"Stage 2: Hunk RLVR {model_label}"
            if args.repair_format == "hunk"
            else f"Stage 2: RLVR {model_label}"
        ),
        repair_format=args.repair_format,
        val_shards=val_shards_uri,
        entropy_model_cfg=ent_cfg,
        entropy_params=ent_params,
        k=args.eval_k,
        gen_batch_size=gen.batch_size,
        seq_len=cfg.packer.seq_len,
        max_patches=cfg.packer.max_patches,
        max_new_bytes=args.max_new_bytes,
        sample_temperature=args.eval_temperature,
        seed=cfg.seed,
        verify_workers=args.verify_workers,
        generator=gen,
        cache_dir=cache,
    )
    print(
        f"[stage2] RLVR {model_label} ({args.repair_format}): comp_bpb={stage2_report['val_bpb']['completion_bpb']:.4f} "
        f"| apply@1={stage2_report['overall']['apply_at_1']*100:.1f}% "
        f"| compile@1={stage2_report['overall']['compile_at_1']*100:.1f}% "
        f"| pass@1={stage2_report['overall']['pass_at_1']*100:.1f}% "
        f"| pass@{args.eval_k}={stage2_report['overall']['pass_at_k']*100:.1f}% "
        f"| reward@1={stage2_report['overall']['mean_reward_at_1']:+.3f} "
        f"| cheat@1={stage2_report['overall']['cheat_rate_at_1']*100:.1f}%",
        flush=True,
    )

    rlvr_summary = {k: v for k, v in rlvr_res.items() if k not in ("params", "final_params")}
    rlvr_summary["timestamp_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    rlvr_summary["non_finite_params"] = bad
    rlvr_summary["rlvr_config"] = copy.deepcopy(rlvr_cfg.__dict__)
    rlvr_summary["elapsed_s"] = round(time.perf_counter() - t0, 2)

    s2_bytes = json.dumps(stage2_report, indent=2).encode("utf-8")
    rs_bytes = json.dumps(rlvr_summary, indent=2).encode("utf-8")
    write_bytes(work / "stage2_rlvr_eval.json", s2_bytes)
    write_bytes(work / "rlvr_summary.json", rs_bytes)
    if args.report_gcs_dir:
        write_bytes(join_uri(args.report_gcs_dir, "stage2_rlvr_eval.json"), s2_bytes)
        write_bytes(join_uri(args.report_gcs_dir, "rlvr_summary.json"), rs_bytes)
        write_bytes(join_uri(args.report_gcs_dir, "rlvr_history.jsonl"), rlvr_log_path.read_bytes())

    # Assemble 3-stage comparison report if Stage 0 & Stage 1 reports are available.
    stages: list[dict[str, Any]] = []
    for fname in ("stage0_base_eval.json", "stage1_mid_eval.json"):
        local_f = work / fname
        if local_f.is_file():
            stages.append(json.loads(local_f.read_text(encoding="utf-8")))
        elif args.report_gcs_dir and uri_exists(join_uri(args.report_gcs_dir, fname)):
            stages.append(json.loads(read_bytes(join_uri(args.report_gcs_dir, fname)).decode("utf-8")))
    stages.append(stage2_report)

    dataset_stats = None
    if args.dataset_stats_json:
        ds_local = ensure_local_file(args.dataset_stats_json, cache_dir=cache)
        dataset_stats = json.loads(ds_local.read_text(encoding="utf-8"))

    baseline_full_stages = None
    if args.full_baseline_report:
        fb_local = ensure_local_file(args.full_baseline_report, cache_dir=cache)
        fb_json = json.loads(fb_local.read_text(encoding="utf-8"))
        baseline_full_stages = fb_json.get("stages")

    full_report = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "repair_format": args.repair_format,
        "dataset_stats": dataset_stats,
        "rlvr_summary": rlvr_summary,
        "baseline_full_stages": baseline_full_stages,
        "stages": stages,
    }
    md_text = render_three_stage_markdown(
        stages,
        dataset_stats=dataset_stats,
        rlvr_summary=rlvr_summary,
        baseline_full_stages=baseline_full_stages,
    )
    fr_bytes = json.dumps(full_report, indent=2).encode("utf-8")
    md_bytes = md_text.encode("utf-8")
    write_bytes(work / "evaluation_report.json", fr_bytes)
    write_bytes(work / "evaluation_report.md", md_bytes)
    if args.report_gcs_dir:
        write_bytes(join_uri(args.report_gcs_dir, "evaluation_report.json"), fr_bytes)
        write_bytes(join_uri(args.report_gcs_dir, "evaluation_report.md"), md_bytes)

    print("\n" + md_text, flush=True)
    print(f"[rlvr-stage DONE] total elapsed={time.perf_counter() - t0:.1f}s", flush=True)
    return full_report


def cmd_rft_stage(args: argparse.Namespace) -> dict[str, Any]:
    """Run Rejection-Sampled SFT / Expert Iteration (RFT): collect -> filter -> repack -> SFT -> eval."""
    t0 = time.perf_counter()
    cfg = load_train_config(args.config)
    resolved_dtype = _apply_dtype_and_attn(cfg, args.dtype, args.attention_impl)
    cfg.max_steps = int(args.max_steps)
    cfg.optim.muon_lr = float(args.muon_lr)
    cfg.optim.adamw_lr = float(args.adamw_lr)
    cfg.optim.warmup_steps = min(cfg.optim.warmup_steps, max(8, cfg.max_steps // 12))
    cfg.optim.stable_steps = max(0, cfg.max_steps // 5)
    cfg.optim.decay_steps = max(1, cfg.max_steps - cfg.optim.warmup_steps - cfg.optim.stable_steps)
    cfg.prompt_loss_weight = float(args.prompt_loss_weight)

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    ent_cfg, ent_params = _load_entropy_model(
        args.entropy_config,
        args.entropy_weights,
        dtype=resolved_dtype,
        attention_impl=args.attention_impl,
        cache_dir=cache,
    )
    init_params = _load_blt_params(cfg, args.init_weights, cache_dir=cache)
    pool_tasks = load_repair_tasks(ensure_local_file(args.train_pool_jsonl, cache_dir=cache))
    val_select_tasks = load_repair_tasks(ensure_local_file(args.val_select_jsonl, cache_dir=cache))
    eval_tasks = load_repair_tasks(ensure_local_file(args.eval_jsonl, cache_dir=cache))
    retention_tasks = (
        load_repair_tasks(ensure_local_file(args.retention_jsonl, cache_dir=cache))
        if args.retention_jsonl
        else []
    )

    gen = BatchedByteGenerator(
        cfg.model,
        batch_size=max(int(args.eval_batch_size), int(args.rollout_batch_size)),
        seq_len=cfg.packer.seq_len,
        max_patches=cfg.packer.max_patches,
        entropy_model_cfg=ent_cfg,
    )
    collect_cfg = RFTCollectConfig(
        k=int(args.rollout_k),
        temperature=float(args.rollout_temp),
        top_p=float(args.top_p),
        min_diff_threshold=float(args.min_diff_threshold),
        max_new_bytes=int(args.rollout_max_new_bytes),
        gen_batch_size=gen.batch_size,
        verify_workers=int(args.verify_workers),
        seed=int(args.seed),
    )
    collected = collect_rft_rollouts(
        cfg,
        init_params,
        pool_tasks,
        collect_cfg,
        entropy_model_cfg=ent_cfg,
        entropy_params=ent_params,
        generator=gen,
    )
    mixed_tasks, mix_stats = build_rft_mixed_tasks(
        collected["accepted_tasks"],
        collected["unsolved_tasks"],
        retention_tasks=retention_tasks,
        self_weight=int(args.self_weight),
        unsolved_gold_weight=int(args.unsolved_gold_weight),
        seed=int(args.seed),
    )

    raw_dir = work / "rft_raw"
    ent_dir = work / "rft_ent"
    pack_tasks_to_bltshard(
        mixed_tasks,
        raw_dir / "train",
        repair_format="hunk",
        seq_len=cfg.packer.seq_len,
        max_patches=cfg.packer.max_patches,
        seed=int(args.seed),
        shuffle=True,
    )
    pack_tasks_to_bltshard(
        val_select_tasks,
        raw_dir / "val",
        repair_format="hunk",
        seq_len=cfg.packer.seq_len,
        max_patches=cfg.packer.max_patches,
        seed=int(args.seed) + 1,
        shuffle=False,
    )
    for split in ("train", "val"):
        _repack_split_if_needed(
            str(raw_dir / split),
            str(ent_dir / split),
            ent_dir / split,
            ent_cfg=ent_cfg,
            ent_params=ent_params,
            tau=cfg.packer.entropy_threshold,
            delta_tau=cfg.packer.delta_threshold,
            max_patches=cfg.packer.max_patches,
            max_patch_len=cfg.packer.max_patch_len,
            cache_dir=cache,
            overwrite=True,
        )

    rft_res = run_rft_sft_training(
        cfg,
        init_params,
        ent_dir / "train",
        ent_dir / "val",
        val_select_tasks,
        entropy_model_cfg=ent_cfg,
        entropy_params=ent_params,
        generator=gen,
        eval_every=int(args.eval_every),
        max_new_bytes=int(args.max_new_bytes),
        verify_workers=int(args.verify_workers),
        max_bpb_degradation=float(args.max_bpb_degradation),
        cache_dir=cache,
    )
    rft_params = rft_res["params"]
    bad = _count_non_finite(rft_params)
    if bad != 0:
        raise RuntimeError(f"RFT weights contain {bad} non-finite values!")
    saved_uri = save_params_npz(rft_params, args.export_rft_npz, compress_2d_fp16=True)

    eval_report = evaluate_repair_tasks(
        cfg,
        rft_params,
        eval_tasks,
        stage_name=f"RFT {args.model_label}",
        repair_format="hunk",
        val_shards=join_uri(args.ent_shards_dir, "val"),
        entropy_model_cfg=ent_cfg,
        entropy_params=ent_params,
        k=args.eval_k,
        gen_batch_size=gen.batch_size,
        seq_len=cfg.packer.seq_len,
        max_patches=cfg.packer.max_patches,
        max_new_bytes=args.max_new_bytes,
        sample_temperature=args.eval_temperature,
        seed=cfg.seed,
        verify_workers=args.verify_workers,
        generator=gen,
        cache_dir=cache,
    )
    summary = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dtype": resolved_dtype,
        "export_rft_npz": str(saved_uri),
        "non_finite_params": bad,
        "collect_stats": collected["stats"],
        "mix_stats": mix_stats,
        "best_step": rft_res["best_step"],
        "best_val_pass_at_1": rft_res["best_val_pass_at_1"],
        "best_val_comp_bpb": rft_res["best_val_comp_bpb"],
        "init_val_comp_bpb": rft_res["init_val_comp_bpb"],
        "val_curve": rft_res["val_curve"],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    write_bytes(work / "rft_summary.json", json.dumps(summary, indent=2).encode("utf-8"))
    write_bytes(work / "rft_eval.json", json.dumps(eval_report, indent=2).encode("utf-8"))
    if args.report_gcs_dir:
        write_bytes(join_uri(args.report_gcs_dir, "rft_summary.json"), json.dumps(summary, indent=2).encode("utf-8"))
        write_bytes(join_uri(args.report_gcs_dir, "rft_eval.json"), json.dumps(eval_report, indent=2).encode("utf-8"))
    return summary


def cmd_eval_stage(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate a single exported `.npz` checkpoint on Held-out Eval + Repair Val BPB."""
    t0 = time.perf_counter()
    cfg = load_train_config(args.config)
    resolved_dtype = _apply_dtype_and_attn(cfg, args.dtype, args.attention_impl)

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    ent_cfg, ent_params = _load_entropy_model(
        args.entropy_config,
        args.entropy_weights,
        dtype=resolved_dtype,
        attention_impl=args.attention_impl,
        cache_dir=cache,
    )
    eval_jsonl = ensure_local_file(args.eval_jsonl, cache_dir=cache)
    eval_tasks = load_repair_tasks(eval_jsonl)
    val_shards_uri = join_uri(args.ent_shards_dir, "val")
    params = _load_blt_params(cfg, args.weights, cache_dir=cache)

    report = evaluate_repair_tasks(
        cfg,
        params,
        eval_tasks,
        stage_name=args.stage_name,
        repair_format=args.repair_format,
        val_shards=val_shards_uri,
        entropy_model_cfg=ent_cfg,
        entropy_params=ent_params,
        k=args.eval_k,
        gen_batch_size=args.eval_batch_size,
        seq_len=cfg.packer.seq_len,
        max_patches=cfg.packer.max_patches,
        max_new_bytes=args.max_new_bytes,
        sample_temperature=args.eval_temperature,
        seed=cfg.seed,
        verify_workers=args.verify_workers,
        cache_dir=cache,
    )
    print(
        f"[eval-stage] {args.stage_name} ({args.repair_format}): comp_bpb={report['val_bpb']['completion_bpb']:.4f} "
        f"| apply@1={report['overall']['apply_at_1']*100:.1f}% "
        f"| pass@1={report['overall']['pass_at_1']*100:.1f}% "
        f"| pass@{args.eval_k}={report['overall']['pass_at_k']*100:.1f}% "
        f"| compile@1={report['overall']['compile_at_1']*100:.1f}% "
        f"| reward@1={report['overall']['mean_reward_at_1']:+.3f} "
        f"| cheat@1={report['overall']['cheat_rate_at_1']*100:.1f}% "
        f"| elapsed={time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    raw = json.dumps(report, indent=2).encode("utf-8")
    write_bytes(work / args.output_name, raw)
    if args.report_gcs_dir:
        write_bytes(join_uri(args.report_gcs_dir, args.output_name), raw)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Phase 2 150M Repair Mid-training & RLVR runner.")
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", type=str, default="configs/repair_mid_150m.yaml")
        p.add_argument("--entropy-config", type=str, default="configs/entropy_30m.yaml")
        p.add_argument("--entropy-weights", type=str, required=True)
        p.add_argument("--ent-shards-dir", type=str, required=True)
        p.add_argument("--eval-jsonl", type=str, required=True)
        p.add_argument("--report-gcs-dir", type=str, default=None)
        p.add_argument("--work-dir", type=str, default="/content/phase2_work")
        p.add_argument("--cache-dir", type=str, default="/tmp/blt_phase2_cache")
        p.add_argument("--dtype", type=str, choices=("auto", "bf16", "fp16", "fp32"), default="auto")
        p.add_argument("--attention-impl", type=str, choices=("auto", "scan", "cudnn", "xla"), default="auto")
        p.add_argument("--eval-k", type=int, default=4)
        p.add_argument("--eval-batch-size", type=int, default=16)
        p.add_argument("--eval-temperature", type=float, default=0.65)
        p.add_argument("--max-new-bytes", type=int, default=448)
        p.add_argument("--verify-workers", type=int, default=8)
        p.add_argument("--repair-format", type=str, choices=("full", "hunk"), default="full")
        p.add_argument("--model-label", type=str, default="150M")

    p_mid = sub.add_parser("mid-stage", help="Repack + Stage 0 Base Eval + Mid-training + Stage 1 Eval.")
    _add_common(p_mid)
    p_mid.add_argument("--raw-shards-dir", type=str, required=True)
    p_mid.add_argument("--base-weights", type=str, required=True)
    p_mid.add_argument("--export-mid-npz", type=str, required=True)
    p_mid.add_argument("--max-steps", type=int, default=250)
    p_mid.add_argument("--eval-every", type=int, default=50)
    p_mid.add_argument("--batch-size", type=int, default=None)
    p_mid.add_argument("--grad-accum-steps", type=int, default=None)
    p_mid.add_argument("--prompt-loss-weight", type=float, default=None)
    p_mid.add_argument("--overwrite-repack", action="store_true")
    p_mid.add_argument("--skip-base-eval", action="store_true")

    p_rlvr = sub.add_parser("rlvr-stage", help="Deterministic GRPO RLVR + Stage 2 Eval + 3-Stage Report.")
    _add_common(p_rlvr)
    p_rlvr.add_argument("--mid-weights", type=str, required=True)
    p_rlvr.add_argument("--train-rlvr-jsonl", type=str, required=True)
    p_rlvr.add_argument("--dataset-stats-json", type=str, default=None)
    p_rlvr.add_argument("--full-baseline-report", type=str, default=None)
    p_rlvr.add_argument("--export-rlvr-npz", type=str, required=True)
    p_rlvr.add_argument("--rlvr-steps", type=int, default=40)
    p_rlvr.add_argument("--prompts-per-step", type=int, default=4)
    p_rlvr.add_argument("--group-size", type=int, default=4)
    p_rlvr.add_argument("--ppo-epochs", type=int, default=2)
    p_rlvr.add_argument("--micro-batch-size", type=int, default=4)
    p_rlvr.add_argument("--advantage-mode", type=str, choices=("grpo", "rloo", "drgrpo"), default="grpo")
    p_rlvr.add_argument("--length-norm", type=str, choices=("token", "constant"), default="token")
    p_rlvr.add_argument(
        "--reward-profile",
        type=str,
        choices=("default", "hard_rlvr", "strict_pass"),
        default="default",
    )
    p_rlvr.add_argument("--val-select-jsonl", type=str, default=None)
    p_rlvr.add_argument("--eval-every", type=int, default=0)
    p_rlvr.add_argument("--select-best-on-val", action="store_true")
    p_rlvr.add_argument("--export-final-npz", type=str, default=None)
    p_rlvr.add_argument("--clip-eps", type=float, default=0.2)
    p_rlvr.add_argument("--kl-coef", type=float, default=0.04)
    p_rlvr.add_argument("--rlvr-lr", type=float, default=1.5e-5)
    p_rlvr.add_argument("--rlvr-temperature", type=float, default=0.75)
    p_rlvr.add_argument("--top-p", type=float, default=0.95)
    p_rlvr.add_argument("--seed", type=int, default=42)

    p_rft = sub.add_parser("rft-stage", help="Phase 4 Rejection-Sampled SFT / Expert Iteration (RFT).")
    _add_common(p_rft)
    p_rft.add_argument("--init-weights", type=str, required=True)
    p_rft.add_argument("--train-pool-jsonl", type=str, required=True)
    p_rft.add_argument("--val-select-jsonl", type=str, required=True)
    p_rft.add_argument("--export-rft-npz", type=str, required=True)
    p_rft.add_argument("--retention-jsonl", type=str, default=None)
    p_rft.add_argument("--rollout-k", type=int, default=4)
    p_rft.add_argument("--rollout-temp", type=float, default=0.72)
    p_rft.add_argument("--top-p", type=float, default=0.95)
    p_rft.add_argument("--rollout-batch-size", type=int, default=48)
    p_rft.add_argument("--rollout-max-new-bytes", type=int, default=128)
    p_rft.add_argument("--min-diff-threshold", type=float, default=0.85)
    p_rft.add_argument("--self-weight", type=int, default=2)
    p_rft.add_argument("--unsolved-gold-weight", type=int, default=1)
    p_rft.add_argument("--max-steps", type=int, default=180)
    p_rft.add_argument("--muon-lr", type=float, default=1.2e-4)
    p_rft.add_argument("--adamw-lr", type=float, default=2.5e-5)
    p_rft.add_argument("--prompt-loss-weight", type=float, default=0.05)
    p_rft.add_argument("--eval-every", type=int, default=40)
    p_rft.add_argument("--max-bpb-degradation", type=float, default=0.015)
    p_rft.add_argument("--seed", type=int, default=42)

    p_ev = sub.add_parser("eval-stage", help="Evaluate a single .npz checkpoint on Held-out Eval.")
    _add_common(p_ev)
    p_ev.add_argument("--weights", type=str, required=True)
    p_ev.add_argument("--stage-name", type=str, required=True)
    p_ev.add_argument("--output-name", type=str, default="stage1_mid_eval.json")

    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = build_parser()
    args = parser.parse_args(argv)
    os.environ.setdefault("JAX_PLATFORMS", "")
    if args.command == "mid-stage":
        return cmd_mid_stage(args)
    if args.command == "rlvr-stage":
        return cmd_rlvr_stage(args)
    if args.command == "rft-stage":
        return cmd_rft_stage(args)
    if args.command == "eval-stage":
        return cmd_eval_stage(args)
    raise ValueError(f"Unknown command: {args.command!r}")


if __name__ == "__main__":
    main()
