#!/usr/bin/env python3
"""Autonomous multi-session GCS (`gs://`) relay runner for BLT-RustTS.

Subcommands designed for headless Colab L4/T4/TPU relay execution (`colab exec`):
  - `upload-dir`: Idempotently upload a local directory tree to `gs://<bucket>/<prefix>`.
  - `repack-to-gcs`: Repack `.bltshard` splits locally using the 30M `ByteEntropyModel`
    and upload repacked shards + `manifest.json` to GCS (skipping populated splits).
  - `train-leg`: Run one resumable training leg (`--resume latest`, `--session-steps`,
    optional `--init-weights`, optional `--export-npz`), evaluate held-out validation
    BPB via `val_loader.next_batch()`, run byte-level completion probes via
    `ByteGenerator`, and emit `report_step_<step>.json` + `latest_report.json`
    locally and optionally to `--report-gcs-dir`.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import optax  # noqa: E402
from flax import nnx  # noqa: E402

from blt_rust_ts.bytes import PAD_BYTE, ControlByte, encode_segments  # noqa: E402
from blt_rust_ts.data_pipeline import (  # noqa: E402
    _discover_bltshard_paths,
    create_shard_loader,
)
from blt_rust_ts.eval.bpb import LN2, BPBReport  # noqa: E402
from blt_rust_ts.gcs_io import (  # noqa: E402
    cache_path_for_uri,
    ensure_local_file,
    is_gcs_uri,
    join_uri,
    list_uris_with_sizes,
    upload_file,
    uri_basename,
    uri_exists,
    write_bytes,
)
from blt_rust_ts.generate import ByteGenerator  # noqa: E402
from blt_rust_ts.model.config import TrainConfig, load_train_config  # noqa: E402
from blt_rust_ts.patcher import ByteEntropyModel  # noqa: E402
from blt_rust_ts.repack import (  # noqa: E402
    load_params_npz,
    make_entropy_compute_fn,
    repack_single_bltshard,
)
from blt_rust_ts.train import (  # noqa: E402
    apply_cli_overrides,
    build_model,
    run_training,
)

DEFAULT_CODE_PROBES: tuple[tuple[str, str, str], ...] = (
    (
        "rust_sum_slice",
        "src/lib.rs",
        "/// Compute saturating sum of a u64 slice.\npub fn sum_u64(xs: &[u64]) -> u64 {\n",
    ),
    (
        "ts_match_prefix",
        "src/router.ts",
        "export function matchPrefix(path: string, prefix: string): boolean {\n",
    ),
    (
        "rust_token_enum",
        "src/parser.rs",
        "#[derive(Debug, Clone, PartialEq, Eq)]\npub enum Token {\n",
    ),
)


def upload_dir_to_gcs(
    local_dir: str | Path,
    gcs_uri: str,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Idempotently upload all files under `local_dir` to `gcs_uri`."""
    if not is_gcs_uri(gcs_uri):
        raise ValueError(f"--gcs-uri must start with gs://, got {gcs_uri!r}")
    root = Path(local_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Local directory not found: {root}")

    existing_sizes: dict[str, int] = (
        {} if overwrite else list_uris_with_sizes(gcs_uri, recursive=True)
    )
    local_files = sorted(p for p in root.rglob("*") if p.is_file())

    uploaded = 0
    skipped = 0
    uploaded_bytes = 0
    skipped_bytes = 0

    for local_file in local_files:
        rel_posix = local_file.relative_to(root).as_posix()
        target_uri = join_uri(gcs_uri, rel_posix)
        local_sz = int(local_file.stat().st_size)

        if not overwrite and existing_sizes.get(target_uri) == local_sz:
            skipped += 1
            skipped_bytes += local_sz
            continue

        upload_file(local_file, target_uri, overwrite=True)
        uploaded += 1
        uploaded_bytes += local_sz

    return {
        "local_dir": str(root),
        "gcs_uri": gcs_uri.rstrip("/"),
        "total_files": len(local_files),
        "uploaded": uploaded,
        "skipped": skipped,
        "uploaded_bytes": uploaded_bytes,
        "skipped_bytes": skipped_bytes,
        "overwrite": overwrite,
    }


def _safe_discover_bltshards(uri: str) -> list[str]:
    try:
        return _discover_bltshard_paths(uri)
    except FileNotFoundError:
        return []


def _resolve_repack_splits(src_shards: str, dst_gcs_dir: str) -> tuple[bool, list[tuple[str, str, str]]]:
    """Detect `(train, val, val_compat)` split layout vs single-directory layout."""
    split_entries: list[tuple[str, str, str]] = []
    for split_name in ("train", "val", "val_compat"):
        src_split = join_uri(src_shards, split_name)
        if _safe_discover_bltshards(src_split):
            split_entries.append((split_name, src_split, join_uri(dst_gcs_dir, split_name)))
    if split_entries:
        return True, split_entries
    return False, [("default", src_shards, dst_gcs_dir.rstrip("/"))]


def repack_to_gcs(
    src_shards: str,
    entropy_weights: str,
    dst_gcs_dir: str,
    *,
    entropy_config: str | Path = "configs/entropy_30m.yaml",
    tau: float | None = None,
    delta_tau: float | None = None,
    max_patch_len: int | None = None,
    max_patches: int | None = None,
    batch_size: int = 8,
    dtype: str | None = None,
    attention_impl: str | None = None,
    work_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Repack `.bltshard` splits locally with `ByteEntropyModel` and upload to GCS."""
    if not is_gcs_uri(dst_gcs_dir):
        raise ValueError(f"--dst-gcs-dir must start with gs://, got {dst_gcs_dir!r}")

    train_cfg = load_train_config(entropy_config)
    ent_cfg = train_cfg.entropy_model
    if dtype is not None:
        ent_cfg.dtype = dtype
    if attention_impl is not None:
        ent_cfg.attention_impl = attention_impl

    eff_tau = train_cfg.packer.entropy_threshold if tau is None else float(tau)
    eff_delta_tau = train_cfg.packer.delta_threshold if delta_tau is None else float(delta_tau)
    eff_max_patch_len = (
        train_cfg.packer.max_patch_len if max_patch_len is None else int(max_patch_len)
    )
    eff_max_patches = train_cfg.packer.max_patches if max_patches is None else int(max_patches)

    is_multi_split, splits = _resolve_repack_splits(src_shards, dst_gcs_dir)

    params_pure: dict[str, Any] | None = None
    compute_entropies_fn: Any = None
    split_reports: dict[str, Any] = {}
    any_repacked = False
    cleanup_ephemeral = work_dir is None

    def _run_in_root(staging_root: Path) -> None:
        nonlocal params_pure, compute_entropies_fn, any_repacked
        for split_name, src_split_uri, dst_split_uri in splits:
            dst_manifest_uri = join_uri(dst_split_uri, "manifest.json")
            existing_remote = list_uris_with_sizes(dst_split_uri, suffix=".bltshard", recursive=False)
            if not overwrite and uri_exists(dst_manifest_uri) and existing_remote:
                print(
                    f"[repack-to-gcs] Skipping split={split_name!r}: already populated at "
                    f"{dst_split_uri} ({len(existing_remote)} shards).",
                    flush=True,
                )
                split_reports[split_name] = {
                    "status": "skipped",
                    "src": src_split_uri,
                    "dst": dst_split_uri,
                    "existing_shards": len(existing_remote),
                }
                continue

            if params_pure is None:
                local_weights = ensure_local_file(entropy_weights, cache_dir=cache_dir)
                abstract_model = nnx.eval_shape(lambda: ByteEntropyModel(ent_cfg, rngs=nnx.Rngs(0)))
                template_pure = nnx.to_pure_dict(nnx.state(abstract_model, nnx.Param))
                params_pure = load_params_npz(local_weights, template_pure)
                compute_entropies_fn = make_entropy_compute_fn(ent_cfg)

            shard_uris = _discover_bltshard_paths(src_split_uri)
            local_split_out = staging_root / split_name
            local_split_out.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()

            total_samples = 0
            total_bytes = 0
            total_patches = 0
            observed_max_patch_len = 0
            truncated_seqs = 0
            control_violations = 0
            shard_names: list[str] = []
            uploaded = 0
            skipped = 0
            uploaded_bytes = 0
            skipped_bytes = 0

            for idx, shard_uri in enumerate(shard_uris, start=1):
                shard_name = uri_basename(shard_uri)
                shard_names.append(shard_name)
                target_uri = join_uri(dst_split_uri, shard_name)
                if not overwrite and target_uri in existing_remote and existing_remote[target_uri] > 32:
                    skipped += 1
                    skipped_bytes += existing_remote[target_uri]
                    print(
                        f"[repack-to-gcs] [{split_name} {idx}/{len(shard_uris)}] "
                        f"skip existing {shard_name}",
                        flush=True,
                    )
                    continue

                t_sh = time.perf_counter()
                out_file = local_split_out / shard_name
                st = repack_single_bltshard(
                    shard_uri,
                    out_file,
                    compute_entropies_fn=compute_entropies_fn,
                    params_pure=params_pure,
                    tau=eff_tau,
                    delta_tau=eff_delta_tau,
                    max_patch_len=eff_max_patch_len,
                    max_patches=eff_max_patches,
                    batch_size=batch_size,
                    cache_dir=cache_dir,
                )
                upload_file(out_file, target_uri, overwrite=True)
                uploaded += 1
                uploaded_bytes += int(st["file_size_bytes"])

                total_samples += int(st["samples"])
                total_bytes += int(st["total_bytes"])
                total_patches += int(st["total_patches"])
                if int(st["observed_max_patch_len"]) > observed_max_patch_len:
                    observed_max_patch_len = int(st["observed_max_patch_len"])
                truncated_seqs += int(st["truncated_seqs"])
                control_violations += int(st["control_boundary_violations"])

                sh_dt = max(time.perf_counter() - t_sh, 1e-6)
                print(
                    f"[repack-to-gcs] [{split_name} {idx}/{len(shard_uris)}] {shard_name} "
                    f"bytes={st['total_bytes']:,} mean_plen={st['mean_patch_len']:.2f} "
                    f"trunc={st['truncated_seq_ratio']*100:.2f}% ctrl_viol={st['control_boundary_violations']} "
                    f"rate={st['total_bytes']/sh_dt/1e3:.1f}KB/s ({sh_dt:.1f}s)",
                    flush=True,
                )

                if cleanup_ephemeral:
                    if out_file.exists():
                        out_file.unlink()
                    if is_gcs_uri(shard_uri):
                        cached_raw = cache_path_for_uri(shard_uri, cache_dir=cache_dir)
                        if cached_raw.exists():
                            cached_raw.unlink()

            elapsed_s = max(time.perf_counter() - t0, 1e-6)
            mean_patch_len = (float(total_bytes) / float(total_patches)) if total_patches > 0 else 0.0
            truncated_seq_ratio = (
                float(truncated_seqs) / float(total_samples) if total_samples > 0 else 0.0
            )
            stats = {
                "shards": len(shard_uris),
                "shard_names": shard_names,
                "samples": total_samples,
                "total_bytes": total_bytes,
                "total_patches": total_patches,
                "mean_patch_len": mean_patch_len,
                "observed_max_patch_len": observed_max_patch_len,
                "truncated_seq_ratio": truncated_seq_ratio,
                "control_boundary_violations": control_violations,
            }

            manifest_payload = {
                "shards": shard_names,
                "metadata": {
                    "source": src_split_uri,
                    "tau": eff_tau,
                    "delta_tau": eff_delta_tau,
                    "max_patch_len": eff_max_patch_len,
                    "max_patches": eff_max_patches,
                    "elapsed_s": round(elapsed_s, 3),
                    "stats": {k: v for k, v in stats.items() if k != "shard_names"},
                },
            }
            manifest_bytes = json.dumps(manifest_payload, indent=2).encode("utf-8")
            write_bytes(dst_manifest_uri, manifest_bytes)
            if not cleanup_ephemeral:
                (local_split_out / "manifest.json").write_bytes(manifest_bytes)

            upload_summary = {
                "local_dir": str(local_split_out),
                "gcs_uri": dst_split_uri.rstrip("/"),
                "total_files": len(shard_names) + 1,
                "uploaded": uploaded + 1,
                "skipped": skipped,
                "uploaded_bytes": uploaded_bytes + len(manifest_bytes),
                "skipped_bytes": skipped_bytes,
                "overwrite": overwrite,
            }
            any_repacked = True
            split_reports[split_name] = {
                "status": "repacked",
                "src": src_split_uri,
                "dst": dst_split_uri,
                "elapsed_s": round(elapsed_s, 3),
                "stats": stats,
                "upload": upload_summary,
            }

    if work_dir is not None:
        staging = Path(work_dir)
        staging.mkdir(parents=True, exist_ok=True)
        _run_in_root(staging)
    else:
        with tempfile.TemporaryDirectory(prefix="blt_repack_gcs_") as tmp_dir:
            _run_in_root(Path(tmp_dir))

    if is_multi_split:
        root_manifest_uri = join_uri(dst_gcs_dir, "manifest.json")
        if any_repacked or overwrite or not uri_exists(root_manifest_uri):
            root_payload = {
                "splits": sorted(split_reports.keys()),
                "tau": eff_tau,
                "delta_tau": eff_delta_tau,
                "max_patch_len": eff_max_patch_len,
                "max_patches": eff_max_patches,
                "reports": split_reports,
            }
            write_bytes(root_manifest_uri, json.dumps(root_payload, indent=2).encode("utf-8"))

    return {
        "src_shards": src_shards,
        "dst_gcs_dir": dst_gcs_dir.rstrip("/"),
        "tau": eff_tau,
        "delta_tau": eff_delta_tau,
        "multi_split": is_multi_split,
        "splits": split_reports,
    }


def evaluate_val_bpb_jitted(
    cfg: TrainConfig,
    params_pure: dict[str, Any],
    val_shards: str | Path,
    *,
    num_batches: int = 16,
    batch_size: int | None = None,
    cache_dir: str | Path | None = None,
) -> BPBReport:
    """Evaluate held-out validation BPB using `val_loader.next_batch()` (JIT-compiled)."""
    if num_batches <= 0:
        raise ValueError(f"val_batches must be > 0, got {num_batches}")

    eval_bs = cfg.batch_size if batch_size is None else int(batch_size)
    model = build_model(cfg)
    graphdef, _, rest_state = nnx.split(model, nnx.Param, ...)

    @jax.jit
    def _eval_batch(
        p_pure: dict[str, Any], batch: dict[str, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        m = nnx.merge(graphdef, nnx.State(p_pure), rest_state)
        byte_ids = batch["byte_ids"]
        if cfg.mode == "entropy":
            logits_next = m(byte_ids)[:, :-1, :].astype(jnp.float32)
        else:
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
        ce = optax.softmax_cross_entropy_with_integer_labels(logits_next, targets)
        valid_f = valid.astype(jnp.float32)
        return jnp.sum(ce * valid_f), jnp.sum(valid)

    val_loader = create_shard_loader(
        val_shards,
        eval_bs,
        shuffle=False,
        seed=cfg.seed,
        cache_dir=cache_dir,
    )
    total_nats = 0.0
    total_bytes = 0
    try:
        for _ in range(num_batches):
            # IMPORTANT: Always advance loaders via `.next_batch()`, never `next(val_loader)`.
            batch = val_loader.next_batch().as_jax()
            batch_nats, batch_bytes = _eval_batch(params_pure, batch)
            total_nats += float(batch_nats)
            total_bytes += int(batch_bytes)
    finally:
        if hasattr(val_loader, "close"):
            val_loader.close()

    mean_nll = total_nats / max(total_bytes, 1)
    return BPBReport(
        total_nats=total_nats,
        total_bytes=total_bytes,
        mean_nll=mean_nll,
        bpb=mean_nll / LN2,
        num_batches=num_batches,
    )


def run_completion_probes(
    cfg: TrainConfig,
    params_pure: dict[str, Any],
    *,
    max_new_bytes: int = 96,
    seq_len: int = 256,
    temperature: float = 0.0,
    top_p: float = 0.9,
    seed: int = 0,
    entropy_weights: str | Path | None = None,
    entropy_config: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Run deterministic byte-level Rust/TypeScript code completion probes via `ByteGenerator`."""
    if cfg.mode != "blt" or max_new_bytes <= 0:
        return []

    ent_cfg = None
    ent_params = None
    if entropy_weights is not None:
        ecfg_path = entropy_config or "configs/entropy_30m.yaml"
        ent_cfg = load_train_config(ecfg_path).entropy_model
        abstract_ent = nnx.eval_shape(lambda: ByteEntropyModel(ent_cfg, rngs=nnx.Rngs(0)))
        ent_template = nnx.to_pure_dict(nnx.state(abstract_ent, nnx.Param))
        ent_params = load_params_npz(entropy_weights, ent_template, cache_dir=cache_dir)

    generator = ByteGenerator(
        cfg.model,
        seq_len=seq_len,
        entropy_model_cfg=ent_cfg,
    )
    results: list[dict[str, Any]] = []
    for idx, (probe_name, file_path, code_prefix) in enumerate(DEFAULT_CODE_PROBES):
        prompt_bytes = encode_segments(
            [ControlByte.BOS, ControlByte.FILE, f"{file_path}\n", code_prefix]
        )
        gen = generator.generate(
            params_pure,
            prompt_bytes,
            max_new_bytes=max_new_bytes,
            temperature=temperature,
            top_p=top_p,
            seed=seed + idx,
            entropy_params=ent_params,
            tau=cfg.packer.entropy_threshold,
            delta_tau=cfg.packer.delta_threshold,
        )
        results.append(
            {
                "name": probe_name,
                "file_path": file_path,
                "prompt": code_prefix,
                "generated_text": gen.text,
                "num_generated_bytes": gen.num_generated_bytes,
                "stopped_on_eos": gen.stopped_on_eos,
            }
        )
    return results


def run_train_leg(args: argparse.Namespace) -> dict[str, Any]:
    """Execute one autonomous relay training leg, validation BPB, probes, and JSON reporting."""
    cfg = load_train_config(args.config)
    apply_cli_overrides(cfg, args)

    os.environ.setdefault("JAX_PLATFORMS", "")
    train_res = run_training(
        cfg,
        resume=args.resume,
        synthetic_data=args.synthetic_data,
        enable_async_checkpointing=not args.no_async_ckpt,
        init_weights=args.init_weights,
        session_steps=args.session_steps,
        export_npz=args.export_npz,
        shard_cache_dir=args.shard_cache_dir,
    )

    step = int(train_res["step"])
    history = train_res["history"]
    first_record = history[0] if history else None
    last_record = history[-1] if history else None

    val_report_dict: dict[str, Any] | None = None
    if args.val_shards:
        val_report = evaluate_val_bpb_jitted(
            cfg,
            train_res["params"],
            args.val_shards,
            num_batches=args.val_batches,
            batch_size=args.val_batch_size,
            cache_dir=args.shard_cache_dir,
        )
        val_report_dict = dataclasses.asdict(val_report)
        if not math.isfinite(val_report.bpb):
            print(f"[val] WARNING: non-finite val_bpb={val_report.bpb}", flush=True)
        else:
            print(
                f"[val] step={step} val_bpb={val_report.bpb:.4f} "
                f"(mean_nll={val_report.mean_nll:.4f}, bytes={val_report.total_bytes:,}, "
                f"batches={val_report.num_batches})",
                flush=True,
            )

    val_compat_report_dict: dict[str, Any] | None = None
    if getattr(args, "val_compat_shards", None):
        vc_report = evaluate_val_bpb_jitted(
            cfg,
            train_res["params"],
            args.val_compat_shards,
            num_batches=args.val_batches,
            batch_size=args.val_batch_size,
            cache_dir=args.shard_cache_dir,
        )
        val_compat_report_dict = dataclasses.asdict(vc_report)
        if not math.isfinite(vc_report.bpb):
            print(f"[val_compat] WARNING: non-finite val_compat_bpb={vc_report.bpb}", flush=True)
        else:
            print(
                f"[val_compat] step={step} val_compat_bpb={vc_report.bpb:.4f} "
                f"(mean_nll={vc_report.mean_nll:.4f}, bytes={vc_report.total_bytes:,}, "
                f"batches={vc_report.num_batches})",
                flush=True,
            )

    probes: list[dict[str, Any]] = []
    if not args.skip_probes and args.probe_max_bytes > 0 and cfg.mode == "blt":
        probes = run_completion_probes(
            cfg,
            train_res["params"],
            max_new_bytes=args.probe_max_bytes,
            seq_len=args.probe_seq_len,
            temperature=args.probe_temperature,
            seed=cfg.seed,
            entropy_weights=args.entropy_weights,
            entropy_config=args.entropy_config,
            cache_dir=args.shard_cache_dir,
        )

    report: dict[str, Any] = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "config": str(args.config),
        "name": cfg.name,
        "mode": cfg.mode,
        "start_step": int(train_res["start_step"]),
        "step": step,
        "max_steps": int(cfg.max_steps),
        "steps_executed": int(train_res["steps_executed"]),
        "session_steps": args.session_steps,
        "train_shards": cfg.shard_dir,
        "val_shards": args.val_shards,
        "val_compat_shards": getattr(args, "val_compat_shards", None),
        "ckpt_dir": cfg.checkpoint_dir,
        "exported_npz": train_res["exported_npz"],
        "data_state": train_res["data_state"],
        "non_finite_steps": int(train_res.get("non_finite_steps", 0)),
        "peak_memory_bytes": int(train_res.get("peak_memory_bytes", 0)),
        "memory_stats": train_res.get("memory_stats", {}),
        "device_info": train_res.get("device_info", {}),
        "train_first": first_record,
        "train_last": last_record,
        "val_bpb": val_report_dict,
        "val_compat_bpb": val_compat_report_dict,
        "probes": probes,
    }

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    step_report_name = f"report_step_{step}.json"
    step_report_path = report_dir / step_report_name
    latest_report_path = report_dir / "latest_report.json"

    encoded = json.dumps(report, indent=2).encode("utf-8")
    write_bytes(step_report_path, encoded)
    write_bytes(latest_report_path, encoded)

    if args.report_gcs_dir:
        if not is_gcs_uri(args.report_gcs_dir):
            raise ValueError(
                f"--report-gcs-dir must start with gs://, got {args.report_gcs_dir!r}"
            )
        write_bytes(join_uri(args.report_gcs_dir, step_report_name), encoded)
        write_bytes(join_uri(args.report_gcs_dir, "latest_report.json"), encoded)
        print(
            f"[report] Uploaded {step_report_name} and latest_report.json to {args.report_gcs_dir}",
            flush=True,
        )

    print(json.dumps(report, indent=2), flush=True)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="BLT-RustTS GCS (`gs://`) autonomous relay training CLI."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- upload-dir ---
    p_up = sub.add_parser(
        "upload-dir",
        help="Idempotently upload a local directory tree to GCS.",
    )
    p_up.add_argument("--local-dir", type=str, required=True, help="Local directory to upload.")
    p_up.add_argument("--gcs-uri", type=str, required=True, help="Destination gs://<bucket>/<prefix>.")
    p_up.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-upload files even if remote object has identical size.",
    )

    # --- repack-to-gcs ---
    p_rep = sub.add_parser(
        "repack-to-gcs",
        help="Repack `.bltshard` splits locally with ByteEntropyModel and upload to GCS.",
    )
    p_rep.add_argument(
        "--src-shards",
        type=str,
        required=True,
        help="Source shard root or directory (local path or gs:// URI).",
    )
    p_rep.add_argument(
        "--entropy-weights",
        type=str,
        required=True,
        help="Path or gs:// URI to Phase 0 `.npz` entropy model weights.",
    )
    p_rep.add_argument(
        "--entropy-config",
        type=str,
        default="configs/entropy_30m.yaml",
        help="YAML config for the ByteEntropyModel (default: configs/entropy_30m.yaml).",
    )
    p_rep.add_argument(
        "--dst-gcs-dir",
        type=str,
        required=True,
        help="Destination gs://<bucket>/<prefix> for repacked shards + manifest.json.",
    )
    p_rep.add_argument("--tau", type=float, default=None, help="Absolute entropy threshold (nats).")
    p_rep.add_argument("--delta-tau", type=float, default=None, help="Entropy jump threshold (nats).")
    p_rep.add_argument("--max-patch-len", type=int, default=None, help="Max bytes per patch (<= 16).")
    p_rep.add_argument("--max-patches", type=int, default=None, help="Max patches per sequence.")
    p_rep.add_argument("--batch-size", type=int, default=8, help="Static inference batch size.")
    p_rep.add_argument("--dtype", type=str, choices=("bf16", "fp16", "fp32"), default=None)
    p_rep.add_argument(
        "--attention-impl",
        type=str,
        choices=("auto", "scan", "cudnn", "xla"),
        default=None,
    )
    p_rep.add_argument("--work-dir", type=str, default=None, help="Optional local staging directory.")
    p_rep.add_argument("--cache-dir", type=str, default=None, help="Optional local SSD cache dir.")
    p_rep.add_argument(
        "--overwrite",
        action="store_true",
        help="Repack and overwrite splits even if already populated on GCS.",
    )

    # --- train-leg ---
    p_tr = sub.add_parser(
        "train-leg",
        help="Run one resumable relay training leg + val BPB + probes + JSON report.",
    )
    p_tr.add_argument("--config", type=str, required=True, help="Path to training YAML config.")
    p_tr.add_argument(
        "--train-shards",
        "--shard-dir",
        dest="shard_dir",
        type=str,
        default=None,
        help="Training shards directory (local path or gs:// URI).",
    )
    p_tr.add_argument(
        "--val-shards",
        type=str,
        default=None,
        help="Optional held-out validation shards directory (local path or gs:// URI).",
    )
    p_tr.add_argument(
        "--val-compat-shards",
        type=str,
        default=None,
        help="Optional Phase 0/1 compatible validation shards directory (serde + tanstack-query).",
    )
    p_tr.add_argument(
        "--ckpt-dir",
        "--checkpoint-dir",
        dest="checkpoint_dir",
        type=str,
        required=True,
        help="Orbax checkpoint directory (local path or gs:// URI).",
    )
    p_tr.add_argument("--resume", type=str, default="latest", help="Resume mode (default: latest).")
    p_tr.add_argument(
        "--init-weights",
        type=str,
        default=None,
        help="Optional .npz weights (local or gs://) used only when no Orbax checkpoint exists.",
    )
    p_tr.add_argument(
        "--session-steps",
        type=int,
        default=None,
        help="Maximum optimizer steps to run in this relay leg.",
    )
    p_tr.add_argument("--max-steps", type=int, default=None, help="Override total max steps.")
    p_tr.add_argument("--batch-size", type=int, default=None, help="Override micro-batch size.")
    p_tr.add_argument("--grad-accum-steps", type=int, default=None, help="Override grad accum steps.")
    p_tr.add_argument("--log-every", type=int, default=None, help="Override logging interval.")
    p_tr.add_argument("--checkpoint-every", type=int, default=None, help="Override save interval.")
    p_tr.add_argument("--seed", type=int, default=None, help="Override RNG seed.")
    p_tr.add_argument(
        "--dtype",
        type=str,
        choices=("auto", "bf16", "fp16", "fp32"),
        default=None,
        help="Override compute dtype.",
    )
    p_tr.add_argument("--no-remat", action="store_true", help="Disable activation rematerialization.")
    rg_group = p_tr.add_mutually_exclusive_group()
    rg_group.add_argument(
        "--remat-global",
        dest="remat_global",
        action="store_true",
        default=None,
        help="Explicitly enable Global LoomFormer activation checkpointing.",
    )
    rg_group.add_argument(
        "--no-remat-global",
        dest="remat_global",
        action="store_false",
        default=None,
        help="Disable Global LoomFormer activation checkpointing only.",
    )
    p_tr.add_argument("--seq-len", type=int, default=None, help="Override packer.seq_len.")
    p_tr.add_argument("--max-patches", type=int, default=None, help="Override packer.max_patches.")
    p_tr.add_argument(
        "--attention-impl",
        type=str,
        choices=("auto", "scan", "cudnn", "xla"),
        default="auto",
        help="Attention backend override.",
    )
    p_tr.add_argument("--synthetic-data", action="store_true", help="Use synthetic stream.")
    p_tr.add_argument(
        "--export-npz",
        type=str,
        default=None,
        help="Optional local path or gs:// URI to export fp16 .npz weights after the leg.",
    )
    p_tr.add_argument(
        "--shard-cache-dir",
        type=str,
        default=None,
        help="Local SSD cache dir for downloaded gs:// shards and weights.",
    )
    p_tr.add_argument(
        "--val-batches",
        type=int,
        default=16,
        help="Number of validation batches to evaluate via val_loader.next_batch() (default: 16).",
    )
    p_tr.add_argument(
        "--val-batch-size",
        type=int,
        default=None,
        help="Optional validation batch size (default: training micro-batch size).",
    )
    p_tr.add_argument(
        "--probe-max-bytes",
        type=int,
        default=96,
        help="Max new bytes per ByteGenerator probe (0 to disable, default: 96).",
    )
    p_tr.add_argument(
        "--probe-seq-len",
        type=int,
        default=256,
        help="Static seq_len for ByteGenerator probes (default: 256).",
    )
    p_tr.add_argument(
        "--probe-temperature",
        type=float,
        default=0.0,
        help="Sampling temperature for probes (default: 0.0 greedy).",
    )
    p_tr.add_argument("--skip-probes", action="store_true", help="Skip ByteGenerator probes.")
    p_tr.add_argument(
        "--entropy-weights",
        type=str,
        default=None,
        help="Optional .npz entropy weights for ByteGenerator probe patching.",
    )
    p_tr.add_argument(
        "--entropy-config",
        type=str,
        default=None,
        help="Optional YAML config for ByteGenerator entropy model.",
    )
    p_tr.add_argument(
        "--report-dir",
        type=str,
        default="relay_reports",
        help="Local directory for report_step_<step>.json and latest_report.json.",
    )
    p_tr.add_argument(
        "--report-gcs-dir",
        type=str,
        default=None,
        help="Optional gs://<bucket>/<prefix> to also upload JSON reports.",
    )
    p_tr.add_argument(
        "--no-async-ckpt",
        action="store_true",
        help="Disable async Orbax checkpointing (useful for synchronous debugging/tests).",
    )

    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "upload-dir":
        summary = upload_dir_to_gcs(args.local_dir, args.gcs_uri, overwrite=args.overwrite)
        print(json.dumps(summary, indent=2), flush=True)
        return summary

    if args.command == "repack-to-gcs":
        summary = repack_to_gcs(
            args.src_shards,
            args.entropy_weights,
            args.dst_gcs_dir,
            entropy_config=args.entropy_config,
            tau=args.tau,
            delta_tau=args.delta_tau,
            max_patch_len=args.max_patch_len,
            max_patches=args.max_patches,
            batch_size=args.batch_size,
            dtype=args.dtype,
            attention_impl=args.attention_impl,
            work_dir=args.work_dir,
            cache_dir=args.cache_dir,
            overwrite=args.overwrite,
        )
        print(json.dumps(summary, indent=2), flush=True)
        return summary

    if args.command == "train-leg":
        return run_train_leg(args)

    raise ValueError(f"Unknown command: {args.command!r}")


if __name__ == "__main__":
    main()
