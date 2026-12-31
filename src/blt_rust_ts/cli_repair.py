"""Local automatic Rust/TypeScript code-repair CLI (`blt-repair`).

Usage:
    blt-repair path/to/file.rs
    blt-repair path/to/file.ts --preset surgery --k 4 --apply --backup
    python -m blt_rust_ts.cli_repair path/to/file.rs --json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from blt_rust_ts.eval.verifier import CommandRunner, default_command_runner
from blt_rust_ts.repair.api_guard import DEFAULT_API_GUARD_MODE, VALID_API_GUARD_MODES
from blt_rust_ts.repair.hunk import DEFAULT_SPAN_SNAP_MODE, VALID_SPAN_SNAP_MODES, SpanSnapMode
from blt_rust_ts.repair.local_engine import (
    DEFAULT_CONFIG_REL_PATH,
    DEFAULT_ENTROPY_CONFIG_REL_PATH,
    DEFAULT_WSL_DISTRO,
    MODEL_PRESETS,
    BatchRepairOutcome,
    CandidateGeneratorFn,
    JaxRepairModel,
    RepairOutcome,
    WslGpuRepairModel,
    repair_file,
    repair_files,
    resolve_backend,
    resolve_model_paths,
    run_wsl_generate_worker,
)
from blt_rust_ts.repair.noop_ban import VALID_NOOP_BAN_MODES, resolve_noop_ban_mode


def build_parser() -> argparse.ArgumentParser:
    preset_help = "; ".join(
        f"{k}: {v['description'].replace('%', '%%')}" for k, v in MODEL_PRESETS.items()
    )
    parser = argparse.ArgumentParser(
        prog="blt-repair",
        description="Local Rust/TypeScript automatic code repair using 500M BLT-RustTS LoomFormer.",
    )
    parser.add_argument(
        "files",
        nargs="*",
        metavar="file",
        help="Path(s) to .rs/.ts file(s) or directory(ies) to diagnose and repair.",
    )
    parser.add_argument(
        "--preset",
        choices=tuple(MODEL_PRESETS.keys()),
        default="phase10",
        help=f"Model weight preset (default: phase10). Options: {preset_help}",
    )
    parser.add_argument(
        "--weights",
        default=None,
        help="Explicit path to a 500M BLT .npz weights file (overrides --preset).",
    )
    parser.add_argument(
        "--entropy-weights",
        default=None,
        help="Path to 30M entropy patcher .npz weights (auto-detected by default; pass 'none' to disable).",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_REL_PATH,
        help=f"BLT model YAML config path (default: {DEFAULT_CONFIG_REL_PATH}).",
    )
    parser.add_argument(
        "--entropy-config",
        default=DEFAULT_ENTROPY_CONFIG_REL_PATH,
        help=f"30M entropy model YAML config path (default: {DEFAULT_ENTROPY_CONFIG_REL_PATH}).",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Override data root directory for preset/entropy auto-discovery.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=4,
        help="Number of candidates (1 = greedy; >1 = Adaptive Best-of-K: 1 greedy + up to k-1 sampled; default: 4).",
    )
    adaptive_group = parser.add_mutually_exclusive_group()
    adaptive_group.add_argument(
        "--adaptive-k",
        action="store_true",
        help="Enable Adaptive Best-of-K early exit (default ON: stop after candidate 0 if clean pass).",
    )
    adaptive_group.add_argument(
        "--no-adaptive-k",
        action="store_true",
        help="Disable Adaptive Best-of-K early exit (always generate all k candidates).",
    )
    parser.add_argument(
        "--api-guard",
        choices=VALID_API_GUARD_MODES,
        default=DEFAULT_API_GUARD_MODE,
        help="Public API signature guard: prefer (default), strict, or off.",
    )
    snap_group = parser.add_mutually_exclusive_group()
    snap_group.add_argument(
        "--span-snap",
        choices=VALID_SPAN_SNAP_MODES,
        default=None,
        help=f"Safe unique intra-line span snap mode: edge, auto, or off (default: {DEFAULT_SPAN_SNAP_MODE}).",
    )
    snap_group.add_argument(
        "--no-span-snap",
        action="store_true",
        help="Disable safe unique intra-line span snapping (equivalent to --span-snap off).",
    )
    parser.add_argument(
        "--turns",
        type=int,
        default=1,
        help="Number of <|diag|> feedback repair turns (1 = single-turn; 2+ = iterative compiler-feedback repair).",
    )
    noop_group = parser.add_mutually_exclusive_group()
    noop_group.add_argument(
        "--ban-noop",
        action="store_true",
        help="Enable decoder-side noop_span ban constraint.",
    )
    noop_group.add_argument(
        "--no-ban-noop",
        action="store_true",
        help="Disable decoder-side noop_span ban constraint.",
    )
    parser.add_argument(
        "--noop-ban-strategy",
        choices=VALID_NOOP_BAN_MODES,
        default=None,
        help="Decoder-side noop_span ban strategy (off, fsm, rollback, rollback-fsm).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.65,
        help="Sampling temperature for candidates 2..k when --k > 1 (default: 0.65).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Nucleus sampling top-p for candidates 2..k (default: 0.95).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed for Best-of-K sampling (default: 42).",
    )
    parser.add_argument(
        "--max-new-bytes",
        type=int,
        default=160,
        help="Maximum generated Hunk Diff bytes per candidate (default: 160).",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=None,
        help="Optional static sequence length override (default: compact power-of-2 fit).",
    )
    parser.add_argument(
        "--max-patches",
        type=int,
        default=None,
        help="Optional static max_patches override.",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "bf16", "fp32", "fp16"),
        default="auto",
        help="Compute dtype override (default: auto).",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Directory for JAX persistent compilation cache (default: F:/cache/blt-rust-ts/jax-cache).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable JAX persistent compilation cache.",
    )
    parser.add_argument(
        "--fast-weights-dir",
        default=None,
        help="Directory for uncompressed mmap fast-weights cache (default: F:/cache/blt-rust-ts/fast-weights).",
    )
    parser.add_argument(
        "--no-fast-weights",
        action="store_true",
        help="Disable uncompressed mmap fast-weights cache and load directly from .npz.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "cpu", "wsl-gpu"),
        default="auto",
        help="Inference backend: auto (uses WSL2 GPU when available on Windows), cpu, or wsl-gpu.",
    )
    parser.add_argument(
        "--wsl-distro",
        default=DEFAULT_WSL_DISTRO,
        help=f"WSL2 distro name for --backend wsl-gpu (default: {DEFAULT_WSL_DISTRO}).",
    )
    parser.add_argument(
        "--wsl-python",
        default=None,
        help="Python executable inside WSL2 GPU venv (default: BLT_WSL_PYTHON or /mnt/f/cache/blt-rust-ts/wsl-gpu-venv/bin/python).",
    )
    parser.add_argument(
        "--_wsl-worker",
        dest="wsl_worker",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--check-cmd",
        default=None,
        help="Custom compiler/check command; '{file}' is replaced with the checked file path.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview verified patch and diff without modifying the file (default).",
    )
    mode_group.add_argument(
        "--apply",
        action="store_true",
        help="Atomically apply the verified 0-cheat patch to the target file.",
    )
    parser.add_argument(
        "--backup",
        action="store_true",
        help="Write a <file>.bak backup before modifying the target file with --apply.",
    )
    parser.add_argument(
        "--early-stop",
        action="store_true",
        help="Stop Best-of-K early once a clean 0-cheat passing candidate (min_diff >= 0.85) is found.",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Emit machine-readable JSON result to stdout.",
    )
    return parser


def _render_human_report(outcome: RepairOutcome) -> str:
    lines: list[str] = []
    status_banner = {
        "already_ok": "ALREADY_OK (no changes needed)",
        "repaired_dry_run": "VERIFIED (dry-run; pass --apply to write)",
        "applied": "APPLIED (verified 0-cheat patch written atomically)",
        "failed": "FAILED (no verified 0-cheat repair found)",
    }.get(outcome.status, outcome.status.upper())

    lines.append(f"[blt-repair] {status_banner}")
    lines.append(f"  File     : {outcome.file_path} ({outcome.language})")
    if outcome.preset or outcome.weights_path:
        lines.append(f"  Model    : preset={outcome.preset} weights={outcome.weights_path}")
    if outcome.device:
        lines.append(f"  Device   : {outcome.device}")
    if outcome.backup_path is not None:
        lines.append(f"  Backup   : {outcome.backup_path}")

    lines.append("")
    lines.append("Initial Diagnostics (<|diag|>):")
    for ln in outcome.initial_diag.strip().splitlines():
        lines.append(f"  {ln}")

    if outcome.candidates:
        lines.append("")
        lines.append(f"Candidates Evaluated ({len(outcome.candidates)}):")
        for c in outcome.candidates:
            tag = (
                "PASS"
                if c.passed
                else (
                    f"CHEAT({','.join(c.cheat_reasons)})"
                    if c.is_cheat
                    else (f"APPLY_FAIL({c.patch_error})" if not c.patch_applied else "COMPILE_FAIL")
                )
            )
            star = "*" if (outcome.selected is not None and outcome.selected.index == c.index) else " "
            lines.append(
                f"  {star} #{c.index} (temp={c.temperature:.2f}, seed={c.seed}, "
                f"bytes={c.num_generated_bytes}, eos={c.stopped_on_eos}): "
                f"{tag} | min_diff={c.minimal_diff_score:.3f}"
            )

    if outcome.selected is not None:
        lines.append("")
        lines.append(f"Selected Hunk Patch (#{outcome.selected.index}, 0-cheat, compile_ok=True):")
        for ln in outcome.selected.patch_text.rstrip().splitlines():
            lines.append(f"  {ln}")
        lines.append("")
        lines.append("Unified Diff:")
        for ln in outcome.unified_diff.rstrip().splitlines():
            lines.append(f"  {ln}")
        lines.append("")
        lines.append("Post-Patch Verifier:")
        for ln in outcome.selected.normalized_diag.strip().splitlines():
            lines.append(f"  {ln}")

    t = outcome.timing
    vram_part = f" | vram={t.peak_vram_mib:.0f}MiB" if t.peak_vram_mib is not None else ""
    lines.append("")
    lines.append(
        "Timing: "
        f"check={t.initial_check_s:.2f}s | load={t.load_weights_s:.2f}s | "
        f"jit={t.jit_compile_s:.2f}s | gen={t.generate_s:.2f}s "
        f"({t.total_generated_bytes}B, {t.bytes_per_sec:.2f} B/s) | "
        f"verify={t.verify_s:.2f}s | total={t.total_s:.2f}s{vram_part}"
    )
    return "\n".join(lines)


def _render_batch_human_report(batch: BatchRepairOutcome) -> str:
    lines: list[str] = []
    banner = "OK" if batch.all_ok else "PARTIAL/FAILED"
    lines.append(
        f"[blt-repair] BATCH {banner} "
        f"(total={batch.total}, already_ok={batch.already_ok}, "
        f"repaired={batch.repaired}, applied={batch.applied}, failed={batch.failed})"
    )
    if batch.preset or batch.weights_path:
        lines.append(f"  Model    : preset={batch.preset} weights={batch.weights_path}")
    if batch.device:
        lines.append(f"  Device   : {batch.device} (model_loads={batch.model_loads})")
    lines.append("")
    for outcome in batch.files:
        tag = outcome.status.upper()
        extra = f" | backup={outcome.backup_path.name}" if outcome.backup_path is not None else ""
        lines.append(
            f"  [{tag}] {outcome.file_path} ({outcome.language}) "
            f"| gen={outcome.timing.generate_s:.2f}s ({outcome.timing.total_generated_bytes}B){extra}"
        )
        if outcome.unified_diff:
            for ln in outcome.unified_diff.rstrip().splitlines():
                lines.append(f"    {ln}")
    vram_part = f" | vram={batch.peak_vram_mib:.0f}MiB" if batch.peak_vram_mib is not None else ""
    lines.append("")
    lines.append(
        "Batch Timing: "
        f"check={batch.initial_check_s:.2f}s | load={batch.load_weights_s:.2f}s "
        f"(loads={batch.model_loads}) | jit={batch.jit_compile_s:.2f}s | "
        f"gen={batch.generate_s:.2f}s | verify={batch.verify_s:.2f}s | "
        f"total={batch.elapsed_sec:.2f}s{vram_part}"
    )
    return "\n".join(lines)


def main(
    argv: Sequence[str] | None = None,
    *,
    generator_fn: CandidateGeneratorFn | None = None,
    runner: CommandRunner = default_command_runner,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.wsl_worker:
        print(run_wsl_generate_worker(sys.stdin.read()), flush=True)
        return 0
    if not args.files:
        parser.error("the following arguments are required: file")

    def _build_model() -> JaxRepairModel | WslGpuRepairModel:
        noop_mode = resolve_noop_ban_mode(
            bool(args.ban_noop),
            bool(args.no_ban_noop),
            args.noop_ban_strategy,
        )
        paths = resolve_model_paths(
            preset=args.preset,
            weights=args.weights,
            entropy_weights=args.entropy_weights,
            config=args.config,
            entropy_config=args.entropy_config,
            data_root=args.data_root,
        )
        resolved = resolve_backend(args.backend, wsl_python=args.wsl_python)
        if resolved == "wsl-gpu":
            return WslGpuRepairModel(
                paths,
                dtype=args.dtype,
                max_new_bytes=args.max_new_bytes,
                top_p=args.top_p,
                seq_len=args.seq_len,
                max_patches=args.max_patches,
                cache_dir=args.cache_dir,
                enable_cache=not bool(args.no_cache),
                fast_weights_dir=args.fast_weights_dir,
                enable_fast_weights=not bool(args.no_fast_weights),
                wsl_distro=args.wsl_distro,
                wsl_python=args.wsl_python,
                noop_ban=noop_mode,
            )
        if resolved == "cpu" and os.name != "nt":
            os.environ.setdefault("JAX_PLATFORMS", "cpu")
        return JaxRepairModel(
            paths,
            dtype=args.dtype,
            max_new_bytes=args.max_new_bytes,
            top_p=args.top_p,
            seq_len=args.seq_len,
            max_patches=args.max_patches,
            cache_dir=args.cache_dir,
            enable_cache=not bool(args.no_cache),
            fast_weights_dir=args.fast_weights_dir,
            enable_fast_weights=not bool(args.no_fast_weights),
            noop_ban=noop_mode,
        )

    is_batch = len(args.files) > 1 or Path(args.files[0]).is_dir()
    span_snap_mode: SpanSnapMode = (
        "off"
        if bool(args.no_span_snap)
        else (args.span_snap if args.span_snap is not None else DEFAULT_SPAN_SNAP_MODE)
    )

    try:
        if is_batch:
            batch_outcome = repair_files(
                args.files,
                model_factory=_build_model if generator_fn is None else None,
                generator_fn=generator_fn,
                k=args.k,
                adaptive_k=not bool(args.no_adaptive_k),
                api_guard=args.api_guard,
                span_snap=span_snap_mode,
                turns=args.turns,
                sample_temperature=args.temperature,
                seed=args.seed,
                apply=bool(args.apply),
                backup=bool(args.backup),
                early_stop=bool(args.early_stop),
                check_cmd=args.check_cmd,
                runner=runner,
            )
            if args.json_output:
                print(json.dumps(batch_outcome.to_dict(), indent=2, ensure_ascii=False))
            else:
                print(_render_batch_human_report(batch_outcome))
            return 0 if batch_outcome.all_ok else 1

        outcome = repair_file(
            args.files[0],
            model_factory=_build_model if generator_fn is None else None,
            generator_fn=generator_fn,
            k=args.k,
            adaptive_k=not bool(args.no_adaptive_k),
            api_guard=args.api_guard,
            span_snap=span_snap_mode,
            turns=args.turns,
            sample_temperature=args.temperature,
            seed=args.seed,
            apply=bool(args.apply),
            backup=bool(args.backup),
            early_stop=bool(args.early_stop),
            check_cmd=args.check_cmd,
            runner=runner,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        if args.json_output:
            print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"[blt-repair] ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json_output:
        print(json.dumps(outcome.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(_render_human_report(outcome))
    return 0 if outcome.repaired else 1


if __name__ == "__main__":
    raise SystemExit(main())
