"""CLI parsing tests for Phase 4 `rft-stage` subcommand in phase2_repair_rlvr_runner."""

from __future__ import annotations

import importlib.util
from pathlib import Path

RUNNER_PATH = Path(__file__).resolve().parent.parent / "scripts" / "phase2_repair_rlvr_runner.py"


def _load_runner_module():
    spec = importlib.util.spec_from_file_location("phase2_repair_rlvr_runner", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rft_stage_cli_parser_accepts_phase4_flags() -> None:
    mod = _load_runner_module()
    parser = mod.build_parser()
    args = parser.parse_args(
        [
            "rft-stage",
            "--config",
            "configs/hunk_mid_500m.yaml",
            "--entropy-weights",
            "gs://bucket/ent.npz",
            "--ent-shards-dir",
            "gs://bucket/shards",
            "--eval-jsonl",
            "gs://bucket/eval.jsonl",
            "--init-weights",
            "gs://bucket/hard_mid.npz",
            "--train-pool-jsonl",
            "gs://bucket/rft_pool.jsonl",
            "--val-select-jsonl",
            "gs://bucket/hard_val.jsonl",
            "--export-rft-npz",
            "gs://bucket/rft_out.npz",
            "--rollout-k",
            "4",
            "--max-steps",
            "180",
            "--muon-lr",
            "1.2e-4",
            "--adamw-lr",
            "2.5e-5",
            "--min-diff-threshold",
            "0.85",
            "--max-bpb-degradation",
            "0.015",
            "--repair-format",
            "hunk",
        ]
    )
    assert args.command == "rft-stage"
    assert args.rollout_k == 4
    assert args.max_steps == 180
    assert args.muon_lr == 1.2e-4
    assert args.adamw_lr == 2.5e-5
    assert args.min_diff_threshold == 0.85
    assert args.max_bpb_degradation == 0.015
    assert args.repair_format == "hunk"
