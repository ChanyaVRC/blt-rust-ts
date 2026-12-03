"""Tests for YAML configs (30M/150M/500M/1.0B param counts), BPB eval, verifier, and Colab notebook."""

from __future__ import annotations

import json
from pathlib import Path

from flax import nnx

from blt_rust_ts.bytes import ControlByte, decode_bytes, encode_segments
from blt_rust_ts.eval.bpb import evaluate_bpb
from blt_rust_ts.eval.verifier import (
    CommandResult,
    verify_rust_project,
    verify_ts_project,
)
from blt_rust_ts.model.blt import BLTModel, count_parameters_eval_shape
from blt_rust_ts.model.config import (
    BLTConfig,
    GlobalTrunkConfig,
    HashEmbedConfig,
    LocalCodecConfig,
    LoomHyperParams,
    load_train_config,
)
from blt_rust_ts.patcher import StaticPackerConfig, heuristic_byte_entropies, pack_batch

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_all_yaml_configs_load_and_match_param_budgets() -> None:
    expectations = [
        ("configs/entropy_30m.yaml", "entropy", 30_057_984),
        ("configs/smoke_150m.yaml", "blt", 151_027_988),
        ("configs/main_500m.yaml", "blt", 505_435_936),
        ("configs/main_1b.yaml", "blt", 1_005_408_424),
    ]
    for rel_path, expected_mode, expected_total in expectations:
        cfg = load_train_config(REPO_ROOT / rel_path)
        assert cfg.mode == expected_mode
        if expected_mode == "blt":
            assert cfg.model.global_trunk.type == "loomformer"
            assert cfg.model.local_codec.max_patch_len == 16
            assert cfg.model.local_codec.mtp_horizon == 4
            assert cfg.model.local_codec.use_remat is True
            assert cfg.model.global_trunk.use_remat is True
        else:
            assert cfg.entropy_model.use_remat is True
        assert cfg.grad_accum_steps >= 1
        counts = count_parameters_eval_shape(cfg)
        total = counts["total"]
        assert total == expected_total, (
            f"{rel_path}: expected exact total {expected_total:,}, got {total:,}"
        )


def test_colab_launcher_notebook_valid_json() -> None:
    nb_path = REPO_ROOT / "colab" / "launcher.ipynb"
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 3
    joined_src = "\n".join("".join(c["source"]) for c in data["cells"])
    assert "blt_rust_ts.train" in joined_src
    assert "--resume" in joined_src
    assert "latest" in joined_src


def test_bpb_eval_harness() -> None:
    cfg = BLTConfig(
        hash_embed=HashEmbedConfig(d_local=32, num_buckets=128, hash_dim=4, dtype="bf16"),
        local_codec=LocalCodecConfig(
            d_local=32, d_global=32, encoder_layers=1, decoder_layers=1, num_heads=4, mlp_dim=64, dtype="bf16"
        ),
        global_trunk=GlobalTrunkConfig(
            type="loomformer",
            d_model=32,
            num_layers=2,
            num_heads=4,
            mlp_dim=64,
            dtype="bf16",
            loom=LoomHyperParams(d_k=8, d_r=16, rope_dim=4, ffn_m_dim=32, last_ffn_x_dim=64),
        ),
    )
    model = BLTModel(cfg, rngs=nnx.Rngs(0))
    seq = encode_segments([ControlByte.BOS, "pub fn hi() -> usize { 42 }\n", ControlByte.EOS])
    batch = pack_batch([seq], [heuristic_byte_entropies(seq)], cfg=StaticPackerConfig(seq_len=48, max_patches=16))
    report = evaluate_bpb(model, [batch])
    assert report.num_batches == 1
    assert report.total_bytes == len(seq) - 1
    # Random 256-way initialization should be close to log2(256) = 8.0 bits/byte
    assert 5.0 < report.bpb < 11.0


def test_verifier_rust_and_ts_mocked_diag_formatting() -> None:
    def mock_rust_runner(cmd, cwd, timeout):
        if "clippy" in cmd:
            return CommandResult(
                command=tuple(cmd),
                returncode=1,
                stdout="",
                stderr="src/lib.rs:12:5: error[E0308]: mismatched types\nsrc/lib.rs:15:9: warning: unused variable `x`\n",
            )
        return CommandResult(
            command=tuple(cmd),
            returncode=1,
            stdout="test tests::adds_two ... FAILED\n",
            stderr="",
        )

    rust_rep = verify_rust_project(".", runner=mock_rust_runner)
    assert not rust_rep.passed
    assert rust_rep.error_count == 2
    assert rust_rep.warning_count == 1
    diag_bytes = rust_rep.to_diag_bytes()
    assert diag_bytes[0] == ControlByte.DIAG
    decoded = decode_bytes(diag_bytes, keep_control_tokens=True)
    assert "<|diag|>[rust]" in decoded
    assert "E0308" in decoded
    assert "tests::adds_two FAILED" in decoded

    def mock_ts_runner(cmd, cwd, timeout):
        if "tsc" in cmd:
            return CommandResult(
                command=tuple(cmd),
                returncode=1,
                stdout="src/router.ts(4,10): error TS2322: Type 'number' is not assignable to type 'string'.\n",
                stderr="",
            )
        if "oxlint" in cmd:
            return CommandResult(
                command=tuple(cmd),
                returncode=0,
                stdout="src/router.ts:8:3: warning [no-unused-vars]: unused variable `tmp`\n",
                stderr="",
            )
        return CommandResult(
            command=tuple(cmd),
            returncode=1,
            stdout=" FAIL  tests/router.test.ts > matches prefix\n",
            stderr="",
        )

    ts_rep = verify_ts_project(".", runner=mock_ts_runner)
    assert not ts_rep.passed
    assert ts_rep.error_count == 2
    assert ts_rep.warning_count == 1
    ts_diag = decode_bytes(ts_rep.to_diag_bytes(), keep_control_tokens=True)
    assert "<|diag|>[typescript]" in ts_diag
    assert "TS2322" in ts_diag
    assert "no-unused-vars" in ts_diag
