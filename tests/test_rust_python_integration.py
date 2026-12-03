"""Cross-language Rust -> Python/JAX integration tests for BLT-RustTS.

Exercises the full hybrid pipeline end to end:
  1. Invokes the compiled Rust CLI (`blt-rust-ts pack` & `inspect`) on real Rust/TS fixtures.
  2. Reads the resulting `.bltshard` zero-copy via Python `BltShardReader` (mmap & buffer)
     and verifies exact control-byte, `max_patch_len <= 16`, and patch-ID parity with Python.
  3. Streams `.bltshard` files through `ResumableBltShardDataset` into a JIT-compiled
     BLT + LoomFormer + Muon/AdamW training run with Orbax `--resume latest`.
  4. Invokes `blt-rust-ts verify` on a real temporary Rust crate and validates `<|diag|>` bytes.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import jax
import numpy as np
import pytest

from blt_rust_ts.bytes import CONTROL_BYTES, PAD_BYTE, ControlByte, decode_bytes
from blt_rust_ts.data_pipeline import BltShardReader, ResumableBltShardDataset
from blt_rust_ts.model.config import (
    BLTConfig,
    EntropyModelConfig,
    GlobalTrunkConfig,
    HashEmbedConfig,
    LocalCodecConfig,
    LoomHyperParams,
    OptimConfig,
    TrainConfig,
)
from blt_rust_ts.patcher import StaticPackerConfig, heuristic_byte_entropies, pack_sequence
from blt_rust_ts.train import run_training

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_MANIFEST = REPO_ROOT / "rust" / "Cargo.toml"


@pytest.fixture(scope="session")
def blt_cli_bin() -> Path:
    """Build and return the path to the Rust `blt-rust-ts` CLI executable."""
    subprocess.run(
        [
            "cargo",
            "build",
            "--manifest-path",
            str(RUST_MANIFEST),
            "--bin",
            "blt-rust-ts",
        ],
        check=True,
        cwd=str(REPO_ROOT),
    )
    exe_name = "blt-rust-ts.exe" if os.name == "nt" else "blt-rust-ts"
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", str(REPO_ROOT / "rust" / "target")))
    binary = target_dir / "debug" / exe_name
    assert binary.is_file(), f"Expected built Rust CLI at {binary}"
    return binary


def _create_rust_ts_fixture(root: Path, variant: int = 0) -> None:
    """Populate a realistic Rust + TypeScript fixture including ignored dirs and binary blobs."""
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "target" / "debug").mkdir(parents=True, exist_ok=True)
    (root / "node_modules" / "pkg").mkdir(parents=True, exist_ok=True)

    (root / "Cargo.toml").write_text(
        f'[package]\nname = "fixture_{variant}"\nversion = "0.1.0"\nedition = "2024"\n',
        encoding="utf-8",
    )
    (root / "src" / "lib.rs").write_text(
        f"// 日本語コメント: UTF-8 制御バイト非衝突テスト ({variant})\n"
        f"pub fn saturating_sum_{variant}(xs: &[u64]) -> u64 {{\n"
        "    xs.iter().copied().fold(0u64, u64::saturating_add)\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "src" / "math.rs").write_text(
        f"pub fn checked_scale_{variant}(a: i64, b: i64) -> Option<i64> {{\n"
        "    a.checked_mul(b)?.checked_add(1)\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "tsconfig.json").write_text(
        '{\n  "compilerOptions": {\n    "strict": true,\n    "target": "ES2022"\n  }\n}\n',
        encoding="utf-8",
    )
    (root / "src" / "router.ts").write_text(
        f"export interface RouteMatch_{variant} {{\n"
        "  readonly path: string;\n"
        "  readonly params: Record<string, string>;\n"
        "}\n"
        f"export function greet_{variant}(name: string): string {{\n"
        "  return `こんにちは ${name} 🚀`;\n"
        "}\n",
        encoding="utf-8",
    )
    # Ignored paths & binary blob that MUST be filtered out by Rust blt-packer
    (root / "target" / "debug" / "ignored.rs").write_text(
        "pub fn should_never_appear_target() -> i32 { 999 }\n" * 3,
        encoding="utf-8",
    )
    (root / "node_modules" / "pkg" / "index.ts").write_text(
        "export const shouldNeverAppearNodeModules = 12345;\n" * 3,
        encoding="utf-8",
    )
    (root / "src" / "binary.rs").write_bytes(b"pub fn bin() {}\x00\x01\x02" * 5)


def _mini_train_config(
    ckpt_dir: Path,
    shard_dir: Path,
    max_steps: int,
    *,
    l_bytes: int = 64,
    l_patches: int = 32,
) -> TrainConfig:
    return TrainConfig(
        name="rust_py_integration",
        mode="blt",
        batch_size=2,
        max_steps=max_steps,
        log_every=1,
        checkpoint_every=1,
        max_checkpoints_to_keep=2,
        checkpoint_dir=str(ckpt_dir),
        shard_dir=str(shard_dir),
        seed=77,
        packer=StaticPackerConfig(seq_len=l_bytes, max_patches=l_patches, max_patch_len=16),
        optim=OptimConfig(
            muon_lr=5e-3,
            adamw_lr=1e-3,
            warmup_steps=1,
            stable_steps=10,
            decay_steps=5,
        ),
        model=BLTConfig(
            hash_embed=HashEmbedConfig(d_local=32, num_buckets=128, hash_dim=4, dtype="bf16"),
            local_codec=LocalCodecConfig(
                d_local=32,
                d_global=32,
                encoder_layers=1,
                decoder_layers=1,
                num_heads=4,
                mlp_dim=64,
                window_size=32,
                max_patch_len=16,
                mtp_horizon=4,
                dtype="bf16",
            ),
            global_trunk=GlobalTrunkConfig(
                type="loomformer",
                d_model=32,
                num_layers=2,
                num_heads=4,
                mlp_dim=64,
                dtype="bf16",
                loom=LoomHyperParams(
                    d_k=8,
                    d_r=16,
                    rope_dim=4,
                    ffn_m_dim=32,
                    last_ffn_x_dim=64,
                ),
            ),
        ),
    )


def test_rust_cli_pack_inspect_and_python_bltshard_reader_parity(
    blt_cli_bin: Path, tmp_path: Path
) -> None:
    fixture_dir = tmp_path / "fixture_repo"
    _create_rust_ts_fixture(fixture_dir, variant=0)
    shard_path = tmp_path / "out" / "shard_000000.bltshard"

    pack_proc = subprocess.run(
        [
            str(blt_cli_bin),
            "pack",
            "--input",
            str(fixture_dir),
            "--output",
            str(shard_path),
            "--l-bytes",
            "96",
            "--l-patches",
            "32",
            "--max-patch-len",
            "16",
            "--fim-ratio",
            "0.4",
            "--seed",
            "42",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "control_violations=0" in pack_proc.stdout
    assert shard_path.is_file()

    inspect_proc = subprocess.run(
        [str(blt_cli_bin), "inspect", str(shard_path), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    rust_report = json.loads(inspect_proc.stdout)
    assert rust_report["valid"] is True
    assert rust_report["control_boundary_violations"] == 0
    assert rust_report["max_patch_len_violations"] == 0
    assert rust_report["observed_max_patch_len"] <= 16

    for use_mmap in (True, False):
        with BltShardReader(shard_path, use_mmap=use_mmap) as reader:
            assert reader.header.version == 1
            assert reader.l_bytes == 96
            assert reader.l_patches == 32
            assert reader.max_patch_len == 16
            assert reader.num_samples == rust_report["header"]["num_samples"]
            assert reader.num_samples >= 2
            assert reader.byte_ids.dtype == np.uint8
            assert reader.patch_ids.dtype == np.dtype("<u2")
            assert reader.patch_mask.dtype == np.uint8

            py_report = reader.verify_invariants()
            assert py_report["valid"] is True
            assert py_report["control_boundary_violations"] == 0
            assert py_report["max_patch_len_violations"] == 0
            assert py_report["total_valid_bytes"] == rust_report["total_valid_bytes"]
            assert py_report["total_valid_patches"] == rust_report["total_valid_patches"]
            assert py_report["observed_max_patch_len"] == rust_report["observed_max_patch_len"]
            assert py_report["observed_max_patch_len"] <= 16

            # Verify exact byte-for-byte packing parity with Python reference packer,
            # control-byte boundaries, and source exclusion hygiene.
            decoded_all = []
            for s in range(reader.num_samples):
                b_row = reader.byte_ids[s]
                p_row = reader.patch_ids[s]
                m_row = reader.patch_mask[s]
                pad_positions = np.nonzero(b_row == PAD_BYTE)[0]
                valid_len = int(pad_positions[0]) if pad_positions.size > 0 else reader.l_bytes
                raw_bytes = bytes(b_row[:valid_len].tolist())

                # Every control byte in valid positions forces a new patch.
                for idx in range(1, valid_len):
                    if int(b_row[idx]) in CONTROL_BYTES:
                        assert int(p_row[idx]) == int(p_row[idx - 1]) + 1

                # Re-pack exact same bytes in Python and verify identical patch_ids & patch_mask.
                py_packed = pack_sequence(
                    raw_bytes,
                    entropies=heuristic_byte_entropies(raw_bytes),
                    seq_len=96,
                    max_patches=32,
                    max_patch_len=16,
                    entropy_threshold=1.6,
                    delta_threshold=0.8,
                )
                np.testing.assert_array_equal(p_row.astype(np.int32), py_packed.patch_ids)
                np.testing.assert_array_equal(m_row.astype(np.bool_), py_packed.patch_mask)

                decoded_all.append(decode_bytes(raw_bytes, keep_control_tokens=True))

            joined = "\n".join(decoded_all)
            assert "<|bos|>" in joined
            assert "<|file|>" in joined
            assert "should_never_appear_target" not in joined
            assert "shouldNeverAppearNodeModules" not in joined
            assert "pub fn bin()" not in joined


def test_rust_bltshard_train_blt_loomformer_and_orbax_resume(
    blt_cli_bin: Path, tmp_path: Path
) -> None:
    shard_dir = tmp_path / "bltshards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    # Generate 2 real .bltshard files using the Rust CLI
    for idx in range(2):
        repo_dir = tmp_path / f"repo_{idx}"
        _create_rust_ts_fixture(repo_dir, variant=idx)
        out_file = shard_dir / f"shard_{idx:06d}.bltshard"
        subprocess.run(
            [
                str(blt_cli_bin),
                "pack",
                "--input",
                str(repo_dir),
                "--output",
                str(out_file),
                "--l-bytes",
                "64",
                "--l-patches",
                "32",
                "--max-patch-len",
                "16",
                "--fim-ratio",
                "0.3",
                "--seed",
                str(100 + idx),
            ],
            check=True,
        )

    # 1. Verify ResumableBltShardDataset cursor save/restore determinism
    with ResumableBltShardDataset(shard_dir, batch_size=2, shuffle=True, seed=55) as ds_a:
        _ = ds_a.next_batch()
        cursor = ds_a.get_state()
        expected = ds_a.next_batch()

    with ResumableBltShardDataset(shard_dir, batch_size=2, shuffle=True, seed=55) as ds_b:
        ds_b.set_state(cursor)
        restored = ds_b.next_batch()
        np.testing.assert_array_equal(restored.byte_ids, expected.byte_ids)
        np.testing.assert_array_equal(restored.patch_ids, expected.patch_ids)
        np.testing.assert_array_equal(restored.patch_mask, expected.patch_mask)

    # 2. JIT-compiled BLT + LoomFormer + Muon/AdamW training & Orbax `--resume latest`
    ckpt_dir = tmp_path / "ckpt_bltshard"
    cfg_part1 = _mini_train_config(ckpt_dir, shard_dir, max_steps=2, l_bytes=64, l_patches=32)
    res1 = run_training(cfg_part1, resume="none", enable_async_checkpointing=False)
    assert res1["step"] == 2
    assert all(np.isfinite(r["loss"]) and r["bpb"] > 0.0 for r in res1["history"])

    cfg_part2 = _mini_train_config(ckpt_dir, shard_dir, max_steps=4, l_bytes=64, l_patches=32)
    res2 = run_training(cfg_part2, resume="latest", enable_async_checkpointing=False)
    assert res2["step"] == 4
    assert len(res2["history"]) == 2

    ckpt_full = tmp_path / "ckpt_full"
    cfg_full = _mini_train_config(ckpt_full, shard_dir, max_steps=4, l_bytes=64, l_patches=32)
    res_full = run_training(cfg_full, resume="none", enable_async_checkpointing=False)
    assert res_full["step"] == 4
    assert res2["data_state"] == res_full["data_state"]

    for a, b in zip(
        jax.tree_util.tree_leaves(res2["params"]),
        jax.tree_util.tree_leaves(res_full["params"]),
    ):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5)


def test_rust_cli_verify_real_rust_workspace(blt_cli_bin: Path, tmp_path: Path) -> None:
    mini_crate = tmp_path / "mini_crate"
    (mini_crate / "src").mkdir(parents=True, exist_ok=True)
    (mini_crate / "Cargo.toml").write_text(
        '[package]\nname = "mini_crate"\nversion = "0.1.0"\nedition = "2024"\n',
        encoding="utf-8",
    )
    (mini_crate / "src" / "lib.rs").write_text(
        "pub fn add(a: i32, b: i32) -> i32 {\n"
        "    a + b\n"
        "}\n\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    use super::add;\n"
        "    #[test]\n"
        "    fn adds_numbers() {\n"
        "        assert_eq!(add(2, 3), 5);\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )

    diag_path = tmp_path / "diag.bin"
    proc = subprocess.run(
        [
            str(blt_cli_bin),
            "verify",
            "--workspace",
            str(mini_crate),
            "--lang",
            "auto",
            "--warnings-before",
            "2",
            "--diff-lines",
            "5",
            "--diag-out",
            str(diag_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["report"]["language"] == "rust"
    assert payload["report"]["passed"] is True
    assert payload["report"]["error_count"] == 0
    assert payload["report"]["warning_count"] == 0
    assert payload["report"]["reward"]["total"] > 0.9
    assert payload["diag_protocol_text"].startswith("<|diag|>[rust]\nOK")

    raw_diag = diag_path.read_bytes()
    assert raw_diag[0] == ControlByte.DIAG
    assert decode_bytes(raw_diag, keep_control_tokens=True) == payload["diag_protocol_text"]


def test_rust_cli_multi_shard_train_val_and_entropy_model_resume(
    blt_cli_bin: Path, tmp_path: Path
) -> None:
    """Verify multi-shard `--output-dir` + `--val-ratio` + directory `inspect` + `ByteEntropyModel` resume."""
    repos_root = tmp_path / "raw_repos"
    for idx in range(4):
        _create_rust_ts_fixture(repos_root / f"repo_{idx}", variant=idx)

    phase0_dir = tmp_path / "phase0"
    subprocess.run(
        [
            str(blt_cli_bin),
            "pack",
            "--input",
            str(repos_root),
            "--output-dir",
            str(phase0_dir),
            "--max-samples-per-shard",
            "2",
            "--val-ratio",
            "0.25",
            "--l-bytes",
            "128",
            "--l-patches",
            "64",
            "--max-patch-len",
            "16",
            "--fim-ratio",
            "0.2",
            "--seed",
            "42",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    manifest = json.loads((phase0_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["valid"] is True
    assert manifest["control_boundary_violations"] == 0
    assert manifest["observed_max_patch_len"] <= 16
    assert manifest["train"]["num_shards"] >= 2
    assert manifest["val"]["num_shards"] >= 1
    assert (phase0_dir / "train" / "manifest.json").is_file()
    assert (phase0_dir / "val" / "manifest.json").is_file()

    inspect_proc = subprocess.run(
        [str(blt_cli_bin), "inspect", str(phase0_dir), "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    dir_report = json.loads(inspect_proc.stdout)
    assert dir_report["valid"] is True
    assert dir_report["control_boundary_violations"] == 0
    assert dir_report["observed_max_patch_len"] <= 16
    assert dir_report["total_samples"] == manifest["total_samples"]

    # Stream both train/ and val/ via ResumableBltShardDataset
    train_dir = phase0_dir / "train"
    val_dir = phase0_dir / "val"
    with ResumableBltShardDataset(train_dir, batch_size=2, shuffle=True, seed=42) as train_ds:
        assert len(train_ds.shard_paths) == manifest["train"]["num_shards"]
        batch = train_ds.next_batch()
        assert batch.byte_ids.shape == (2, 128)
    with ResumableBltShardDataset(val_dir, batch_size=1, shuffle=False, seed=42) as val_ds:
        assert len(val_ds.shard_paths) == manifest["val"]["num_shards"]
        vbatch = val_ds.next_batch()
        assert vbatch.byte_ids.shape == (1, 128)

    # Train ByteEntropyModel (`mode="entropy"`) with Orbax `--resume latest`
    ckpt_dir = tmp_path / "ckpt_entropy"

    def _entropy_cfg(max_steps: int) -> TrainConfig:
        return TrainConfig(
            name="phase0_entropy_smoke",
            mode="entropy",
            batch_size=2,
            max_steps=max_steps,
            log_every=1,
            checkpoint_every=1,
            max_checkpoints_to_keep=2,
            checkpoint_dir=str(ckpt_dir),
            shard_dir=str(train_dir),
            seed=42,
            packer=StaticPackerConfig(seq_len=128, max_patches=64, max_patch_len=16),
            optim=OptimConfig(
                muon_lr=2e-3,
                adamw_lr=6e-4,
                warmup_steps=1,
                stable_steps=10,
                decay_steps=4,
            ),
            entropy_model=EntropyModelConfig(
                vocab_size=256,
                d_model=32,
                num_layers=1,
                num_heads=4,
                mlp_dim=64,
                window_size=64,
                dtype="bf16",
                param_dtype="fp32",
                use_remat=False,
            ),
        )

    res1 = run_training(_entropy_cfg(max_steps=2), resume="none", enable_async_checkpointing=False)
    assert res1["step"] == 2
    assert all(np.isfinite(r["loss"]) and r["bpb"] > 0.0 for r in res1["history"])

    res2 = run_training(
        _entropy_cfg(max_steps=4), resume="latest", enable_async_checkpointing=False
    )
    assert res2["step"] == 4
    assert len(res2["history"]) == 2
    assert all(np.isfinite(r["loss"]) and r["bpb"] > 0.0 for r in res2["history"])
