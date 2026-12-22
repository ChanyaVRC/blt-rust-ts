"""Tests for Phase 0 `.npz` weight I/O, GPU entropy repacker, and BLT byte generator."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from blt_rust_ts.bytes import (
    CONTROL_BYTES,
    EOS_BYTE,
    PAD_BYTE,
    ControlByte,
    encode_segments,
)
from blt_rust_ts.data_pipeline import BltShardReader
from blt_rust_ts.generate import ByteGenerator, generate_bytes
from blt_rust_ts.model.blt import BLTModel
from blt_rust_ts.model.config import (
    BLTConfig,
    EntropyModelConfig,
    GlobalTrunkConfig,
    HashEmbedConfig,
    LocalCodecConfig,
    LoomHyperParams,
    StaticPackerConfig,
    load_train_config,
)
from blt_rust_ts.patcher import ByteEntropyModel, heuristic_byte_entropies, pack_sequence
from blt_rust_ts.repack import (
    load_params_npz,
    repack_bltshard_dir,
    repack_sequence_from_entropies,
    save_params_npz,
    write_bltshard,
)
from blt_rust_ts.repack import main as repack_main

REPO_ROOT = Path(__file__).resolve().parent.parent
PHASE0_WEIGHTS_PATH = Path("F:/source/blt-rust-ts/data/phase0/entropy_30m_weights.npz")


def _tiny_entropy_cfg() -> EntropyModelConfig:
    return EntropyModelConfig(
        d_model=32,
        num_layers=2,
        num_heads=4,
        mlp_dim=64,
        window_size=32,
        dtype="bf16",
        param_dtype="fp32",
        use_remat=False,
    )


def _tiny_blt_cfg() -> BLTConfig:
    return BLTConfig(
        hash_embed=HashEmbedConfig(
            d_local=32,
            num_buckets=128,
            hash_dim=4,
            dtype="bf16",
            param_dtype="fp32",
        ),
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
            param_dtype="fp32",
            use_remat=False,
        ),
        global_trunk=GlobalTrunkConfig(
            type="loomformer",
            d_model=32,
            num_layers=2,
            num_heads=4,
            mlp_dim=64,
            dtype="bf16",
            param_dtype="fp32",
            use_remat=False,
            loom=LoomHyperParams(
                d_k=8,
                d_r=16,
                rope_dim=4,
                ffn_m_dim=32,
                last_ffn_x_dim=64,
            ),
        ),
    )


def test_calibrated_packer_thresholds_in_configs_and_defaults() -> None:
    default_packer = StaticPackerConfig()
    assert default_packer.entropy_threshold == pytest.approx(2.6)
    assert default_packer.delta_threshold == pytest.approx(1.5)

    for rel in (
        "configs/entropy_30m.yaml",
        "configs/smoke_150m.yaml",
        "configs/main_500m.yaml",
        "configs/main_1b.yaml",
    ):
        cfg = load_train_config(REPO_ROOT / rel)
        assert cfg.packer.entropy_threshold == pytest.approx(2.6), rel
        assert cfg.packer.delta_threshold == pytest.approx(1.5), rel


def test_save_and_load_params_npz_roundtrip_fp16_to_fp32(tmp_path: Path) -> None:
    # 1. ByteEntropyModel round-trip
    ent_cfg = _tiny_entropy_cfg()
    ent_model = ByteEntropyModel(ent_cfg, rngs=nnx.Rngs(7))
    ent_pure = nnx.to_pure_dict(nnx.state(ent_model, nnx.Param))

    ent_npz = tmp_path / "entropy_tiny.npz"
    save_params_npz(ent_pure, ent_npz, compress_2d_fp16=True)

    with np.load(ent_npz) as raw:
        assert raw["embed.embedding"].dtype == np.float16
        assert raw["scan_layers.q_proj.kernel"].dtype == np.float16
        assert raw["norm.scale"].dtype == np.float32

    ent_abstract = nnx.eval_shape(lambda: ByteEntropyModel(ent_cfg, rngs=nnx.Rngs(0)))
    ent_template = nnx.to_pure_dict(nnx.state(ent_abstract, nnx.Param))
    restored_ent = load_params_npz(ent_npz, ent_template)

    orig_leaves = jax.tree_util.tree_leaves_with_path(ent_pure)
    restored_leaves = jax.tree_util.tree_leaves_with_path(restored_ent)
    assert [p for p, _ in orig_leaves] == [p for p, _ in restored_leaves]
    for (_, orig_arr), (_, rest_arr) in zip(orig_leaves, restored_leaves):
        assert rest_arr.shape == orig_arr.shape
        assert rest_arr.dtype == jnp.float32
        atol = 1e-2 if orig_arr.ndim >= 2 else 1e-6
        np.testing.assert_allclose(np.asarray(rest_arr), np.asarray(orig_arr), atol=atol, rtol=1e-2)

    # 2. BLTModel (LoomFormer + integer-keyed MTP projections) round-trip
    blt_cfg = _tiny_blt_cfg()
    blt_model = BLTModel(blt_cfg, rngs=nnx.Rngs(11))
    blt_pure = nnx.to_pure_dict(nnx.state(blt_model, nnx.Param))

    blt_npz = tmp_path / "blt_tiny.npz"
    save_params_npz(blt_pure, blt_npz, compress_2d_fp16=True)

    blt_abstract = nnx.eval_shape(lambda: BLTModel(blt_cfg, rngs=nnx.Rngs(0)))
    blt_template = nnx.to_pure_dict(nnx.state(blt_abstract, nnx.Param))
    restored_blt = load_params_npz(blt_npz, blt_template)

    blt_orig = jax.tree_util.tree_leaves_with_path(blt_pure)
    blt_rest = jax.tree_util.tree_leaves_with_path(restored_blt)
    assert [p for p, _ in blt_orig] == [p for p, _ in blt_rest]
    for (_, orig_arr), (_, rest_arr) in zip(blt_orig, blt_rest):
        assert rest_arr.shape == orig_arr.shape
        assert rest_arr.dtype == jnp.float32
        atol = 1e-2 if orig_arr.ndim >= 2 else 1e-6
        np.testing.assert_allclose(np.asarray(rest_arr), np.asarray(orig_arr), atol=atol, rtol=1e-2)

    # 3. Missing key and shape mismatch must fail loudly
    bad_key_npz = tmp_path / "bad_keys.npz"
    np.savez(bad_key_npz, only_one=np.zeros((2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="key mismatch"):
        load_params_npz(bad_key_npz, ent_template)

    with np.load(ent_npz) as raw:
        bad_shape_dict = {k: raw[k] for k in raw.files}
    bad_shape_dict["norm.scale"] = np.zeros((1,), dtype=np.float32)
    bad_shape_npz = tmp_path / "bad_shape.npz"
    np.savez(bad_shape_npz, **bad_shape_dict)
    with pytest.raises(ValueError, match="Shape mismatch"):
        load_params_npz(bad_shape_npz, ent_template)


@pytest.mark.skipif(
    not PHASE0_WEIGHTS_PATH.is_file(),
    reason=f"Phase 0 weights file not present at {PHASE0_WEIGHTS_PATH}",
)
def test_load_real_phase0_entropy_30m_weights_npz() -> None:
    cfg = load_train_config(REPO_ROOT / "configs/entropy_30m.yaml")
    abstract = nnx.eval_shape(lambda: ByteEntropyModel(cfg.entropy_model, rngs=nnx.Rngs(0)))
    template = nnx.to_pure_dict(nnx.state(abstract, nnx.Param))

    loaded = load_params_npz(PHASE0_WEIGHTS_PATH, template)
    leaves = jax.tree_util.tree_leaves(loaded)
    assert len(leaves) == 12
    assert sum(int(x.size) for x in leaves) == 30_057_984
    for leaf in leaves:
        assert leaf.dtype == jnp.float32
        assert bool(jnp.all(jnp.isfinite(leaf)))

    # Sanity forward pass on a real Rust snippet using the loaded weights
    model = ByteEntropyModel(cfg.entropy_model, rngs=nnx.Rngs(0))
    graphdef, _, rest = nnx.split(model, nnx.Param, ...)
    loaded_model = nnx.merge(graphdef, nnx.State(loaded), rest)
    sample = encode_segments(
        [
            ControlByte.BOS,
            ControlByte.FILE,
            "src/lib.rs\n",
            "pub fn add(a: i32, b: i32) -> i32 { a + b }\n",
            ControlByte.EOS,
        ]
    )
    ent = loaded_model.compute_entropies(jnp.asarray([list(sample)], dtype=jnp.int32), in_bits=False)
    assert ent.shape == (1, len(sample))
    assert bool(jnp.all(jnp.isfinite(ent)))
    assert float(ent[0, 0]) == 0.0
    assert bool(jnp.all(ent[0, 1:] > 0.0))


def test_repack_sequence_matches_reference_pack_sequence() -> None:
    cases = [
        (b"a" * 64, np.zeros(64, dtype=np.float32), 80, 16, 16, 2.6, 1.5),
        (
            encode_segments(
                [
                    ControlByte.BOS,
                    "pub fn f() -> u32 { 1 }\n",
                    ControlByte.FILE,
                    "src/a.ts\n",
                    "export const x = '日本語';\n",
                    ControlByte.DIFF_OLD,
                    "old",
                    ControlByte.DIFF_NEW,
                    "new",
                    ControlByte.TOOL_CALL,
                    "call",
                    ControlByte.TOOL_RES,
                    "res",
                    ControlByte.EOS,
                ]
            ),
            None,
            128,
            64,
            16,
            2.6,
            1.5,
        ),
        # Truncation case when max_patches is tight
        (b"0123456789abcdef", np.full(16, 4.0, dtype=np.float32), 24, 6, 16, 2.6, 1.5),
        # Empty sequence (all PAD)
        (b"", np.zeros(0, dtype=np.float32), 16, 8, 16, 2.6, 1.5),
    ]

    for raw, ent_in, seq_len, max_patches, max_patch_len, tau, delta_tau in cases:
        ent = heuristic_byte_entropies(raw) if ent_in is None else ent_in
        ref = pack_sequence(
            raw,
            entropies=ent,
            seq_len=seq_len,
            max_patches=max_patches,
            max_patch_len=max_patch_len,
            entropy_threshold=tau,
            delta_threshold=delta_tau,
        )

        byte_row = np.full(seq_len, PAD_BYTE, dtype=np.uint8)
        ent_row = np.zeros(seq_len, dtype=np.float32)
        if len(raw) > 0:
            byte_row[: len(raw)] = np.frombuffer(raw, dtype=np.uint8)
            ent_row[: len(raw)] = ent

        b_out, p_out, m_out, valid_n, n_patches, obs_max, _ = repack_sequence_from_entropies(
            byte_row,
            ent_row,
            max_patches=max_patches,
            max_patch_len=max_patch_len,
            tau=tau,
            delta_tau=delta_tau,
        )
        np.testing.assert_array_equal(b_out.astype(np.int32), ref.byte_ids)
        np.testing.assert_array_equal(p_out.astype(np.int32), ref.patch_ids)
        np.testing.assert_array_equal(m_out.astype(np.bool_), ref.patch_mask)
        assert valid_n == ref.num_valid_bytes
        assert n_patches == ref.num_valid_patches
        assert obs_max <= max_patch_len


def _make_sample_bltshard(path: Path, raw_seqs: list[bytes], l_bytes: int, l_patches: int) -> None:
    packed = [
        pack_sequence(
            s,
            entropies=heuristic_byte_entropies(s),
            seq_len=l_bytes,
            max_patches=l_patches,
            max_patch_len=16,
        )
        for s in raw_seqs
    ]
    write_bltshard(
        path,
        np.stack([p.byte_ids for p in packed], axis=0),
        np.stack([p.patch_ids for p in packed], axis=0),
        np.stack([p.patch_mask for p in packed], axis=0),
        max_patch_len=16,
    )


def test_repack_bltshard_dir_and_cli(tmp_path: Path) -> None:
    in_dir = tmp_path / "in_shards"
    out_dir = tmp_path / "out_shards"
    l_bytes = 96
    l_patches = 48

    seqs_shard0 = [
        encode_segments(
            [
                ControlByte.BOS,
                ControlByte.FILE,
                "src/lib.rs\n",
                "pub fn sum(xs: &[u64]) -> u64 { xs.iter().sum() }\n",
                ControlByte.EOS,
            ]
        ),
        encode_segments(
            [
                ControlByte.BOS,
                ControlByte.FILE,
                "src/app.ts\n",
                "export const msg: string = 'hello 世界';\n",
                ControlByte.EOS,
            ]
        ),
        encode_segments(
            [
                ControlByte.BOS,
                ControlByte.DIFF_OLD,
                "let a = 1;",
                ControlByte.DIFF_NEW,
                "let a = 2;",
                ControlByte.DIAG,
                "ok\n",
                ControlByte.EOS,
            ]
        ),
        encode_segments([ControlByte.BOS, "x" * 70, ControlByte.EOS]),
        encode_segments(
            [
                ControlByte.BOS,
                ControlByte.THINK,
                "plan",
                ControlByte.TOOL_CALL,
                "cargo test",
                ControlByte.TOOL_RES,
                "ok",
                ControlByte.EOS,
            ]
        ),
    ]
    seqs_shard1 = [
        encode_segments(
            [
                ControlByte.BOS,
                ControlByte.FIM_PRE,
                "fn f() { ",
                ControlByte.FIM_SUF,
                " }",
                ControlByte.FIM_MID,
                "42",
                ControlByte.EOS,
            ]
        ),
        encode_segments([ControlByte.BOS, "export type Id = string;\n", ControlByte.EOS]),
        encode_segments([ControlByte.BOS, "y" * 50, ControlByte.EOS]),
    ]

    _make_sample_bltshard(in_dir / "shard_000000.bltshard", seqs_shard0, l_bytes, l_patches)
    _make_sample_bltshard(in_dir / "shard_000001.bltshard", seqs_shard1, l_bytes, l_patches)

    ent_cfg = _tiny_entropy_cfg()
    ent_model = ByteEntropyModel(ent_cfg, rngs=nnx.Rngs(3))
    ent_pure = nnx.to_pure_dict(nnx.state(ent_model, nnx.Param))

    # Use batch_size=4 so shard0 (5 samples) and shard1 (3 samples) both exercise static padding.
    stats = repack_bltshard_dir(
        in_dir,
        out_dir,
        entropy_model_cfg=ent_cfg,
        params_pure=ent_pure,
        tau=2.6,
        delta_tau=1.5,
        max_patch_len=16,
        max_patches=l_patches,
        batch_size=4,
    )

    assert stats["shards"] == 2
    assert stats["samples"] == 8
    assert stats["total_bytes"] > 0
    assert stats["total_patches"] > 0
    assert stats["mean_patch_len"] > 0.0
    assert 1 <= stats["observed_max_patch_len"] <= 16
    assert 0.0 <= stats["truncated_seq_ratio"] <= 1.0
    assert stats["control_boundary_violations"] == 0

    for fname, expected_n in (("shard_000000.bltshard", 5), ("shard_000001.bltshard", 3)):
        out_file = out_dir / fname
        assert out_file.is_file()
        with BltShardReader(out_file) as reader:
            assert reader.num_samples == expected_n
            assert reader.l_bytes == l_bytes
            assert reader.l_patches == l_patches
            assert reader.max_patch_len == 16
            inv = reader.verify_invariants()
            assert inv["valid"] is True
            assert inv["observed_max_patch_len"] <= 16
            assert inv["control_boundary_violations"] == 0
            assert inv["max_patch_len_violations"] == 0

            # Explicit spot-check on every control byte across all repacked samples
            for s in range(reader.num_samples):
                b_row = reader.byte_ids[s]
                p_row = reader.patch_ids[s]
                for t in range(1, reader.l_bytes):
                    b = int(b_row[t])
                    if b == PAD_BYTE:
                        break
                    if b in CONTROL_BYTES:
                        assert int(p_row[t]) == int(p_row[t - 1]) + 1

    # Also verify CLI entrypoint (`python -m blt_rust_ts.repack`)
    cfg_path = tmp_path / "tiny_entropy.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "name: tiny_entropy",
                "mode: entropy",
                "packer:",
                "  seq_len: 96",
                f"  max_patches: {l_patches}",
                "  max_patch_len: 16",
                "  entropy_threshold: 2.6",
                "  delta_threshold: 1.5",
                "entropy_model:",
                "  vocab_size: 256",
                "  d_model: 32",
                "  num_layers: 2",
                "  num_heads: 4",
                "  mlp_dim: 64",
                "  window_size: 32",
                "  dtype: bf16",
                "  param_dtype: fp32",
                "  use_remat: false",
            ]
        ),
        encoding="utf-8",
    )
    weights_path = tmp_path / "tiny_weights.npz"
    save_params_npz(ent_pure, weights_path)
    cli_out = tmp_path / "cli_out"
    cli_stats = repack_main(
        [
            "--input-dir",
            str(in_dir),
            "--output-dir",
            str(cli_out),
            "--weights",
            str(weights_path),
            "--config",
            str(cfg_path),
            "--batch-size",
            "4",
        ]
    )
    assert cli_stats["shards"] == 2
    assert cli_stats["samples"] == 8
    assert cli_stats["control_boundary_violations"] == 0
    assert (cli_out / "shard_000000.bltshard").is_file()


def test_generate_bytes_greedy_top_p_entropy_and_eos_stop() -> None:
    blt_cfg = _tiny_blt_cfg()
    blt_model = BLTModel(blt_cfg, rngs=nnx.Rngs(19))
    params_pure = nnx.to_pure_dict(nnx.state(blt_model, nnx.Param))

    prompt = encode_segments(
        [
            ControlByte.BOS,
            ControlByte.FILE,
            "src/lib.rs\n",
            "pub fn add(a: i32, b: i32) -> i32 {",
        ]
    )

    # 1. Greedy generation with heuristic entropies: deterministic & finite
    res_g1 = generate_bytes(
        blt_cfg,
        params_pure,
        prompt,
        max_new_bytes=12,
        temperature=0.0,
        seq_len=64,
    )
    res_g2 = generate_bytes(
        blt_cfg,
        params_pure,
        prompt,
        max_new_bytes=12,
        temperature=0.0,
        seq_len=64,
    )
    assert res_g1.generated_bytes == res_g2.generated_bytes
    assert res_g1.text == res_g2.text
    assert 0 <= res_g1.num_generated_bytes <= 12
    assert PAD_BYTE not in res_g1.generated_bytes
    assert EOS_BYTE not in res_g1.generated_bytes
    assert isinstance(res_g1.text, str)

    # 2. Top-p sampling: reproducible with fixed seed via reusable ByteGenerator
    gen = ByteGenerator(blt_cfg, seq_len=64)
    res_s1 = gen.generate(
        params_pure,
        prompt,
        max_new_bytes=12,
        temperature=0.9,
        top_p=0.9,
        seed=123,
    )
    res_s2 = gen.generate(
        params_pure,
        prompt,
        max_new_bytes=12,
        temperature=0.9,
        top_p=0.9,
        seed=123,
    )
    assert res_s1.generated_bytes == res_s2.generated_bytes
    assert PAD_BYTE not in res_s1.generated_bytes
    assert EOS_BYTE not in res_s1.generated_bytes

    # 3. Generation with an explicit ByteEntropyModel (entropy_params)
    ent_cfg = _tiny_entropy_cfg()
    ent_model = ByteEntropyModel(ent_cfg, rngs=nnx.Rngs(5))
    ent_pure = nnx.to_pure_dict(nnx.state(ent_model, nnx.Param))
    res_ent = generate_bytes(
        blt_cfg,
        params_pure,
        prompt,
        max_new_bytes=6,
        temperature=0.0,
        entropy_params=ent_pure,
        entropy_model_cfg=ent_cfg,
        tau=2.6,
        delta_tau=1.5,
        seq_len=64,
    )
    assert 0 <= res_ent.num_generated_bytes <= 6
    assert PAD_BYTE not in res_ent.generated_bytes

    # 4. Deterministic `<|eos|>` (0xF6) early stopping
    # Run 1 greedy step to get a non-zero column that produces a positive dot product with h0,
    # then place that direction solely on the EOS_BYTE column so EOS is strictly argmax on step 0.
    eos_params = jax.tree_util.tree_map(lambda x: jnp.array(x), params_pure)
    lm_w = np.asarray(eos_params["local_decoder"]["mtp_head"]["lm_head"]["kernel"], dtype=np.float32)
    packed_prompt = pack_sequence(
        prompt,
        entropies=heuristic_byte_entropies(prompt),
        seq_len=64,
        max_patches=64,
        max_patch_len=16,
    )
    logits0 = np.asarray(
        blt_model(
            jnp.asarray(packed_prompt.byte_ids[None, :], dtype=jnp.int32),
            jnp.asarray(packed_prompt.patch_ids[None, :], dtype=jnp.int32),
            jnp.asarray(packed_prompt.patch_mask[None, :], dtype=jnp.bool_),
        )[0, len(prompt) - 1, 0, :],
        dtype=np.float32,
    )
    top_col = int(np.argmax(np.abs(logits0)))
    sign = 1.0 if logits0[top_col] >= 0.0 else -1.0
    eos_w = np.zeros_like(lm_w)
    eos_w[:, EOS_BYTE] = sign * lm_w[:, top_col] * 20.0
    eos_params["local_decoder"]["mtp_head"]["lm_head"]["kernel"] = jnp.asarray(
        eos_w, dtype=jnp.float32
    )

    res_eos = gen.generate(
        eos_params,
        prompt,
        max_new_bytes=16,
        temperature=0.0,
    )
    assert res_eos.stopped_on_eos is True
    assert res_eos.num_generated_bytes == 0
    assert res_eos.generated_bytes == b""
    assert res_eos.text == ""
