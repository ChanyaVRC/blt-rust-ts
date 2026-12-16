"""CPU unit tests for Phase 2 500M preparation: remat_global, eval_shape, Orbax resume, and corpus guards."""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from blt_rust_ts.bytes import ControlByte, encode_segments
from blt_rust_ts.gcs_io import use_gcs_backend
from blt_rust_ts.model.blt import BLTModel, compute_mtp_loss, count_parameters_eval_shape
from blt_rust_ts.model.config import (
    BLTConfig,
    EntropyModelConfig,
    GlobalTrunkConfig,
    HashEmbedConfig,
    LocalCodecConfig,
    LoomHyperParams,
    OptimConfig,
    StaticPackerConfig,
    TrainConfig,
    load_train_config,
)
from blt_rust_ts.patcher import (
    ByteEntropyModel,
    heuristic_byte_entropies,
    pack_batch,
)
from blt_rust_ts.repack import save_params_npz, write_bltshard
from blt_rust_ts.train import apply_cli_overrides, parse_args, run_training

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))


def _mini_500m_style_train_cfg(
    *,
    remat_global: bool = True,
    use_remat_local: bool = True,
    dtype: str = "fp32",
    grad_accum_steps: int = 2,
    shard_dir: str | None = None,
    checkpoint_dir: str = "ckpt",
) -> TrainConfig:
    return TrainConfig(
        name="mini_500m_test",
        mode="blt",
        batch_size=2,
        grad_accum_steps=grad_accum_steps,
        max_steps=6,
        log_every=2,
        checkpoint_every=3,
        max_checkpoints_to_keep=2,
        checkpoint_dir=checkpoint_dir,
        shard_dir=shard_dir,
        seed=17,
        packer=StaticPackerConfig(seq_len=64, max_patches=24, max_patch_len=16),
        optim=OptimConfig(
            muon_lr=1.5e-3,
            adamw_lr=3.0e-4,
            warmup_steps=2,
            stable_steps=4,
            decay_steps=2,
            decay_type="sqrt",
        ),
        model=BLTConfig(
            dtype=dtype,
            param_dtype="fp32",
            remat_global=remat_global,
            hash_embed=HashEmbedConfig(
                d_local=32, num_buckets=128, hash_dim=4, dtype=dtype, param_dtype="fp32"
            ),
            local_codec=LocalCodecConfig(
                d_local=32,
                d_global=48,
                encoder_layers=2,
                decoder_layers=2,
                num_heads=4,
                mlp_dim=64,
                window_size=32,
                max_patch_len=16,
                mtp_horizon=4,
                dtype=dtype,
                param_dtype="fp32",
                use_remat=use_remat_local,
            ),
            global_trunk=GlobalTrunkConfig(
                type="loomformer",
                d_model=48,
                num_layers=3,
                num_heads=4,
                mlp_dim=96,
                rope_mode="rirope",
                dtype=dtype,
                param_dtype="fp32",
                use_remat=remat_global,
                remat_global=remat_global,
                loom=LoomHyperParams(
                    d_k=8,
                    d_r=16,
                    rope_dim=4,
                    ffn_m_dim=48,
                    last_ffn_x_dim=128,
                    clone_vo_init=True,
                ),
            ),
        ),
    )


def test_500m_eval_shape_zero_allocation_param_count_and_static_shapes() -> None:
    """Verify 500M config zero-allocation parameter count (~505.4M) and static 4K/16K output shapes."""
    cfg = load_train_config(REPO_ROOT / "configs" / "main_500m.yaml")
    assert cfg.model.remat_global is True
    assert cfg.model.global_trunk.effective_use_remat is True
    assert cfg.model.global_trunk.num_layers == 24
    assert cfg.model.global_trunk.d_model == 1280
    assert cfg.optim.decay_type == "sqrt"
    assert cfg.optim.stable_steps >= 50_000

    counts = count_parameters_eval_shape(cfg)
    assert counts["total"] == 505_435_936
    assert counts["global_trunk"] > 400_000_000
    assert counts["hash_embed"] > 0
    assert counts["local_encoder"] > 0
    assert counts["local_decoder"] > 0

    # Verify zero-allocation abstract forward shapes for both 4096/1024 and 16384/3072 static shapes
    for l_bytes, l_patches in ((4096, 1024), (16384, 3072)):
        def _abstract_forward(b_ids, p_ids, p_mask):
            model = BLTModel(cfg.model, rngs=nnx.Rngs(0))
            return model(b_ids, p_ids, p_mask)

        out_shape = jax.eval_shape(
            _abstract_forward,
            jax.ShapeDtypeStruct((1, l_bytes), jnp.int32),
            jax.ShapeDtypeStruct((1, l_bytes), jnp.int32),
            jax.ShapeDtypeStruct((1, l_patches), jnp.bool_),
        )
        assert out_shape.shape == (1, l_bytes, 4, 256)
        assert out_shape.dtype == jnp.float32


def test_remat_global_cli_and_exact_gradient_parity() -> None:
    """`remat_global=True` vs `False` must match forward outputs and every parameter gradient."""
    # CLI flag wiring test
    cfg_cli = load_train_config(REPO_ROOT / "configs" / "main_500m.yaml")
    args_off = parse_args(["--config", "configs/main_500m.yaml", "--no-remat-global"])
    apply_cli_overrides(cfg_cli, args_off)
    assert cfg_cli.model.remat_global is False
    assert cfg_cli.model.global_trunk.effective_use_remat is False
    assert cfg_cli.model.local_codec.use_remat is True  # local stays on

    args_on = parse_args(
        ["--config", "configs/main_500m.yaml", "--no-remat", "--remat-global", "--seq-len", "4096", "--max-patches", "1024"]
    )
    apply_cli_overrides(cfg_cli, args_on)
    assert cfg_cli.model.remat_global is True
    assert cfg_cli.model.global_trunk.effective_use_remat is True
    assert cfg_cli.model.local_codec.use_remat is False
    assert cfg_cli.packer.seq_len == 4096
    assert cfg_cli.packer.max_patches == 1024

    # Exact forward + gradient parity on mini 500M architecture
    cfg_re = _mini_500m_style_train_cfg(remat_global=True, use_remat_local=True, dtype="fp32")
    cfg_no = _mini_500m_style_train_cfg(remat_global=False, use_remat_local=False, dtype="fp32")

    m_re = BLTModel(cfg_re.model, rngs=nnx.Rngs(7))
    m_no = BLTModel(cfg_no.model, rngs=nnx.Rngs(7))
    gd_re, ps_re, rs_re = nnx.split(m_re, nnx.Param, ...)
    gd_no, ps_no, rs_no = nnx.split(m_no, nnx.Param, ...)
    p_re = nnx.to_pure_dict(ps_re)
    p_no = nnx.to_pure_dict(ps_no)

    seqs = [
        encode_segments([ControlByte.BOS, ControlByte.FILE, "src/a.rs\n", "pub fn f(x: u32) -> u32 { x + 1 }\n", ControlByte.EOS]),
        encode_segments([ControlByte.BOS, ControlByte.FILE, "src/b.ts\n", "export const inc = (x: number): number => x + 1;\n", ControlByte.EOS]),
    ]
    batch = pack_batch(
        seqs,
        [heuristic_byte_entropies(s) for s in seqs],
        cfg=StaticPackerConfig(seq_len=64, max_patches=24, max_patch_len=16),
    ).as_jax()

    @jax.jit
    def eval_re(p):
        def fn(pp):
            logits = nnx.merge(gd_re, nnx.State(pp), rs_re)(
                batch["byte_ids"],
                batch["patch_ids"],
                batch["patch_mask"],
                patch_byte_indices=batch["patch_byte_indices"],
                patch_byte_mask=batch["patch_byte_mask"],
            )
            loss, _ = compute_mtp_loss(logits, batch["byte_ids"], mtp_weights=cfg_re.model.mtp_weights)
            return loss, logits

        return jax.value_and_grad(fn, has_aux=True)(p)

    @jax.jit
    def eval_no(p):
        def fn(pp):
            logits = nnx.merge(gd_no, nnx.State(pp), rs_no)(
                batch["byte_ids"],
                batch["patch_ids"],
                batch["patch_mask"],
                patch_byte_indices=batch["patch_byte_indices"],
                patch_byte_mask=batch["patch_byte_mask"],
            )
            loss, _ = compute_mtp_loss(logits, batch["byte_ids"], mtp_weights=cfg_no.model.mtp_weights)
            return loss, logits

        return jax.value_and_grad(fn, has_aux=True)(p)

    (loss_re, logits_re), grads_re = eval_re(p_re)
    (loss_no, logits_no), grads_no = eval_no(p_no)

    np.testing.assert_allclose(float(loss_re), float(loss_no), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(logits_re), np.asarray(logits_no), rtol=1e-5, atol=1e-5)
    for g_re, g_no in zip(jax.tree_util.tree_leaves(grads_re), jax.tree_util.tree_leaves(grads_no)):
        np.testing.assert_allclose(np.asarray(g_re), np.asarray(g_no), rtol=1e-5, atol=1e-5)


def _write_dummy_bltshards(shard_dir: Path, *, num_shards: int = 3, samples_per_shard: int = 8) -> None:
    shard_dir.mkdir(parents=True, exist_ok=True)
    packer_cfg = StaticPackerConfig(seq_len=64, max_patches=24, max_patch_len=16)
    for s_idx in range(num_shards):
        seqs = [
            encode_segments(
                [
                    ControlByte.BOS,
                    ControlByte.FILE,
                    f"src/s{s_idx}_i{i}.rs\n",
                    f"pub fn fn_{s_idx}_{i}(v: i32) -> i32 {{ v + {i + 1} }}\n",
                    ControlByte.EOS,
                ]
            )
            for i in range(samples_per_shard)
        ]
        packed = pack_batch(seqs, [heuristic_byte_entropies(s) for s in seqs], cfg=packer_cfg)
        write_bltshard(
            shard_dir / f"shard_{s_idx:05d}.bltshard",
            packed.byte_ids.astype(np.uint8),
            packed.patch_ids.astype(np.uint16),
            packed.patch_mask.astype(np.uint8),
            max_patch_len=16,
        )


def test_500m_style_orbax_two_leg_resume_matches_continuous(tmp_path: Path) -> None:
    """2-leg Orbax `--resume latest` with multi-shard streaming + grad_accum matches uninterrupted run."""
    shard_dir = tmp_path / "shards"
    _write_dummy_bltshards(shard_dir, num_shards=3, samples_per_shard=6)

    # Continuous 6-step baseline
    cfg_cont = _mini_500m_style_train_cfg(
        remat_global=True,
        grad_accum_steps=2,
        shard_dir=str(shard_dir),
        checkpoint_dir=str(tmp_path / "ckpt_cont"),
    )
    res_cont = run_training(cfg_cont, resume="none", enable_async_checkpointing=False)
    assert res_cont["step"] == 6
    assert res_cont["non_finite_steps"] == 0

    # Two-leg relay: Leg 1 (0 -> 3), Leg 2 (--resume latest: 3 -> 6)
    ckpt_relay = str(tmp_path / "ckpt_relay")
    cfg_leg1 = _mini_500m_style_train_cfg(
        remat_global=True,
        grad_accum_steps=2,
        shard_dir=str(shard_dir),
        checkpoint_dir=ckpt_relay,
    )
    res_leg1 = run_training(
        cfg_leg1, resume="latest", session_steps=3, enable_async_checkpointing=False
    )
    assert res_leg1["start_step"] == 0
    assert res_leg1["step"] == 3
    assert res_leg1["non_finite_steps"] == 0

    cfg_leg2 = _mini_500m_style_train_cfg(
        remat_global=True,
        grad_accum_steps=2,
        shard_dir=str(shard_dir),
        checkpoint_dir=ckpt_relay,
    )
    res_leg2 = run_training(
        cfg_leg2, resume="latest", session_steps=3, enable_async_checkpointing=False
    )
    assert res_leg2["start_step"] == 3
    assert res_leg2["step"] == 6
    assert res_leg2["non_finite_steps"] == 0
    assert res_leg2["data_state"] == res_cont["data_state"]

    # Loss trajectory & final weights match continuous run
    np.testing.assert_allclose(
        res_leg2["history"][-1]["loss"], res_cont["history"][-1]["loss"], rtol=1e-5, atol=1e-5
    )
    for l_rel, l_cont in zip(
        jax.tree_util.tree_leaves(res_leg2["params"]),
        jax.tree_util.tree_leaves(res_cont["params"]),
    ):
        np.testing.assert_allclose(np.asarray(l_rel), np.asarray(l_cont), rtol=1e-5, atol=1e-5)


class _InMemoryGcsBackend:
    def __init__(self) -> None:
        self._store: dict[tuple[str, str], bytes] = {}

    def exists(self, bucket: str, blob_path: str) -> bool:
        return (bucket, blob_path) in self._store

    def size(self, bucket: str, blob_path: str) -> int | None:
        data = self._store.get((bucket, blob_path))
        return len(data) if data is not None else None

    def list_blobs(
        self, bucket: str, prefix: str, *, recursive: bool = False
    ) -> list[tuple[str, int]]:
        norm = prefix.strip("/")
        norm_p = f"{norm}/" if norm else ""
        out: list[tuple[str, int]] = []
        for (b, name), data in self._store.items():
            if b != bucket or not name.startswith(norm_p):
                continue
            rem = name[len(norm_p) :]
            if not rem:
                continue
            if not recursive and "/" in rem:
                continue
            out.append((name, len(data)))
        out.sort()
        return out

    def read_bytes(self, bucket: str, blob_path: str) -> bytes:
        return self._store[(bucket, blob_path)]

    def write_bytes(self, bucket: str, blob_path: str, data: bytes) -> None:
        self._store[(bucket, blob_path)] = bytes(data)

    def download_to_path(self, bucket: str, blob_path: str, local_path: Path) -> None:
        local_path.write_bytes(self._store[(bucket, blob_path)])

    def upload_from_path(self, local_path: Path, bucket: str, blob_path: str) -> None:
        self._store[(bucket, blob_path)] = local_path.read_bytes()


def test_gcs_relay_repack_val_compat_and_shard_resume(tmp_path: Path) -> None:
    """Verify `repack_to_gcs` handles train/val/val_compat splits and per-shard resume."""
    import gcs_relay

    src_root = tmp_path / "raw_shards"
    for split in ("train", "val", "val_compat"):
        _write_dummy_bltshards(src_root / split, num_shards=2, samples_per_shard=2)

    ent_cfg = EntropyModelConfig(
        d_model=32, num_layers=1, num_heads=4, mlp_dim=64, window_size=32, dtype="fp32", use_remat=False
    )
    ent_cfg_path = tmp_path / "ent.yaml"
    ent_cfg_path.write_text(
        "name: mini_ent\nmode: entropy\npacker:\n  seq_len: 64\n  max_patches: 24\n  max_patch_len: 16\n"
        "  entropy_threshold: 2.6\n  delta_threshold: 1.5\n"
        "entropy_model:\n  d_model: 32\n  num_layers: 1\n  num_heads: 4\n  mlp_dim: 64\n"
        "  window_size: 32\n  dtype: fp32\n  use_remat: false\n",
        encoding="utf-8",
    )
    ent_model = ByteEntropyModel(ent_cfg, rngs=nnx.Rngs(0))
    weights_path = tmp_path / "ent.npz"
    save_params_npz(nnx.state(ent_model, nnx.Param), weights_path)

    backend = _InMemoryGcsBackend()
    with use_gcs_backend(backend):
        res1 = gcs_relay.repack_to_gcs(
            str(src_root),
            str(weights_path),
            "gs://test-bucket/phase2_500m",
            entropy_config=ent_cfg_path,
            batch_size=2,
        )
        assert set(res1["splits"].keys()) == {"train", "val", "val_compat"}
        for split in ("train", "val", "val_compat"):
            assert res1["splits"][split]["status"] == "repacked"
            assert res1["splits"][split]["stats"]["control_boundary_violations"] == 0

        # Second call skips all populated splits cleanly
        res2 = gcs_relay.repack_to_gcs(
            str(src_root),
            str(weights_path),
            "gs://test-bucket/phase2_500m",
            entropy_config=ent_cfg_path,
            batch_size=2,
        )
        for split in ("train", "val", "val_compat"):
            assert res2["splits"][split]["status"] == "skipped"


def test_corpus_builder_fast_heuristic_and_leak_guards() -> None:
    """Verify fast NumPy entropy heuristic matches reference and leak guards cover all 16 Eval clusters."""
    import build_phase2_500m_corpus as cb

    raw = encode_segments(
        [
            ControlByte.BOS,
            ControlByte.FILE,
            "src/lib.rs\n",
            "pub fn add(a: u64, b: u64) -> u64 { a + b }\n",
            ControlByte.EOS,
            ControlByte.PAD,
            ControlByte.PAD,
        ]
    )
    u8 = np.frombuffer(raw, dtype=np.uint8)
    ref = heuristic_byte_entropies(u8)
    fast = cb.heuristic_entropies_fast(u8)
    np.testing.assert_allclose(fast, ref, rtol=0.0, atol=0.0)

    guards = cb.build_eval_leak_guards()
    assert len(guards["cluster_ids"]) == 16
    assert len(guards["symbols"]) >= 16
    assert "serde" in cb.FORBIDDEN_TRAIN_REPOS
    assert "tanstack-query" in cb.FORBIDDEN_TRAIN_REPOS
    for r in ("tantivy", "sqlx", "ratatui", "svelte", "astro", "solid"):
        assert r in cb.FORBIDDEN_TRAIN_REPOS
