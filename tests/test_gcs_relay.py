"""Offline unit & integration tests for GCS (`gs://`) I/O, caching, and multi-session relay."""

from __future__ import annotations

import builtins
import importlib.util
import json
from pathlib import Path
from typing import Any

import jax
import numpy as np
import orbax.checkpoint as ocp
import pytest
import yaml
from etils import epath
from flax import nnx

from blt_rust_ts import gcs_io
from blt_rust_ts.bytes import ControlByte, encode_segments
from blt_rust_ts.data_pipeline import (
    BltShardReader,
    ResumableBltShardDataset,
    ResumableShardLoader,
    create_shard_loader,
    write_packed_shard,
    write_shard_manifest,
)
from blt_rust_ts.model.blt import BLTModel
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
from blt_rust_ts.patcher import (
    ByteEntropyModel,
    StaticPackerConfig,
    heuristic_byte_entropies,
    pack_batch,
    pack_sequence,
)
from blt_rust_ts.repack import load_params_npz, save_params_npz, write_bltshard
from blt_rust_ts.train import (
    OrbaxCheckpointer,
    _resolve_checkpoint_dir,
    run_from_args,
    run_training,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_gcs_relay_module() -> Any:
    script_path = REPO_ROOT / "scripts" / "gcs_relay.py"
    spec = importlib.util.spec_from_file_location("gcs_relay_script", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeGcsBackend:
    """In-memory mock GCS backend with call counters (zero network access)."""

    def __init__(self) -> None:
        self.blobs: dict[tuple[str, str], bytes] = {}
        self.download_calls: list[tuple[str, str]] = []
        self.upload_calls: list[tuple[str, str]] = []
        self.fail_next_download: bool = False

    def put(self, uri: str, data: bytes) -> None:
        bucket, blob_path = gcs_io.parse_gcs_uri(uri)
        self.blobs[(bucket, blob_path)] = bytes(data)

    def get(self, uri: str) -> bytes:
        bucket, blob_path = gcs_io.parse_gcs_uri(uri)
        return self.blobs[(bucket, blob_path)]

    def exists(self, bucket: str, blob_path: str) -> bool:
        return (bucket, blob_path) in self.blobs

    def size(self, bucket: str, blob_path: str) -> int | None:
        data = self.blobs.get((bucket, blob_path))
        return len(data) if data is not None else None

    def list_blobs(
        self, bucket: str, prefix: str, *, recursive: bool = False
    ) -> list[tuple[str, int]]:
        norm = gcs_io._normalize_list_prefix(prefix)
        out: list[tuple[str, int]] = []
        for (b, name), data in self.blobs.items():
            if b != bucket:
                continue
            if norm and not name.startswith(norm):
                continue
            rel = name[len(norm) :] if norm else name
            if not rel:
                continue
            if not recursive and "/" in rel:
                continue
            out.append((name, len(data)))
        out.sort(key=lambda item: item[0])
        return out

    def read_bytes(self, bucket: str, blob_path: str) -> bytes:
        if (bucket, blob_path) not in self.blobs:
            raise FileNotFoundError(f"gs://{bucket}/{blob_path}")
        return self.blobs[(bucket, blob_path)]

    def write_bytes(self, bucket: str, blob_path: str, data: bytes) -> None:
        self.blobs[(bucket, blob_path)] = bytes(data)
        self.upload_calls.append((bucket, blob_path))

    def download_to_path(self, bucket: str, blob_path: str, local_path: Path) -> None:
        self.download_calls.append((bucket, blob_path))
        if self.fail_next_download:
            self.fail_next_download = False
            local_path.write_bytes(b"partial-corrupt")
            raise RuntimeError("Simulated mid-download network failure")
        data = self.read_bytes(bucket, blob_path)
        local_path.write_bytes(data)

    def upload_from_path(self, local_path: Path, bucket: str, blob_path: str) -> None:
        self.blobs[(bucket, blob_path)] = local_path.read_bytes()
        self.upload_calls.append((bucket, blob_path))


def _make_bltshard_bytes(
    tmp_path: Path,
    name: str,
    raw_seqs: list[bytes],
    *,
    l_bytes: int = 48,
    l_patches: int = 16,
) -> bytes:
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
    out_file = tmp_path / name
    write_bltshard(
        out_file,
        np.stack([p.byte_ids for p in packed], axis=0),
        np.stack([p.patch_ids for p in packed], axis=0),
        np.stack([p.patch_mask for p in packed], axis=0),
        max_patch_len=16,
    )
    return out_file.read_bytes()


def _tiny_blt_train_config(
    ckpt_dir: str | Path,
    shard_dir: str | Path | None,
    *,
    max_steps: int = 6,
    checkpoint_every: int = 100,
) -> TrainConfig:
    return TrainConfig(
        name="tiny_relay_blt",
        mode="blt",
        batch_size=2,
        grad_accum_steps=1,
        max_steps=max_steps,
        log_every=1,
        checkpoint_every=checkpoint_every,
        max_checkpoints_to_keep=3,
        checkpoint_dir=str(ckpt_dir),
        shard_dir=str(shard_dir) if shard_dir is not None else None,
        seed=77,
        packer=StaticPackerConfig(seq_len=48, max_patches=16, max_patch_len=16),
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
                use_remat=False,
            ),
            global_trunk=GlobalTrunkConfig(
                type="loomformer",
                d_model=32,
                num_layers=2,
                num_heads=4,
                mlp_dim=64,
                dtype="bf16",
                use_remat=False,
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


def _write_tiny_yaml(path: Path, cfg_dict: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")
    return path


def test_gcs_io_uris_listing_caching_atomic_and_missing_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert gcs_io.is_gcs_uri("gs://bucket/a/b")
    assert not gcs_io.is_gcs_uri(tmp_path / "local")
    assert gcs_io.parse_gcs_uri("gs://my-bucket/dir/file.bin") == ("my-bucket", "dir/file.bin")
    assert gcs_io.parse_gcs_uri("gs://my-bucket/") == ("my-bucket", "")
    with pytest.raises(ValueError, match="missing a bucket"):
        gcs_io.parse_gcs_uri("gs:///only/path")

    assert gcs_io.join_uri("gs://b/prefix/", "sub", "shard_000000.bltshard") == (
        "gs://b/prefix/sub/shard_000000.bltshard"
    )
    assert gcs_io.join_uri("gs://b/prefix", r"sub\nested.json") == "gs://b/prefix/sub/nested.json"
    assert gcs_io.uri_basename("gs://b/prefix/shard_000000.bltshard") == "shard_000000.bltshard"
    assert gcs_io.uri_basename(tmp_path / "x.txt") == "x.txt"

    fake = FakeGcsBackend()
    fake.put("gs://b/run/train/shard_000000.bltshard", b"train-0")
    fake.put("gs://b/run/train/shard_000001.bltshard", b"train-1")
    fake.put("gs://b/run/train/manifest.json", b"{}")
    fake.put("gs://b/run/train_old/shard_000000.bltshard", b"old-0")
    fake.put("gs://b/run/val/shard_000000.bltshard", b"val-0")

    with gcs_io.use_gcs_backend(fake):
        # Prefix boundary check: listing `train` must never match `train_old`
        listed = gcs_io.list_uris("gs://b/run/train", suffix=".bltshard", recursive=False)
        assert listed == [
            "gs://b/run/train/shard_000000.bltshard",
            "gs://b/run/train/shard_000001.bltshard",
        ]
        rec = gcs_io.list_uris("gs://b/run", suffix=".bltshard", recursive=True)
        assert len(rec) == 4

        # Atomic cache miss -> hit -> env var default -> zero split collision
        cache_root = tmp_path / "ssd_cache"
        monkeypatch.setenv("BLT_SHARD_CACHE_DIR", str(cache_root))
        p_train = gcs_io.ensure_local_file("gs://b/run/train/shard_000000.bltshard")
        p_val = gcs_io.ensure_local_file("gs://b/run/val/shard_000000.bltshard")
        assert p_train != p_val
        assert p_train.read_bytes() == b"train-0"
        assert p_val.read_bytes() == b"val-0"
        assert len(fake.download_calls) == 2

        # Second call is a pure cache hit (no download)
        p_train_again = gcs_io.ensure_local_file("gs://b/run/train/shard_000000.bltshard")
        assert p_train_again == p_train
        assert len(fake.download_calls) == 2
        assert not (p_train.parent / f"{p_train.name}.tmp").exists()

        # Simulated download failure must not leave partial destination or `.tmp` file behind
        fake.fail_next_download = True
        fail_dst = tmp_path / "atomic_fail" / "shard.bin"
        with pytest.raises(RuntimeError, match="Simulated mid-download"):
            gcs_io.download_file("gs://b/run/train/shard_000001.bltshard", fail_dst)
        assert not fail_dst.exists()
        assert not (fail_dst.parent / f"{fail_dst.name}.tmp").exists()

        # Upload idempotency (overwrite=False skips identical size, uploads when changed)
        src_file = tmp_path / "upload_me.bin"
        src_file.write_bytes(b"hello-world")
        assert gcs_io.upload_file(src_file, "gs://b/up/file.bin", overwrite=False) is True
        assert gcs_io.upload_file(src_file, "gs://b/up/file.bin", overwrite=False) is False
        src_file.write_bytes(b"hello-world-longer")
        assert gcs_io.upload_file(src_file, "gs://b/up/file.bin", overwrite=False) is True
        assert gcs_io.read_bytes("gs://b/up/file.bin") == b"hello-world-longer"

    # Clean ImportError when neither google.cloud.storage nor gcsfs is importable
    real_import = builtins.__import__

    def _block_gcs_imports(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "gcsfs" or name.startswith("google.cloud"):
            raise ImportError(f"blocked {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(gcs_io, "_BACKEND_OVERRIDE", None)
    monkeypatch.setattr(gcs_io, "_CACHED_BACKEND", None)
    monkeypatch.setattr(builtins, "__import__", _block_gcs_imports)
    with pytest.raises(ImportError, match="google-cloud-storage.*gcsfs"):
        gcs_io.get_gcs_backend()


def test_bltshard_and_npz_loaders_over_mocked_gcs_with_local_ssd_cache(tmp_path: Path) -> None:
    seqs_0 = [
        encode_segments([ControlByte.BOS, f"pub fn a_{i}() -> i32 {{ {i} }}\n", ControlByte.EOS])
        for i in range(4)
    ]
    seqs_1 = [
        encode_segments([ControlByte.BOS, f"export const b_{i} = {i};\n", ControlByte.EOS])
        for i in range(4)
    ]
    raw_0 = _make_bltshard_bytes(tmp_path, "s0.bltshard", seqs_0)
    raw_1 = _make_bltshard_bytes(tmp_path, "s1.bltshard", seqs_1)

    fake = FakeGcsBackend()
    base_uri = "gs://mock-bucket/phase1/train"
    fake.put(f"{base_uri}/shard_000000.bltshard", raw_0)
    fake.put(f"{base_uri}/shard_000001.bltshard", raw_1)
    fake.put(
        f"{base_uri}/manifest.json",
        json.dumps({"shards": ["shard_000000.bltshard", "shard_000001.bltshard"]}).encode("utf-8"),
    )

    cache_dir = tmp_path / "shard_cache"
    with gcs_io.use_gcs_backend(fake):
        # 1. Direct BltShardReader uses local SSD cache + native mmap
        with BltShardReader(f"{base_uri}/shard_000000.bltshard", cache_dir=cache_dir) as r1:
            assert r1.path == f"{base_uri}/shard_000000.bltshard"
            assert r1.local_path.is_file()
            assert r1._mmap is not None
            assert r1.num_samples == 4
            assert r1.verify_invariants()["valid"] is True
            expected_bytes_0 = r1.byte_ids.copy()
        assert len(fake.download_calls) == 1

        # Second open hits cache (still 1 download total)
        with BltShardReader(f"{base_uri}/shard_000000.bltshard", cache_dir=cache_dir) as r2:
            np.testing.assert_array_equal(r2.byte_ids, expected_bytes_0)
        assert len(fake.download_calls) == 1

        # 2. ResumableBltShardDataset / create_shard_loader with resume cursor continuity
        loader_a = create_shard_loader(
            base_uri, batch_size=3, shuffle=True, seed=17, cache_dir=cache_dir
        )
        assert isinstance(loader_a, ResumableBltShardDataset)
        try:
            _ = loader_a.next_batch()
            saved_cursor = loader_a.get_state()
            expected_next = loader_a.next_batch()
        finally:
            loader_a.close()

        # Both shards were downloaded at most once each
        assert len(fake.download_calls) == 2

        loader_b = create_shard_loader(
            base_uri, batch_size=3, shuffle=True, seed=17, cache_dir=cache_dir
        )
        try:
            loader_b.set_state(saved_cursor)
            restored_next = loader_b.next_batch()
        finally:
            loader_b.close()

        np.testing.assert_array_equal(restored_next.byte_ids, expected_next.byte_ids)
        np.testing.assert_array_equal(restored_next.patch_ids, expected_next.patch_ids)
        np.testing.assert_array_equal(restored_next.patch_mask, expected_next.patch_mask)
        # Re-opening loader_b triggered zero extra downloads
        assert len(fake.download_calls) == 2

        # 3. Also test discovery when manifest.json is absent
        no_manifest_uri = "gs://mock-bucket/phase1/val"
        fake.put(f"{no_manifest_uri}/shard_000000.bltshard", raw_1)
        val_loader = create_shard_loader(
            no_manifest_uri, batch_size=2, shuffle=False, cache_dir=cache_dir
        )
        try:
            vb = val_loader.next_batch()
            assert vb.byte_ids.shape == (2, 48)
        finally:
            val_loader.close()

        # 4. Also verify legacy `.npz` ResumableShardLoader over mocked gs://
        packer_cfg = StaticPackerConfig(seq_len=48, max_patches=16, max_patch_len=16)
        packed = pack_batch(seqs_0, [heuristic_byte_entropies(s) for s in seqs_0], cfg=packer_cfg)
        npz_uri = "gs://mock-bucket/npz_shards"
        p_out = write_packed_shard(npz_uri, 0, packed)
        write_shard_manifest(npz_uri, [gcs_io.uri_basename(p_out)], {"seq_len": 48})
        npz_loader = create_shard_loader(npz_uri, batch_size=2, cache_dir=cache_dir)
        assert isinstance(npz_loader, ResumableShardLoader)
        nb = npz_loader.next_batch()
        assert nb.byte_ids.shape == (2, 48)


def test_orbax_checkpointer_preserves_gs_uri_without_path_resolve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gs_ckpt = "gs://my-relay-bucket/blt-rust-ts/checkpoints/smoke_150m/"
    resolved = _resolve_checkpoint_dir(gs_ckpt)
    assert isinstance(resolved, epath.Path)
    assert str(resolved) == "gs://my-relay-bucket/blt-rust-ts/checkpoints/smoke_150m"
    assert "\\" not in str(resolved)
    assert str(resolved).startswith("gs://")

    captured: dict[str, Any] = {}

    class _DummyManager:
        def __init__(self, directory: Any, options: Any = None) -> None:
            captured["directory"] = directory
            captured["options"] = options

        def latest_step(self) -> int | None:
            return None

        def wait_until_finished(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(ocp, "CheckpointManager", _DummyManager)
    cp = OrbaxCheckpointer(gs_ckpt, max_to_keep=2, enable_async=False)
    try:
        assert isinstance(cp.directory, epath.Path)
        assert str(cp.directory) == "gs://my-relay-bucket/blt-rust-ts/checkpoints/smoke_150m"
        assert str(captured["directory"]) == "gs://my-relay-bucket/blt-rust-ts/checkpoints/smoke_150m"
    finally:
        cp.close()


def test_multi_session_relay_init_weights_resume_session_steps_and_export_npz(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seqs = [
        encode_segments([ControlByte.BOS, f"pub fn relay_{i}() -> u32 {{ {i} }}\n", ControlByte.EOS])
        for i in range(8)
    ]
    shard_bytes = _make_bltshard_bytes(tmp_path, "relay_0.bltshard", seqs)

    fake = FakeGcsBackend()
    train_uri = "gs://relay-bucket/phase1/train"
    fake.put(f"{train_uri}/shard_000000.bltshard", shard_bytes)
    fake.put(
        f"{train_uri}/manifest.json",
        json.dumps({"shards": ["shard_000000.bltshard"]}).encode("utf-8"),
    )

    ckpt_dir = tmp_path / "ckpt_relay"
    cache_dir = tmp_path / "cache_relay"
    cfg_base = _tiny_blt_train_config(ckpt_dir, train_uri, max_steps=5, checkpoint_every=100)

    # Create two distinct init weight `.npz` files in mocked GCS:
    # - init_v1: used in Session 1 (distinct seed=999)
    # - init_v2: passed in Session 2, MUST be ignored because Orbax checkpoint exists!
    model_v1 = BLTModel(cfg_base.model, rngs=nnx.Rngs(params=999))
    params_v1 = nnx.to_pure_dict(nnx.state(model_v1, nnx.Param))
    model_v2 = BLTModel(cfg_base.model, rngs=nnx.Rngs(params=555))
    params_v2 = nnx.to_pure_dict(nnx.state(model_v2, nnx.Param))

    init_v1_uri = "gs://relay-bucket/weights/init_v1.npz"
    init_v2_uri = "gs://relay-bucket/weights/init_v2.npz"
    export_leg1_uri = "gs://relay-bucket/weights/leg1.npz"
    export_leg2_uri = "gs://relay-bucket/weights/leg2.npz"

    with gcs_io.use_gcs_backend(fake):
        save_params_npz(params_v1, init_v1_uri)
        save_params_npz(params_v2, init_v2_uri)

        # Session 1: 0 -> 2 with --init-weights (v1), --session-steps 2, --export-npz
        res1 = run_training(
            _tiny_blt_train_config(ckpt_dir, train_uri, max_steps=5, checkpoint_every=100),
            resume="latest",
            enable_async_checkpointing=False,
            init_weights=init_v1_uri,
            session_steps=2,
            export_npz=export_leg1_uri,
            shard_cache_dir=cache_dir,
        )
        out1 = capsys.readouterr().out
        assert "[init-weights] Loaded initial weights" in out1
        assert res1["start_step"] == 0
        assert res1["step"] == 2
        assert res1["steps_executed"] == 2
        assert len(res1["history"]) == 2
        assert res1["exported_npz"] == export_leg1_uri
        assert gcs_io.uri_exists(export_leg1_uri)

        # Even though checkpoint_every=100, end-of-session checkpoint at step 2 MUST exist
        cp = OrbaxCheckpointer(ckpt_dir, enable_async=False)
        try:
            assert cp.latest_step() == 2
        finally:
            cp.close()

        # Verify exported fp16 .npz from Session 1 reloads cleanly into template
        reloaded_leg1 = load_params_npz(export_leg1_uri, res1["params"], cache_dir=cache_dir)
        for a, b in zip(
            jax.tree_util.tree_leaves(res1["params"]),
            jax.tree_util.tree_leaves(reloaded_leg1),
        ):
            atol = 1e-2 if a.ndim >= 2 else 1e-6
            np.testing.assert_allclose(np.asarray(b), np.asarray(a), atol=atol, rtol=1e-2)

        # Session 2: 2 -> 4 with --resume latest + --init-weights (v2 MUST be ignored)
        res2 = run_training(
            _tiny_blt_train_config(ckpt_dir, train_uri, max_steps=5, checkpoint_every=100),
            resume="latest",
            enable_async_checkpointing=False,
            init_weights=init_v2_uri,
            session_steps=2,
            export_npz=export_leg2_uri,
            shard_cache_dir=cache_dir,
        )
        out2 = capsys.readouterr().out
        assert "Skipping --init-weights" in out2
        assert res2["start_step"] == 2
        assert res2["step"] == 4
        assert res2["steps_executed"] == 2
        assert [int(r["step"]) for r in res2["history"]] == [3, 4]
        assert gcs_io.uri_exists(export_leg2_uri)

        # Compare Session 1+2 (0 -> 2 -> 4) against uninterrupted 0 -> 4 run starting from init_v1
        ckpt_uninterrupted = tmp_path / "ckpt_uninterrupted"
        res_full = run_training(
            _tiny_blt_train_config(
                ckpt_uninterrupted, train_uri, max_steps=4, checkpoint_every=100
            ),
            resume="none",
            enable_async_checkpointing=False,
            init_weights=init_v1_uri,
            shard_cache_dir=cache_dir,
        )
        assert res2["data_state"] == res_full["data_state"]
        for a, b in zip(
            jax.tree_util.tree_leaves(res2["params"]),
            jax.tree_util.tree_leaves(res_full["params"]),
        ):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5)

        # Session 3: session_steps=5 caps cleanly at max_steps=5 (runs only 1 step: 4 -> 5)
        res3 = run_training(
            _tiny_blt_train_config(ckpt_dir, train_uri, max_steps=5, checkpoint_every=100),
            resume="latest",
            enable_async_checkpointing=False,
            session_steps=5,
            shard_cache_dir=cache_dir,
        )
        assert res3["start_step"] == 4
        assert res3["step"] == 5
        assert res3["steps_executed"] == 1

        # Session 4: already at max_steps=5 -> cleanly executes 0 steps
        res4 = run_training(
            _tiny_blt_train_config(ckpt_dir, train_uri, max_steps=5, checkpoint_every=100),
            resume="latest",
            enable_async_checkpointing=False,
            session_steps=2,
            shard_cache_dir=cache_dir,
        )
        assert res4["start_step"] == 5
        assert res4["step"] == 5
        assert res4["steps_executed"] == 0
        assert res4["history"] == []


def test_gcs_relay_cli_upload_repack_and_train_leg_offline(tmp_path: Path) -> None:
    relay = _load_gcs_relay_module()
    fake = FakeGcsBackend()

    # 1. `upload-dir` idempotency
    local_src = tmp_path / "local_phase0"
    (local_src / "train").mkdir(parents=True)
    (local_src / "val").mkdir(parents=True)
    seqs_tr = [
        encode_segments([ControlByte.BOS, f"pub fn tr_{i}() -> i32 {{ {i} }}\n", ControlByte.EOS])
        for i in range(4)
    ]
    seqs_va = [
        encode_segments([ControlByte.BOS, f"export const va_{i} = {i};\n", ControlByte.EOS])
        for i in range(4)
    ]
    (local_src / "train" / "shard_000000.bltshard").write_bytes(
        _make_bltshard_bytes(tmp_path, "tr0.bltshard", seqs_tr)
    )
    (local_src / "val" / "shard_000000.bltshard").write_bytes(
        _make_bltshard_bytes(tmp_path, "va0.bltshard", seqs_va)
    )

    with gcs_io.use_gcs_backend(fake):
        up1 = relay.main(
            [
                "upload-dir",
                "--local-dir",
                str(local_src),
                "--gcs-uri",
                "gs://relay-test/phase0",
            ]
        )
        assert up1["uploaded"] == 2
        assert up1["skipped"] == 0

        up2 = relay.main(
            [
                "upload-dir",
                "--local-dir",
                str(local_src),
                "--gcs-uri",
                "gs://relay-test/phase0",
            ]
        )
        assert up2["uploaded"] == 0
        assert up2["skipped"] == 2

        up3 = relay.main(
            [
                "upload-dir",
                "--local-dir",
                str(local_src),
                "--gcs-uri",
                "gs://relay-test/phase0",
                "--overwrite",
            ]
        )
        assert up3["uploaded"] == 2
        assert up3["skipped"] == 0

        # 2. `repack-to-gcs` over mocked GCS train/ and val/ splits
        ent_cfg_path = _write_tiny_yaml(
            tmp_path / "tiny_entropy.yaml",
            {
                "name": "tiny_entropy",
                "mode": "entropy",
                "packer": {
                    "seq_len": 48,
                    "max_patches": 16,
                    "max_patch_len": 16,
                    "entropy_threshold": 2.6,
                    "delta_threshold": 1.5,
                },
                "entropy_model": {
                    "vocab_size": 256,
                    "d_model": 32,
                    "num_layers": 2,
                    "num_heads": 4,
                    "mlp_dim": 64,
                    "window_size": 32,
                    "dtype": "bf16",
                    "param_dtype": "fp32",
                    "use_remat": False,
                },
            },
        )
        ent_model = ByteEntropyModel(
            EntropyModelConfig(
                d_model=32, num_layers=2, num_heads=4, mlp_dim=64, window_size=32, use_remat=False
            ),
            rngs=nnx.Rngs(params=13),
        )
        ent_weights_uri = "gs://relay-test/weights/entropy_tiny.npz"
        save_params_npz(nnx.state(ent_model, nnx.Param), ent_weights_uri)

        rep1 = relay.main(
            [
                "repack-to-gcs",
                "--src-shards",
                "gs://relay-test/phase0",
                "--entropy-weights",
                ent_weights_uri,
                "--entropy-config",
                str(ent_cfg_path),
                "--dst-gcs-dir",
                "gs://relay-test/phase1",
                "--tau",
                "2.6",
                "--delta-tau",
                "1.5",
                "--batch-size",
                "2",
                "--cache-dir",
                str(tmp_path / "repack_cache"),
            ]
        )
        assert rep1["multi_split"] is True
        assert rep1["splits"]["train"]["status"] == "repacked"
        assert rep1["splits"]["val"]["status"] == "repacked"
        assert gcs_io.uri_exists("gs://relay-test/phase1/train/shard_000000.bltshard")
        assert gcs_io.uri_exists("gs://relay-test/phase1/train/manifest.json")
        assert gcs_io.uri_exists("gs://relay-test/phase1/val/shard_000000.bltshard")
        assert gcs_io.uri_exists("gs://relay-test/phase1/val/manifest.json")
        assert gcs_io.uri_exists("gs://relay-test/phase1/manifest.json")

        # Second invocation skips already populated splits
        rep2 = relay.main(
            [
                "repack-to-gcs",
                "--src-shards",
                "gs://relay-test/phase0",
                "--entropy-weights",
                ent_weights_uri,
                "--entropy-config",
                str(ent_cfg_path),
                "--dst-gcs-dir",
                "gs://relay-test/phase1",
                "--cache-dir",
                str(tmp_path / "repack_cache"),
            ]
        )
        assert rep2["splits"]["train"]["status"] == "skipped"
        assert rep2["splits"]["val"]["status"] == "skipped"

        # 3. `train-leg` end-to-end: trains 2 steps, computes val BPB via `.next_batch()`,
        #    runs ByteGenerator probes, exports fp16 .npz, and writes local + GCS JSON reports.
        blt_cfg_path = _write_tiny_yaml(
            tmp_path / "tiny_blt.yaml",
            {
                "name": "tiny_blt_leg",
                "mode": "blt",
                "batch_size": 2,
                "grad_accum_steps": 1,
                "max_steps": 6,
                "log_every": 1,
                "checkpoint_every": 50,
                "max_checkpoints_to_keep": 2,
                "seed": 42,
                "packer": {
                    "seq_len": 48,
                    "max_patches": 16,
                    "max_patch_len": 16,
                    "entropy_threshold": 2.6,
                    "delta_threshold": 1.5,
                },
                "optim": {
                    "muon_lr": 2e-3,
                    "adamw_lr": 1e-3,
                    "warmup_steps": 1,
                    "stable_steps": 10,
                    "decay_steps": 5,
                },
                "model": {
                    "dtype": "bf16",
                    "param_dtype": "fp32",
                    "hash_embed": {
                        "d_local": 32,
                        "num_buckets": 128,
                        "hash_dim": 4,
                        "dtype": "bf16",
                    },
                    "local_codec": {
                        "d_local": 32,
                        "d_global": 32,
                        "encoder_layers": 1,
                        "decoder_layers": 1,
                        "num_heads": 4,
                        "mlp_dim": 64,
                        "window_size": 32,
                        "max_patch_len": 16,
                        "mtp_horizon": 4,
                        "dtype": "bf16",
                        "use_remat": False,
                    },
                    "global_trunk": {
                        "type": "loomformer",
                        "d_model": 32,
                        "num_layers": 2,
                        "num_heads": 4,
                        "mlp_dim": 64,
                        "dtype": "bf16",
                        "use_remat": False,
                        "loom": {
                            "d_k": 8,
                            "d_r": 16,
                            "rope_dim": 4,
                            "ffn_m_dim": 32,
                            "last_ffn_x_dim": 64,
                        },
                    },
                },
            },
        )

        report_dir = tmp_path / "reports"
        ckpt_dir = tmp_path / "leg_ckpt"
        report = relay.main(
            [
                "train-leg",
                "--config",
                str(blt_cfg_path),
                "--train-shards",
                "gs://relay-test/phase1/train",
                "--val-shards",
                "gs://relay-test/phase1/val",
                "--ckpt-dir",
                str(ckpt_dir),
                "--resume",
                "latest",
                "--session-steps",
                "2",
                "--export-npz",
                "gs://relay-test/exports/step2.npz",
                "--shard-cache-dir",
                str(tmp_path / "leg_cache"),
                "--val-batches",
                "2",
                "--probe-max-bytes",
                "6",
                "--probe-seq-len",
                "64",
                "--report-dir",
                str(report_dir),
                "--report-gcs-dir",
                "gs://relay-test/reports",
                "--no-async-ckpt",
            ]
        )
        assert report["step"] == 2
        assert report["steps_executed"] == 2
        assert report["exported_npz"] == "gs://relay-test/exports/step2.npz"
        assert report["val_bpb"] is not None
        assert report["val_bpb"]["num_batches"] == 2
        assert report["val_bpb"]["total_bytes"] > 0
        assert np.isfinite(report["val_bpb"]["bpb"])
        assert len(report["probes"]) == len(relay.DEFAULT_CODE_PROBES)
        for p in report["probes"]:
            assert isinstance(p["generated_text"], str)
            assert 0 <= p["num_generated_bytes"] <= 6

        assert (report_dir / "report_step_2.json").is_file()
        assert (report_dir / "latest_report.json").is_file()
        assert gcs_io.uri_exists("gs://relay-test/exports/step2.npz")
        assert gcs_io.uri_exists("gs://relay-test/reports/report_step_2.json")
        assert gcs_io.uri_exists("gs://relay-test/reports/latest_report.json")
        remote_latest = json.loads(
            gcs_io.read_bytes("gs://relay-test/reports/latest_report.json").decode("utf-8")
        )
        assert remote_latest["step"] == 2
        assert remote_latest["val_bpb"]["bpb"] == pytest.approx(report["val_bpb"]["bpb"])

        # Also verify `train.py` CLI aliases `--ckpt-dir`, `--train-shards`, `--session-steps`, `--export-npz`
        cli_ckpt = tmp_path / "cli_alias_ckpt"
        cli_res = run_from_args(
            [
                "--config",
                str(blt_cfg_path),
                "--train-shards",
                "gs://relay-test/phase1/train",
                "--ckpt-dir",
                str(cli_ckpt),
                "--resume",
                "latest",
                "--session-steps",
                "1",
                "--shard-cache-dir",
                str(tmp_path / "leg_cache"),
                "--export-npz",
                "gs://relay-test/exports/cli_step1.npz",
            ]
        )
        assert cli_res["step"] == 1
        assert gcs_io.uri_exists("gs://relay-test/exports/cli_step1.npz")


def test_gcs_backend_adapters_google_cloud_storage_and_gcsfs(tmp_path: Path) -> None:
    """Verify both `_GoogleCloudStorageBackend` and `_GcsFsBackend` adapters offline."""
    import io

    # 1. Fake `google.cloud.storage.Client`
    gcs_store: dict[tuple[str, str], bytes] = {}

    class _FakeBlob:
        def __init__(self, bucket: str, name: str) -> None:
            self.bucket = bucket
            self.name = name

        @property
        def size(self) -> int | None:
            data = gcs_store.get((self.bucket, self.name))
            return len(data) if data is not None else None

        def exists(self) -> bool:
            return (self.bucket, self.name) in gcs_store

        def download_as_bytes(self) -> bytes:
            return gcs_store[(self.bucket, self.name)]

        def upload_from_string(self, data: bytes) -> None:
            gcs_store[(self.bucket, self.name)] = bytes(data)

        def download_to_filename(self, filename: str) -> None:
            Path(filename).write_bytes(gcs_store[(self.bucket, self.name)])

        def upload_from_filename(self, filename: str) -> None:
            gcs_store[(self.bucket, self.name)] = Path(filename).read_bytes()

    class _FakeBucket:
        def __init__(self, name: str) -> None:
            self.name = name

        def exists(self) -> bool:
            return True

        def blob(self, blob_path: str) -> _FakeBlob:
            return _FakeBlob(self.name, blob_path)

        def get_blob(self, blob_path: str) -> _FakeBlob | None:
            return _FakeBlob(self.name, blob_path) if (self.name, blob_path) in gcs_store else None

    class _FakeStorageClient:
        def bucket(self, name: str) -> _FakeBucket:
            return _FakeBucket(name)

        def list_blobs(self, bucket: str, prefix: str = "", delimiter: str | None = None) -> list[_FakeBlob]:
            out: list[_FakeBlob] = []
            for b, name in sorted(gcs_store.keys()):
                if b != bucket or not name.startswith(prefix):
                    continue
                rel = name[len(prefix) :]
                if delimiter and delimiter in rel:
                    continue
                out.append(_FakeBlob(b, name))
            return out

    gcs_backend = gcs_io._GoogleCloudStorageBackend(client=_FakeStorageClient())
    src_f = tmp_path / "adapter_src.bin"
    src_f.write_bytes(b"adapter-payload")
    gcs_backend.upload_from_path(src_f, "bkt", "dir/a.bin")
    assert gcs_backend.exists("bkt", "dir/a.bin")
    assert gcs_backend.size("bkt", "dir/a.bin") == len(b"adapter-payload")
    assert gcs_backend.read_bytes("bkt", "dir/a.bin") == b"adapter-payload"
    assert gcs_backend.list_blobs("bkt", "dir", recursive=False) == [("dir/a.bin", 15)]
    dst_f = tmp_path / "adapter_dst.bin"
    gcs_backend.download_to_path("bkt", "dir/a.bin", dst_f)
    assert dst_f.read_bytes() == b"adapter-payload"

    # 2. Fake `gcsfs.GCSFileSystem`
    fs_store: dict[str, bytes] = {}

    class _WriteCloser(io.BytesIO):
        def __init__(self, key: str) -> None:
            super().__init__()
            self._key = key

        def close(self) -> None:
            if not self.closed:
                fs_store[self._key] = self.getvalue()
            super().close()

    class _FakeGcsFs:
        def exists(self, path: str) -> bool:
            return path in fs_store

        def info(self, path: str) -> dict[str, Any]:
            if path not in fs_store:
                raise FileNotFoundError(path)
            return {"name": path, "type": "file", "size": len(fs_store[path])}

        def ls(self, path: str, detail: bool = False) -> list[dict[str, Any]]:
            prefix = path.rstrip("/") + "/"
            out = []
            for k, v in sorted(fs_store.items()):
                if k.startswith(prefix) and "/" not in k[len(prefix) :]:
                    out.append({"name": k, "type": "file", "size": len(v)})
            return out

        def find(self, path: str, detail: bool = False) -> dict[str, dict[str, Any]]:
            prefix = path.rstrip("/") + "/"
            return {
                k: {"name": k, "type": "file", "size": len(v)}
                for k, v in sorted(fs_store.items())
                if k.startswith(prefix)
            }

        def open(self, path: str, mode: str) -> Any:
            if "w" in mode:
                return _WriteCloser(path)
            if path not in fs_store:
                raise FileNotFoundError(path)
            return io.BytesIO(fs_store[path])

    fs_backend = gcs_io._GcsFsBackend(fs=_FakeGcsFs())
    fs_backend.upload_from_path(src_f, "bkt", "dir/b.bin")
    assert fs_backend.exists("bkt", "dir/b.bin")
    assert fs_backend.size("bkt", "dir/b.bin") == len(b"adapter-payload")
    assert fs_backend.read_bytes("bkt", "dir/b.bin") == b"adapter-payload"
    assert fs_backend.list_blobs("bkt", "dir", recursive=False) == [("dir/b.bin", 15)]
    assert fs_backend.list_blobs("bkt", "dir", recursive=True) == [("dir/b.bin", 15)]
    dst_f2 = tmp_path / "adapter_dst2.bin"
    fs_backend.download_to_path("bkt", "dir/b.bin", dst_f2)
    assert dst_f2.read_bytes() == b"adapter-payload"
