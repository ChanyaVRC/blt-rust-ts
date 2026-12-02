"""Tests for the 30M entropy model and static-shape XLA pre-packer (`blt_rust_ts.patcher`)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from flax import nnx

from blt_rust_ts.bytes import (
    CONTROL_BYTES,
    PAD_BYTE,
    ControlByte,
    encode_segments,
)
from blt_rust_ts.patcher import (
    ByteEntropyModel,
    EntropyModelConfig,
    StaticPackerConfig,
    derive_patch_gather_indices_jax,
    heuristic_byte_entropies,
    pack_batch,
    pack_sequence,
)


def test_static_packer_max_patch_len_and_shapes() -> None:
    # 64 identical ASCII bytes with zero entropy: must still split strictly every 16 bytes.
    raw = b"a" * 64
    ent = np.zeros(len(raw), dtype=np.float32)
    packed = pack_sequence(
        raw,
        entropies=ent,
        seq_len=96,
        max_patches=16,
        max_patch_len=16,
        entropy_threshold=1.6,
        delta_threshold=0.8,
    )
    assert packed.byte_ids.shape == (96,)
    assert packed.patch_ids.shape == (96,)
    assert packed.patch_mask.shape == (16,)
    assert packed.patch_byte_indices.shape == (16, 16)
    assert packed.patch_byte_mask.shape == (16, 16)
    assert packed.num_valid_bytes == 64
    assert packed.num_valid_patches == 4
    assert np.all(packed.byte_ids[64:] == PAD_BYTE)
    assert np.sum(packed.patch_mask) == 4
    # Every active patch has length <= 16 (here exactly 16).
    patch_lens = np.sum(packed.patch_byte_mask[:4], axis=1)
    assert np.all(patch_lens == 16)


def test_control_bytes_always_force_new_patch() -> None:
    raw = encode_segments(
        [
            ControlByte.BOS,
            "abc",
            ControlByte.FILE,
            "a.rs",
            ControlByte.DIFF_OLD,
            "x",
            ControlByte.DIFF_NEW,
            "y",
            ControlByte.TOOL_CALL,
            "t",
            ControlByte.TOOL_RES,
            "r",
            ControlByte.EOS,
        ]
    )
    ent = np.zeros(len(raw), dtype=np.float32)
    packed = pack_sequence(raw, entropies=ent, seq_len=64, max_patches=32, max_patch_len=16)

    for idx in range(1, packed.num_valid_bytes):
        b = int(packed.byte_ids[idx])
        if b in CONTROL_BYTES:
            assert packed.patch_ids[idx] == packed.patch_ids[idx - 1] + 1, (
                f"Control byte 0x{b:02X} at pos {idx} did not start a new patch"
            )


def test_entropy_threshold_and_delta_splitting() -> None:
    raw = b"0123456789"
    # Spike via absolute threshold at index 3, and monotonic delta spike at index 7.
    ent = np.array([0.0, 0.2, 0.2, 2.0, 0.2, 0.2, 0.2, 1.2, 1.2, 1.2], dtype=np.float32)
    packed = pack_sequence(
        raw,
        entropies=ent,
        seq_len=16,
        max_patches=10,
        max_patch_len=16,
        entropy_threshold=1.5,
        delta_threshold=0.8,
    )
    # Patches: [0,1,2], [3,4,5,6], [7,8,9]
    assert packed.patch_ids[:10].tolist() == [0, 0, 0, 1, 1, 1, 1, 2, 2, 2]
    assert packed.num_valid_patches == 3


def test_safe_truncation_when_max_patches_exceeded() -> None:
    # Every byte has high entropy -> 1 byte per patch, but max_patches=5!
    raw = b"abcdefghij"
    ent = np.full(len(raw), 5.0, dtype=np.float32)
    packed = pack_sequence(raw, entropies=ent, seq_len=16, max_patches=5, max_patch_len=16)
    assert packed.num_valid_patches == 5
    assert packed.num_valid_bytes == 5
    assert np.all(packed.byte_ids[5:] == PAD_BYTE)
    assert np.all(packed.patch_ids[:5] == np.arange(5))
    assert np.all(packed.patch_mask[:5])


def test_jax_gather_derivation_matches_numpy_packer() -> None:
    seqs = [
        encode_segments([ControlByte.BOS, "fn foo() { 1 + 2 }\n", ControlByte.EOS]),
        encode_segments([ControlByte.BOS, "export const x = '日本語';\n", ControlByte.EOS]),
    ]
    ents = [heuristic_byte_entropies(s) for s in seqs]
    batch = pack_batch(
        seqs,
        ents,
        cfg=StaticPackerConfig(seq_len=64, max_patches=24, max_patch_len=16),
    )
    jax_batch = batch.as_jax()
    derived_idx, derived_mask = derive_patch_gather_indices_jax(
        jax_batch["byte_ids"],
        jax_batch["patch_ids"],
        jax_batch["patch_mask"],
        max_patch_len=16,
    )
    np.testing.assert_array_equal(np.asarray(derived_mask), batch.patch_byte_mask)
    np.testing.assert_array_equal(
        np.where(batch.patch_byte_mask, np.asarray(derived_idx), 0),
        np.where(batch.patch_byte_mask, batch.patch_byte_indices, 0),
    )


def test_byte_entropy_model_forward_and_entropies() -> None:
    cfg = EntropyModelConfig(
        d_model=64, num_layers=2, num_heads=4, mlp_dim=128, window_size=32, dtype="bf16"
    )
    model = ByteEntropyModel(cfg, rngs=nnx.Rngs(0))
    byte_ids = jnp.asarray([[ControlByte.BOS, 97, 98, 99, ControlByte.EOS, PAD_BYTE]], dtype=jnp.int32)
    logits = model(byte_ids)
    assert logits.shape == (1, 6, 256)
    assert logits.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(logits)))

    ent = model.compute_entropies(byte_ids)
    assert ent.shape == (1, 6)
    assert float(ent[0, 0]) == 0.0
    assert float(ent[0, 5]) == 0.0  # PAD position masked to 0
    assert bool(jnp.all(ent[0, 1:5] > 0.0))
