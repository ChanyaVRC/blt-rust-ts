"""30M byte-level causal entropy model and static-shape XLA pre-packer.

In the hybrid BLT-RustTS architecture, high-throughput offline pre-packing into `.bltshard`
binary shards is handled by the Rust core (`rust/crates/blt-packer` / `blt-rust-ts pack`).
This module hosts the TPU-side `ByteEntropyModel` (30M Flax NNX), the pure-JAX on-device
`derive_patch_gather_indices_jax` helper, and a byte-identical Python reference packer.

Implements:
1. `ByteEntropyModel` (Flax NNX): lightweight causal byte Transformer (~30M config)
   computing per-byte next-byte negative log-likelihood H(b_t | b_<t).
2. Static-shape pre-packer producing fixed-shape tensors for TPU XLA:
   - `byte_ids`:   [B, L_bytes]   (int32/uint8, padded with PAD_BYTE = 0xF7)
   - `patch_ids`:  [B, L_bytes]   (int32 in [0, L_patches - 1])
   - `patch_mask`: [B, L_patches] (bool)
   - `patch_byte_indices`: optional [B, L_patches, max_patch_len] (int32)
   - `patch_byte_mask`:    optional [B, L_patches, max_patch_len] (bool)

Boundary rules:
  (a) H(b_t | b_<t) > entropy_threshold  OR  H_t - H_{t-1} > delta_threshold
  (b) Any of the 13 UTF-8 control bytes (0xC0, 0xC1, 0xF5..0xFF) ALWAYS starts a new patch
  (c) Strict maximum patch length: `max_patch_len = 16`
  (d) Safe truncation & padding to fixed `(L_bytes, L_patches)`
"""

from __future__ import annotations

import dataclasses
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from blt_rust_ts.bytes import (
    PAD_BYTE,
    is_control_byte,
    to_byte_array,
)
from blt_rust_ts.model.config import EntropyModelConfig, StaticPackerConfig
from blt_rust_ts.model.layers import (
    RMSNorm,
    SwiGLU,
    apply_rotary_embedding,
    chunked_causal_attention,
    parse_dtype,
    scan_module_layers,
    vmap_init_layers,
)

Array = jax.Array


class _EntropyBlock(nnx.Module):
    def __init__(self, cfg: EntropyModelConfig, *, rngs: nnx.Rngs):
        dtype = parse_dtype(cfg.dtype)
        param_dtype = parse_dtype(cfg.param_dtype)
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.d_model // cfg.num_heads
        self.window_size = cfg.window_size
        self.rope_base = cfg.rope_base
        self.dtype = dtype
        self.use_remat = cfg.use_remat
        self.attention_impl = cfg.attention_impl

        self.ln1 = RMSNorm(cfg.d_model, eps=cfg.norm_eps, dtype=dtype, param_dtype=param_dtype)
        self.q_proj = nnx.Linear(
            cfg.d_model, cfg.d_model, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.k_proj = nnx.Linear(
            cfg.d_model, cfg.d_model, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.v_proj = nnx.Linear(
            cfg.d_model, cfg.d_model, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.o_proj = nnx.Linear(
            cfg.d_model, cfg.d_model, use_bias=False, dtype=dtype, param_dtype=param_dtype, rngs=rngs
        )
        self.ln2 = RMSNorm(cfg.d_model, eps=cfg.norm_eps, dtype=dtype, param_dtype=param_dtype)
        self.mlp = SwiGLU(
            cfg.d_model,
            cfg.mlp_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(self, x: Array, positions: Array, valid_mask: Array | None = None) -> Array:
        b, t, d = x.shape
        h = self.ln1(x)
        q = self.q_proj(h).reshape(b, t, self.num_heads, self.head_dim)
        k = self.k_proj(h).reshape(b, t, self.num_heads, self.head_dim)
        v = self.v_proj(h).reshape(b, t, self.num_heads, self.head_dim)
        q = apply_rotary_embedding(q, positions, base=self.rope_base)
        k = apply_rotary_embedding(k, positions, base=self.rope_base)
        attn = chunked_causal_attention(
            q,
            k,
            v,
            window_size=self.window_size,
            strict_causal=False,
            valid_mask=valid_mask,
            use_remat=self.use_remat,
            attention_impl=self.attention_impl,
            assume_right_padded=True,
        )
        x = x + self.o_proj(attn.reshape(b, t, d))
        x = x + self.mlp(self.ln2(x))
        return x


class ByteEntropyModel(nnx.Module):
    """Lightweight causal byte-level Transformer for entropy-guided patching."""

    def __init__(self, cfg: EntropyModelConfig, *, rngs: nnx.Rngs):
        self.cfg = cfg
        self.dtype = parse_dtype(cfg.dtype)
        self.param_dtype = parse_dtype(cfg.param_dtype)
        self.embed = nnx.Embed(
            num_embeddings=cfg.vocab_size,
            features=cfg.d_model,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            rngs=rngs,
        )
        if cfg.num_layers > 0:
            self.scan_layers: _EntropyBlock | None = vmap_init_layers(
                cfg.num_layers,
                lambda layer_rngs: _EntropyBlock(cfg, rngs=layer_rngs),
                rngs=rngs,
            )
        else:
            self.scan_layers = None
        self.norm = RMSNorm(
            cfg.d_model, eps=cfg.norm_eps, dtype=self.dtype, param_dtype=self.param_dtype
        )
        self.lm_head = nnx.Linear(
            cfg.d_model,
            cfg.vocab_size,
            use_bias=False,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            rngs=rngs,
        )

    def __call__(self, byte_ids: Array) -> Array:
        """Return next-byte logits `[B, L, 256]` in float32."""
        b, seq_len = byte_ids.shape
        x = self.embed(byte_ids.astype(jnp.int32))
        positions = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None, :], (b, seq_len))
        valid_mask = byte_ids != PAD_BYTE
        if self.scan_layers is not None:
            x = scan_module_layers(
                self.scan_layers,
                x,
                lambda layer, carry: layer(carry, positions, valid_mask=valid_mask),
                use_remat=self.cfg.use_remat,
            )
        logits = self.lm_head(self.norm(x))
        return logits.astype(jnp.float32)

    def compute_entropies(self, byte_ids: Array, *, in_bits: bool = False) -> Array:
        """Compute per-byte negative log-likelihood `H(b_t | b_<t)` of shape `[B, L]`.

        Position 0 has no prior context and is assigned `0.0` (position 0 always starts
        patch 0). Padding positions (`PAD_BYTE`) are masked to `0.0`.
        """
        logits = self(byte_ids)  # [B, L, 256]
        log_probs = jax.nn.log_softmax(logits[:, :-1, :], axis=-1)
        targets = byte_ids[:, 1:].astype(jnp.int32)
        nll = -jnp.take_along_axis(log_probs, targets[..., None], axis=-1)[..., 0]
        if in_bits:
            nll = nll / jnp.log(jnp.asarray(2.0, dtype=jnp.float32))
        valid = (byte_ids[:, 1:] != PAD_BYTE) & (byte_ids[:, :-1] != PAD_BYTE)
        nll = jnp.where(valid, nll, jnp.asarray(0.0, dtype=jnp.float32))
        zeros = jnp.zeros((byte_ids.shape[0], 1), dtype=jnp.float32)
        return jnp.concatenate([zeros, nll], axis=1)


@dataclasses.dataclass
class PackedSequence:
    """Fixed-shape packed single sequence ready for TPU XLA."""

    byte_ids: np.ndarray  # [L_bytes], int32
    patch_ids: np.ndarray  # [L_bytes], int32 in [0, L_patches - 1]
    patch_mask: np.ndarray  # [L_patches], bool
    patch_byte_indices: np.ndarray  # [L_patches, max_patch_len], int32
    patch_byte_mask: np.ndarray  # [L_patches, max_patch_len], bool
    num_valid_bytes: int
    num_valid_patches: int


@dataclasses.dataclass
class PackedBatch:
    """Batched static-shape tensors matching the BLT-RustTS XLA tensor contract."""

    byte_ids: np.ndarray  # [B, L_bytes], int32
    patch_ids: np.ndarray  # [B, L_bytes], int32
    patch_mask: np.ndarray  # [B, L_patches], bool
    patch_byte_indices: np.ndarray | None = None  # [B, L_patches, max_patch_len], int32
    patch_byte_mask: np.ndarray | None = None  # [B, L_patches, max_patch_len], bool

    def as_jax(self) -> dict[str, Array]:
        out: dict[str, Array] = {
            "byte_ids": jnp.asarray(self.byte_ids, dtype=jnp.int32),
            "patch_ids": jnp.asarray(self.patch_ids, dtype=jnp.int32),
            "patch_mask": jnp.asarray(self.patch_mask, dtype=jnp.bool_),
        }
        if self.patch_byte_indices is not None and self.patch_byte_mask is not None:
            out["patch_byte_indices"] = jnp.asarray(self.patch_byte_indices, dtype=jnp.int32)
            out["patch_byte_mask"] = jnp.asarray(self.patch_byte_mask, dtype=jnp.bool_)
        return out


def derive_patch_gather_indices_numpy(
    byte_ids: np.ndarray,
    patch_ids: np.ndarray,
    patch_mask: np.ndarray,
    *,
    max_patch_len: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive `[B, L_patches, max_patch_len]` gather indices and masks in NumPy."""
    b, l_bytes = byte_ids.shape
    l_patches = patch_mask.shape[1]
    indices = np.zeros((b, l_patches, max_patch_len), dtype=np.int32)
    mask = np.zeros((b, l_patches, max_patch_len), dtype=np.bool_)
    for bi in range(b):
        counts = np.zeros(l_patches, dtype=np.int32)
        for t in range(l_bytes):
            if int(byte_ids[bi, t]) == PAD_BYTE:
                break
            pid = int(patch_ids[bi, t])
            if 0 <= pid < l_patches and patch_mask[bi, pid]:
                slot = int(counts[pid])
                if slot < max_patch_len:
                    indices[bi, pid, slot] = t
                    mask[bi, pid, slot] = True
                    counts[pid] = slot + 1
    return indices, mask


def heuristic_byte_entropies(byte_ids: bytes | np.ndarray) -> np.ndarray:
    """Fast deterministic entropy surrogate when no trained 30M model is loaded.

    Assigns elevated entropy at whitespace/punctuation/newline transitions to mimic
    code token boundaries (~4-6 bytes/patch) for CPU tests and bootstrapping.
    """
    arr = to_byte_array(byte_ids)
    n = arr.shape[0]
    ent = np.full(n, 0.5, dtype=np.float32)
    if n == 0:
        return ent
    ent[0] = 0.0
    delimiters = {ord(c) for c in " \t\n\r()[]{}.,;:+-*/=<>!&|^~\"'`"}
    for i in range(1, n):
        prev_b = int(arr[i - 1])
        cur_b = int(arr[i])
        if cur_b == PAD_BYTE:
            ent[i] = 0.0
        elif cur_b in delimiters and prev_b not in delimiters:
            ent[i] = 2.0
        elif prev_b in delimiters and cur_b not in delimiters:
            ent[i] = 2.2
        elif cur_b == ord("\n"):
            ent[i] = 2.5
    return ent


def pack_sequence(
    raw_bytes: bytes | bytearray | Sequence[int] | np.ndarray,
    entropies: np.ndarray | None = None,
    *,
    seq_len: int = 16384,
    max_patches: int = 3072,
    max_patch_len: int = 16,
    entropy_threshold: float = 1.6,
    delta_threshold: float = 0.8,
) -> PackedSequence:
    """Pre-pack a byte sequence into fixed XLA-static shapes.

    Enforces all 4 packing invariants:
      1. Split when `H[t] > entropy_threshold` or `H[t] - H[t-1] > delta_threshold`.
      2. Every reserved control byte (`0xC0, 0xC1, 0xF5..0xFF`) starts a new patch.
      3. No patch ever exceeds `max_patch_len` bytes (strictly `<= 16` by default).
      4. Output shapes are strictly fixed to `(seq_len,)` and `(max_patches,)`,
         safely truncating when either `seq_len` or `max_patches` is exhausted.
    """
    if max_patch_len <= 0 or seq_len <= 0 or max_patches <= 0:
        raise ValueError("seq_len, max_patches, and max_patch_len must be positive")

    arr = to_byte_array(raw_bytes)
    n_in = min(int(arr.shape[0]), seq_len)

    if entropies is not None:
        ent = np.asarray(entropies, dtype=np.float32)
        if ent.ndim != 1 or ent.shape[0] < n_in:
            raise ValueError(
                f"entropies must be 1D with length >= {n_in}, got shape {ent.shape}"
            )
    else:
        ent = None

    byte_ids = np.full(seq_len, PAD_BYTE, dtype=np.int32)
    patch_ids = np.zeros(seq_len, dtype=np.int32)
    patch_mask = np.zeros(max_patches, dtype=np.bool_)
    patch_byte_indices = np.zeros((max_patches, max_patch_len), dtype=np.int32)
    patch_byte_mask = np.zeros((max_patches, max_patch_len), dtype=np.bool_)

    cur_patch = -1
    cur_len = 0
    active_bytes = 0

    for t in range(n_in):
        b = int(arr[t])
        if b == PAD_BYTE:
            break

        if cur_patch == -1:
            start_new = True
        else:
            start_new = False
            if is_control_byte(b):
                start_new = True
            elif cur_len >= max_patch_len:
                start_new = True
            elif ent is not None:
                h_t = float(ent[t])
                h_prev = float(ent[t - 1])
                if h_t > entropy_threshold or (h_t - h_prev) > delta_threshold:
                    start_new = True

        if start_new:
            next_patch = cur_patch + 1
            if next_patch >= max_patches:
                # Truncate cleanly so active bytes never exceed max_patches.
                break
            cur_patch = next_patch
            cur_len = 0
            patch_mask[cur_patch] = True

        byte_ids[t] = b
        patch_ids[t] = cur_patch
        patch_byte_indices[cur_patch, cur_len] = t
        patch_byte_mask[cur_patch, cur_len] = True
        cur_len += 1
        active_bytes = t + 1

    num_valid_patches = cur_patch + 1 if cur_patch >= 0 else 0
    return PackedSequence(
        byte_ids=byte_ids,
        patch_ids=patch_ids,
        patch_mask=patch_mask,
        patch_byte_indices=patch_byte_indices,
        patch_byte_mask=patch_byte_mask,
        num_valid_bytes=active_bytes,
        num_valid_patches=num_valid_patches,
    )


def pack_batch(
    sequences: Sequence[bytes | bytearray | Sequence[int] | np.ndarray],
    entropies_list: Sequence[np.ndarray | None] | None = None,
    *,
    cfg: StaticPackerConfig | None = None,
    seq_len: int | None = None,
    max_patches: int | None = None,
    max_patch_len: int | None = None,
    entropy_threshold: float | None = None,
    delta_threshold: float | None = None,
) -> PackedBatch:
    """Pack a batch of variable-length byte sequences into static-shape arrays."""
    c = cfg or StaticPackerConfig()
    eff_seq_len = c.seq_len if seq_len is None else seq_len
    eff_max_patches = c.max_patches if max_patches is None else max_patches
    eff_max_patch_len = c.max_patch_len if max_patch_len is None else max_patch_len
    eff_tau = c.entropy_threshold if entropy_threshold is None else entropy_threshold
    eff_delta = c.delta_threshold if delta_threshold is None else delta_threshold

    if entropies_list is not None and len(entropies_list) != len(sequences):
        raise ValueError("entropies_list must have the same length as sequences")

    packed: list[PackedSequence] = []
    for idx, seq in enumerate(sequences):
        ent = None if entropies_list is None else entropies_list[idx]
        packed.append(
            pack_sequence(
                seq,
                entropies=ent,
                seq_len=eff_seq_len,
                max_patches=eff_max_patches,
                max_patch_len=eff_max_patch_len,
                entropy_threshold=eff_tau,
                delta_threshold=eff_delta,
            )
        )

    return PackedBatch(
        byte_ids=np.stack([p.byte_ids for p in packed], axis=0),
        patch_ids=np.stack([p.patch_ids for p in packed], axis=0),
        patch_mask=np.stack([p.patch_mask for p in packed], axis=0),
        patch_byte_indices=np.stack([p.patch_byte_indices for p in packed], axis=0),
        patch_byte_mask=np.stack([p.patch_byte_mask for p in packed], axis=0),
    )


def derive_patch_gather_indices_jax(
    byte_ids: Array,
    patch_ids: Array,
    patch_mask: Array,
    *,
    max_patch_len: int = 16,
) -> tuple[Array, Array]:
    """Derive `[B, L_patches, max_patch_len]` gather indices and masks in pure JAX.

    Used automatically when a caller supplies only `(byte_ids, patch_ids, patch_mask)`
    without precomputed gather indices.
    """
    b, l_bytes = byte_ids.shape
    l_patches = patch_mask.shape[1]
    valid_byte = byte_ids != PAD_BYTE

    idx = jnp.arange(l_bytes, dtype=jnp.int32)
    is_start = jnp.concatenate(
        [jnp.ones((b, 1), dtype=jnp.bool_), patch_ids[:, 1:] != patch_ids[:, :-1]],
        axis=1,
    )
    start_vals = jnp.where(is_start & valid_byte, idx[None, :], 0)
    patch_starts = jax.lax.associative_scan(jnp.maximum, start_vals, axis=1)
    local_offset = jnp.clip(idx[None, :] - patch_starts, 0, max_patch_len - 1)
    in_bounds_offset = (idx[None, :] - patch_starts) < max_patch_len

    safe_patch = jnp.clip(patch_ids.astype(jnp.int32), 0, l_patches - 1)
    valid_write = valid_byte & in_bounds_offset & jnp.take_along_axis(patch_mask, safe_patch, axis=1)

    batch_idx = jnp.broadcast_to(jnp.arange(b, dtype=jnp.int32)[:, None], (b, l_bytes))
    indices = jnp.zeros((b, l_patches, max_patch_len), dtype=jnp.int32)
    mask = jnp.zeros((b, l_patches, max_patch_len), dtype=jnp.bool_)

    # Scatter valid byte positions into fixed-width patch slots; drop invalid writes safely.
    target_patch = jnp.where(valid_write, safe_patch, l_patches)
    indices = indices.at[batch_idx, target_patch, local_offset].set(idx[None, :], mode="drop")
    mask = mask.at[batch_idx, target_patch, local_offset].set(True, mode="drop")
    return indices, mask
