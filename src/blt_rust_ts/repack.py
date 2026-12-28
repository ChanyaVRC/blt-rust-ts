"""Phase 0 `.npz` weight I/O and GPU-accelerated entropy repacker for `.bltshard` v1 files.

Provides:
1. `save_params_npz` / `load_params_npz`:
   Flat dot-separated `.npz` serialization compatible with Phase 0 exported weights
   (`float16` for >=2D floating arrays, `float32` for 1D normalization/bias vectors),
   strictly restored back into `template_params_pure` shapes and master dtypes (`fp32`).
2. `write_bltshard` / `repack_sequence_from_entropies`:
   Bit-exact BLT boundary repacking (13 control bytes, `H[t] > tau`,
   `H[t] - H[t-1] > delta_tau`, `max_patch_len <= 16`, safe `max_patches` truncation)
   and `.bltshard` v1 binary emission (`BLTSH01\\0` 32-byte header).
3. `repack_bltshard_dir` & CLI (`python -m blt_rust_ts.repack`):
   Streams `.bltshard` files through a JIT-compiled `ByteEntropyModel.compute_entropies`
   pass (padded to static `batch_size` to avoid XLA recompilation) and writes repacked
   `.bltshard` shards with identical filenames.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import io
import json
import os
import struct
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
from flax import nnx

from blt_rust_ts.bytes import _CONTROL_LUT, PAD_BYTE

if TYPE_CHECKING:
    from blt_rust_ts.model.config import EntropyModelConfig

Array = jax.Array


def _is_gcs_uri(path: str | Path) -> bool:
    return os.fspath(path).startswith("gs://")

FAST_WEIGHTS_MAGIC: bytes = b"BLTW0001"
FAST_WEIGHTS_FORMAT_VERSION: int = 1
_FAST_WEIGHTS_ALIGN: int = 64
_FAST_WEIGHTS_EDGE_BYTES: int = 65536
_FAST_CAST_KEY_SUFFIXES: tuple[str, ...] = (".kernel", ".embedding")
DEFAULT_FAST_WEIGHTS_WIN = Path("F:/cache/blt-rust-ts/fast-weights")
DEFAULT_FAST_WEIGHTS_WSL = Path("/mnt/f/cache/blt-rust-ts/fast-weights")

_FAST_DTYPE_FROM_NAME: dict[str, np.dtype[Any]] = {
    "bfloat16": np.dtype(ml_dtypes.bfloat16),
    "float16": np.dtype(np.float16),
    "float32": np.dtype(np.float32),
    "float64": np.dtype(np.float64),
    "int32": np.dtype(np.int32),
    "int64": np.dtype(np.int64),
    "uint8": np.dtype(np.uint8),
    "uint16": np.dtype(np.uint16),
    "bool": np.dtype(np.bool_),
}


def default_fast_weights_dir() -> Path:
    """Resolve persistent uncompressed mmap fast-weights cache directory (preferring F:\\ / /mnt/f)."""
    env_dir = os.environ.get("BLT_FAST_WEIGHTS_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    if os.name == "nt":
        if Path("F:/").exists():
            return DEFAULT_FAST_WEIGHTS_WIN
        return Path(tempfile.gettempdir()) / "blt-rust-ts" / "fast-weights"
    if Path("/mnt/f").exists():
        return DEFAULT_FAST_WEIGHTS_WSL
    return Path.home() / ".cache" / "blt-rust-ts" / "fast-weights"


def _npz_edge_fingerprint(npz_path: Path) -> tuple[int, int, str]:
    st = npz_path.stat()
    size = int(st.st_size)
    mtime_s = int(st.st_mtime)
    h = hashlib.sha256()
    h.update(struct.pack("<Q", size))
    with open(npz_path, "rb") as f:
        head = f.read(_FAST_WEIGHTS_EDGE_BYTES)
        h.update(head)
        if size > _FAST_WEIGHTS_EDGE_BYTES:
            f.seek(max(0, size - _FAST_WEIGHTS_EDGE_BYTES))
            h.update(f.read(_FAST_WEIGHTS_EDGE_BYTES))
    return size, mtime_s, h.hexdigest()


def _fast_dtype_name(dtype: np.dtype[Any]) -> str:
    if dtype == np.dtype(ml_dtypes.bfloat16):
        return "bfloat16"
    return str(dtype.name)


def _select_fast_storage_dtype(
    flat_key: str,
    template_dtype: Any,
    infer_dtype: str,
) -> tuple[str, np.dtype[Any]]:
    tmpl_np = np.dtype(ml_dtypes.bfloat16) if template_dtype == jnp.bfloat16 else np.dtype(template_dtype)
    if infer_dtype == "bf16" and flat_key.endswith(_FAST_CAST_KEY_SUFFIXES) and (
        tmpl_np == np.dtype(ml_dtypes.bfloat16) or np.issubdtype(tmpl_np, np.floating)
    ):
        return "bfloat16", np.dtype(ml_dtypes.bfloat16)
    if infer_dtype == "fp16" and flat_key.endswith(_FAST_CAST_KEY_SUFFIXES) and (
        tmpl_np == np.dtype(ml_dtypes.bfloat16) or np.issubdtype(tmpl_np, np.floating)
    ):
        return "float16", np.dtype(np.float16)
    return _fast_dtype_name(tmpl_np), tmpl_np


def _align_up(value: int, align: int = _FAST_WEIGHTS_ALIGN) -> int:
    return (value + align - 1) // align * align


def _fast_cache_path(
    npz_path: Path,
    edge_sha256: str,
    infer_dtype: str,
    fast_weights_dir: str | Path | None = None,
) -> Path:
    cache_root = Path(fast_weights_dir) if fast_weights_dir is not None else default_fast_weights_dir()
    return cache_root / f"{npz_path.stem}_{edge_sha256[:12]}_{infer_dtype}.bltw"


def _key_entry_to_str(entry: Any) -> str:
    if isinstance(entry, jax.tree_util.DictKey):
        return str(entry.key)
    if isinstance(entry, jax.tree_util.SequenceKey):
        return str(entry.idx)
    if isinstance(entry, jax.tree_util.GetAttrKey):
        return str(entry.name)
    return str(entry)


def _path_to_flat_key(key_path: tuple[Any, ...]) -> str:
    return ".".join(_key_entry_to_str(entry) for entry in key_path)


def _as_pure_dict(params: dict[str, Any] | nnx.State) -> dict[str, Any]:
    if isinstance(params, nnx.State):
        return nnx.to_pure_dict(params)
    return params


def save_params_npz(
    params_pure: dict[str, Any] | nnx.State,
    path: str | Path,
    *,
    compress_2d_fp16: bool = True,
    compressed: bool = True,
) -> Path | str:
    """Save a pure NNX parameter pytree as a flat dot-separated `.npz` archive (local or `gs://`).

    By default (`compress_2d_fp16=True`), >=2D floating-point arrays are cast to
    `float16` while 1D normalization/bias vectors are kept in `float32`, matching
    the Phase 0 `entropy_30m_weights.npz` export format.
    """
    pure = _as_pure_dict(params_pure)
    flat: dict[str, np.ndarray] = {}
    for key_path, leaf in jax.tree_util.tree_leaves_with_path(pure):
        flat_key = _path_to_flat_key(key_path)
        if flat_key in flat:
            raise ValueError(f"Duplicate flattened parameter key: {flat_key!r}")
        arr = np.asarray(leaf)
        if np.issubdtype(arr.dtype, np.floating):
            if compress_2d_fp16 and arr.ndim >= 2:
                arr = arr.astype(np.float16)
            else:
                arr = arr.astype(np.float32)
        flat[flat_key] = arr

    saver = np.savez_compressed if compressed else np.savez
    raw_path = os.fspath(path)
    if _is_gcs_uri(raw_path):
        from blt_rust_ts.gcs_io import upload_file, uri_basename

        with tempfile.TemporaryDirectory(prefix="blt_npz_export_") as tmp_dir:
            tmp_file = Path(tmp_dir) / (uri_basename(raw_path) or "weights.npz")
            with open(tmp_file, "wb") as f:
                saver(f, **flat)
            upload_file(tmp_file, raw_path, overwrite=True)
        return raw_path

    out_path = Path(raw_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        saver(f, **flat)
    return out_path


def load_params_npz(
    path: str | Path,
    template_params_pure: dict[str, Any] | nnx.State,
    *,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load flat dot-separated `.npz` weights (local or `gs://`) strictly into `template_params_pure`.

    Verifies exact key set equality and exact per-tensor shape matching, then casts
    every loaded array to the corresponding template leaf dtype (e.g. `float32`
    master weights).
    """
    template = _as_pure_dict(template_params_pure)
    expected_leaves: dict[str, Any] = {}
    for key_path, leaf in jax.tree_util.tree_leaves_with_path(template):
        flat_key = _path_to_flat_key(key_path)
        if flat_key in expected_leaves:
            raise ValueError(f"Duplicate flattened template key: {flat_key!r}")
        expected_leaves[flat_key] = leaf

    if _is_gcs_uri(path):
        from blt_rust_ts.gcs_io import ensure_local_file

        npz_path = ensure_local_file(path, cache_dir=cache_dir)
    else:
        npz_path = Path(path)
    if not npz_path.is_file():
        raise FileNotFoundError(f"Weights .npz file not found: {npz_path}")

    # Single sequential read avoids hundreds of small zip seeks over WSL2 /mnt/f (9p).
    with np.load(io.BytesIO(npz_path.read_bytes()), allow_pickle=False) as npz:
        actual_keys = set(npz.files)
        expected_keys = set(expected_leaves.keys())
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            unexpected = sorted(actual_keys - expected_keys)
            parts: list[str] = []
            if missing:
                parts.append(f"missing keys ({len(missing)}): {missing[:10]}")
            if unexpected:
                parts.append(f"unexpected keys ({len(unexpected)}): {unexpected[:10]}")
            raise ValueError(f"Parameter key mismatch in {npz_path}: " + "; ".join(parts))

        loaded_arrays: dict[str, np.ndarray] = {}
        for key, template_leaf in expected_leaves.items():
            arr = npz[key]
            expected_shape = tuple(template_leaf.shape)
            if tuple(arr.shape) != expected_shape:
                raise ValueError(
                    f"Shape mismatch for parameter {key!r} in {npz_path}: "
                    f"expected {expected_shape}, got {tuple(arr.shape)}"
                )
            loaded_arrays[key] = arr

    def _restore_leaf(key_path: tuple[Any, ...], template_leaf: Any) -> Array:
        flat_key = _path_to_flat_key(key_path)
        return jnp.asarray(loaded_arrays[flat_key], dtype=template_leaf.dtype)

    return jax.tree_util.tree_map_with_path(_restore_leaf, template)


def build_fast_weights_cache(
    npz_path: str | Path,
    template_params_pure: dict[str, Any] | nnx.State,
    *,
    fast_weights_dir: str | Path | None = None,
    infer_dtype: str = "bf16",
) -> Path:
    """Convert a compressed `.npz` weight archive into an uncompressed 64B-aligned `.bltw` mmap cache."""
    if infer_dtype not in ("bf16", "fp16"):
        raise ValueError(f"Unsupported fast-weights infer_dtype {infer_dtype!r}; expected 'bf16' or 'fp16'")
    src = Path(npz_path)
    if not src.is_file():
        raise FileNotFoundError(f"Weights .npz file not found: {src}")

    template = _as_pure_dict(template_params_pure)
    ordered_keys: list[tuple[str, Any]] = []
    seen: set[str] = set()
    for key_path, leaf in jax.tree_util.tree_leaves_with_path(template):
        flat_key = _path_to_flat_key(key_path)
        if flat_key in seen:
            raise ValueError(f"Duplicate flattened template key: {flat_key!r}")
        seen.add(flat_key)
        ordered_keys.append((flat_key, leaf))

    source_size, source_mtime_s, edge_sha = _npz_edge_fingerprint(src)
    dst_path = _fast_cache_path(src, edge_sha, infer_dtype, fast_weights_dir)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    with np.load(io.BytesIO(src.read_bytes()), allow_pickle=False) as npz:
        actual_keys = set(npz.files)
        if actual_keys != seen:
            missing = sorted(seen - actual_keys)
            unexpected = sorted(actual_keys - seen)
            parts: list[str] = []
            if missing:
                parts.append(f"missing keys ({len(missing)}): {missing[:10]}")
            if unexpected:
                parts.append(f"unexpected keys ({len(unexpected)}): {unexpected[:10]}")
            raise ValueError(f"Parameter key mismatch in {src}: " + "; ".join(parts))

        raw_buffers: list[bytes] = []
        tensor_meta: list[dict[str, Any]] = []
        rel_offset = 0
        for flat_key, tmpl_leaf in ordered_keys:
            arr = npz[flat_key]
            expected_shape = tuple(tmpl_leaf.shape)
            if tuple(arr.shape) != expected_shape:
                raise ValueError(
                    f"Shape mismatch for parameter {flat_key!r} in {src}: "
                    f"expected {expected_shape}, got {tuple(arr.shape)}"
                )
            dtype_name, target_np_dtype = _select_fast_storage_dtype(
                flat_key, tmpl_leaf.dtype, infer_dtype
            )
            # Upcast float16 via float32 before bfloat16 so conversion matches JAX fp16->fp32->bf16 bit-exactly.
            if target_np_dtype == np.dtype(ml_dtypes.bfloat16) and arr.dtype == np.float16:
                conv = np.ascontiguousarray(arr.astype(np.float32), dtype=target_np_dtype)
            else:
                conv = np.ascontiguousarray(arr, dtype=target_np_dtype)
            buf = conv.tobytes()
            rel_offset = _align_up(rel_offset)
            tensor_meta.append(
                {
                    "key": flat_key,
                    "dtype": dtype_name,
                    "shape": list(expected_shape),
                    "rel_offset": rel_offset,
                    "nbytes": len(buf),
                }
            )
            raw_buffers.append(buf)
            rel_offset += len(buf)

    header = {
        "format_version": FAST_WEIGHTS_FORMAT_VERSION,
        "storage_mode": infer_dtype,
        "source_name": src.name,
        "source_size": source_size,
        "source_mtime_s": source_mtime_s,
        "source_edge_sha256": edge_sha,
        "tensors": tensor_meta,
    }
    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    prefix_len = len(FAST_WEIGHTS_MAGIC) + 8 + len(header_bytes)
    data_start = _align_up(prefix_len)
    header_pad = data_start - prefix_len

    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst_path.name}.", suffix=".tmp", dir=str(dst_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(FAST_WEIGHTS_MAGIC)
            f.write(struct.pack("<Q", len(header_bytes)))
            f.write(header_bytes)
            if header_pad:
                f.write(b"\x00" * header_pad)
            cur = 0
            for meta, buf in zip(tensor_meta, raw_buffers):
                gap = int(meta["rel_offset"]) - cur
                if gap > 0:
                    f.write(b"\x00" * gap)
                    cur += gap
                f.write(buf)
                cur += len(buf)
            f.flush()
        os.replace(tmp_path, dst_path)
    except Exception:
        with contextlib.suppress(OSError):
            if tmp_path.exists():
                tmp_path.unlink()
        raise
    return dst_path


def _try_load_fast_cache_file(
    cache_path: Path,
    template: dict[str, Any],
    *,
    expected_size: int,
    expected_mtime_s: int,
    expected_edge_sha: str,
    infer_dtype: str,
) -> dict[str, Any] | None:
    if not cache_path.is_file():
        return None
    file_size = int(cache_path.stat().st_size)
    min_header = len(FAST_WEIGHTS_MAGIC) + 8
    if file_size < min_header:
        return None

    with open(cache_path, "rb") as f:
        magic = f.read(len(FAST_WEIGHTS_MAGIC))
        if magic != FAST_WEIGHTS_MAGIC:
            return None
        header_len = struct.unpack("<Q", f.read(8))[0]
        if header_len == 0 or min_header + header_len > file_size:
            return None
        try:
            header = json.loads(f.read(header_len).decode("utf-8"))
        except Exception:
            return None

    if (
        header.get("format_version") != FAST_WEIGHTS_FORMAT_VERSION
        or header.get("storage_mode") != infer_dtype
        or header.get("source_size") != expected_size
        or header.get("source_mtime_s") != expected_mtime_s
        or header.get("source_edge_sha256") != expected_edge_sha
    ):
        return None

    data_start = _align_up(min_header + header_len)
    tensors = header.get("tensors")
    if not isinstance(tensors, list):
        return None

    meta_by_key: dict[str, dict[str, Any]] = {}
    for item in tensors:
        k = item.get("key")
        if not isinstance(k, str) or k in meta_by_key:
            return None
        meta_by_key[k] = item

    leaves_with_path, treedef = jax.tree_util.tree_flatten_with_path(template)
    expected_keys = {_path_to_flat_key(kp) for kp, _ in leaves_with_path}
    if set(meta_by_key.keys()) != expected_keys:
        return None

    specs: list[tuple[int, int, np.dtype[Any], tuple[int, ...]]] = []
    for kp, leaf in leaves_with_path:
        flat_key = _path_to_flat_key(kp)
        meta = meta_by_key[flat_key]
        dtype_name = meta.get("dtype")
        np_dtype = _FAST_DTYPE_FROM_NAME.get(dtype_name)
        shape = tuple(int(d) for d in meta.get("shape", ()))
        if np_dtype is None or shape != tuple(leaf.shape):
            return None
        abs_off = data_start + int(meta["rel_offset"])
        nbytes = int(meta["nbytes"])
        expected_nbytes = int(np.prod(shape, dtype=np.int64)) * int(np_dtype.itemsize)
        if nbytes != expected_nbytes or abs_off < data_start or abs_off + nbytes > file_size:
            return None
        specs.append((abs_off, nbytes, np_dtype, shape))

    devs = jax.devices()
    target_dev = devs[0] if devs else None
    is_cpu_dev = target_dev is None or target_dev.platform.lower() == "cpu"
    mm = np.memmap(cache_path, dtype=np.uint8, mode="r")
    views: list[np.ndarray] = []
    try:
        for abs_off, nbytes, np_dtype, shape in specs:
            views.append(mm[abs_off : abs_off + nbytes].view(np_dtype).reshape(shape))
        if is_cpu_dev:
            # CPU device_put can zero-copy alias mmap pages; copy into JAX-owned buffers before closing mmap.
            placed = [jnp.array(v, copy=True) for v in views]
        else:
            placed = jax.device_put(views, target_dev)
        jax.block_until_ready(placed)
        views.clear()
    finally:
        views.clear()
        with contextlib.suppress(Exception):
            mm._mmap.close()
        del mm

    return jax.tree_util.tree_unflatten(treedef, placed)


def load_params_fast(
    path: str | Path,
    template_params_pure: dict[str, Any] | nnx.State,
    *,
    fast_weights_dir: str | Path | None = None,
    infer_dtype: str = "bf16",
    enable_fast_cache: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load model weights using uncompressed 64B-aligned mmap cache (auto-built from `.npz`).

    Falls back to `load_params_npz` when `enable_fast_cache=False`, when `path` is a
    `gs://` URI, or when `infer_dtype == "fp32"` (preserving full fp32 precision without
    duplicating 2+ GB cache files on disk). Original `.npz` files are never modified.
    """
    if not enable_fast_cache or _is_gcs_uri(path) or infer_dtype not in ("bf16", "fp16"):
        return load_params_npz(path, template_params_pure, cache_dir=cache_dir)

    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Weights .npz file not found: {src}")

    template = _as_pure_dict(template_params_pure)
    source_size, source_mtime_s, edge_sha = _npz_edge_fingerprint(src)
    cache_path = _fast_cache_path(src, edge_sha, infer_dtype, fast_weights_dir)

    loaded = _try_load_fast_cache_file(
        cache_path,
        template,
        expected_size=source_size,
        expected_mtime_s=source_mtime_s,
        expected_edge_sha=edge_sha,
        infer_dtype=infer_dtype,
    )
    if loaded is not None:
        return loaded

    rebuilt_path = build_fast_weights_cache(
        src,
        template,
        fast_weights_dir=fast_weights_dir,
        infer_dtype=infer_dtype,
    )
    loaded = _try_load_fast_cache_file(
        rebuilt_path,
        template,
        expected_size=source_size,
        expected_mtime_s=source_mtime_s,
        expected_edge_sha=edge_sha,
        infer_dtype=infer_dtype,
    )
    if loaded is None:
        raise RuntimeError(f"Failed to reload freshly built fast-weights cache: {rebuilt_path}")
    return loaded


def write_bltshard(
    path: str | Path,
    byte_ids: np.ndarray,
    patch_ids: np.ndarray,
    patch_mask: np.ndarray,
    *,
    max_patch_len: int = 16,
    flags: int = 0,
) -> Path:
    """Write a `.bltshard` v1 binary file matching the `BLTSH01\\0` 32-byte header spec."""
    b_arr = np.ascontiguousarray(byte_ids, dtype=np.uint8)
    p_arr = np.ascontiguousarray(patch_ids, dtype=np.dtype("<u2"))
    m_arr = np.ascontiguousarray(patch_mask, dtype=np.uint8)

    if b_arr.ndim != 2 or p_arr.ndim != 2 or m_arr.ndim != 2:
        raise ValueError(
            f"Expected 2D arrays for byte_ids/patch_ids/patch_mask, got "
            f"{b_arr.shape}, {p_arr.shape}, {m_arr.shape}"
        )
    num_samples, l_bytes = b_arr.shape
    if p_arr.shape != (num_samples, l_bytes):
        raise ValueError(
            f"patch_ids shape {p_arr.shape} does not match byte_ids shape {b_arr.shape}"
        )
    if m_arr.shape[0] != num_samples:
        raise ValueError(
            f"patch_mask sample count {m_arr.shape[0]} does not match byte_ids ({num_samples})"
        )
    l_patches = m_arr.shape[1]
    if l_bytes <= 0 or l_patches <= 0 or l_patches > 65535:
        raise ValueError(f"Invalid .bltshard dimensions: l_bytes={l_bytes}, l_patches={l_patches}")
    if not (1 <= max_patch_len <= 16):
        raise ValueError(f"Invalid max_patch_len={max_patch_len} (must be in 1..=16)")

    from blt_rust_ts.data_pipeline import (
        _BLTSHARD_HEADER_STRUCT,
        BLTSHARD_MAGIC,
        BLTSHARD_VERSION,
    )

    header_bytes = _BLTSHARD_HEADER_STRUCT.pack(
        BLTSHARD_MAGIC,
        BLTSHARD_VERSION,
        int(num_samples),
        int(l_bytes),
        int(l_patches),
        int(max_patch_len),
        int(flags),
    )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header_bytes)
        f.write(b_arr.tobytes())
        f.write(p_arr.tobytes())
        f.write(m_arr.tobytes())
    return out_path


def repack_sequence_from_entropies(
    byte_row: np.ndarray,
    ent_row: np.ndarray,
    *,
    max_patches: int = 3072,
    max_patch_len: int = 16,
    tau: float = 2.6,
    delta_tau: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, bool]:
    """Repack a single static-length byte row using per-byte entropies.

    Produces arrays bit-for-bit identical to `patcher.pack_sequence`:
      - Every reserved control byte (`0xC0, 0xC1, 0xF5..0xFF`) starts a new patch.
      - Splits whenever `H[t] > tau` or `H[t] - H[t-1] > delta_tau`.
      - Enforces strict `patch_len <= max_patch_len`.
      - Safely truncates to `max_patches`, padding dropped tail bytes with `PAD_BYTE`.

    Returns:
        `(out_bytes_u8, out_patch_ids_u16, out_patch_mask_u8,
          valid_bytes, num_patches, observed_max_patch_len, truncated)`
    """
    if max_patches <= 0 or max_patches > 65535:
        raise ValueError(f"max_patches must be in 1..=65535, got {max_patches}")
    if not (1 <= max_patch_len <= 16):
        raise ValueError(f"max_patch_len must be in 1..=16, got {max_patch_len}")

    b_in = np.asarray(byte_row, dtype=np.uint8)
    l_bytes = int(b_in.shape[0])
    h_in = np.asarray(ent_row, dtype=np.float32)
    if h_in.ndim != 1 or h_in.shape[0] < l_bytes:
        raise ValueError(f"ent_row must be 1D with length >= {l_bytes}, got {h_in.shape}")

    out_bytes = np.full(l_bytes, PAD_BYTE, dtype=np.uint8)
    out_patch_ids = np.zeros(l_bytes, dtype=np.dtype("<u2"))
    out_patch_mask = np.zeros(max_patches, dtype=np.uint8)

    pad_positions = np.flatnonzero(b_in == PAD_BYTE)
    orig_n = int(pad_positions[0]) if pad_positions.size > 0 else l_bytes
    if orig_n == 0:
        return out_bytes, out_patch_ids, out_patch_mask, 0, 0, 0, False

    b = b_in[:orig_n]
    h64 = h_in[:orig_n].astype(np.float64, copy=False)

    primary = np.empty(orig_n, dtype=np.bool_)
    primary[0] = True
    if orig_n > 1:
        primary[1:] = (
            _CONTROL_LUT[b[1:]]
            | (h64[1:] > float(tau))
            | ((h64[1:] - h64[:-1]) > float(delta_tau))
        )

    starts = np.flatnonzero(primary)
    ends = np.empty_like(starts)
    if starts.size > 1:
        ends[:-1] = starts[1:]
    ends[-1] = orig_n
    run_lens = ends - starts

    long_idx = np.flatnonzero(run_lens > max_patch_len)
    if long_idx.size == 0:
        all_starts = starts
    else:
        extra = [
            np.arange(int(starts[i]) + max_patch_len, int(ends[i]), max_patch_len, dtype=np.int64)
            for i in long_idx
        ]
        all_starts = np.sort(np.concatenate([starts, *extra]))

    if all_starts.size > max_patches:
        truncated = True
        valid_n = int(all_starts[max_patches])
        all_starts = all_starts[:max_patches]
    else:
        truncated = False
        valid_n = orig_n

    num_patches = int(all_starts.size)
    patch_lens = np.empty(num_patches, dtype=np.int64)
    if num_patches > 1:
        patch_lens[:-1] = all_starts[1:] - all_starts[:-1]
    patch_lens[-1] = valid_n - int(all_starts[-1])

    out_bytes[:valid_n] = b[:valid_n]
    out_patch_ids[:valid_n] = np.repeat(
        np.arange(num_patches, dtype=np.dtype("<u2")),
        patch_lens,
    )
    out_patch_mask[:num_patches] = 1
    obs_max_len = int(patch_lens.max())
    return out_bytes, out_patch_ids, out_patch_mask, valid_n, num_patches, obs_max_len, truncated


def _count_control_violations(byte_ids: np.ndarray, patch_ids: np.ndarray, valid_n: int) -> int:
    if valid_n <= 1:
        return 0
    is_ctrl = _CONTROL_LUT[byte_ids[1:valid_n]]
    same_patch = patch_ids[1:valid_n] == patch_ids[: valid_n - 1]
    return int(np.sum(is_ctrl & same_patch))


def make_entropy_compute_fn(
    entropy_model_cfg: EntropyModelConfig,
) -> Callable[[dict[str, Any], Array], Array]:
    """Build a JIT-compiled `ByteEntropyModel.compute_entropies` function with `use_remat=False`."""
    from blt_rust_ts.patcher import ByteEntropyModel

    infer_cfg = dataclasses.replace(entropy_model_cfg, use_remat=False)
    model = ByteEntropyModel(infer_cfg, rngs=nnx.Rngs(0))
    graphdef, _, rest_state = nnx.split(model, nnx.Param, ...)

    @jax.jit
    def _compute_entropies(p_pure: dict[str, Any], byte_ids_b: Array) -> Array:
        m = nnx.merge(graphdef, nnx.State(p_pure), rest_state)
        return m.compute_entropies(byte_ids_b, in_bits=False)

    return _compute_entropies


def repack_single_bltshard(
    shard_uri: str | Path,
    output_path: str | Path,
    *,
    compute_entropies_fn: Callable[[dict[str, Any], Array], Array],
    params_pure: dict[str, Any],
    tau: float = 2.6,
    delta_tau: float = 1.5,
    max_patch_len: int = 16,
    max_patches: int = 3072,
    batch_size: int = 8,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Repack one `.bltshard` file using a pre-compiled `compute_entropies_fn`."""
    from blt_rust_ts.data_pipeline import BltShardReader

    with BltShardReader(shard_uri, use_mmap=False, cache_dir=cache_dir) as reader:
        n_samples = reader.num_samples
        l_bytes = reader.l_bytes
        flags = reader.header.flags
        in_bytes = np.array(reader.byte_ids, dtype=np.uint8, copy=True)

    out_bytes = np.full((n_samples, l_bytes), PAD_BYTE, dtype=np.uint8)
    out_patch_ids = np.zeros((n_samples, l_bytes), dtype=np.dtype("<u2"))
    out_patch_mask = np.zeros((n_samples, max_patches), dtype=np.uint8)

    total_bytes = 0
    total_patches = 0
    observed_max_patch_len = 0
    truncated_seqs = 0
    control_violations = 0

    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        actual_bs = end - start
        chunk = in_bytes[start:end]
        if actual_bs < batch_size:
            padded = np.full((batch_size, l_bytes), PAD_BYTE, dtype=np.uint8)
            padded[:actual_bs] = chunk
            batch_jnp = jnp.asarray(padded, dtype=jnp.int32)
        else:
            batch_jnp = jnp.asarray(chunk, dtype=jnp.int32)

        ent_np = np.asarray(compute_entropies_fn(params_pure, batch_jnp), dtype=np.float32)[
            :actual_bs
        ]

        for local_i in range(actual_bs):
            row_idx = start + local_i
            b_out, p_out, m_out, valid_n, n_patches, obs_max, is_trunc = (
                repack_sequence_from_entropies(
                    chunk[local_i],
                    ent_np[local_i],
                    max_patches=max_patches,
                    max_patch_len=max_patch_len,
                    tau=tau,
                    delta_tau=delta_tau,
                )
            )
            out_bytes[row_idx] = b_out
            out_patch_ids[row_idx] = p_out
            out_patch_mask[row_idx] = m_out

            total_bytes += valid_n
            total_patches += n_patches
            if obs_max > observed_max_patch_len:
                observed_max_patch_len = obs_max
            if is_trunc:
                truncated_seqs += 1
            control_violations += _count_control_violations(b_out, p_out, valid_n)

    out_file = write_bltshard(
        output_path,
        out_bytes,
        out_patch_ids,
        out_patch_mask,
        max_patch_len=max_patch_len,
        flags=flags,
    )
    return {
        "shard_name": out_file.name,
        "samples": n_samples,
        "total_bytes": total_bytes,
        "total_patches": total_patches,
        "mean_patch_len": (float(total_bytes) / float(total_patches)) if total_patches > 0 else 0.0,
        "observed_max_patch_len": observed_max_patch_len,
        "truncated_seqs": truncated_seqs,
        "truncated_seq_ratio": (float(truncated_seqs) / float(n_samples)) if n_samples > 0 else 0.0,
        "control_boundary_violations": control_violations,
        "file_size_bytes": int(out_file.stat().st_size),
    }


def repack_bltshard_dir(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    entropy_model_cfg: EntropyModelConfig,
    params_pure: dict[str, Any] | nnx.State,
    tau: float = 2.6,
    delta_tau: float = 1.5,
    max_patch_len: int = 16,
    max_patches: int = 3072,
    batch_size: int = 8,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Repack all `.bltshard` v1 files in `input_dir` (local or `gs://`) using true 30M model entropies.

    Runs JIT-compiled `ByteEntropyModel.compute_entropies(byte_ids, in_bits=False)`
    with static `batch_size` padding to minimize XLA compilations, re-applies exact
    BLT boundary rules, writes repacked `.bltshard` v1 files to `output_dir` with
    identical filenames, and returns aggregate statistics.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    from blt_rust_ts.data_pipeline import _discover_bltshard_paths
    from blt_rust_ts.gcs_io import uri_basename

    in_str = os.fspath(input_dir)
    out_path = Path(output_dir)
    shard_uris = _discover_bltshard_paths(in_str)
    if not shard_uris:
        raise FileNotFoundError(f"No *.bltshard files found in {in_str}")

    out_path.mkdir(parents=True, exist_ok=True)

    pure = _as_pure_dict(params_pure)
    _compute_entropies = make_entropy_compute_fn(entropy_model_cfg)

    total_samples = 0
    total_bytes = 0
    total_patches = 0
    observed_max_patch_len = 0
    truncated_seqs = 0
    control_violations = 0
    written_names: list[str] = []

    for shard_uri in shard_uris:
        shard_name = uri_basename(shard_uri)
        st = repack_single_bltshard(
            shard_uri,
            out_path / shard_name,
            compute_entropies_fn=_compute_entropies,
            params_pure=pure,
            tau=tau,
            delta_tau=delta_tau,
            max_patch_len=max_patch_len,
            max_patches=max_patches,
            batch_size=batch_size,
            cache_dir=cache_dir,
        )
        total_samples += st["samples"]
        total_bytes += st["total_bytes"]
        total_patches += st["total_patches"]
        if st["observed_max_patch_len"] > observed_max_patch_len:
            observed_max_patch_len = st["observed_max_patch_len"]
        truncated_seqs += st["truncated_seqs"]
        control_violations += st["control_boundary_violations"]
        written_names.append(shard_name)

    mean_patch_len = (float(total_bytes) / float(total_patches)) if total_patches > 0 else 0.0
    truncated_seq_ratio = (
        float(truncated_seqs) / float(total_samples) if total_samples > 0 else 0.0
    )
    return {
        "shards": len(shard_uris),
        "shard_names": written_names,
        "samples": total_samples,
        "total_bytes": total_bytes,
        "total_patches": total_patches,
        "mean_patch_len": mean_patch_len,
        "observed_max_patch_len": observed_max_patch_len,
        "truncated_seq_ratio": truncated_seq_ratio,
        "control_boundary_violations": control_violations,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Repack `.bltshard` v1 files using a trained 30M ByteEntropyModel (.npz)."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Input directory or `.bltshard` file (local path or gs:// URI).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory where repacked `.bltshard` files will be written.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Path or gs:// URI to Phase 0 `.npz` weights (e.g. entropy_30m_weights.npz).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/entropy_30m.yaml"),
        help="Path to entropy model YAML config (default: configs/entropy_30m.yaml).",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=None,
        help="Override absolute entropy threshold tau in nats (default: from config).",
    )
    parser.add_argument(
        "--delta-tau",
        type=float,
        default=None,
        help="Override entropy jump threshold delta_tau in nats (default: from config).",
    )
    parser.add_argument(
        "--max-patch-len",
        type=int,
        default=None,
        help="Override max bytes per patch (default: from config, <= 16).",
    )
    parser.add_argument(
        "--max-patches",
        type=int,
        default=None,
        help="Override max patches per sequence (default: from config).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Static inference batch size for ByteEntropyModel (default: 8).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=("bf16", "fp16", "fp32"),
        default=None,
        help="Optional compute dtype override for ByteEntropyModel.",
    )
    parser.add_argument(
        "--attention-impl",
        type=str,
        choices=("auto", "scan", "cudnn", "xla"),
        default=None,
        help="Optional attention implementation override.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write repacking statistics as JSON.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    from blt_rust_ts.model.config import load_train_config
    from blt_rust_ts.patcher import ByteEntropyModel

    args = parse_args(argv)
    train_cfg = load_train_config(args.config)
    entropy_cfg = train_cfg.entropy_model
    if args.dtype is not None:
        entropy_cfg.dtype = args.dtype
    if args.attention_impl is not None:
        entropy_cfg.attention_impl = args.attention_impl

    tau = train_cfg.packer.entropy_threshold if args.tau is None else args.tau
    delta_tau = train_cfg.packer.delta_threshold if args.delta_tau is None else args.delta_tau
    max_patch_len = (
        train_cfg.packer.max_patch_len if args.max_patch_len is None else args.max_patch_len
    )
    max_patches = train_cfg.packer.max_patches if args.max_patches is None else args.max_patches

    abstract_model = nnx.eval_shape(lambda: ByteEntropyModel(entropy_cfg, rngs=nnx.Rngs(0)))
    template_pure = nnx.to_pure_dict(nnx.state(abstract_model, nnx.Param))
    params_pure = load_params_npz(args.weights, template_pure)

    t0 = time.perf_counter()
    stats = repack_bltshard_dir(
        args.input_dir,
        args.output_dir,
        entropy_model_cfg=entropy_cfg,
        params_pure=params_pure,
        tau=tau,
        delta_tau=delta_tau,
        max_patch_len=max_patch_len,
        max_patches=max_patches,
        batch_size=args.batch_size,
    )
    elapsed_s = max(time.perf_counter() - t0, 1e-6)
    stats_out = dict(stats)
    stats_out["elapsed_s"] = round(elapsed_s, 3)
    stats_out["bytes_per_s"] = round(stats["total_bytes"] / elapsed_s, 1)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(stats_out, indent=2), encoding="utf-8")

    print(json.dumps(stats_out, indent=2), flush=True)
    return stats_out


if __name__ == "__main__":
    main()
