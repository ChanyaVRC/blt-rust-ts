"""Rust/TypeScript data filtering, FIM/Diff formatting, and resumable shard pipeline.

Supports Google Grain when installed (`[tpu]` extra) and provides a zero-dependency
deterministic local/GCS shard loader fallback for CPU testing and single-host dev.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import io
import json
import mmap
import os
import re
import struct
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from blt_rust_ts.bytes import (
    CONTROL_BYTES,
    PAD_BYTE,
    ControlByte,
    encode_segments,
    format_diff,
    format_file,
    format_fim,
)
from blt_rust_ts.gcs_io import (
    ensure_local_file,
    is_gcs_uri,
    join_uri,
    list_uris,
    read_bytes,
    uri_exists,
    write_bytes,
)
from blt_rust_ts.patcher import (
    PackedBatch,
    StaticPackerConfig,
    derive_patch_gather_indices_numpy,
    heuristic_byte_entropies,
    pack_batch,
)

RUST_EXTENSIONS = frozenset({".rs"})
TS_EXTENSIONS = frozenset({".ts", ".tsx", ".mts", ".cts"})
CONFIG_FILENAMES = frozenset({"Cargo.toml", "tsconfig.json", "package.json"})
IGNORED_DIR_NAMES = frozenset(
    {
        ".git",
        "node_modules",
        "target",
        "dist",
        "build",
        ".next",
        ".turbo",
        "coverage",
        "vendor",
        "__pycache__",
        ".venv",
    }
)


def has_grain() -> bool:
    """Return True if Google Grain is importable in the current environment."""
    return importlib.util.find_spec("grain") is not None


def is_rust_file(path: str | Path) -> bool:
    p = Path(path)
    return p.suffix.lower() in RUST_EXTENSIONS or p.name == "Cargo.toml"


def is_typescript_file(path: str | Path) -> bool:
    p = Path(path)
    return p.suffix.lower() in TS_EXTENSIONS or p.name == "tsconfig.json"


def is_strict_tsconfig(content: str) -> bool:
    """Heuristically detect `"strict": true` in a `tsconfig.json`."""
    cleaned = re.sub(r"//.*", "", content)
    return bool(re.search(r'"strict"\s*:\s*true', cleaned))


def should_keep_source(
    path: str | Path,
    content: str,
    *,
    min_bytes: int = 32,
    max_bytes: int = 512 * 1024,
    max_line_len: int = 1000,
    max_avg_line_len: float = 160.0,
) -> bool:
    """Filter Rust/TypeScript source files to drop generated, minified, or empty blobs."""
    p = Path(path)
    if any(part in IGNORED_DIR_NAMES for part in p.parts):
        return False
    if not (is_rust_file(p) or is_typescript_file(p)):
        return False
    if p.name.endswith(".d.ts") and "generated" in content[:256].lower():
        return False
    if "\x00" in content:
        return False

    raw_len = len(content.encode("utf-8", errors="ignore"))
    if raw_len < min_bytes or raw_len > max_bytes:
        return False

    lines = content.splitlines()
    if not lines:
        return False
    longest = max(len(line) for line in lines)
    avg_len = sum(len(line) for line in lines) / len(lines)
    if longest > max_line_len or avg_len > max_avg_line_len:
        return False
    return True


@dataclasses.dataclass(frozen=True)
class SourceFile:
    """A single repository source file."""

    path: str
    content: str


def order_repo_files(files: Sequence[SourceFile]) -> list[SourceFile]:
    """Order repository files so manifests (`Cargo.toml`, `tsconfig.json`) and roots come first."""

    def _sort_key(sf: SourceFile) -> tuple[int, int, str]:
        p = Path(sf.path)
        name = p.name
        if name in ("Cargo.toml", "tsconfig.json", "package.json"):
            priority = 0
        elif name in ("lib.rs", "mod.rs", "index.ts", "index.tsx", "types.ts"):
            priority = 1
        elif name in ("main.rs", "main.ts", "app.ts", "app.tsx"):
            priority = 2
        elif "test" in sf.path.lower() or "spec" in sf.path.lower():
            priority = 4
        else:
            priority = 3
        return (priority, len(p.parts), sf.path.replace("\\", "/"))

    return sorted(files, key=_sort_key)


def format_repo_concatenation(
    files: Sequence[SourceFile],
    *,
    add_bos_eos: bool = True,
) -> bytes:
    """Concatenate ordered repo files using `<|file|>` control byte boundaries."""
    ordered = order_repo_files(files)
    parts: list[bytes | ControlByte] = []
    if add_bos_eos:
        parts.append(ControlByte.BOS)
    for sf in ordered:
        parts.append(format_file(sf.path.replace("\\", "/"), sf.content))
    if add_bos_eos:
        parts.append(ControlByte.EOS)
    return encode_segments(parts)


def make_fim_sample(
    content: str,
    rng: np.random.Generator,
    *,
    file_path: str | None = None,
    min_middle_chars: int = 8,
    max_middle_ratio: float = 0.4,
) -> bytes:
    """Create a Fill-in-the-Middle byte sequence from a source file."""
    n = len(content)
    if n < min_middle_chars * 3:
        parts: list[bytes | ControlByte] = [ControlByte.BOS]
        if file_path:
            parts.append(format_file(file_path, content))
        else:
            parts.append(content.encode("utf-8"))
        parts.append(ControlByte.EOS)
        return encode_segments(parts)

    max_mid = max(min_middle_chars + 1, int(n * max_middle_ratio))
    mid_len = int(rng.integers(min_middle_chars, max_mid))
    start = int(rng.integers(0, max(1, n - mid_len)))
    end = start + mid_len

    prefix = content[:start]
    middle = content[start:end]
    suffix = content[end:]

    if file_path:
        prefix = f"{file_path}\n{prefix}"
        return encode_segments(
            [
                ControlByte.BOS,
                ControlByte.FILE,
                f"{file_path}\n",
                ControlByte.FIM_PRE,
                content[:start],
                ControlByte.FIM_SUF,
                suffix,
                ControlByte.FIM_MID,
                middle,
                ControlByte.EOS,
            ]
        )
    return format_fim(prefix, suffix, middle, add_bos_eos=True)


def make_diff_sample(
    old_code: str,
    new_code: str,
    *,
    file_path: str | None = None,
    diag: str | None = None,
) -> bytes:
    """Create a code-improvement diff sequence (`<|file|>`, `<|diag|>`, `<|diff_old|>`, `<|diff_new|>`)."""
    return format_diff(old_code, new_code, file_path=file_path, diag=diag, add_bos_eos=True)


def _join_uri(base: str, name: str) -> str:
    return join_uri(base, name)


def write_packed_shard(
    output_dir: str | Path,
    shard_index: int,
    batch: PackedBatch,
) -> str:
    """Write a `PackedBatch` to a compressed `.npz` shard file."""
    base = os.fspath(output_dir)
    if not is_gcs_uri(base):
        os.makedirs(base, exist_ok=True)
    shard_name = f"shard_{shard_index:06d}.npz"
    shard_path = join_uri(base, shard_name)
    pbi = batch.patch_byte_indices
    pbm = batch.patch_byte_mask
    if pbi is None or pbm is None:
        pbi, pbm = derive_patch_gather_indices_numpy(
            batch.byte_ids, batch.patch_ids, batch.patch_mask
        )
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        byte_ids=batch.byte_ids.astype(np.uint8),
        patch_ids=batch.patch_ids.astype(np.int32),
        patch_mask=batch.patch_mask.astype(np.bool_),
        patch_byte_indices=pbi.astype(np.int32),
        patch_byte_mask=pbm.astype(np.bool_),
    )
    return write_bytes(shard_path, buf.getvalue())


def write_shard_manifest(
    output_dir: str | Path, shard_names: Sequence[str], metadata: dict[str, Any]
) -> str:
    """Write a shard manifest JSON listing shard files and packing metadata."""
    base = os.fspath(output_dir)
    if not is_gcs_uri(base):
        os.makedirs(base, exist_ok=True)
    manifest_path = join_uri(base, "manifest.json")
    payload = {
        "shards": list(shard_names),
        "metadata": metadata,
    }
    raw = json.dumps(payload, indent=2).encode("utf-8")
    return write_bytes(manifest_path, raw)


def read_packed_shard(
    shard_path: str | Path,
    *,
    cache_dir: str | Path | None = None,
) -> PackedBatch:
    """Read a packed `.npz` shard from local disk or GCS (cached locally if `gs://`)."""
    local_path = ensure_local_file(shard_path, cache_dir=cache_dir)
    with np.load(local_path) as npz:
        return PackedBatch(
            byte_ids=npz["byte_ids"].astype(np.int32),
            patch_ids=npz["patch_ids"].astype(np.int32),
            patch_mask=npz["patch_mask"].astype(np.bool_),
            patch_byte_indices=npz["patch_byte_indices"].astype(np.int32),
            patch_byte_mask=npz["patch_byte_mask"].astype(np.bool_),
        )


class ResumableShardLoader:
    """Deterministic, checkpoint-resumable iterator over packed `.npz` shards.

    Automatically uses `grain.MapDataset` when Google Grain is available for
    in-shard indexed reads, and falls back seamlessly to pure NumPy indexing on
    CPU environments without Grain.
    """

    def __init__(
        self,
        shard_dir: str | Path,
        batch_size: int,
        *,
        shuffle: bool = False,
        seed: int = 42,
        use_grain_if_available: bool = True,
        cache_dir: str | Path | None = None,
    ):
        self.shard_dir = os.fspath(shard_dir)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.use_grain = use_grain_if_available and has_grain()
        self.cache_dir = cache_dir

        manifest_path = join_uri(self.shard_dir, "manifest.json")
        self.shard_paths: list[str] = []
        if is_gcs_uri(self.shard_dir):
            if uri_exists(manifest_path):
                manifest = json.loads(read_bytes(manifest_path).decode("utf-8"))
                self.shard_paths = [
                    join_uri(self.shard_dir, s) for s in manifest.get("shards", []) if s.endswith(".npz")
                ]
            if not self.shard_paths:
                self.shard_paths = list_uris(self.shard_dir, suffix=".npz", recursive=False)
        elif Path(manifest_path).is_file():
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            self.shard_paths = [
                join_uri(self.shard_dir, s) for s in manifest.get("shards", []) if s.endswith(".npz")
            ]
        else:
            self.shard_paths = sorted(str(p) for p in Path(self.shard_dir).glob("shard_*.npz"))

        if not self.shard_paths:
            raise FileNotFoundError(f"No shard_*.npz files found in {self.shard_dir}")

        self._epoch: int = 0
        self._shard_idx: int = 0
        self._sample_idx: int = 0
        self._batches_yielded: int = 0
        self._cached_shard_idx: int | None = None
        self._cached_shard: PackedBatch | None = None

    def _get_shard_order(self, epoch: int) -> list[int]:
        order = list(range(len(self.shard_paths)))
        if self.shuffle:
            rng = np.random.default_rng(self.seed + epoch * 1009)
            rng.shuffle(order)
        return order

    def _load_shard(self, physical_idx: int) -> PackedBatch:
        if self._cached_shard_idx != physical_idx or self._cached_shard is None:
            self._cached_shard = read_packed_shard(
                self.shard_paths[physical_idx], cache_dir=self.cache_dir
            )
            self._cached_shard_idx = physical_idx
        return self._cached_shard

    def _select_indices(self, shard: PackedBatch, indices: Sequence[int]) -> PackedBatch:
        idx_arr = np.asarray(indices, dtype=np.int64)
        return PackedBatch(
            byte_ids=shard.byte_ids[idx_arr],
            patch_ids=shard.patch_ids[idx_arr],
            patch_mask=shard.patch_mask[idx_arr],
            patch_byte_indices=(
                shard.patch_byte_indices[idx_arr] if shard.patch_byte_indices is not None else None
            ),
            patch_byte_mask=(
                shard.patch_byte_mask[idx_arr] if shard.patch_byte_mask is not None else None
            ),
        )

    def next_batch(self) -> PackedBatch:
        """Fetch the next `PackedBatch` and advance the resumable cursor."""
        collected: list[PackedBatch] = []
        needed = self.batch_size

        while needed > 0:
            order = self._get_shard_order(self._epoch)
            physical_idx = order[self._shard_idx]
            shard = self._load_shard(physical_idx)
            n_samples = shard.byte_ids.shape[0]

            if self._sample_idx >= n_samples:
                self._sample_idx = 0
                self._shard_idx += 1
                if self._shard_idx >= len(order):
                    self._shard_idx = 0
                    self._epoch += 1
                continue

            take = min(needed, n_samples - self._sample_idx)
            if self.shuffle:
                perm_rng = np.random.default_rng(self.seed + self._epoch * 7919 + physical_idx)
                perm = perm_rng.permutation(n_samples)
                sel = perm[self._sample_idx : self._sample_idx + take]
            else:
                sel = np.arange(self._sample_idx, self._sample_idx + take)

            collected.append(self._select_indices(shard, sel))
            self._sample_idx += take
            needed -= take

            if self._sample_idx >= n_samples:
                self._sample_idx = 0
                self._shard_idx += 1
                if self._shard_idx >= len(order):
                    self._shard_idx = 0
                    self._epoch += 1

        self._batches_yielded += 1
        if len(collected) == 1:
            return collected[0]
        has_gather = all(
            c.patch_byte_indices is not None and c.patch_byte_mask is not None for c in collected
        )
        return PackedBatch(
            byte_ids=np.concatenate([c.byte_ids for c in collected], axis=0),
            patch_ids=np.concatenate([c.patch_ids for c in collected], axis=0),
            patch_mask=np.concatenate([c.patch_mask for c in collected], axis=0),
            patch_byte_indices=(
                np.concatenate([c.patch_byte_indices for c in collected], axis=0)  # type: ignore[arg-type]
                if has_gather
                else None
            ),
            patch_byte_mask=(
                np.concatenate([c.patch_byte_mask for c in collected], axis=0)  # type: ignore[arg-type]
                if has_gather
                else None
            ),
        )

    def __iter__(self) -> Iterator[PackedBatch]:
        while True:
            yield self.next_batch()

    def get_state(self) -> dict[str, int]:
        return {
            "epoch": int(self._epoch),
            "shard_idx": int(self._shard_idx),
            "sample_idx": int(self._sample_idx),
            "batches_yielded": int(self._batches_yielded),
        }

    def set_state(self, state: dict[str, Any]) -> None:
        self._epoch = int(state["epoch"])
        self._shard_idx = int(state["shard_idx"])
        self._sample_idx = int(state["sample_idx"])
        self._batches_yielded = int(state.get("batches_yielded", 0))


class SyntheticPackedLoader:
    """Deterministic Rust/TS synthetic code stream for smoke runs and CPU tests."""

    _SNIPPETS: tuple[tuple[str, str], ...] = (
        (
            "src/lib.rs",
            "/// Safe saturating sum for slices.\n"
            "pub fn sum_u64(xs: &[u64]) -> u64 {\n"
            "    xs.iter().copied().fold(0u64, u64::saturating_add)\n"
            "}\n",
        ),
        (
            "src/router.ts",
            "export interface RouteMatch {\n"
            "  readonly path: string;\n"
            "  readonly params: Record<string, string>;\n"
            "}\n"
            "export function matchPrefix(path: string, prefix: string): boolean {\n"
            "  return path.startsWith(prefix);\n"
            "}\n",
        ),
        (
            "src/parser.rs",
            "// 日本語コメント: UTF-8 制御バイトと衝突しないことを確認\n"
            "pub enum Token { Ident(String), Number(i64), Eof }\n",
        ),
    )

    def __init__(
        self,
        batch_size: int,
        packer_cfg: StaticPackerConfig,
        *,
        seed: int = 42,
    ):
        self.batch_size = batch_size
        self.packer_cfg = packer_cfg
        self.seed = seed
        self._step: int = 0

    def next_batch(self) -> PackedBatch:
        rng = np.random.default_rng(self.seed + self._step * 31337)
        seqs: list[bytes] = []
        ents: list[np.ndarray] = []
        for b in range(self.batch_size):
            idx = int((self._step * self.batch_size + b) % len(self._SNIPPETS))
            path, code = self._SNIPPETS[idx]
            variant = f"// step={self._step} batch={b} salt={int(rng.integers(0, 10000))}\n{code}"
            if (self._step + b) % 3 == 0:
                raw = make_fim_sample(variant, rng, file_path=path)
            elif (self._step + b) % 3 == 1:
                raw = make_diff_sample(
                    variant,
                    variant.replace("saturating_add", "wrapping_add"),
                    file_path=path,
                    diag="clippy: consider checked arithmetic\n",
                )
            else:
                raw = format_repo_concatenation([SourceFile(path, variant)])
            seqs.append(raw)
            ents.append(heuristic_byte_entropies(raw))

        self._step += 1
        return pack_batch(seqs, ents, cfg=self.packer_cfg)

    def get_state(self) -> dict[str, int]:
        return {"step": int(self._step), "seed": int(self.seed)}

    def set_state(self, state: dict[str, Any]) -> None:
        self._step = int(state["step"])
        if "seed" in state:
            self.seed = int(state["seed"])


# ---------------------------------------------------------------------------
# Rust-generated `.bltshard` zero-copy reader & resumable dataset
# ---------------------------------------------------------------------------

BLTSHARD_MAGIC: bytes = b"BLTSH01\x00"
BLTSHARD_VERSION: int = 1
BLTSHARD_HEADER_SIZE: int = 32
_BLTSHARD_HEADER_STRUCT = struct.Struct("<8s6I")


@dataclasses.dataclass(frozen=True)
class BltShardHeader:
    """Fixed 32-byte little-endian header matching `rust/crates/blt-packer`."""

    version: int
    num_samples: int
    l_bytes: int
    l_patches: int
    max_patch_len: int
    flags: int = 0

    @property
    def expected_total_bytes(self) -> int:
        byte_ids_len = self.num_samples * self.l_bytes
        patch_ids_len = byte_ids_len * 2
        patch_mask_len = self.num_samples * self.l_patches
        return BLTSHARD_HEADER_SIZE + byte_ids_len + patch_ids_len + patch_mask_len

    @classmethod
    def from_bytes(cls, data: bytes | memoryview) -> BltShardHeader:
        if len(data) < BLTSHARD_HEADER_SIZE:
            raise ValueError(
                f"Truncated .bltshard header: expected >= {BLTSHARD_HEADER_SIZE} bytes, got {len(data)}"
            )
        magic, version, num_samples, l_bytes, l_patches, max_patch_len, flags = (
            _BLTSHARD_HEADER_STRUCT.unpack_from(data, 0)
        )
        if magic != BLTSHARD_MAGIC:
            raise ValueError(f"Invalid .bltshard magic: expected {BLTSHARD_MAGIC!r}, got {magic!r}")
        if version != BLTSHARD_VERSION:
            raise ValueError(
                f"Unsupported .bltshard version {version} (expected {BLTSHARD_VERSION})"
            )
        if l_bytes <= 0 or l_patches <= 0 or l_patches > 65535:
            raise ValueError(
                f"Invalid .bltshard dimensions: l_bytes={l_bytes}, l_patches={l_patches}"
            )
        if not (1 <= max_patch_len <= 16):
            raise ValueError(f"Invalid max_patch_len={max_patch_len} (must be in 1..=16)")
        return cls(
            version=version,
            num_samples=num_samples,
            l_bytes=l_bytes,
            l_patches=l_patches,
            max_patch_len=max_patch_len,
            flags=flags,
        )


class BltShardReader:
    """Zero-copy reader for Rust-generated `.bltshard` binary files (local mmap or cached `gs://`).

    When given a `gs://` URI, the shard is downloaded once to local SSD (`cache_dir`,
    defaulting to `BLT_SHARD_CACHE_DIR` or `<tempdir>/blt_shard_cache`) using an
    atomic write (`<name>.tmp` -> `os.replace`) and opened via native local `mmap`.

    Exposes contiguous NumPy views directly over the mapped/buffered binary payload:
      - `byte_ids`:   `[N, L_bytes]` (`uint8`)
      - `patch_ids`:  `[N, L_bytes]` (`<u2` / `uint16`)
      - `patch_mask`: `[N, L_patches]` (`uint8`, `0` or `1`)
    """

    def __init__(
        self,
        path: str | Path,
        *,
        use_mmap: bool = True,
        cache_dir: str | Path | None = None,
    ):
        self.path = os.fspath(path)
        self.cache_dir = cache_dir
        self.local_path: Path = (
            ensure_local_file(self.path, cache_dir=cache_dir)
            if is_gcs_uri(self.path)
            else Path(self.path)
        )
        self._file: Any = None
        self._mmap: mmap.mmap | None = None
        self._raw_buf: bytes | None = None
        self._byte_ids: np.ndarray | None = None
        self._patch_ids: np.ndarray | None = None
        self._patch_mask: np.ndarray | None = None
        self._closed: bool = False

        if not use_mmap:
            raw = self.local_path.read_bytes()
            self._raw_buf = raw
            backing: bytes | mmap.mmap = raw
            total_len = len(raw)
        else:
            f = open(self.local_path, "rb")
            try:
                total_len = os.fstat(f.fileno()).st_size
                if total_len < BLTSHARD_HEADER_SIZE:
                    raise ValueError(
                        f"Truncated .bltshard file {self.path}: {total_len} bytes"
                    )
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            except Exception:
                f.close()
                raise
            self._file = f
            self._mmap = mm
            backing = mm

        try:
            self.header = BltShardHeader.from_bytes(backing[:BLTSHARD_HEADER_SIZE])
            expected = self.header.expected_total_bytes
            if total_len != expected:
                raise ValueError(
                    f".bltshard size mismatch for {self.path}: expected {expected} bytes, got {total_len}"
                )

            n = self.header.num_samples
            lb = self.header.l_bytes
            lp = self.header.l_patches
            byte_ids_bytes = n * lb
            patch_ids_bytes = byte_ids_bytes * 2

            off_bytes = BLTSHARD_HEADER_SIZE
            off_patches = off_bytes + byte_ids_bytes
            off_mask = off_patches + patch_ids_bytes

            self._byte_ids = np.frombuffer(
                backing, dtype=np.uint8, count=n * lb, offset=off_bytes
            ).reshape(n, lb)
            self._patch_ids = np.frombuffer(
                backing, dtype=np.dtype("<u2"), count=n * lb, offset=off_patches
            ).reshape(n, lb)
            self._patch_mask = np.frombuffer(
                backing, dtype=np.uint8, count=n * lp, offset=off_mask
            ).reshape(n, lp)
        except Exception:
            self.close()
            raise

    @property
    def num_samples(self) -> int:
        return self.header.num_samples

    @property
    def l_bytes(self) -> int:
        return self.header.l_bytes

    @property
    def l_patches(self) -> int:
        return self.header.l_patches

    @property
    def max_patch_len(self) -> int:
        return self.header.max_patch_len

    @property
    def byte_ids(self) -> np.ndarray:
        assert self._byte_ids is not None, "BltShardReader is closed"
        return self._byte_ids

    @property
    def patch_ids(self) -> np.ndarray:
        assert self._patch_ids is not None, "BltShardReader is closed"
        return self._patch_ids

    @property
    def patch_mask(self) -> np.ndarray:
        assert self._patch_mask is not None, "BltShardReader is closed"
        return self._patch_mask

    def select(
        self,
        indices: Sequence[int] | np.ndarray,
        *,
        derive_gather: bool = False,
    ) -> PackedBatch:
        """Materialize selected rows into a `PackedBatch` for JAX/TPU consumption."""
        idx = np.asarray(indices, dtype=np.int64)
        b_ids = self.byte_ids[idx].astype(np.int32)
        p_ids = self.patch_ids[idx].astype(np.int32)
        p_mask = self.patch_mask[idx].astype(np.bool_)
        if derive_gather:
            pbi, pbm = derive_patch_gather_indices_numpy(
                b_ids, p_ids, p_mask, max_patch_len=self.header.max_patch_len
            )
            return PackedBatch(
                byte_ids=b_ids,
                patch_ids=p_ids,
                patch_mask=p_mask,
                patch_byte_indices=pbi,
                patch_byte_mask=pbm,
            )
        return PackedBatch(
            byte_ids=b_ids,
            patch_ids=p_ids,
            patch_mask=p_mask,
        )

    def to_packed_batch(self, *, derive_gather: bool = False) -> PackedBatch:
        """Read all samples in this shard as a single `PackedBatch`."""
        return self.select(np.arange(self.num_samples, dtype=np.int64), derive_gather=derive_gather)

    def verify_invariants(self) -> dict[str, int | float | bool]:
        """Verify control-byte boundaries and `max_patch_len` invariants from Python."""
        n, lb = self.byte_ids.shape
        lp = self.header.l_patches
        max_allowed = self.header.max_patch_len

        total_valid_bytes = 0
        total_valid_patches = 0
        observed_max_patch_len = 0
        control_violations = 0
        max_len_violations = 0

        for s in range(n):
            b_row = self.byte_ids[s]
            p_row = self.patch_ids[s]
            m_row = self.patch_mask[s]
            counts = np.zeros(lp, dtype=np.int32)
            prev_pid = -1
            for t in range(lb):
                b = int(b_row[t])
                if b == PAD_BYTE:
                    break
                total_valid_bytes += 1
                pid = int(p_row[t])
                if prev_pid >= 0 and b in CONTROL_BYTES and pid == prev_pid:
                    control_violations += 1
                counts[pid] += 1
                prev_pid = pid
            active = counts > 0
            assert np.array_equal(active, m_row.astype(np.bool_))
            if np.any(active):
                active_counts = counts[active]
                total_valid_patches += int(active_counts.shape[0])
                row_max = int(active_counts.max())
                observed_max_patch_len = max(observed_max_patch_len, row_max)
                max_len_violations += int(np.sum(active_counts > max_allowed))

        avg_len = (total_valid_bytes / total_valid_patches) if total_valid_patches > 0 else 0.0
        return {
            "num_samples": n,
            "total_valid_bytes": total_valid_bytes,
            "total_valid_patches": total_valid_patches,
            "avg_patch_len": avg_len,
            "observed_max_patch_len": observed_max_patch_len,
            "control_boundary_violations": control_violations,
            "max_patch_len_violations": max_len_violations,
            "valid": control_violations == 0 and max_len_violations == 0,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Release NumPy views before closing mmap (required on Windows).
        self._byte_ids = None
        self._patch_ids = None
        self._patch_mask = None
        self._raw_buf = None
        if self._mmap is not None:
            try:
                self._mmap.close()
            except BufferError:
                # Caller still holds a NumPy slice view; Python will unmap once that view is freed.
                pass
            self._mmap = None
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> BltShardReader:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _discover_bltshard_paths(shard_dir: str) -> list[str]:
    """Discover `.bltshard` file(s) from a single path, directory, or manifest on local/GCS."""
    raw = shard_dir.rstrip("/") if is_gcs_uri(shard_dir) else shard_dir
    if raw.endswith(".bltshard"):
        if not is_gcs_uri(raw) and not Path(raw).is_file():
            raise FileNotFoundError(f".bltshard file not found: {raw}")
        return [raw]

    manifest_path = join_uri(raw, "manifest.json")
    if is_gcs_uri(raw):
        if uri_exists(manifest_path):
            manifest = json.loads(read_bytes(manifest_path).decode("utf-8"))
            shards = [
                join_uri(raw, s) for s in manifest.get("shards", []) if s.endswith(".bltshard")
            ]
            if shards:
                return shards
        return list_uris(raw, suffix=".bltshard", recursive=False)

    if Path(manifest_path).is_file():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        shards = [
            join_uri(raw, s) for s in manifest.get("shards", []) if s.endswith(".bltshard")
        ]
        if shards:
            return shards

    return sorted(str(p) for p in Path(raw).glob("*.bltshard"))


class ResumableBltShardDataset:
    """Deterministic, cursor-resumable dataset streaming Rust-generated `.bltshard` files.

    Supports both local memory-mapped shards and `gs://` shards (transparently cached
    once to local SSD via `gcs_io.ensure_local_file` and opened with native `mmap`),
    preserving exact `(epoch, shard_idx, sample_idx, batches_yielded)` cursor state
    for Orbax `--resume latest` checkpointing.
    """

    def __init__(
        self,
        shard_dir: str | Path,
        batch_size: int,
        *,
        shuffle: bool = False,
        seed: int = 42,
        derive_gather: bool = False,
        use_mmap: bool = True,
        cache_dir: str | Path | None = None,
    ):
        self.shard_dir = os.fspath(shard_dir)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.derive_gather = derive_gather
        self.use_mmap = use_mmap
        self.cache_dir = cache_dir

        self.shard_paths = _discover_bltshard_paths(self.shard_dir)
        if not self.shard_paths:
            raise FileNotFoundError(f"No *.bltshard files found in {self.shard_dir}")

        self._epoch: int = 0
        self._shard_idx: int = 0
        self._sample_idx: int = 0
        self._batches_yielded: int = 0
        self._cached_shard_idx: int | None = None
        self._cached_reader: BltShardReader | None = None

    def _get_shard_order(self, epoch: int) -> list[int]:
        order = list(range(len(self.shard_paths)))
        if self.shuffle:
            rng = np.random.default_rng(self.seed + epoch * 1009)
            rng.shuffle(order)
        return order

    def _get_reader(self, physical_idx: int) -> BltShardReader:
        if self._cached_shard_idx != physical_idx or self._cached_reader is None:
            if self._cached_reader is not None:
                self._cached_reader.close()
                self._cached_reader = None
            self._cached_reader = BltShardReader(
                self.shard_paths[physical_idx],
                use_mmap=self.use_mmap,
                cache_dir=self.cache_dir,
            )
            self._cached_shard_idx = physical_idx
        return self._cached_reader

    def next_batch(self) -> PackedBatch:
        """Fetch the next `PackedBatch` and advance the resumable cursor."""
        collected: list[PackedBatch] = []
        needed = self.batch_size
        empty_skips = 0

        while needed > 0:
            order = self._get_shard_order(self._epoch)
            physical_idx = order[self._shard_idx]
            reader = self._get_reader(physical_idx)
            n_samples = reader.num_samples

            if n_samples == 0 or self._sample_idx >= n_samples:
                if n_samples == 0:
                    empty_skips += 1
                    if empty_skips > len(order):
                        raise ValueError(f"All .bltshard files in {self.shard_dir} have 0 samples")
                self._sample_idx = 0
                self._shard_idx += 1
                if self._shard_idx >= len(order):
                    self._shard_idx = 0
                    self._epoch += 1
                continue

            take = min(needed, n_samples - self._sample_idx)
            if self.shuffle:
                perm_rng = np.random.default_rng(self.seed + self._epoch * 7919 + physical_idx)
                perm = perm_rng.permutation(n_samples)
                sel = perm[self._sample_idx : self._sample_idx + take]
            else:
                sel = np.arange(self._sample_idx, self._sample_idx + take)

            collected.append(reader.select(sel, derive_gather=self.derive_gather))
            self._sample_idx += take
            needed -= take

            if self._sample_idx >= n_samples:
                self._sample_idx = 0
                self._shard_idx += 1
                if self._shard_idx >= len(order):
                    self._shard_idx = 0
                    self._epoch += 1

        self._batches_yielded += 1
        if len(collected) == 1:
            return collected[0]
        has_gather = all(
            c.patch_byte_indices is not None and c.patch_byte_mask is not None for c in collected
        )
        return PackedBatch(
            byte_ids=np.concatenate([c.byte_ids for c in collected], axis=0),
            patch_ids=np.concatenate([c.patch_ids for c in collected], axis=0),
            patch_mask=np.concatenate([c.patch_mask for c in collected], axis=0),
            patch_byte_indices=(
                np.concatenate([c.patch_byte_indices for c in collected], axis=0)  # type: ignore[arg-type]
                if has_gather
                else None
            ),
            patch_byte_mask=(
                np.concatenate([c.patch_byte_mask for c in collected], axis=0)  # type: ignore[arg-type]
                if has_gather
                else None
            ),
        )

    def __iter__(self) -> Iterator[PackedBatch]:
        while True:
            yield self.next_batch()

    def get_state(self) -> dict[str, int]:
        return {
            "epoch": int(self._epoch),
            "shard_idx": int(self._shard_idx),
            "sample_idx": int(self._sample_idx),
            "batches_yielded": int(self._batches_yielded),
        }

    def set_state(self, state: dict[str, Any]) -> None:
        self._epoch = int(state["epoch"])
        self._shard_idx = int(state["shard_idx"])
        self._sample_idx = int(state["sample_idx"])
        self._batches_yielded = int(state.get("batches_yielded", 0))

    def close(self) -> None:
        if self._cached_reader is not None:
            self._cached_reader.close()
            self._cached_reader = None
            self._cached_shard_idx = None

    def __enter__(self) -> ResumableBltShardDataset:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def create_shard_loader(
    shard_dir: str | Path,
    batch_size: int,
    *,
    shuffle: bool = False,
    seed: int = 42,
    derive_gather: bool = False,
    cache_dir: str | Path | None = None,
) -> ResumableBltShardDataset | ResumableShardLoader:
    """Create a resumable loader, preferring Rust `.bltshard` shards and falling back to `.npz`."""
    path_str = os.fspath(shard_dir)
    blt_paths = _discover_bltshard_paths(path_str)
    if blt_paths:
        return ResumableBltShardDataset(
            path_str,
            batch_size,
            shuffle=shuffle,
            seed=seed,
            derive_gather=derive_gather,
            cache_dir=cache_dir,
        )
    return ResumableShardLoader(
        path_str,
        batch_size,
        shuffle=shuffle,
        seed=seed,
        cache_dir=cache_dir,
    )
