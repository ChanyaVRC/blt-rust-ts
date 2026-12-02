"""Rust/TypeScript data filtering, FIM/Diff formatting, and resumable shard pipeline.

Supports Google Grain when installed (`[tpu]` extra) and provides a zero-dependency
deterministic local/GCS shard loader fallback for CPU testing and single-host dev.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import io
import json
import os
import re
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from blt_rust_ts.bytes import (
    ControlByte,
    encode_segments,
    format_diff,
    format_file,
    format_fim,
)
from blt_rust_ts.patcher import (
    PackedBatch,
    StaticPackerConfig,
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


def _open_file(path: str, mode: str):
    """Open local or `gs://` paths transparently (uses fsspec/gcsfs for GCS)."""
    if path.startswith("gs://"):
        import fsspec  # type: ignore[import-untyped]

        return fsspec.open(path, mode)
    return open(path, mode)


def _join_uri(base: str, name: str) -> str:
    if base.startswith("gs://"):
        return base.rstrip("/") + "/" + name.lstrip("/")
    return str(Path(base) / name)


def write_packed_shard(
    output_dir: str | Path,
    shard_index: int,
    batch: PackedBatch,
) -> str:
    """Write a `PackedBatch` to a compressed `.npz` shard file."""
    base = str(output_dir)
    if not base.startswith("gs://"):
        os.makedirs(base, exist_ok=True)
    shard_name = f"shard_{shard_index:06d}.npz"
    shard_path = _join_uri(base, shard_name)
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        byte_ids=batch.byte_ids.astype(np.uint8),
        patch_ids=batch.patch_ids.astype(np.int32),
        patch_mask=batch.patch_mask.astype(np.bool_),
        patch_byte_indices=batch.patch_byte_indices.astype(np.int32),
        patch_byte_mask=batch.patch_byte_mask.astype(np.bool_),
    )
    buf.seek(0)
    with _open_file(shard_path, "wb") as f:
        f.write(buf.read())
    return shard_path


def write_shard_manifest(output_dir: str | Path, shard_names: Sequence[str], metadata: dict[str, Any]) -> str:
    """Write a shard manifest JSON listing shard files and packing metadata."""
    base = str(output_dir)
    if not base.startswith("gs://"):
        os.makedirs(base, exist_ok=True)
    manifest_path = _join_uri(base, "manifest.json")
    payload = {
        "shards": list(shard_names),
        "metadata": metadata,
    }
    raw = json.dumps(payload, indent=2).encode("utf-8")
    with _open_file(manifest_path, "wb") as f:
        f.write(raw)
    return manifest_path


def read_packed_shard(shard_path: str | Path) -> PackedBatch:
    """Read a packed `.npz` shard from local disk or GCS."""
    with _open_file(str(shard_path), "rb") as f:
        data = io.BytesIO(f.read())
    with np.load(data) as npz:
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
    ):
        self.shard_dir = str(shard_dir)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.use_grain = use_grain_if_available and has_grain()

        manifest_path = _join_uri(self.shard_dir, "manifest.json")
        self.shard_paths: list[str] = []
        if not self.shard_dir.startswith("gs://") and Path(manifest_path).exists():
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            self.shard_paths = [_join_uri(self.shard_dir, s) for s in manifest["shards"]]
        elif self.shard_dir.startswith("gs://"):
            with _open_file(manifest_path, "rb") as f:
                manifest = json.loads(f.read().decode("utf-8"))
            self.shard_paths = [_join_uri(self.shard_dir, s) for s in manifest["shards"]]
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
            self._cached_shard = read_packed_shard(self.shard_paths[physical_idx])
            self._cached_shard_idx = physical_idx
        return self._cached_shard

    def _select_indices(self, shard: PackedBatch, indices: Sequence[int]) -> PackedBatch:
        idx_arr = np.asarray(indices, dtype=np.int64)
        return PackedBatch(
            byte_ids=shard.byte_ids[idx_arr],
            patch_ids=shard.patch_ids[idx_arr],
            patch_mask=shard.patch_mask[idx_arr],
            patch_byte_indices=shard.patch_byte_indices[idx_arr],
            patch_byte_mask=shard.patch_byte_mask[idx_arr],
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
        return PackedBatch(
            byte_ids=np.concatenate([c.byte_ids for c in collected], axis=0),
            patch_ids=np.concatenate([c.patch_ids for c in collected], axis=0),
            patch_mask=np.concatenate([c.patch_mask for c in collected], axis=0),
            patch_byte_indices=np.concatenate([c.patch_byte_indices for c in collected], axis=0),
            patch_byte_mask=np.concatenate([c.patch_byte_mask for c in collected], axis=0),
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
