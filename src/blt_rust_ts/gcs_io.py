"""Unified local & Google Cloud Storage (`gs://`) URI I/O and local SSD cache helpers.

Provides a single testable layer shared across `data_pipeline.py`, `train.py`,
`repack.py`, and `scripts/gcs_relay.py` so `gs://bucket/prefix` URIs are never
corrupted by `pathlib.Path(...).resolve()` on Windows or POSIX.

Backend discovery order for `gs://` URIs:
  1. `google.cloud.storage` (preinstalled on Google Colab and GCP VMs)
  2. `gcsfs` (installed via the `[tpu]` extra)
If neither library is available when a `gs://` operation is attempted, a clear
`ImportError` is raised explaining how to install one.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterator, Protocol

GCS_SCHEME: str = "gs://"
CACHE_DIR_ENV_VAR: str = "BLT_SHARD_CACHE_DIR"


class GcsBackend(Protocol):
    """Minimal GCS storage backend interface (mockable for offline tests)."""

    def exists(self, bucket: str, blob_path: str) -> bool: ...

    def size(self, bucket: str, blob_path: str) -> int | None: ...

    def list_blobs(
        self, bucket: str, prefix: str, *, recursive: bool = False
    ) -> list[tuple[str, int]]: ...

    def read_bytes(self, bucket: str, blob_path: str) -> bytes: ...

    def write_bytes(self, bucket: str, blob_path: str, data: bytes) -> None: ...

    def download_to_path(self, bucket: str, blob_path: str, local_path: Path) -> None: ...

    def upload_from_path(self, local_path: Path, bucket: str, blob_path: str) -> None: ...


class _GoogleCloudStorageBackend:
    """GCS backend powered by `google.cloud.storage`."""

    def __init__(self, client: Any | None = None) -> None:
        if client is None:
            from google.cloud import storage  # type: ignore[import-untyped]

            client = storage.Client()
        self._client = client

    def exists(self, bucket: str, blob_path: str) -> bool:
        if not blob_path:
            return bool(self._client.bucket(bucket).exists())
        return bool(self._client.bucket(bucket).blob(blob_path).exists())

    def size(self, bucket: str, blob_path: str) -> int | None:
        if not blob_path:
            return None
        blob = self._client.bucket(bucket).get_blob(blob_path)
        if blob is None or blob.size is None:
            return None
        return int(blob.size)

    def list_blobs(
        self, bucket: str, prefix: str, *, recursive: bool = False
    ) -> list[tuple[str, int]]:
        norm_prefix = _normalize_list_prefix(prefix)
        delimiter = None if recursive else "/"
        blobs = self._client.list_blobs(bucket, prefix=norm_prefix, delimiter=delimiter)
        out: list[tuple[str, int]] = []
        for blob in blobs:
            name = str(blob.name)
            if name.endswith("/") or name == norm_prefix:
                continue
            out.append((name, int(blob.size or 0)))
        out.sort(key=lambda item: item[0])
        return out

    def read_bytes(self, bucket: str, blob_path: str) -> bytes:
        return bytes(self._client.bucket(bucket).blob(blob_path).download_as_bytes())

    def write_bytes(self, bucket: str, blob_path: str, data: bytes) -> None:
        self._client.bucket(bucket).blob(blob_path).upload_from_string(data)

    def download_to_path(self, bucket: str, blob_path: str, local_path: Path) -> None:
        self._client.bucket(bucket).blob(blob_path).download_to_filename(str(local_path))

    def upload_from_path(self, local_path: Path, bucket: str, blob_path: str) -> None:
        self._client.bucket(bucket).blob(blob_path).upload_from_filename(str(local_path))


class _GcsFsBackend:
    """GCS backend powered by `gcsfs`."""

    def __init__(self, fs: Any | None = None) -> None:
        if fs is None:
            import gcsfs  # type: ignore[import-untyped]

            fs = gcsfs.GCSFileSystem()
        self._fs = fs

    @staticmethod
    def _full(bucket: str, blob_path: str) -> str:
        return f"{bucket}/{blob_path}" if blob_path else bucket

    @staticmethod
    def _strip_bucket(bucket: str, raw_name: str) -> str:
        cleaned = raw_name[len(GCS_SCHEME) :] if raw_name.startswith(GCS_SCHEME) else raw_name
        cleaned = cleaned.lstrip("/")
        prefix = f"{bucket}/"
        if cleaned.startswith(prefix):
            return cleaned[len(prefix) :]
        return cleaned

    def exists(self, bucket: str, blob_path: str) -> bool:
        return bool(self._fs.exists(self._full(bucket, blob_path)))

    def size(self, bucket: str, blob_path: str) -> int | None:
        if not blob_path:
            return None
        try:
            info = self._fs.info(self._full(bucket, blob_path))
        except FileNotFoundError:
            return None
        if info.get("type") == "directory":
            return None
        raw_size = info.get("size")
        return int(raw_size) if raw_size is not None else None

    def list_blobs(
        self, bucket: str, prefix: str, *, recursive: bool = False
    ) -> list[tuple[str, int]]:
        norm_prefix = _normalize_list_prefix(prefix)
        target = self._full(bucket, norm_prefix.rstrip("/"))
        out: list[tuple[str, int]] = []
        try:
            if recursive:
                entries = self._fs.find(target, detail=True)
                items = list(entries.values()) if isinstance(entries, dict) else list(entries)
            else:
                items = list(self._fs.ls(target, detail=True))
        except FileNotFoundError:
            return []

        for info in items:
            if not isinstance(info, dict):
                name = self._strip_bucket(bucket, str(info))
                if not name or name.endswith("/") or (norm_prefix and not name.startswith(norm_prefix)):
                    continue
                out.append((name, 0))
                continue
            if info.get("type") == "directory":
                continue
            name = self._strip_bucket(bucket, str(info.get("name", "")))
            if not name or name.endswith("/") or name == norm_prefix:
                continue
            if norm_prefix and not name.startswith(norm_prefix):
                continue
            out.append((name, int(info.get("size") or 0)))

        out.sort(key=lambda item: item[0])
        return out

    def read_bytes(self, bucket: str, blob_path: str) -> bytes:
        with self._fs.open(self._full(bucket, blob_path), "rb") as f:
            return bytes(f.read())

    def write_bytes(self, bucket: str, blob_path: str, data: bytes) -> None:
        with self._fs.open(self._full(bucket, blob_path), "wb") as f:
            f.write(data)

    def download_to_path(self, bucket: str, blob_path: str, local_path: Path) -> None:
        with self._fs.open(self._full(bucket, blob_path), "rb") as src, open(local_path, "wb") as dst:
            shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)

    def upload_from_path(self, local_path: Path, bucket: str, blob_path: str) -> None:
        with open(local_path, "rb") as src, self._fs.open(self._full(bucket, blob_path), "wb") as dst:
            shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)


_BACKEND_OVERRIDE: GcsBackend | None = None
_CACHED_BACKEND: GcsBackend | None = None


def set_gcs_backend(backend: GcsBackend | None) -> None:
    """Override the active GCS backend (primarily for offline unit tests)."""
    global _BACKEND_OVERRIDE
    _BACKEND_OVERRIDE = backend


@contextlib.contextmanager
def use_gcs_backend(backend: GcsBackend) -> Iterator[GcsBackend]:
    """Context manager that temporarily installs a custom/mocked GCS backend."""
    global _BACKEND_OVERRIDE
    prev = _BACKEND_OVERRIDE
    _BACKEND_OVERRIDE = backend
    try:
        yield backend
    finally:
        _BACKEND_OVERRIDE = prev


def get_gcs_backend() -> GcsBackend:
    """Return the active GCS backend, preferring `google.cloud.storage` over `gcsfs`."""
    global _CACHED_BACKEND
    if _BACKEND_OVERRIDE is not None:
        return _BACKEND_OVERRIDE
    if _CACHED_BACKEND is not None:
        return _CACHED_BACKEND

    try:
        import google.cloud.storage  # noqa: F401  # type: ignore[import-untyped]

        _CACHED_BACKEND = _GoogleCloudStorageBackend()
        return _CACHED_BACKEND
    except ImportError:
        pass

    try:
        import gcsfs  # noqa: F401  # type: ignore[import-untyped]

        _CACHED_BACKEND = _GcsFsBackend()
        return _CACHED_BACKEND
    except ImportError:
        pass

    raise ImportError(
        "Accessing gs:// URIs requires either 'google-cloud-storage' or 'gcsfs'. "
        "Install one with: pip install google-cloud-storage  # or pip install gcsfs"
    )


def _normalize_list_prefix(prefix: str) -> str:
    cleaned = prefix.strip("/")
    return f"{cleaned}/" if cleaned else ""


def is_gcs_uri(path: str | os.PathLike[str]) -> bool:
    """Return True if `path` is a Google Cloud Storage `gs://` URI."""
    return os.fspath(path).startswith(GCS_SCHEME)


def parse_gcs_uri(uri: str | os.PathLike[str]) -> tuple[str, str]:
    """Split `gs://<bucket>/<blob_path>` into `(bucket, blob_path)`."""
    raw = os.fspath(uri)
    if not raw.startswith(GCS_SCHEME):
        raise ValueError(f"Not a gs:// URI: {raw!r}")
    rest = raw[len(GCS_SCHEME) :]
    if "/" in rest:
        bucket, blob_path = rest.split("/", 1)
        blob_path = blob_path.lstrip("/").rstrip("/")
    else:
        bucket, blob_path = rest, ""
    if not bucket:
        raise ValueError(f"GCS URI is missing a bucket name: {raw!r}")
    return bucket, blob_path


def join_uri(base: str | os.PathLike[str], *parts: str) -> str:
    """Join path segments onto a local path or `gs://` URI without corrupting the scheme."""
    base_str = os.fspath(base)
    if is_gcs_uri(base_str):
        out = base_str.rstrip("/")
        for part in parts:
            cleaned = str(part).replace("\\", "/").strip("/")
            if cleaned:
                out = f"{out}/{cleaned}"
        return out
    return str(Path(base_str).joinpath(*parts))


def uri_basename(uri: str | os.PathLike[str]) -> str:
    """Return the final filename component of a local path or `gs://` URI."""
    raw = os.fspath(uri)
    if is_gcs_uri(raw):
        cleaned = raw.rstrip("/")
        if cleaned == "gs:/" or "/" not in cleaned[len(GCS_SCHEME) :]:
            return ""
        return cleaned.rsplit("/", 1)[-1]
    return Path(raw).name


def uri_exists(uri: str | os.PathLike[str]) -> bool:
    """Check whether a local file/directory or `gs://` blob exists."""
    raw = os.fspath(uri)
    if is_gcs_uri(raw):
        bucket, blob_path = parse_gcs_uri(raw)
        return get_gcs_backend().exists(bucket, blob_path)
    return Path(raw).exists()


def uri_size(uri: str | os.PathLike[str]) -> int | None:
    """Return byte size of a local file or `gs://` blob, or `None` if absent."""
    raw = os.fspath(uri)
    if is_gcs_uri(raw):
        bucket, blob_path = parse_gcs_uri(raw)
        return get_gcs_backend().size(bucket, blob_path)
    p = Path(raw)
    if not p.is_file():
        return None
    return int(p.stat().st_size)


def list_uris_with_sizes(
    prefix: str | os.PathLike[str],
    *,
    suffix: str | None = None,
    recursive: bool = False,
) -> dict[str, int]:
    """List files under a local directory or `gs://` prefix, returning `{uri: size_bytes}`."""
    raw = os.fspath(prefix)
    if is_gcs_uri(raw):
        bucket, blob_prefix = parse_gcs_uri(raw)
        blobs = get_gcs_backend().list_blobs(bucket, blob_prefix, recursive=recursive)
        result: dict[str, int] = {}
        for name, size in blobs:
            if suffix is not None and not name.endswith(suffix):
                continue
            result[f"{GCS_SCHEME}{bucket}/{name}"] = int(size)
        return result

    root = Path(raw)
    if not root.is_dir():
        return {}
    iterator = root.rglob("*") if recursive else root.iterdir()
    files = sorted(p for p in iterator if p.is_file())
    out: dict[str, int] = {}
    for p in files:
        if suffix is not None and not p.name.endswith(suffix):
            continue
        out[str(p)] = int(p.stat().st_size)
    return out


def list_uris(
    prefix: str | os.PathLike[str],
    *,
    suffix: str | None = None,
    recursive: bool = False,
) -> list[str]:
    """List sorted file paths or `gs://` URIs under `prefix`."""
    return sorted(list_uris_with_sizes(prefix, suffix=suffix, recursive=recursive).keys())


def read_bytes(uri: str | os.PathLike[str]) -> bytes:
    """Read raw bytes from a local file or `gs://` URI."""
    raw = os.fspath(uri)
    if is_gcs_uri(raw):
        bucket, blob_path = parse_gcs_uri(raw)
        return get_gcs_backend().read_bytes(bucket, blob_path)
    return Path(raw).read_bytes()


def write_bytes(uri: str | os.PathLike[str], data: bytes) -> str:
    """Write raw bytes to a local file (atomically) or `gs://` URI."""
    raw = os.fspath(uri)
    if is_gcs_uri(raw):
        bucket, blob_path = parse_gcs_uri(raw)
        get_gcs_backend().write_bytes(bucket, blob_path, data)
        return raw

    dst = Path(raw)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_name(f"{dst.name}.tmp")
    try:
        tmp_path.write_bytes(data)
        os.replace(tmp_path, dst)
    except Exception:
        with contextlib.suppress(OSError):
            if tmp_path.exists():
                tmp_path.unlink()
        raise
    return str(dst)


def default_shard_cache_dir() -> Path:
    """Return the default local SSD cache directory for downloaded `gs://` files."""
    env_val = os.environ.get(CACHE_DIR_ENV_VAR, "").strip()
    if env_val:
        return Path(env_val)
    return Path(tempfile.gettempdir()) / "blt_shard_cache"


def cache_path_for_uri(uri: str | os.PathLike[str], *, cache_dir: str | Path | None = None) -> Path:
    """Map `gs://<bucket>/<blob_path>` to a collision-free local cache file path."""
    bucket, blob_path = parse_gcs_uri(uri)
    if not blob_path:
        raise ValueError(f"Cannot cache a bucket root URI without a blob path: {uri!r}")
    root = Path(cache_dir) if cache_dir is not None else default_shard_cache_dir()
    parts = [seg for seg in blob_path.split("/") if seg and seg not in (".", "..")]
    if not parts:
        raise ValueError(f"Invalid GCS blob path for caching: {uri!r}")
    return root.joinpath(bucket, *parts)


def download_file(gcs_uri: str | os.PathLike[str], local_path: str | Path) -> Path:
    """Download a `gs://` object to `local_path` via atomic `<name>.tmp` -> `os.replace`."""
    bucket, blob_path = parse_gcs_uri(gcs_uri)
    if not blob_path:
        raise ValueError(f"Cannot download bucket root URI: {gcs_uri!r}")

    dst = Path(local_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_name(f"{dst.name}.tmp")
    try:
        get_gcs_backend().download_to_path(bucket, blob_path, tmp_path)
        os.replace(tmp_path, dst)
    except Exception:
        with contextlib.suppress(OSError):
            if tmp_path.exists():
                tmp_path.unlink()
        raise
    return dst


def upload_file(
    local_path: str | Path,
    gcs_uri: str | os.PathLike[str],
    *,
    overwrite: bool = True,
) -> bool:
    """Upload a local file to `gs://`, returning True if uploaded or False if skipped."""
    src = Path(local_path)
    if not src.is_file():
        raise FileNotFoundError(f"Local file not found for upload: {src}")
    bucket, blob_path = parse_gcs_uri(gcs_uri)
    if not blob_path:
        raise ValueError(f"Cannot upload to bucket root URI without a blob path: {gcs_uri!r}")

    if not overwrite:
        remote_sz = get_gcs_backend().size(bucket, blob_path)
        if remote_sz is not None and remote_sz == src.stat().st_size:
            return False

    get_gcs_backend().upload_from_path(src, bucket, blob_path)
    return True


def ensure_local_file(
    uri: str | os.PathLike[str],
    *,
    cache_dir: str | Path | None = None,
    force_refresh: bool = False,
) -> Path:
    """Return a local `Path` for `uri`, downloading once to local SSD cache if `gs://`."""
    raw = os.fspath(uri)
    if not is_gcs_uri(raw):
        return Path(raw)

    dst = cache_path_for_uri(raw, cache_dir=cache_dir)
    if not force_refresh and dst.is_file() and dst.stat().st_size > 0:
        return dst
    return download_file(raw, dst)
