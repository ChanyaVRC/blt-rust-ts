#!/usr/bin/env python3
"""Reproducible Phase 0 real-corpus collector and `.bltshard` packer for BLT-RustTS.

Clones MIT / Apache-2.0 Rust & TypeScript OSS repositories (shallow `--depth 1`,
reusing existing clones under `--data-root/raw_repos`), builds the Rust `blt-rust-ts`
release binary (with `CARGO_TARGET_DIR=F:/cache/blt-rust-ts/cargo-target` by default), packs
deterministic repo-level `train/` and `val/` multi-shard `.bltshard` files, and
runs full `blt-rust-ts inspect` invariant verification.

Examples:
    # Build ~100 MiB balanced Rust/TS starter dataset under F:/source/blt-rust-ts/data/phase0
    python scripts/build_phase0_shards.py --target-mb 100

    # Scale up toward 300 MiB or 3 GiB using custom repo catalog
    python scripts/build_phase0_shards.py --target-mb 300 --repos-config my_repos.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_ROOT = Path("F:/source/blt-rust-ts/data")
DEFAULT_CARGO_TARGET_DIR = Path("F:/cache/blt-rust-ts/cargo-target")

IGNORED_DIRS = frozenset(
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
RUST_EXTS = frozenset({".rs"})
TS_EXTS = frozenset({".ts", ".tsx", ".mts", ".cts"})


@dataclasses.dataclass(frozen=True)
class RepoSpec:
    """Definition of a public permissive-license OSS repository."""

    name: str
    url: str
    language: str  # "rust" or "typescript"
    license: str
    subdir: str | None = None


# Curated permissive (MIT / Apache-2.0) Rust & TypeScript repositories.
# Ordered from fast starter repositories to larger scale-up repositories.
DEFAULT_REPO_CATALOG: tuple[RepoSpec, ...] = (
    # --- Rust (MIT / Apache-2.0) ---
    RepoSpec("serde", "https://github.com/serde-rs/serde.git", "rust", "MIT OR Apache-2.0"),
    RepoSpec("ripgrep", "https://github.com/BurntSushi/ripgrep.git", "rust", "MIT OR Unlicense"),
    RepoSpec("tokio", "https://github.com/tokio-rs/tokio.git", "rust", "MIT"),
    RepoSpec("clap", "https://github.com/clap-rs/clap.git", "rust", "MIT OR Apache-2.0"),
    RepoSpec("axum", "https://github.com/tokio-rs/axum.git", "rust", "MIT"),
    RepoSpec("syn", "https://github.com/dtolnay/syn.git", "rust", "MIT OR Apache-2.0"),
    RepoSpec("hyper", "https://github.com/hyperium/hyper.git", "rust", "MIT"),
    RepoSpec("rayon", "https://github.com/rayon-rs/rayon.git", "rust", "MIT OR Apache-2.0"),
    RepoSpec("ratatui", "https://github.com/ratatui/ratatui.git", "rust", "MIT"),
    RepoSpec("cargo", "https://github.com/rust-lang/cargo.git", "rust", "MIT OR Apache-2.0"),
    RepoSpec("alacritty", "https://github.com/alacritty/alacritty.git", "rust", "Apache-2.0"),
    RepoSpec("bat", "https://github.com/sharkdp/bat.git", "rust", "MIT OR Apache-2.0"),
    RepoSpec("oxc", "https://github.com/oxc-project/oxc.git", "rust", "MIT"),
    RepoSpec("ruff", "https://github.com/astral-sh/ruff.git", "rust", "MIT"),
    RepoSpec("nushell", "https://github.com/nushell/nushell.git", "rust", "MIT"),
    RepoSpec("biome", "https://github.com/biomejs/biome.git", "rust", "MIT OR Apache-2.0"),
    # --- TypeScript (MIT / Apache-2.0) ---
    RepoSpec("hono", "https://github.com/honojs/hono.git", "typescript", "MIT"),
    RepoSpec("zod", "https://github.com/colinhacks/zod.git", "typescript", "MIT"),
    RepoSpec("vitest", "https://github.com/vitest-dev/vitest.git", "typescript", "MIT"),
    RepoSpec("vite", "https://github.com/vitejs/vite.git", "typescript", "MIT"),
    RepoSpec("trpc", "https://github.com/trpc/trpc.git", "typescript", "MIT"),
    RepoSpec("vuejs-core", "https://github.com/vuejs/core.git", "typescript", "MIT"),
    RepoSpec("tanstack-query", "https://github.com/TanStack/query.git", "typescript", "MIT"),
    RepoSpec("tanstack-router", "https://github.com/TanStack/router.git", "typescript", "MIT"),
    RepoSpec("nestjs", "https://github.com/nestjs/nest.git", "typescript", "MIT"),
    RepoSpec(
        "drizzle-orm",
        "https://github.com/drizzle-team/drizzle-orm.git",
        "typescript",
        "Apache-2.0",
    ),
    RepoSpec("effect", "https://github.com/Effect-TS/effect.git", "typescript", "MIT"),
    RepoSpec("solid", "https://github.com/solidjs/solid.git", "typescript", "MIT"),
    RepoSpec("angular", "https://github.com/angular/angular.git", "typescript", "MIT"),
    RepoSpec(
        "typescript",
        "https://github.com/microsoft/TypeScript.git",
        "typescript",
        "Apache-2.0",
        subdir="src",
    ),
)


def load_repo_catalog(config_path: Path | None) -> list[RepoSpec]:
    """Load repository catalog from JSON/YAML config or return the default curated list."""
    if config_path is None:
        return list(DEFAULT_REPO_CATALOG)
    raw_text = config_path.read_text(encoding="utf-8")
    if config_path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        data = yaml.safe_load(raw_text)
    else:
        data = json.loads(raw_text)

    entries = data["repos"] if isinstance(data, dict) and "repos" in data else data
    if not isinstance(entries, list):
        raise ValueError(f"Expected a list of repo objects in {config_path}")

    catalog: list[RepoSpec] = []
    for item in entries:
        lang = str(item["language"]).strip().lower()
        if lang not in {"rust", "typescript"}:
            raise ValueError(f"Unsupported language {lang!r} for repo {item.get('name')}")
        catalog.append(
            RepoSpec(
                name=str(item["name"]),
                url=str(item["url"]),
                language=lang,
                license=str(item.get("license", "UNKNOWN")),
                subdir=item.get("subdir"),
            )
        )
    return catalog


def measure_eligible_bytes(
    root: Path,
    *,
    min_bytes: int = 32,
    max_bytes: int = 512 * 1024,
) -> tuple[int, int]:
    """Return approximate `(rust_bytes, ts_bytes)` eligible for `blt-packer` under `root`."""
    rust_bytes = 0
    ts_bytes = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in IGNORED_DIRS]
        for fname in filenames:
            ext = os.path.splitext(fname)[1].lower()
            is_rs = fname == "Cargo.toml" or ext in RUST_EXTS
            is_ts = fname in {"tsconfig.json", "package.json"} or ext in TS_EXTS
            if not (is_rs or is_ts):
                continue
            fpath = os.path.join(dirpath, fname)
            try:
                size = os.path.getsize(fpath)
            except OSError:
                continue
            if size < min_bytes or size > max_bytes:
                continue
            if is_rs:
                rust_bytes += size
            else:
                ts_bytes += size
    return rust_bytes, ts_bytes


def ensure_repo_cloned(
    spec: RepoSpec,
    raw_repos_dir: Path,
    *,
    skip_clone: bool,
    clone_timeout: int,
) -> Path | None:
    """Clone `spec` shallowly into `raw_repos_dir/<name>` if missing; return target input path."""
    repo_dir = raw_repos_dir / spec.name
    if repo_dir.is_dir() and any(repo_dir.iterdir()):
        print(f"[clone] Reusing existing {spec.name} ({repo_dir})", flush=True)
    else:
        if skip_clone:
            return None
        raw_repos_dir.mkdir(parents=True, exist_ok=True)
        if repo_dir.exists():
            shutil.rmtree(repo_dir, ignore_errors=True)
        print(
            f"[clone] Cloning {spec.name} ({spec.language}, {spec.license}) <- {spec.url}",
            flush=True,
        )
        t0 = time.perf_counter()
        try:
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    "--single-branch",
                    "--no-tags",
                    spec.url,
                    str(repo_dir),
                ],
                check=True,
                timeout=clone_timeout,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            dt = time.perf_counter() - t0
            print(f"[clone] Cloned {spec.name} in {dt:.1f}s", flush=True)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            print(f"[clone] WARN: failed to clone {spec.name}: {exc}", flush=True)
            shutil.rmtree(repo_dir, ignore_errors=True)
            return None

    target = repo_dir / spec.subdir if spec.subdir else repo_dir
    if not target.is_dir():
        print(f"[clone] WARN: subdir {target} not found for {spec.name}", flush=True)
        return None
    return target


def collect_balanced_repos(
    catalog: list[RepoSpec],
    raw_repos_dir: Path,
    *,
    target_mb: float,
    rust_share: float,
    min_repos_per_lang: int,
    skip_clone: bool,
    clone_timeout: int,
) -> list[tuple[RepoSpec, Path]]:
    """Clone/select repositories to reach `target_mb` with a balanced Rust/TS ratio."""
    target_bytes = int(target_mb * 1024 * 1024)
    target_rust_bytes = int(target_bytes * rust_share)
    target_ts_bytes = target_bytes - target_rust_bytes

    selected: list[tuple[RepoSpec, Path]] = []
    for lang, lang_target in (("rust", target_rust_bytes), ("typescript", target_ts_bytes)):
        acc_bytes = 0
        lang_count = 0
        lang_specs = [r for r in catalog if r.language == lang]
        for spec in lang_specs:
            if acc_bytes >= lang_target and lang_count >= min_repos_per_lang:
                break
            path = ensure_repo_cloned(
                spec,
                raw_repos_dir,
                skip_clone=skip_clone,
                clone_timeout=clone_timeout,
            )
            if path is None:
                continue
            rs_b, ts_b = measure_eligible_bytes(path)
            contrib = rs_b if lang == "rust" else ts_b
            if contrib == 0:
                print(f"[collect] Skipping {spec.name}: 0 eligible {lang} bytes", flush=True)
                continue
            selected.append((spec, path))
            acc_bytes += contrib
            lang_count += 1
            print(
                f"[collect] +{spec.name:16s} ({lang:10s}): "
                f"{contrib / (1024 * 1024):6.2f} MiB (running {lang}: "
                f"{acc_bytes / (1024 * 1024):6.2f} / {lang_target / (1024 * 1024):6.2f} MiB)",
                flush=True,
            )
    return selected


def build_release_binary(cargo_target_dir: Path, *, skip_build: bool) -> Path:
    """Build `blt-rust-ts` in release mode using `CARGO_TARGET_DIR` and return its path."""
    exe_name = "blt-rust-ts.exe" if os.name == "nt" else "blt-rust-ts"
    binary = cargo_target_dir / "release" / exe_name
    if skip_build and binary.is_file():
        print(f"[build] Reusing release binary {binary}", flush=True)
        return binary

    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(cargo_target_dir)
    manifest = REPO_ROOT / "rust" / "Cargo.toml"
    print(
        f"[build] Building release blt-rust-ts (CARGO_TARGET_DIR={cargo_target_dir})...",
        flush=True,
    )
    t0 = time.perf_counter()
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--manifest-path",
            str(manifest),
            "--bin",
            "blt-rust-ts",
        ],
        check=True,
        env=env,
        cwd=str(REPO_ROOT),
    )
    if not binary.is_file():
        raise FileNotFoundError(f"Expected release binary not found at {binary}")
    print(f"[build] Built {binary} in {time.perf_counter() - t0:.1f}s", flush=True)
    return binary


def run_pack_and_inspect(
    binary: Path,
    selected: list[tuple[RepoSpec, Path]],
    output_dir: Path,
    *,
    max_samples_per_shard: int,
    val_ratio: float,
    l_bytes: int,
    l_patches: int,
    max_patch_len: int,
    fim_ratio: float,
    seed: int,
) -> dict[str, Any]:
    """Run `blt-rust-ts pack --output-dir` and verify output via `blt-rust-ts inspect --json`."""
    if not selected:
        raise RuntimeError("No repositories were selected for packing.")

    cmd = [str(binary), "pack"]
    for _, path in selected:
        cmd.extend(["--input", str(path)])
    cmd.extend(
        [
            "--output-dir",
            str(output_dir),
            "--max-samples-per-shard",
            str(max_samples_per_shard),
            "--val-ratio",
            str(val_ratio),
            "--l-bytes",
            str(l_bytes),
            "--l-patches",
            str(l_patches),
            "--max-patch-len",
            str(max_patch_len),
            "--fim-ratio",
            str(fim_ratio),
            "--seed",
            str(seed),
        ]
    )

    print(f"[pack] Packing {len(selected)} repos into {output_dir}...", flush=True)
    t0 = time.perf_counter()
    pack_proc = subprocess.run(cmd, check=True, text=True, capture_output=True)
    pack_elapsed_s = max(time.perf_counter() - t0, 1e-6)
    if pack_proc.stdout.strip():
        print(f"[pack] {pack_proc.stdout.strip()}", flush=True)

    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_mb = manifest["total_raw_bytes"] / (1024 * 1024)
    pack_mb_per_s = raw_mb / pack_elapsed_s

    print(f"[inspect] Verifying all shards under {output_dir}...", flush=True)
    inspect_proc = subprocess.run(
        [str(binary), "inspect", str(output_dir), "--json"],
        check=True,
        text=True,
        capture_output=True,
    )
    inspection = json.loads(inspect_proc.stdout)

    if not inspection["valid"]:
        raise RuntimeError(f"Shard directory inspection failed: {inspection}")
    if inspection["control_boundary_violations"] != 0:
        raise RuntimeError(
            f"Control boundary violations != 0: {inspection['control_boundary_violations']}"
        )
    if inspection["observed_max_patch_len"] > max_patch_len:
        raise RuntimeError(
            f"Observed max_patch_len {inspection['observed_max_patch_len']} > {max_patch_len}"
        )

    summary = {
        "output_dir": str(output_dir),
        "repos": [
            {
                "name": spec.name,
                "url": spec.url,
                "language": spec.language,
                "license": spec.license,
            }
            for spec, _ in selected
        ],
        "total_files": manifest["total_files"],
        "rust_files": manifest["rust_files"],
        "ts_files": manifest["ts_files"],
        "total_raw_bytes": manifest["total_raw_bytes"],
        "total_raw_mb": round(raw_mb, 3),
        "rust_ratio": round(manifest["rust_ratio"], 4),
        "ts_ratio": round(manifest["ts_ratio"], 4),
        "total_shards": manifest["total_shards"],
        "train_shards": manifest["train"]["num_shards"],
        "val_shards": manifest["val"]["num_shards"] if manifest.get("val") else 0,
        "total_samples": manifest["total_samples"],
        "train_samples": manifest["train"]["num_samples"],
        "val_samples": manifest["val"]["num_samples"] if manifest.get("val") else 0,
        "avg_patch_len": round(inspection["avg_patch_len"], 4),
        "observed_min_patch_len": inspection["observed_min_patch_len"],
        "observed_max_patch_len": inspection["observed_max_patch_len"],
        "control_boundary_violations": inspection["control_boundary_violations"],
        "max_patch_len_violations": inspection["max_patch_len_violations"],
        "mask_consistency_violations": inspection["mask_consistency_violations"],
        "shape_mismatch_violations": inspection["shape_mismatch_violations"],
        "pack_elapsed_s": round(pack_elapsed_s, 3),
        "pack_mb_per_s": round(pack_mb_per_s, 2),
        "valid": inspection["valid"],
    }
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect Rust/TypeScript OSS repos and pack Phase 0 `.bltshard` shards."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help=f"External data root on F: drive (default: {DEFAULT_DATA_ROOT}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for packed shards (default: <data-root>/phase0).",
    )
    parser.add_argument(
        "--cargo-target-dir",
        type=Path,
        default=Path(os.environ.get("CARGO_TARGET_DIR", str(DEFAULT_CARGO_TARGET_DIR))),
        help=f"Cargo target dir (default: {DEFAULT_CARGO_TARGET_DIR}).",
    )
    parser.add_argument(
        "--repos-config",
        type=Path,
        default=None,
        help="Optional JSON or YAML file defining custom repositories to clone and pack.",
    )
    parser.add_argument(
        "--target-mb",
        type=float,
        default=100.0,
        help="Target eligible raw source size in MiB (50-300 starter, up to 3000 production).",
    )
    parser.add_argument(
        "--rust-share",
        type=float,
        default=0.5,
        help="Target Rust share of raw source bytes in (0, 1) (default: 0.5).",
    )
    parser.add_argument(
        "--min-repos-per-lang",
        type=int,
        default=2,
        help="Minimum repositories per language before stopping on --target-mb.",
    )
    parser.add_argument(
        "--max-samples-per-shard",
        type=int,
        default=512,
        help="Maximum packed samples per .bltshard file (default: 512).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Deterministic repo-level validation split ratio in [0.0, 1.0) (default: 0.1).",
    )
    parser.add_argument("--l-bytes", type=int, default=16_384, help="Fixed L_bytes (default: 16384).")
    parser.add_argument(
        "--l-patches", type=int, default=3_072, help="Fixed L_patches (default: 3072)."
    )
    parser.add_argument(
        "--max-patch-len", type=int, default=16, help="Max bytes per patch (default: 16)."
    )
    parser.add_argument("--fim-ratio", type=float, default=0.2, help="FIM ratio (default: 0.2).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42).")
    parser.add_argument(
        "--clone-timeout",
        type=int,
        default=120,
        help="Per-repo git clone timeout in seconds (default: 120).",
    )
    parser.add_argument(
        "--skip-clone",
        action="store_true",
        help="Do not invoke git clone; only reuse repositories already present in raw_repos/.",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Reuse existing release blt-rust-ts binary if already built.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not (0.0 < args.rust_share < 1.0):
        raise ValueError(f"--rust-share must be in (0, 1), got {args.rust_share}")
    if args.target_mb <= 0.0:
        raise ValueError(f"--target-mb must be positive, got {args.target_mb}")

    raw_repos_dir = args.data_root / "raw_repos"
    output_dir = args.output_dir or (args.data_root / "phase0")

    catalog = load_repo_catalog(args.repos_config)
    selected = collect_balanced_repos(
        catalog,
        raw_repos_dir,
        target_mb=args.target_mb,
        rust_share=args.rust_share,
        min_repos_per_lang=args.min_repos_per_lang,
        skip_clone=args.skip_clone,
        clone_timeout=args.clone_timeout,
    )
    binary = build_release_binary(args.cargo_target_dir, skip_build=args.skip_build)
    summary = run_pack_and_inspect(
        binary,
        selected,
        output_dir,
        max_samples_per_shard=args.max_samples_per_shard,
        val_ratio=args.val_ratio,
        l_bytes=args.l_bytes,
        l_patches=args.l_patches,
        max_patch_len=args.max_patch_len,
        fim_ratio=args.fim_ratio,
        seed=args.seed,
    )

    print("\n=== Phase 0 Build Summary ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
