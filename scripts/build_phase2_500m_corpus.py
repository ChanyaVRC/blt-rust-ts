#!/usr/bin/env python3
"""Build the Phase 2 500M pretraining corpus (1.5-3.0 GB raw bytes, zero-leak).

Collects permissive-license (MIT / Apache-2.0 / BSD / Unlicense) Rust & TypeScript
OSS repositories, extracts cross-file `<|file|>` sequences, FIM sequences, real Git
commit Hunk Diffs (`format="hunk"` + standard diff), and technical Markdown docs
(EN + JA), performs strict quality filtering, two-level deduplication, and zero-leak
auditing against Phase 0/1 val repos (`serde`, `tanstack-query`), new unseen val
repos, and all 16 Phase 2 Held-out Eval clusters/symbols.

Outputs static `.bltshard` v1 files (`seq_len=4096, max_patches=1024, max_patch_len=16`
by default, ~54.5 MiB per 4096-sample shard) into:
  - `<output_dir>/shards_raw/train/`
  - `<output_dir>/shards_raw/val/`
  - `<output_dir>/shards_raw/val_compat/`
plus `corpus_manifest.json` and `leak_check_report.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from blt_rust_ts.bytes import (  # noqa: E402
    PAD_BYTE,
    ControlByte,
    encode_segments,
    format_diff,
    format_file,
)
from blt_rust_ts.data_pipeline import (  # noqa: E402
    SourceFile,
    make_fim_sample,
    order_repo_files,
)
from blt_rust_ts.repack import (  # noqa: E402
    _count_control_violations,
    repack_sequence_from_entropies,
    write_bltshard,
)
from blt_rust_ts.repair.dataset import (  # noqa: E402
    _extract_symbols,
    _norm_code_hash,
)
from blt_rust_ts.repair.hunk import (  # noqa: E402
    apply_hunk_patch,
    extract_minimal_hunk_patch,
    format_numbered_source,
)
from blt_rust_ts.repair.rust_corpus import RUST_EVAL_CLUSTERS  # noqa: E402
from blt_rust_ts.repair.ts_corpus import TS_EVAL_CLUSTERS  # noqa: E402

DEFAULT_DATA_ROOT = Path("F:/source/blt-rust-ts/data/phase2_500m")
EXISTING_RAW_REPOS = Path("F:/source/blt-rust-ts/data/raw_repos")

IGNORED_DIRS = frozenset(
    {
        ".git",
        ".github",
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
        "fixtures",
        "testdata",
        "__snapshots__",
        "snapshots",
        "generated",
        "third_party",
        "third-party",
        "out",
        ".cache",
        "bower_components",
    }
)

IGNORED_FILENAMES = frozenset(
    {
        "Cargo.lock",
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "bun.lockb",
        "CHANGELOG.md",
        "CHANGES.md",
        "HISTORY.md",
        "LICENSE",
        "LICENSE.md",
        "LICENSE-MIT",
        "LICENSE-APACHE",
        "CODE_OF_CONDUCT.md",
        "SECURITY.md",
    }
)

RUST_EXTS = frozenset({".rs"})
TS_EXTS = frozenset({".ts", ".tsx", ".mts", ".cts"})
DOC_EXTS = frozenset({".md", ".mdx"})

_DELIM_LUT = np.zeros(256, dtype=np.bool_)
for _ch in " \t\n\r()[]{}.,;:+-*/=<>!&|^~\"'`":
    _DELIM_LUT[ord(_ch)] = True


@dataclasses.dataclass(frozen=True)
class CorpusRepoSpec:
    name: str
    url: str
    role: str  # "train_rust", "train_ts", "train_docs", "val_rust", "val_ts", "val_compat_rust", "val_compat_ts"
    license: str
    subdir: str | None = None
    git_depth: int = 1
    extract_diffs: bool = False
    diff_max_commits: int = 80


# Strict permissive OSS catalog (MIT / Apache-2.0 / BSD / Unlicense).
# `serde` and `tanstack-query` are strictly reserved for `val_compat`.
# `tantivy`, `sqlx`, `ratatui`, `svelte`, `astro`, `solid` are strictly reserved for `val`.
CORPUS_CATALOG: tuple[CorpusRepoSpec, ...] = (
    # --- val_compat (exact Phase 0/1 unseen comparison repos) ---
    CorpusRepoSpec("serde", "https://github.com/serde-rs/serde.git", "val_compat_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("tanstack-query", "https://github.com/TanStack/query.git", "val_compat_ts", "MIT"),
    # --- val (broader unseen Rust + TS validation repos) ---
    CorpusRepoSpec("tantivy", "https://github.com/quickwit-oss/tantivy.git", "val_rust", "MIT"),
    CorpusRepoSpec("sqlx", "https://github.com/launchbadge/sqlx.git", "val_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("ratatui", "https://github.com/ratatui/ratatui.git", "val_rust", "MIT"),
    CorpusRepoSpec("svelte", "https://github.com/sveltejs/svelte.git", "val_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("astro", "https://github.com/withastro/astro.git", "val_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("solid", "https://github.com/solidjs/solid.git", "val_ts", "MIT", subdir="packages"),
    # --- train_rust (existing + large high-quality Rust OSS) ---
    CorpusRepoSpec("tokio", "https://github.com/tokio-rs/tokio.git", "train_rust", "MIT", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("axum", "https://github.com/tokio-rs/axum.git", "train_rust", "MIT", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("clap", "https://github.com/clap-rs/clap.git", "train_rust", "MIT OR Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("ripgrep", "https://github.com/BurntSushi/ripgrep.git", "train_rust", "MIT OR Unlicense", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("syn", "https://github.com/dtolnay/syn.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("hyper", "https://github.com/hyperium/hyper.git", "train_rust", "MIT"),
    CorpusRepoSpec("rayon", "https://github.com/rayon-rs/rayon.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("cargo", "https://github.com/rust-lang/cargo.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("alacritty", "https://github.com/alacritty/alacritty.git", "train_rust", "Apache-2.0"),
    CorpusRepoSpec("bat", "https://github.com/sharkdp/bat.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("oxc", "https://github.com/oxc-project/oxc.git", "train_rust", "MIT", git_depth=600, extract_diffs=True, diff_max_commits=580),
    CorpusRepoSpec("ruff", "https://github.com/astral-sh/ruff.git", "train_rust", "MIT", git_depth=600, extract_diffs=True, diff_max_commits=580),
    CorpusRepoSpec("uv", "https://github.com/astral-sh/uv.git", "train_rust", "MIT OR Apache-2.0", git_depth=600, extract_diffs=True, diff_max_commits=580),
    CorpusRepoSpec("biome", "https://github.com/biomejs/biome.git", "train_rust", "MIT OR Apache-2.0", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("nushell", "https://github.com/nushell/nushell.git", "train_rust", "MIT", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("deno", "https://github.com/denoland/deno.git", "train_rust", "MIT", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("polars", "https://github.com/pola-rs/polars.git", "train_rust", "MIT", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("datafusion", "https://github.com/apache/datafusion.git", "train_rust", "Apache-2.0", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("arrow-rs", "https://github.com/apache/arrow-rs.git", "train_rust", "Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("rust-analyzer", "https://github.com/rust-lang/rust-analyzer.git", "train_rust", "MIT OR Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("swc", "https://github.com/swc-project/swc.git", "train_rust", "Apache-2.0"),
    CorpusRepoSpec("bevy", "https://github.com/bevyengine/bevy.git", "train_rust", "MIT OR Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("wgpu", "https://github.com/gfx-rs/wgpu.git", "train_rust", "MIT OR Apache-2.0", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("wasmtime", "https://github.com/bytecodealliance/wasmtime.git", "train_rust", "Apache-2.0"),
    CorpusRepoSpec("reth", "https://github.com/paradigmxyz/reth.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("tikv", "https://github.com/tikv/tikv.git", "train_rust", "Apache-2.0"),
    CorpusRepoSpec("meilisearch", "https://github.com/meilisearch/meilisearch.git", "train_rust", "MIT", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("rust-clippy", "https://github.com/rust-lang/rust-clippy.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("foundry", "https://github.com/foundry-rs/foundry.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("rolldown", "https://github.com/rolldown/rolldown.git", "train_rust", "MIT", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("qdrant", "https://github.com/qdrant/qdrant.git", "train_rust", "Apache-2.0"),
    CorpusRepoSpec("risingwave", "https://github.com/risingwavelabs/risingwave.git", "train_rust", "Apache-2.0"),
    CorpusRepoSpec("greptimedb", "https://github.com/GreptimeTeam/greptimedb.git", "train_rust", "Apache-2.0"),
    CorpusRepoSpec("lance", "https://github.com/lancedb/lance.git", "train_rust", "Apache-2.0"),
    CorpusRepoSpec("diesel", "https://github.com/diesel-rs/diesel.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("rustls", "https://github.com/rustls/rustls.git", "train_rust", "Apache-2.0 OR ISC OR MIT"),
    CorpusRepoSpec("tonic", "https://github.com/hyperium/tonic.git", "train_rust", "MIT"),
    CorpusRepoSpec("tower", "https://github.com/tower-rs/tower.git", "train_rust", "MIT"),
    CorpusRepoSpec("turborepo", "https://github.com/vercel/turborepo.git", "train_rust", "MIT"),
    CorpusRepoSpec("velox-rs-delta", "https://github.com/delta-io/delta-rs.git", "train_rust", "Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("duckdb-vortex", "https://github.com/vortex-data/vortex.git", "train_rust", "Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("pingora", "https://github.com/cloudflare/pingora.git", "train_rust", "Apache-2.0", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("iced", "https://github.com/iced-rs/iced.git", "train_rust", "MIT", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("sea-orm", "https://github.com/SeaQL/sea-orm.git", "train_rust", "MIT OR Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    # --- train_ts (existing + large strict TypeScript OSS) ---
    CorpusRepoSpec("hono", "https://github.com/honojs/hono.git", "train_ts", "MIT", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("zod", "https://github.com/colinhacks/zod.git", "train_ts", "MIT", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("vite", "https://github.com/vitejs/vite.git", "train_ts", "MIT", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("vitest", "https://github.com/vitest-dev/vitest.git", "train_ts", "MIT", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("trpc", "https://github.com/trpc/trpc.git", "train_ts", "MIT", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("vuejs-core", "https://github.com/vuejs/core.git", "train_ts", "MIT", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("tanstack-router", "https://github.com/TanStack/router.git", "train_ts", "MIT"),
    CorpusRepoSpec("vscode", "https://github.com/microsoft/vscode.git", "train_ts", "MIT", subdir="src", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("typescript", "https://github.com/microsoft/TypeScript.git", "train_ts", "Apache-2.0", subdir="src", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("next.js", "https://github.com/vercel/next.js.git", "train_ts", "MIT", subdir="packages", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("angular", "https://github.com/angular/angular.git", "train_ts", "MIT", subdir="packages", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("effect", "https://github.com/Effect-TS/effect.git", "train_ts", "MIT", subdir="packages", git_depth=600, extract_diffs=True, diff_max_commits=580),
    CorpusRepoSpec("babylonjs", "https://github.com/BabylonJS/Babylon.js.git", "train_ts", "Apache-2.0", subdir="packages/dev"),
    CorpusRepoSpec("playwright", "https://github.com/microsoft/playwright.git", "train_ts", "Apache-2.0", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("drizzle-orm", "https://github.com/drizzle-team/drizzle-orm.git", "train_ts", "Apache-2.0", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("prisma", "https://github.com/prisma/prisma.git", "train_ts", "Apache-2.0", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("storybook", "https://github.com/storybookjs/storybook.git", "train_ts", "MIT", subdir="code"),
    CorpusRepoSpec("ant-design", "https://github.com/ant-design/ant-design.git", "train_ts", "MIT", subdir="components"),
    CorpusRepoSpec("mui", "https://github.com/mui/material-ui.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("ai-sdk", "https://github.com/vercel/ai.git", "train_ts", "Apache-2.0", subdir="packages", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("typeorm", "https://github.com/typeorm/typeorm.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("nestjs", "https://github.com/nestjs/nest.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("nuxt", "https://github.com/nuxt/nuxt.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("react-router", "https://github.com/remix-run/react-router.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("ts-morph", "https://github.com/dsherret/ts-morph.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("rxjs", "https://github.com/ReactiveX/rxjs.git", "train_ts", "Apache-2.0", subdir="packages"),
    CorpusRepoSpec("excalidraw", "https://github.com/excalidraw/excalidraw.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("rollup", "https://github.com/rollup/rollup.git", "train_ts", "MIT", subdir="src", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("lexical", "https://github.com/facebook/lexical.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("pixijs", "https://github.com/pixijs/pixijs.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("payload", "https://github.com/payloadcms/payload.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("backstage", "https://github.com/backstage/backstage.git", "train_ts", "Apache-2.0", subdir="packages"),
    CorpusRepoSpec("fluentui", "https://github.com/microsoft/fluentui.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("nx", "https://github.com/nrwl/nx.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("echarts", "https://github.com/apache/echarts.git", "train_ts", "Apache-2.0", subdir="src", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("angular-components", "https://github.com/angular/components.git", "train_ts", "MIT", subdir="src", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("medusa", "https://github.com/medusajs/medusa.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("rushstack", "https://github.com/microsoft/rushstack.git", "train_ts", "MIT", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("docusaurus", "https://github.com/facebook/docusaurus.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("kysely", "https://github.com/kysely-org/kysely.git", "train_ts", "MIT", subdir="src", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("valibot", "https://github.com/fabian-hiller/valibot.git", "train_ts", "MIT", subdir="library", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("recharts", "https://github.com/recharts/recharts.git", "train_ts", "MIT", subdir="src", git_depth=400, extract_diffs=True, diff_max_commits=380),
    # --- train_docs (official Rust/TS technical documentation, EN + JA) ---
    CorpusRepoSpec("rust-book", "https://github.com/rust-lang/book.git", "train_docs", "MIT OR Apache-2.0"),
    CorpusRepoSpec("rust-reference", "https://github.com/rust-lang/reference.git", "train_docs", "MIT OR Apache-2.0"),
    CorpusRepoSpec("rust-rfcs", "https://github.com/rust-lang/rfcs.git", "train_docs", "MIT OR Apache-2.0"),
    CorpusRepoSpec("rust-book-ja", "https://github.com/rust-lang-ja/book-ja.git", "train_docs", "MIT OR Apache-2.0"),
    CorpusRepoSpec("rustc-dev-guide", "https://github.com/rust-lang/rustc-dev-guide.git", "train_docs", "MIT OR Apache-2.0"),
    CorpusRepoSpec("rust-nomicon", "https://github.com/rust-lang/nomicon.git", "train_docs", "MIT OR Apache-2.0"),
    CorpusRepoSpec("rust-by-example", "https://github.com/rust-lang/rust-by-example.git", "train_docs", "MIT OR Apache-2.0"),
    CorpusRepoSpec("astro-docs", "https://github.com/withastro/docs.git", "train_docs", "MIT", subdir="src/content/docs"),
    CorpusRepoSpec("vuejs-docs", "https://github.com/vuejs/docs.git", "train_docs", "MIT", subdir="src"),
    CorpusRepoSpec("tokio-website", "https://github.com/tokio-rs/website.git", "train_docs", "MIT", subdir="content"),
    CorpusRepoSpec(
        "ts-website",
        "https://github.com/microsoft/TypeScript-Website.git",
        "train_docs",
        "MIT",
        subdir="packages/documentation/copy",
    ),
)

FORBIDDEN_TRAIN_REPOS: frozenset[str] = frozenset(
    r.name for r in CORPUS_CATALOG if r.role.startswith("val")
)


def heuristic_entropies_fast(arr_u8: np.ndarray) -> np.ndarray:
    """Vectorized NumPy equivalent of `heuristic_byte_entropies` (100x faster)."""
    n = arr_u8.shape[0]
    ent = np.full(n, 0.5, dtype=np.float32)
    if n <= 1:
        if n == 1:
            ent[0] = 0.0
        return ent
    ent[0] = 0.0
    cur = arr_u8[1:]
    prev = arr_u8[:-1]
    cur_delim = _DELIM_LUT[cur]
    prev_delim = _DELIM_LUT[prev]

    # Priority matches patcher.heuristic_byte_entropies:
    # 1. PAD_BYTE -> 0.0
    # 2. cur_delim & ~prev_delim -> 2.0
    # 3. prev_delim & ~cur_delim -> 2.2
    # 4. cur == '\n' -> 2.5
    vals = np.full(n - 1, 0.5, dtype=np.float32)
    vals = np.where(cur == ord("\n"), 2.5, vals)
    vals = np.where(prev_delim & (~cur_delim), 2.2, vals)
    vals = np.where(cur_delim & (~prev_delim), 2.0, vals)
    vals = np.where(cur == PAD_BYTE, 0.0, vals)
    ent[1:] = vals
    return ent


def get_repo_head_sha(repo_dir: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=15,
        )
        return out.strip()
    except Exception:
        return "unknown"


def ensure_repo_cloned(
    spec: CorpusRepoSpec,
    repos_dir: Path,
    *,
    existing_raw_repos: Path,
    clone_timeout: int = 240,
) -> tuple[CorpusRepoSpec, Path | None, str]:
    """Clone or reuse a repo, upgrading shallow depth if `extract_diffs=True`."""
    dest = repos_dir / spec.name
    reused_existing = existing_raw_repos / spec.name

    # Reuse from F:/source/blt-rust-ts/data/raw_repos if it exists AND we don't need deeper history
    if not dest.is_dir() and reused_existing.is_dir() and not spec.extract_diffs:
        return spec, reused_existing, get_repo_head_sha(reused_existing)

    if dest.is_dir() and (dest / ".git").exists():
        return spec, dest, get_repo_head_sha(dest)

    repos_dir.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)

    depth = max(1, int(spec.git_depth))
    t0 = time.perf_counter()
    try:
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                str(depth),
                "--single-branch",
                "--no-tags",
                spec.url,
                str(dest),
            ],
            check=True,
            timeout=clone_timeout,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        sha = get_repo_head_sha(dest)
        print(
            f"[clone] OK {spec.name:18s} ({spec.role:15s}, depth={depth:3d}) "
            f"sha={sha[:10]} in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
        return spec, dest, sha
    except Exception as exc:
        print(f"[clone] WARN {spec.name}: {exc}", flush=True)
        shutil.rmtree(dest, ignore_errors=True)
        # Fallback to existing raw_repos if available
        if reused_existing.is_dir():
            return spec, reused_existing, get_repo_head_sha(reused_existing)
        return spec, None, "failed"


def build_eval_leak_guards() -> dict[str, Any]:
    """Extract all Phase 2 Held-out Eval cluster IDs, paths, hashes, and exported symbols."""
    all_eval = [*RUST_EVAL_CLUSTERS, *TS_EVAL_CLUSTERS]
    cluster_ids = sorted({c.cluster_id for c in all_eval})
    eval_paths = {c.file_path.replace("\\", "/") for c in all_eval}
    eval_symbols: set[str] = set()
    eval_hashes: set[str] = set()
    for c in all_eval:
        eval_symbols.update(_extract_symbols(c.clean_code))
        eval_hashes.add(_norm_code_hash(c.clean_code))
        for m in c.mutations:
            mutated = c.clean_code
            for src, dst in m.replacements:
                if src and src in mutated:
                    mutated = mutated.replace(src, dst, 1)
            eval_hashes.add(_norm_code_hash(mutated))
    return {
        "cluster_ids": cluster_ids,
        "paths": eval_paths,
        "symbols": eval_symbols,
        "hashes": eval_hashes,
    }


def _passes_text_quality(
    text: str,
    *,
    min_bytes: int,
    max_bytes: int,
    max_line_len: int,
    max_avg_line_len: float,
) -> bool:
    if "\x00" in text:
        return False
    raw = text.encode("utf-8", errors="strict")
    if len(raw) < min_bytes or len(raw) > max_bytes:
        return False
    lines = text.splitlines()
    if len(lines) < 3:
        return False
    longest = max(len(ln) for ln in lines)
    if longest > max_line_len:
        return False
    avg_len = sum(len(ln) for ln in lines) / len(lines)
    if avg_len > max_avg_line_len:
        return False
    # Reject files that look mostly like numeric/hex data tables
    alnum = sum(1 for ch in text[:2048] if ch.isalnum())
    if alnum < min(20, len(text[:2048]) // 8):
        return False
    return True


def _is_generated_or_minified(filename: str, head_text: str) -> bool:
    low_name = filename.lower()
    if filename in IGNORED_FILENAMES:
        return True
    if any(
        low_name.endswith(suf)
        for suf in (".min.ts", ".min.js", ".bundle.ts", ".snap", ".pb.rs", ".generated.ts", ".generated.rs")
    ):
        return True
    head_low = head_text[:512].lower()
    if "@generated" in head_low or "do not edit" in head_low or "auto-generated" in head_low:
        return True
    if low_name.endswith(".d.ts") and "generated" in head_low:
        return True
    return False


def collect_repo_files(
    spec: CorpusRepoSpec,
    repo_dir: Path,
    *,
    include_docs: bool = True,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str]]]:
    """Return `(code_files, doc_files)` where code_files is `[(lang, rel_path, content)]`."""
    scan_root = (repo_dir / spec.subdir) if spec.subdir else repo_dir
    if not scan_root.is_dir():
        scan_root = repo_dir

    code_files: list[tuple[str, str, str]] = []
    doc_files: list[tuple[str, str]] = []

    want_rust = spec.role in ("train_rust", "val_rust", "val_compat_rust")
    want_ts = spec.role in ("train_ts", "val_ts", "val_compat_ts")
    docs_only = spec.role == "train_docs"

    for dirpath, dirnames, filenames in os.walk(scan_root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS and not d.startswith("."))
        for fname in sorted(filenames):
            if fname in IGNORED_FILENAMES:
                continue
            ext = os.path.splitext(fname)[1].lower()
            is_rs = (fname == "Cargo.toml") or (ext in RUST_EXTS)
            is_ts = (fname in ("tsconfig.json", "package.json")) or (ext in TS_EXTS)
            is_doc = ext in DOC_EXTS

            if docs_only and not is_doc:
                continue
            if not docs_only:
                if is_rs and not want_rust:
                    continue
                if is_ts and not want_ts:
                    continue
                if is_doc and not include_docs:
                    continue
                if not (is_rs or is_ts or is_doc):
                    continue

            fpath = Path(dirpath) / fname
            try:
                sz = fpath.stat().st_size
            except OSError:
                continue
            if is_doc:
                if sz < 256 or sz > 128 * 1024:
                    continue
            else:
                if sz < 64 or sz > 256 * 1024:
                    continue

            try:
                text = fpath.read_text(encoding="utf-8", errors="strict")
            except (OSError, UnicodeDecodeError):
                continue

            if _is_generated_or_minified(fname, text):
                continue

            rel_path = f"{spec.name}/{fpath.relative_to(repo_dir).as_posix()}"
            if is_doc:
                if _passes_text_quality(
                    text, min_bytes=256, max_bytes=128 * 1024, max_line_len=600, max_avg_line_len=180.0
                ):
                    doc_files.append((rel_path, text))
            else:
                if _passes_text_quality(
                    text, min_bytes=64, max_bytes=256 * 1024, max_line_len=400, max_avg_line_len=140.0
                ):
                    lang = "rust" if is_rs else "typescript"
                    code_files.append((lang, rel_path, text))

    return code_files, doc_files


def extract_git_hunk_diffs(
    spec: CorpusRepoSpec,
    repo_dir: Path,
    *,
    forbidden_symbols: set[str],
    forbidden_hashes: set[str],
    eval_paths: set[str],
    max_seq_bytes: int = 3900,
    seed: int = 42,
) -> tuple[list[bytes], dict[str, int]]:
    """Fast single-pass `git log -p -U10` extractor producing verified Hunk + standard Diffs."""
    if not spec.extract_diffs or not (repo_dir / ".git").exists():
        return [], {"commits_scanned": 0, "hunk_samples": 0, "full_diff_samples": 0}

    rng = np.random.default_rng(
        seed + int(hashlib.sha256(spec.name.encode()).hexdigest()[:8], 16) % 100000
    )
    commit_marker = "===BLT_COMMIT==="
    try:
        proc = subprocess.run(
            [
                "git",
                "-C",
                str(repo_dir),
                "log",
                f"-n{spec.diff_max_commits}",
                "--no-merges",
                "--diff-filter=M",
                "-p",
                "-U10",
                "--no-color",
                f"--format={commit_marker}%H\x1f%s",
                "--",
                "*.rs",
                "*.ts",
                "*.tsx",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=90,
        )
        raw_out = proc.stdout.decode("utf-8", errors="replace")
    except Exception:
        return [], {"commits_scanned": 0, "hunk_samples": 0, "full_diff_samples": 0}

    samples: list[bytes] = []
    commits_scanned = 0
    hunk_count = 0
    full_diff_count = 0
    local_seen: set[str] = set()

    cur_subject = ""
    cur_file = ""
    old_lines: list[str] = []
    new_lines: list[str] = []
    in_hunk = False
    commit_files_seen = 0

    def _flush_hunk() -> None:
        nonlocal hunk_count, full_diff_count
        if not cur_file or not old_lines or not new_lines:
            return
        if old_lines == new_lines:
            return
        if cur_file in eval_paths:
            return
        if any(seg in IGNORED_DIRS for seg in cur_file.split("/")):
            return
        if _is_generated_or_minified(os.path.basename(cur_file), ""):
            return

        old_win = "\n".join(old_lines) + "\n"
        new_win = "\n".join(new_lines) + "\n"
        if not _passes_text_quality(
            old_win, min_bytes=120, max_bytes=2300, max_line_len=400, max_avg_line_len=140.0
        ):
            return
        if not _passes_text_quality(
            new_win, min_bytes=120, max_bytes=2300, max_line_len=400, max_avg_line_len=140.0
        ):
            return
        if (_extract_symbols(old_win) | _extract_symbols(new_win)) & forbidden_symbols:
            return
        h_old = _norm_code_hash(old_win)
        h_new = _norm_code_hash(new_win)
        if h_old in forbidden_hashes or h_new in forbidden_hashes:
            return
        pair_hash = hashlib.sha256(f"{h_old}:{h_new}".encode()).hexdigest()
        if pair_hash in local_seen:
            return
        local_seen.add(pair_hash)

        lang = "rust" if cur_file.endswith(".rs") else "typescript"
        diag = f"[git:{lang}] {cur_subject}\n"
        logical_path = f"{spec.name}/{cur_file}"

        use_hunk = float(rng.random()) < 0.82
        if use_hunk:
            try:
                patch = extract_minimal_hunk_patch(old_win, new_win)
                res = apply_hunk_patch(old_win, patch)
                if not res.ok or res.patched_code != new_win:
                    return
            except Exception:
                return
            numbered = format_numbered_source(old_win)
            encoded = encode_segments(
                [
                    ControlByte.BOS,
                    ControlByte.FILE,
                    f"{logical_path}\n",
                    ControlByte.DIAG,
                    diag,
                    ControlByte.DIFF_OLD,
                    numbered,
                    ControlByte.DIFF_NEW,
                    patch,
                    ControlByte.EOS,
                ]
            )
            if len(encoded) <= max_seq_bytes:
                samples.append(encoded)
                hunk_count += 1
        else:
            encoded = format_diff(
                old_win,
                new_win,
                file_path=logical_path,
                diag=diag,
                add_bos_eos=True,
            )
            if len(encoded) <= max_seq_bytes:
                samples.append(encoded)
                full_diff_count += 1

    for line in raw_out.splitlines():
        if line.startswith(commit_marker):
            if in_hunk:
                _flush_hunk()
            in_hunk = False
            old_lines.clear()
            new_lines.clear()
            cur_file = ""
            commit_files_seen = 0
            commits_scanned += 1
            payload = line[len(commit_marker) :]
            cur_subject = payload.split("\x1f", 1)[1].strip()[:160] if "\x1f" in payload else ""
            continue
        if line.startswith("diff --git "):
            if in_hunk:
                _flush_hunk()
            in_hunk = False
            old_lines.clear()
            new_lines.clear()
            cur_file = ""
            commit_files_seen += 1
            continue
        if line.startswith("+++ b/"):
            if commit_files_seen <= 8:
                cur_file = line[6:].strip()
            else:
                cur_file = ""
            continue
        if line.startswith("@@ "):
            if in_hunk:
                _flush_hunk()
            old_lines.clear()
            new_lines.clear()
            in_hunk = bool(cur_file)
            continue
        if not in_hunk:
            continue
        if line.startswith(" "):
            text = line[1:]
            old_lines.append(text)
            new_lines.append(text)
        elif line.startswith("-"):
            old_lines.append(line[1:])
        elif line.startswith("+"):
            new_lines.append(line[1:])
        elif line.startswith("\\ No newline"):
            continue
        else:
            _flush_hunk()
            in_hunk = False
            old_lines.clear()
            new_lines.clear()

    if in_hunk:
        _flush_hunk()

    return samples, {
        "commits_scanned": commits_scanned,
        "hunk_samples": hunk_count,
        "full_diff_samples": full_diff_count,
    }


def _chunk_stream_into_sequences(
    blobs: Sequence[bytes],
    seq_len: int,
    *,
    seen_chunk_hashes: set[str],
    dedup_chunks: bool = True,
) -> tuple[list[bytes], int, int]:
    """Pack variable-length byte blobs cleanly into `<= seq_len` rows with chunk-level dedup."""
    rows: list[bytes] = []
    buf = bytearray()
    chunks_before = 0
    chunks_dropped = 0

    def _flush(data: bytes) -> None:
        nonlocal chunks_before, chunks_dropped
        if len(data) < 64:
            return
        chunks_before += 1
        if dedup_chunks:
            h = hashlib.sha256(data).hexdigest()
            if h in seen_chunk_hashes:
                chunks_dropped += 1
                return
            seen_chunk_hashes.add(h)
        rows.append(data)

    for blob in blobs:
        if not blob:
            continue
        if len(blob) > seq_len:
            if buf:
                _flush(bytes(buf))
                buf.clear()
            # Slice oversized files into seq_len windows preserving leading <|bos|><|file|>
            pos = 0
            n = len(blob)
            while pos < n:
                chunk = blob[pos : pos + seq_len]
                _flush(chunk)
                pos += seq_len
            continue

        if len(buf) + len(blob) > seq_len:
            _flush(bytes(buf))
            buf.clear()
        buf.extend(blob)

    if buf:
        _flush(bytes(buf))
    return rows, chunks_before, chunks_dropped


def _build_code_and_fim_blobs(
    files: Sequence[tuple[str, str]],
    *,
    fim_ratio: float,
    rng: np.random.Generator,
) -> tuple[list[bytes], list[bytes], int, int]:
    """Build cross-file `<|file|>` concat blobs and FIM blobs from `(path, content)` list."""
    ordered = order_repo_files([SourceFile(p, c) for p, c in files])
    std_blobs: list[bytes] = []
    fim_blobs: list[bytes] = []
    std_bytes = 0
    fim_bytes = 0

    for sf in ordered:
        if fim_ratio > 0.0 and len(sf.content) >= 160 and float(rng.random()) < fim_ratio:
            b = make_fim_sample(sf.content, rng, file_path=sf.path, min_middle_chars=16, max_middle_ratio=0.35)
            fim_blobs.append(b)
            fim_bytes += len(b)
        else:
            b = encode_segments([ControlByte.BOS, format_file(sf.path, sf.content), ControlByte.EOS])
            std_blobs.append(b)
            std_bytes += len(b)
    return std_blobs, fim_blobs, std_bytes, fim_bytes


def _pack_single_shard_worker(
    args: tuple[str, list[bytes], int, int, int, float, float],
) -> dict[str, Any]:
    """Worker process: pack a chunk of raw byte sequences into one `.bltshard` file."""
    shard_path_str, rows, seq_len, max_patches, max_patch_len, tau, delta_tau = args
    n = len(rows)
    byte_arr = np.full((n, seq_len), PAD_BYTE, dtype=np.uint8)
    patch_arr = np.zeros((n, seq_len), dtype=np.dtype("<u2"))
    mask_arr = np.zeros((n, max_patches), dtype=np.uint8)

    total_valid_bytes = 0
    total_patches = 0
    obs_max_len = 0
    truncated = 0
    ctrl_violations = 0

    for i, raw in enumerate(rows):
        copy_n = min(len(raw), seq_len)
        u8 = np.full(seq_len, PAD_BYTE, dtype=np.uint8)
        u8[:copy_n] = np.frombuffer(raw[:copy_n], dtype=np.uint8)
        ent = np.zeros(seq_len, dtype=np.float32)
        ent[:copy_n] = heuristic_entropies_fast(u8[:copy_n])

        b_out, p_out, m_out, valid_n, num_p, max_p, is_trunc = repack_sequence_from_entropies(
            u8,
            ent,
            max_patches=max_patches,
            max_patch_len=max_patch_len,
            tau=tau,
            delta_tau=delta_tau,
        )
        byte_arr[i] = b_out
        patch_arr[i] = p_out
        mask_arr[i] = m_out
        total_valid_bytes += valid_n
        total_patches += num_p
        if max_p > obs_max_len:
            obs_max_len = max_p
        if is_trunc:
            truncated += 1
        ctrl_violations += _count_control_violations(b_out, p_out, valid_n)

    out_path = write_bltshard(
        shard_path_str,
        byte_arr,
        patch_arr,
        mask_arr,
        max_patch_len=max_patch_len,
    )
    return {
        "filename": out_path.name,
        "num_samples": n,
        "file_size_bytes": int(out_path.stat().st_size),
        "total_valid_bytes": total_valid_bytes,
        "total_valid_patches": total_patches,
        "observed_max_patch_len": obs_max_len,
        "truncated_seqs": truncated,
        "control_boundary_violations": ctrl_violations,
    }


def write_split_bltshards(
    split_dir: Path,
    rows: list[bytes],
    *,
    seq_len: int,
    max_patches: int,
    max_patch_len: int,
    samples_per_shard: int,
    tau: float,
    delta_tau: float,
    seed: int,
    shuffle: bool,
    workers: int,
) -> dict[str, Any]:
    """Shuffle (optional) and write a split's `.bltshard` files + `manifest.json` in parallel."""
    split_dir.mkdir(parents=True, exist_ok=True)
    for stale in split_dir.glob("shard_*.bltshard"):
        stale.unlink()

    if shuffle:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(rows))
        ordered_rows = [rows[int(i)] for i in perm]
    else:
        ordered_rows = list(rows)

    tasks: list[tuple[str, list[bytes], int, int, int, float, float]] = []
    for shard_idx, start in enumerate(range(0, len(ordered_rows), samples_per_shard)):
        chunk = ordered_rows[start : start + samples_per_shard]
        shard_path = split_dir / f"shard_{shard_idx:05d}.bltshard"
        tasks.append((str(shard_path), chunk, seq_len, max_patches, max_patch_len, tau, delta_tau))

    details: list[dict[str, Any]] = []
    if workers > 1 and len(tasks) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            details = list(pool.map(_pack_single_shard_worker, tasks))
    else:
        details = [_pack_single_shard_worker(t) for t in tasks]

    details.sort(key=lambda d: d["filename"])
    tot_samples = sum(d["num_samples"] for d in details)
    tot_bytes = sum(d["total_valid_bytes"] for d in details)
    tot_patches = sum(d["total_valid_patches"] for d in details)
    tot_trunc = sum(d["truncated_seqs"] for d in details)
    tot_ctrl_viol = sum(d["control_boundary_violations"] for d in details)
    obs_max = max((d["observed_max_patch_len"] for d in details), default=0)

    if tot_ctrl_viol != 0:
        raise RuntimeError(f"Control boundary violation detected in {split_dir}: {tot_ctrl_viol}")
    if obs_max > max_patch_len:
        raise RuntimeError(f"Max patch len exceeded in {split_dir}: {obs_max} > {max_patch_len}")

    manifest = {
        "shards": [d["filename"] for d in details],
        "metadata": {
            "num_shards": len(details),
            "num_samples": tot_samples,
            "seq_len": seq_len,
            "max_patches": max_patches,
            "max_patch_len": max_patch_len,
            "total_valid_bytes": tot_bytes,
            "total_valid_patches": tot_patches,
            "mean_patch_len": round(tot_bytes / max(tot_patches, 1), 4),
            "observed_max_patch_len": obs_max,
            "truncated_seq_ratio": round(tot_trunc / max(tot_samples, 1), 6),
            "control_boundary_violations": tot_ctrl_viol,
            "total_shard_disk_bytes": sum(d["file_size_bytes"] for d in details),
        },
        "shard_details": details,
    }
    (split_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build 500M zero-leak Rust+TS+FIM+HunkDiff+Docs corpus.")
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--existing-raw-repos", type=Path, default=EXISTING_RAW_REPOS)
    p.add_argument("--target-rust-mb", type=float, default=740.0)
    p.add_argument("--target-ts-mb", type=float, default=740.0)
    p.add_argument("--target-diff-mb", type=float, default=240.0)
    p.add_argument("--target-docs-mb", type=float, default=160.0)
    p.add_argument("--fim-ratio", type=float, default=0.23, help="FIM share of code+docs -> ~20% overall.")
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--max-patches", type=int, default=1024)
    p.add_argument("--max-patch-len", type=int, default=16)
    p.add_argument("--samples-per-shard", type=int, default=4096, help="4096 * 13.3KB ~= 54.5 MB/shard.")
    p.add_argument("--tau", type=float, default=2.6)
    p.add_argument("--delta-tau", type=float, default=1.5)
    p.add_argument("--clone-workers", type=int, default=8)
    p.add_argument("--pack-workers", type=int, default=8)
    p.add_argument("--clone-timeout", type=int, default=240)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    t_all = time.perf_counter()
    args = parse_args(argv)
    data_root: Path = args.data_root
    repos_dir = data_root / "raw_repos_500m"
    shards_raw_dir = data_root / "shards_raw"
    data_root.mkdir(parents=True, exist_ok=True)

    eval_guards = build_eval_leak_guards()
    print(
        f"[init] Loaded {len(eval_guards['cluster_ids'])} Phase 2 Eval clusters, "
        f"{len(eval_guards['symbols'])} guarded symbols, "
        f"{len(FORBIDDEN_TRAIN_REPOS)} held-out val/val_compat repos.",
        flush=True,
    )

    # 1. Parallel clone all repos in catalog
    print(f"[stage 1] Cloning/reusing {len(CORPUS_CATALOG)} permissive OSS repos...", flush=True)
    cloned: dict[str, tuple[CorpusRepoSpec, Path, str]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.clone_workers)) as pool:
        futs = [
            pool.submit(
                ensure_repo_cloned,
                spec,
                repos_dir,
                existing_raw_repos=args.existing_raw_repos,
                clone_timeout=args.clone_timeout,
            )
            for spec in CORPUS_CATALOG
        ]
        for fut in concurrent.futures.as_completed(futs):
            spec, path, sha = fut.result()
            if path is not None and path.is_dir():
                cloned[spec.name] = (spec, path, sha)
    print(f"[stage 1] Ready repos: {len(cloned)} / {len(CORPUS_CATALOG)}", flush=True)

    # 2. Collect val_compat & val FIRST so every single val file hash is strictly blocked from train
    val_compat_files: list[tuple[str, str]] = []
    val_compat_hashes: set[str] = set()
    val_files: list[tuple[str, str]] = []
    val_hashes: set[str] = set()
    repo_manifest_entries: list[dict[str, Any]] = []

    for spec in CORPUS_CATALOG:
        if spec.name not in cloned:
            continue
        if not spec.role.startswith("val"):
            continue
        _, rpath, sha = cloned[spec.name]
        code_f, _ = collect_repo_files(spec, rpath, include_docs=False)
        kept_bytes = 0
        kept_files = 0
        seen_local: set[str] = set()
        for _, rel, text in code_f:
            h = _norm_code_hash(text)
            if h in seen_local:
                continue
            seen_local.add(h)
            kept_files += 1
            kept_bytes += len(text.encode("utf-8"))
            if spec.role.startswith("val_compat"):
                val_compat_files.append((rel, text))
                val_compat_hashes.add(h)
            else:
                val_files.append((rel, text))
                val_hashes.add(h)
        repo_manifest_entries.append(
            {
                "name": spec.name,
                "url": spec.url,
                "role": spec.role,
                "license": spec.license,
                "commit_sha": sha,
                "files_kept": kept_files,
                "raw_bytes": kept_bytes,
            }
        )
    print(
        f"[stage 2] Held-out val_compat: {len(val_compat_files)} files ({sum(len(t.encode()) for _, t in val_compat_files)/1e6:.2f} MB) | "
        f"val: {len(val_files)} files ({sum(len(t.encode()) for _, t in val_files)/1e6:.2f} MB)",
        flush=True,
    )

    # 3. Collect Train Rust, Train TS, Train Docs with strict zero-leak & file-level dedup
    forbidden_hashes: set[str] = set(eval_guards["hashes"]) | val_compat_hashes | val_hashes
    forbidden_symbols: set[str] = set(eval_guards["symbols"])
    eval_paths: set[str] = set(eval_guards["paths"])

    seen_train_hashes: set[str] = set()
    train_rust_files: list[tuple[str, str]] = []
    train_ts_files: list[tuple[str, str]] = []
    train_doc_files: list[tuple[str, str]] = []

    target_rust_b = int(args.target_rust_mb * 1024 * 1024)
    target_ts_b = int(args.target_ts_mb * 1024 * 1024)
    target_diff_b = int(args.target_diff_mb * 1024 * 1024)
    target_docs_b = int(args.target_docs_mb * 1024 * 1024)

    acc_rust_b = 0
    acc_ts_b = 0
    acc_docs_b = 0
    files_before_dedup = 0
    files_dropped_dedup = 0
    files_dropped_leak = 0
    train_repos_used: set[str] = set()

    for spec in CORPUS_CATALOG:
        if spec.name not in cloned or not spec.role.startswith("train"):
            continue
        if spec.name in FORBIDDEN_TRAIN_REPOS:
            raise RuntimeError(f"Forbidden repo entered train loop: {spec.name}")

        _, rpath, sha = cloned[spec.name]
        need_code = (
            (spec.role == "train_rust" and acc_rust_b < target_rust_b)
            or (spec.role == "train_ts" and acc_ts_b < target_ts_b)
        )
        need_docs = acc_docs_b < target_docs_b
        if not need_code and not need_docs:
            continue

        code_f, doc_f = collect_repo_files(spec, rpath, include_docs=need_docs)
        repo_code_b = 0
        repo_docs_b = 0
        repo_kept = 0

        if need_code:
            for lang, rel, text in code_f:
                if lang == "rust" and acc_rust_b >= target_rust_b:
                    continue
                if lang == "typescript" and acc_ts_b >= target_ts_b:
                    continue
                files_before_dedup += 1
                if rel in eval_paths or _extract_symbols(text) & forbidden_symbols:
                    files_dropped_leak += 1
                    continue
                h = _norm_code_hash(text)
                if h in forbidden_hashes:
                    files_dropped_leak += 1
                    continue
                if h in seen_train_hashes:
                    files_dropped_dedup += 1
                    continue
                seen_train_hashes.add(h)
                b_len = len(text.encode("utf-8"))
                if lang == "rust":
                    train_rust_files.append((rel, text))
                    acc_rust_b += b_len
                else:
                    train_ts_files.append((rel, text))
                    acc_ts_b += b_len
                repo_code_b += b_len
                repo_kept += 1

        if need_docs:
            for rel, text in doc_f:
                if acc_docs_b >= target_docs_b:
                    break
                files_before_dedup += 1
                if _extract_symbols(text) & forbidden_symbols:
                    files_dropped_leak += 1
                    continue
                h = _norm_code_hash(text)
                if h in forbidden_hashes:
                    files_dropped_leak += 1
                    continue
                if h in seen_train_hashes:
                    files_dropped_dedup += 1
                    continue
                seen_train_hashes.add(h)
                b_len = len(text.encode("utf-8"))
                train_doc_files.append((rel, text))
                acc_docs_b += b_len
                repo_docs_b += b_len
                repo_kept += 1

        if repo_kept > 0:
            train_repos_used.add(spec.name)
            repo_manifest_entries.append(
                {
                    "name": spec.name,
                    "url": spec.url,
                    "role": spec.role,
                    "license": spec.license,
                    "commit_sha": sha,
                    "files_kept": repo_kept,
                    "code_bytes": repo_code_b,
                    "docs_bytes": repo_docs_b,
                }
            )
            print(
                f"[collect] {spec.name:18s} ({spec.role:10s}): "
                f"code={repo_code_b/1e6:5.1f}MB docs={repo_docs_b/1e6:4.1f}MB | "
                f"tot rs={acc_rust_b/1e6:6.1f} ts={acc_ts_b/1e6:6.1f} docs={acc_docs_b/1e6:5.1f} MB",
                flush=True,
            )

    # 4. Extract Real Git Commit Hunk Diffs in parallel
    print("[stage 4] Extracting real Git commit Hunk Diffs (format='hunk' + standard diff)...", flush=True)
    diff_specs = [
        (cloned[s.name][0], cloned[s.name][1])
        for s in CORPUS_CATALOG
        if s.name in cloned and s.role.startswith("train") and s.extract_diffs
    ]
    diff_blobs: list[bytes] = []
    diff_stats_total = Counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, max(1, len(diff_specs)))) as pool:
        futs = [
            pool.submit(
                extract_git_hunk_diffs,
                spec,
                rpath,
                forbidden_symbols=forbidden_symbols,
                forbidden_hashes=forbidden_hashes,
                eval_paths=eval_paths,
                max_seq_bytes=args.seq_len - 16,
                seed=args.seed,
            )
            for spec, rpath in diff_specs
        ]
        for fut in concurrent.futures.as_completed(futs):
            s_list, st = fut.result()
            diff_blobs.extend(s_list)
            for k, v in st.items():
                diff_stats_total[k] += v

    # Deterministic shuffle & cap diff_blobs to target_diff_b (if exceeded)
    rng_main = np.random.default_rng(args.seed)
    if diff_blobs:
        order_d = rng_main.permutation(len(diff_blobs))
        diff_blobs = [diff_blobs[int(i)] for i in order_d]
    acc_diff_b = 0
    kept_diff_blobs: list[bytes] = []
    for b in diff_blobs:
        if acc_diff_b >= target_diff_b:
            break
        kept_diff_blobs.append(b)
        acc_diff_b += len(b)

    # If raw single-pass git diffs are below target_diff_b (e.g. ~80-150 MB from depth 120),
    # record authentic raw diff bytes and optionally upsample at most 2x only if < 6% of total;
    # prefer pure non-duplicated real commits whenever >= 5% of corpus!
    print(
        f"[stage 4] Git commits scanned={diff_stats_total['commits_scanned']}, "
        f"hunk_diffs={diff_stats_total['hunk_samples']}, full_diffs={diff_stats_total['full_diff_samples']}, "
        f"diff_bytes={acc_diff_b/1e6:.2f} MB",
        flush=True,
    )

    # 5. Format code + FIM + docs + diff into seq_len chunks with chunk-level dedup
    print("[stage 5] Formatting <file> concat, FIM, HunkDiff, and Docs into static chunks...", flush=True)
    rs_std, rs_fim, rs_std_b, rs_fim_b = _build_code_and_fim_blobs(
        train_rust_files, fim_ratio=args.fim_ratio, rng=np.random.default_rng(args.seed + 101)
    )
    ts_std, ts_fim, ts_std_b, ts_fim_b = _build_code_and_fim_blobs(
        train_ts_files, fim_ratio=args.fim_ratio, rng=np.random.default_rng(args.seed + 202)
    )
    doc_std, doc_fim, doc_std_b, doc_fim_b = _build_code_and_fim_blobs(
        train_doc_files, fim_ratio=0.0, rng=np.random.default_rng(args.seed + 303)
    )

    seen_train_chunks: set[str] = set()
    rows_rs_std, cb1, cd1 = _chunk_stream_into_sequences(rs_std, args.seq_len, seen_chunk_hashes=seen_train_chunks)
    rows_rs_fim, cb2, cd2 = _chunk_stream_into_sequences(rs_fim, args.seq_len, seen_chunk_hashes=seen_train_chunks)
    rows_ts_std, cb3, cd3 = _chunk_stream_into_sequences(ts_std, args.seq_len, seen_chunk_hashes=seen_train_chunks)
    rows_ts_fim, cb4, cd4 = _chunk_stream_into_sequences(ts_fim, args.seq_len, seen_chunk_hashes=seen_train_chunks)
    rows_docs, cb5, cd5 = _chunk_stream_into_sequences(doc_std, args.seq_len, seen_chunk_hashes=seen_train_chunks)
    rows_diff, cb6, cd6 = _chunk_stream_into_sequences(kept_diff_blobs, args.seq_len, seen_chunk_hashes=seen_train_chunks)

    train_rows = [*rows_rs_std, *rows_rs_fim, *rows_ts_std, *rows_ts_fim, *rows_docs, *rows_diff]
    chunks_before = cb1 + cb2 + cb3 + cb4 + cb5 + cb6
    chunks_dropped = cd1 + cd2 + cd3 + cd4 + cd5 + cd6

    # Build val and val_compat rows (standard cross-file concat + 20% FIM, matching Phase 0)
    vc_std, vc_fim, _, _ = _build_code_and_fim_blobs(
        val_compat_files, fim_ratio=0.20, rng=np.random.default_rng(args.seed + 404)
    )
    val_compat_rows, _, _ = _chunk_stream_into_sequences(
        [*vc_std, *vc_fim], args.seq_len, seen_chunk_hashes=set(), dedup_chunks=True
    )

    v_std, v_fim, _, _ = _build_code_and_fim_blobs(
        val_files, fim_ratio=0.20, rng=np.random.default_rng(args.seed + 505)
    )
    val_rows, _, _ = _chunk_stream_into_sequences(
        [*v_std, *v_fim], args.seq_len, seen_chunk_hashes=set(), dedup_chunks=True
    )

    # 6. Independent Zero-Leak Audit across every single Train file & row
    print("[stage 6] Running independent zero-leak audit...", flush=True)
    leak_val_compat_repos = sorted(train_repos_used & {"serde", "tanstack-query"})
    leak_val_repos = sorted(train_repos_used & (FORBIDDEN_TRAIN_REPOS - {"serde", "tanstack-query"}))
    leak_file_hash_vs_val = len(seen_train_hashes & val_hashes)
    leak_file_hash_vs_vc = len(seen_train_hashes & val_compat_hashes)
    leak_file_hash_vs_eval = len(seen_train_hashes & eval_guards["hashes"])

    # Scan all train files & diff blobs for any Eval exported symbol declaration or Eval file path
    eval_sym_overlap: set[str] = set()
    eval_path_overlap: set[str] = set()
    for rel, text in [*train_rust_files, *train_ts_files, *train_doc_files]:
        if rel in eval_paths:
            eval_path_overlap.add(rel)
        hit = _extract_symbols(text) & forbidden_symbols
        if hit:
            eval_sym_overlap.update(hit)
    for blob in kept_diff_blobs:
        decoded_txt = blob.decode("utf-8", errors="ignore")
        hit = _extract_symbols(decoded_txt) & forbidden_symbols
        if hit:
            eval_sym_overlap.update(hit)

    zero_leak_passed = (
        len(leak_val_compat_repos) == 0
        and len(leak_val_repos) == 0
        and leak_file_hash_vs_val == 0
        and leak_file_hash_vs_vc == 0
        and leak_file_hash_vs_eval == 0
        and len(eval_sym_overlap) == 0
        and len(eval_path_overlap) == 0
    )

    leak_report = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "zero_leak_passed": zero_leak_passed,
        "excluded_val_compat_repos": ["serde", "tanstack-query"],
        "excluded_val_repos": sorted(FORBIDDEN_TRAIN_REPOS - {"serde", "tanstack-query"}),
        "val_compat_repos_found_in_train": leak_val_compat_repos,
        "val_repos_found_in_train": leak_val_repos,
        "eval_clusters_checked": len(eval_guards["cluster_ids"]),
        "eval_cluster_ids": eval_guards["cluster_ids"],
        "eval_exported_symbols_checked": sorted(forbidden_symbols),
        "eval_exported_symbols_overlap": sorted(eval_sym_overlap),
        "eval_file_paths_overlap": sorted(eval_path_overlap),
        "eval_code_hash_overlap": leak_file_hash_vs_eval,
        "train_vs_val_file_hash_overlap": leak_file_hash_vs_val,
        "train_vs_val_compat_file_hash_overlap": leak_file_hash_vs_vc,
        "files_filtered_out_by_leak_guard": files_dropped_leak,
    }
    (data_root / "leak_check_report.json").write_text(
        json.dumps(leak_report, indent=2), encoding="utf-8"
    )
    if not zero_leak_passed:
        raise RuntimeError(f"Zero-leak audit FAILED: {json.dumps(leak_report, indent=2)}")
    print("[stage 6] ZERO-LEAK AUDIT PASSED (zero_leak_passed=true)", flush=True)

    # 7. Parallel pack `.bltshard` files for train, val, val_compat
    print(
        f"[stage 7] Packing .bltshard files (train={len(train_rows):,}, "
        f"val={len(val_rows):,}, val_compat={len(val_compat_rows):,})...",
        flush=True,
    )
    t_pack = time.perf_counter()
    train_man = write_split_bltshards(
        shards_raw_dir / "train",
        train_rows,
        seq_len=args.seq_len,
        max_patches=args.max_patches,
        max_patch_len=args.max_patch_len,
        samples_per_shard=args.samples_per_shard,
        tau=args.tau,
        delta_tau=args.delta_tau,
        seed=args.seed,
        shuffle=True,
        workers=args.pack_workers,
    )
    val_man = write_split_bltshards(
        shards_raw_dir / "val",
        val_rows,
        seq_len=args.seq_len,
        max_patches=args.max_patches,
        max_patch_len=args.max_patch_len,
        samples_per_shard=args.samples_per_shard,
        tau=args.tau,
        delta_tau=args.delta_tau,
        seed=args.seed + 1,
        shuffle=False,
        workers=min(4, args.pack_workers),
    )
    vc_man = write_split_bltshards(
        shards_raw_dir / "val_compat",
        val_compat_rows,
        seq_len=args.seq_len,
        max_patches=args.max_patches,
        max_patch_len=args.max_patch_len,
        samples_per_shard=args.samples_per_shard,
        tau=args.tau,
        delta_tau=args.delta_tau,
        seed=args.seed + 2,
        shuffle=False,
        workers=min(4, args.pack_workers),
    )
    pack_elapsed = time.perf_counter() - t_pack

    # Compute exact category & task ratios
    tot_train_raw = acc_rust_b + acc_ts_b + acc_docs_b + acc_diff_b
    tot_task_b = rs_std_b + rs_fim_b + ts_std_b + ts_fim_b + doc_std_b + acc_diff_b

    corpus_manifest = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "data_root": str(data_root),
        "static_shape": {
            "seq_len": args.seq_len,
            "max_patches": args.max_patches,
            "max_patch_len": args.max_patch_len,
            "samples_per_shard": args.samples_per_shard,
        },
        "train_raw_bytes": {
            "total": tot_train_raw,
            "total_gb": round(tot_train_raw / (1024**3), 4),
            "rust_code": acc_rust_b,
            "typescript_code": acc_ts_b,
            "git_hunk_diff": acc_diff_b,
            "docs_markdown": acc_docs_b,
        },
        "train_category_ratios": {
            "rust_code": round(acc_rust_b / max(tot_train_raw, 1), 4),
            "typescript_code": round(acc_ts_b / max(tot_train_raw, 1), 4),
            "git_hunk_diff": round(acc_diff_b / max(tot_train_raw, 1), 4),
            "docs_markdown": round(acc_docs_b / max(tot_train_raw, 1), 4),
        },
        "train_task_ratios": {
            "standard_next_byte": round((rs_std_b + ts_std_b + doc_std_b) / max(tot_task_b, 1), 4),
            "fim": round((rs_fim_b + ts_fim_b) / max(tot_task_b, 1), 4),
            "git_diff": round(acc_diff_b / max(tot_task_b, 1), 4),
        },
        "git_diff_stats": dict(diff_stats_total),
        "dedup_stats": {
            "files_before_dedup": files_before_dedup,
            "files_dropped_dedup": files_dropped_dedup,
            "files_dropped_leak": files_dropped_leak,
            "file_dedup_rate": round(files_dropped_dedup / max(files_before_dedup, 1), 4),
            "chunks_before_dedup": chunks_before,
            "chunks_dropped_dedup": chunks_dropped,
            "chunk_dedup_rate": round(chunks_dropped / max(chunks_before, 1), 4),
        },
        "zero_leak_passed": zero_leak_passed,
        "splits": {
            "train": train_man["metadata"],
            "val": val_man["metadata"],
            "val_compat": vc_man["metadata"],
        },
        "repo_count": len(repo_manifest_entries),
        "train_repo_count": len(train_repos_used),
        "repos": repo_manifest_entries,
        "pack_elapsed_s": round(pack_elapsed, 2),
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    (data_root / "corpus_manifest.json").write_text(
        json.dumps(corpus_manifest, indent=2), encoding="utf-8"
    )
    (shards_raw_dir / "manifest.json").write_text(
        json.dumps(
            {
                "splits": ["train", "val", "val_compat"],
                "static_shape": corpus_manifest["static_shape"],
                "splits_summary": corpus_manifest["splits"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== Phase 2 500M Corpus Build Summary ===", flush=True)
    print(
        json.dumps(
            {
                "train_raw_bytes": corpus_manifest["train_raw_bytes"],
                "train_category_ratios": corpus_manifest["train_category_ratios"],
                "train_task_ratios": corpus_manifest["train_task_ratios"],
                "dedup_stats": corpus_manifest["dedup_stats"],
                "zero_leak_passed": zero_leak_passed,
                "splits": corpus_manifest["splits"],
                "total_elapsed_s": corpus_manifest["total_elapsed_s"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
