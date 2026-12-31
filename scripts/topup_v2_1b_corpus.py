#!/usr/bin/env python3
"""Additive mega-repo top-up for BLT-RustTS v2 1.0B corpus to hit 4.5-5.0 GB with six-way zero-leak.

Reads existing `corpus_manifest.json` + `shards_raw/train/`, computes the remaining byte budget
for Rust (~38%), TypeScript (~38%), Git Hunk+Standard Diff (~18%), and Docs (~6%) up to ~4.75 GB,
streams additional strictly permissive-license (MIT / Apache-2.0 / BSD-3 / ISC) mega OSS repos,
enforces strict six-way zero-leak + cross-split & existing-train chunk deduplication, deletes every
clone immediately after extraction, appends new `.bltshard` files (`shard_00300.bltshard`...),
and updates `manifest.json`, `corpus_manifest.json`, and `leak_check_report.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import shutil
import stat
import struct
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_phase2_500m_corpus import (  # noqa: E402
    CorpusRepoSpec,
    _build_code_and_fim_blobs,
    _chunk_stream_into_sequences,
    collect_repo_files,
    ensure_repo_cloned,
)
from build_v2_1b_corpus import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    FORBIDDEN_TRAIN_REPOS,
    _pack_bucket_file_worker,
    build_sextuple_eval_leak_guards,
    extract_git_hunk_diffs_v2,
)

from blt_rust_ts.data_pipeline import BltShardReader  # noqa: E402
from blt_rust_ts.repair.dataset import _extract_symbols, _norm_code_hash  # noqa: E402

MEGA_TOPUP_CATALOG: tuple[CorpusRepoSpec, ...] = (
    # --- Mega Rust (strictly MIT / Apache-2.0 / BSD-3) ---
    CorpusRepoSpec("rust-compiler-lib", "https://github.com/rust-lang/rust.git", "train_rust", "MIT OR Apache-2.0", subdir="compiler", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("agave", "https://github.com/anza-xyz/agave.git", "train_rust", "Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("sui", "https://github.com/MystenLabs/sui.git", "train_rust", "Apache-2.0", subdir="crates", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("aptos-core", "https://github.com/aptos-labs/aptos-core.git", "train_rust", "Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("nearcore", "https://github.com/near/nearcore.git", "train_rust", "MIT OR Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("rerun", "https://github.com/rerun-io/rerun.git", "train_rust", "MIT OR Apache-2.0", subdir="crates", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("influxdb-rs", "https://github.com/influxdata/influxdb.git", "train_rust", "MIT OR Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("smithy-rs", "https://github.com/awslabs/smithy-rs.git", "train_rust", "Apache-2.0", subdir="rust-runtime"),
    CorpusRepoSpec("alloy-rs", "https://github.com/alloy-rs/alloy.git", "train_rust", "MIT OR Apache-2.0", subdir="crates", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("sway", "https://github.com/FuelLabs/sway.git", "train_rust", "Apache-2.0", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("revm", "https://github.com/bluealloy/revm.git", "train_rust", "MIT", subdir="crates", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("azure-sdk-for-rust", "https://github.com/Azure/azure-sdk-for-rust.git", "train_rust", "MIT", subdir="sdk"),
    CorpusRepoSpec("google-cloud-rust", "https://github.com/googleapis/google-cloud-rust.git", "train_rust", "Apache-2.0", subdir="src"),
    CorpusRepoSpec("miri", "https://github.com/rust-lang/miri.git", "train_rust", "MIT OR Apache-2.0", subdir="src"),
    CorpusRepoSpec("rustfmt", "https://github.com/rust-lang/rustfmt.git", "train_rust", "MIT OR Apache-2.0", subdir="src"),
    CorpusRepoSpec("crates-io", "https://github.com/rust-lang/crates.io.git", "train_rust", "MIT OR Apache-2.0", subdir="src", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("salsa-rs", "https://github.com/salsa-rs/salsa.git", "train_rust", "MIT OR Apache-2.0", subdir="components"),
    CorpusRepoSpec("datafusion-comet", "https://github.com/apache/datafusion-comet.git", "train_rust", "Apache-2.0", subdir="native"),
    CorpusRepoSpec("cargo-component", "https://github.com/bytecodealliance/cargo-component.git", "train_rust", "Apache-2.0"),
    CorpusRepoSpec("rust-stdlib", "https://github.com/rust-lang/rust.git", "train_rust", "MIT OR Apache-2.0", subdir="library"),
    # --- Mega TypeScript (strictly MIT / Apache-2.0 / BSD-3 / ISC) ---
    CorpusRepoSpec("azure-sdk-for-js", "https://github.com/Azure/azure-sdk-for-js.git", "train_ts", "MIT", subdir="sdk", git_depth=250, extract_diffs=True, diff_max_commits=240),
    CorpusRepoSpec("fluidframework", "https://github.com/microsoft/FluidFramework.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("firebase-js-sdk", "https://github.com/firebase/firebase-js-sdk.git", "train_ts", "Apache-2.0", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("superset-fe", "https://github.com/apache/superset.git", "train_ts", "Apache-2.0", subdir="superset-frontend/src", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("elastic-eui", "https://github.com/elastic/eui.git", "train_ts", "Apache-2.0", subdir="packages", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("primer-react", "https://github.com/primer/react.git", "train_ts", "MIT", subdir="packages", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("carbon-ibm", "https://github.com/carbon-design-system/carbon.git", "train_ts", "Apache-2.0", subdir="packages"),
    CorpusRepoSpec("supabase-studio", "https://github.com/supabase/supabase.git", "train_ts", "Apache-2.0", subdir="apps/studio", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("appsmith-fe", "https://github.com/appsmithorg/appsmith.git", "train_ts", "Apache-2.0", subdir="app/client/src", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("hoppscotch", "https://github.com/hoppscotch/hoppscotch.git", "train_ts", "MIT", subdir="packages", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("strapi", "https://github.com/strapi/strapi.git", "train_ts", "MIT", subdir="packages", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("jupyterlab", "https://github.com/jupyterlab/jupyterlab.git", "train_ts", "BSD-3-Clause", subdir="packages", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("univer", "https://github.com/dream-num/univer.git", "train_ts", "Apache-2.0", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("antvis-g2", "https://github.com/antvis/G2.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("antvis-x6", "https://github.com/antvis/X6.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("vega-lite", "https://github.com/vega/vega-lite.git", "train_ts", "BSD-3-Clause", subdir="src"),
    CorpusRepoSpec("roosterjs", "https://github.com/microsoft/roosterjs.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("blockly", "https://github.com/google/blockly.git", "train_ts", "Apache-2.0", subdir="core"),
    CorpusRepoSpec("jest", "https://github.com/jestjs/jest.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("relay", "https://github.com/facebook/relay.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("babel", "https://github.com/babel/babel.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("mui-x", "https://github.com/mui/mui-x.git", "train_ts", "MIT", subdir="packages/x-data-grid"),
    # --- Extra Official Docs (strictly MIT / Apache-2.0, excluding all val repos) ---
    CorpusRepoSpec("cargo-book-docs", "https://github.com/rust-lang/cargo.git", "train_docs", "MIT OR Apache-2.0", subdir="src/doc/src"),
    CorpusRepoSpec("angular-docs", "https://github.com/angular/angular.git", "train_docs", "MIT", subdir="adev/src/content"),
    CorpusRepoSpec("storybook-docs", "https://github.com/storybookjs/storybook.git", "train_docs", "MIT", subdir="docs"),
    CorpusRepoSpec("tauri-docs", "https://github.com/tauri-apps/tauri-docs.git", "train_docs", "MIT", subdir="src/content/docs"),
    CorpusRepoSpec("bevy-website-docs", "https://github.com/bevyengine/bevy-website.git", "train_docs", "MIT", subdir="content"),
    CorpusRepoSpec("polars-docs", "https://github.com/pola-rs/polars.git", "train_docs", "MIT", subdir="docs/src"),
    CorpusRepoSpec("ruff-docs", "https://github.com/astral-sh/ruff.git", "train_docs", "MIT", subdir="docs"),
    CorpusRepoSpec("uv-docs", "https://github.com/astral-sh/uv.git", "train_docs", "MIT OR Apache-2.0", subdir="docs"),
    CorpusRepoSpec("biome-website-docs", "https://github.com/biomejs/website.git", "train_docs", "MIT", subdir="src/content/docs"),
    CorpusRepoSpec("nestjs-docs", "https://github.com/nestjs/docs.nestjs.com.git", "train_docs", "MIT", subdir="content"),
    CorpusRepoSpec("trpc-docs", "https://github.com/trpc/trpc.git", "train_docs", "MIT", subdir="www/docs"),
    CorpusRepoSpec("zod-docs", "https://github.com/colinhacks/zod.git", "train_docs", "MIT", subdir="packages/docs"),
    # --- Wave 2 Hand-Written Mega Permissive Repos (strictly MIT / Apache-2.0 / BSD-2/3) ---
    CorpusRepoSpec("codex-rs", "https://github.com/openai/codex.git", "train_rust", "Apache-2.0", subdir="codex-rs", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("cairo-rs", "https://github.com/starkware-libs/cairo.git", "train_rust", "Apache-2.0", subdir="crates", git_depth=250, extract_diffs=True, diff_max_commits=240),
    CorpusRepoSpec("risc0", "https://github.com/risc0/risc0.git", "train_rust", "Apache-2.0", subdir="risc0", git_depth=250, extract_diffs=True, diff_max_commits=240),
    CorpusRepoSpec("sp1-rs", "https://github.com/succinctlabs/sp1.git", "train_rust", "MIT OR Apache-2.0", subdir="crates"),
    CorpusRepoSpec("linera-protocol", "https://github.com/linera-io/linera-protocol.git", "train_rust", "Apache-2.0"),
    CorpusRepoSpec("graph-node", "https://github.com/graphprotocol/graph-node.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("goose-rs", "https://github.com/block/goose.git", "train_rust", "Apache-2.0", subdir="crates", git_depth=250, extract_diffs=True, diff_max_commits=240),
    CorpusRepoSpec("solana-program-library", "https://github.com/solana-labs/solana-program-library.git", "train_rust", "Apache-2.0", git_depth=200, extract_diffs=True, diff_max_commits=180),
    CorpusRepoSpec("wasm-tools", "https://github.com/bytecodealliance/wasm-tools.git", "train_rust", "Apache-2.0", subdir="crates", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("mountpoint-s3", "https://github.com/awslabs/mountpoint-s3.git", "train_rust", "Apache-2.0"),
    CorpusRepoSpec("quiche-cf", "https://github.com/cloudflare/quiche.git", "train_rust", "BSD-2-Clause"),
    CorpusRepoSpec("deno-core", "https://github.com/denoland/deno_core.git", "train_rust", "MIT"),
    CorpusRepoSpec("arrow-ballista", "https://github.com/apache/datafusion-ballista.git", "train_rust", "Apache-2.0"),
    CorpusRepoSpec("foundations-cf", "https://github.com/cloudflare/foundations.git", "train_rust", "BSD-3-Clause"),
    CorpusRepoSpec("opensearch-dashboards", "https://github.com/opensearch-project/OpenSearch-Dashboards.git", "train_ts", "Apache-2.0", subdir="src", git_depth=250, extract_diffs=True, diff_max_commits=240),
    CorpusRepoSpec("continue-ts", "https://github.com/continuedev/continue.git", "train_ts", "Apache-2.0", subdir="core", git_depth=250, extract_diffs=True, diff_max_commits=240),
    CorpusRepoSpec("cline-ts", "https://github.com/cline/cline.git", "train_ts", "Apache-2.0", subdir="src", git_depth=250, extract_diffs=True, diff_max_commits=240),
    CorpusRepoSpec("vuetify", "https://github.com/vuetifyjs/vuetify.git", "train_ts", "MIT", subdir="packages", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("element-plus", "https://github.com/element-plus/element-plus.git", "train_ts", "MIT", subdir="packages", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("naive-ui", "https://github.com/tusen-ai/naive-ui.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("ionic-framework", "https://github.com/ionic-team/ionic-framework.git", "train_ts", "MIT", subdir="core/src"),
    CorpusRepoSpec("primeng", "https://github.com/primefaces/primeng.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("primereact", "https://github.com/primefaces/primereact.git", "train_ts", "MIT", subdir="components/lib"),
    CorpusRepoSpec("angular-cli", "https://github.com/angular/angular-cli.git", "train_ts", "MIT", subdir="packages", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("deno-std", "https://github.com/denoland/std.git", "train_ts", "MIT"),
    CorpusRepoSpec("keycloak-ui", "https://github.com/keycloak/keycloak.git", "train_ts", "Apache-2.0", subdir="js/apps"),
    CorpusRepoSpec("grafana-scenes", "https://github.com/grafana/scenes.git", "train_ts", "Apache-2.0", subdir="packages"),
    CorpusRepoSpec("aws-jsii", "https://github.com/aws/jsii.git", "train_ts", "Apache-2.0", subdir="packages"),
    CorpusRepoSpec("rustup-docs", "https://github.com/rust-lang/rustup.git", "train_docs", "MIT OR Apache-2.0", subdir="doc/src"),
    CorpusRepoSpec("clippy-docs", "https://github.com/rust-lang/rust-clippy.git", "train_docs", "MIT OR Apache-2.0", subdir="book/src"),
    CorpusRepoSpec("typescript-eslint-docs", "https://github.com/typescript-eslint/typescript-eslint.git", "train_docs", "MIT", subdir="docs"),
    CorpusRepoSpec("pnpm-docs", "https://github.com/pnpm/pnpm.io.git", "train_docs", "MIT", subdir="docs"),
    CorpusRepoSpec("docusaurus-docs", "https://github.com/facebook/docusaurus.git", "train_docs", "MIT", subdir="website/docs"),
    CorpusRepoSpec("turborepo-docs", "https://github.com/vercel/turborepo.git", "train_docs", "MIT", subdir="docs"),
    CorpusRepoSpec("tanstack-table-docs", "https://github.com/TanStack/table.git", "train_docs", "MIT", subdir="docs"),
    CorpusRepoSpec("tanstack-router-docs", "https://github.com/TanStack/router.git", "train_docs", "MIT", subdir="docs"),
    CorpusRepoSpec("effect-docs-extra", "https://github.com/Effect-TS/effect.git", "train_docs", "MIT", subdir="packages"),
    CorpusRepoSpec("deno-manual-extra", "https://github.com/denoland/docs.git", "train_docs", "MIT", subdir="runtime"),
    # --- Wave 3 High-Volume Hand-Written Permissive Repos (cross 4.6+ GB cleanly) ---
    CorpusRepoSpec("zksync-era", "https://github.com/matter-labs/zksync-era.git", "train_rust", "MIT OR Apache-2.0", subdir="core"),
    CorpusRepoSpec("snarkvm", "https://github.com/ProvableHQ/snarkVM.git", "train_rust", "Apache-2.0"),
    CorpusRepoSpec("fuel-core", "https://github.com/FuelLabs/fuel-core.git", "train_rust", "Apache-2.0", subdir="crates"),
    CorpusRepoSpec("anchor-rs", "https://github.com/coral-xyz/anchor.git", "train_rust", "Apache-2.0", subdir="lang"),
    CorpusRepoSpec("ink-rs", "https://github.com/use-ink/ink.git", "train_rust", "Apache-2.0", subdir="crates"),
    CorpusRepoSpec("raft-rs", "https://github.com/tikv/raft-rs.git", "train_rust", "Apache-2.0"),
    CorpusRepoSpec("chalk-rs", "https://github.com/rust-lang/chalk.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("backstage-community-plugins", "https://github.com/backstage/community-plugins.git", "train_ts", "Apache-2.0", subdir="workspaces"),
    CorpusRepoSpec("roo-code", "https://github.com/RooCodeInc/Roo-Code.git", "train_ts", "Apache-2.0", subdir="src"),
    CorpusRepoSpec("quasar", "https://github.com/quasarframework/quasar.git", "train_ts", "MIT", subdir="ui/src"),
    CorpusRepoSpec("ark-ui", "https://github.com/chakra-ui/ark.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("parcel", "https://github.com/parcel-bundler/parcel.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("electron-ts", "https://github.com/electron/electron.git", "train_ts", "MIT", subdir="lib"),
    CorpusRepoSpec("appinsights-js", "https://github.com/microsoft/ApplicationInsights-JS.git", "train_ts", "MIT", subdir="shared"),
    CorpusRepoSpec("botbuilder-js", "https://github.com/microsoft/botbuilder-js.git", "train_ts", "MIT", subdir="libraries"),
    CorpusRepoSpec("react-ts", "https://github.com/facebook/react.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("redux-docs", "https://github.com/reduxjs/redux.git", "train_docs", "MIT", subdir="docs"),
    CorpusRepoSpec("strapi-docs", "https://github.com/strapi/documentation.git", "train_docs", "MIT", subdir="docusaurus/docs"),
    CorpusRepoSpec("mui-docs", "https://github.com/mui/material-ui.git", "train_docs", "MIT", subdir="docs/data"),
    CorpusRepoSpec("rust-std-docs", "https://github.com/rust-lang/rust.git", "train_docs", "MIT OR Apache-2.0", subdir="src/doc"),
)


def _force_rmtree(path: Path) -> None:
    def _on_err(func: Any, fpath: str, _exc: Any) -> None:
        try:
            os.chmod(fpath, stat.S_IWRITE)
            func(fpath)
        except Exception:
            pass

    if path.exists():
        shutil.rmtree(path, onerror=_on_err)


def _load_shard_row_hashes(split_dir: Path) -> set[str]:
    hashes: set[str] = set()
    for p in sorted(split_dir.glob("shard_*.bltshard")):
        reader = BltShardReader(p)
        try:
            for row in reader.byte_ids:
                # Trim right padding 0xF7
                raw = row.tobytes().rstrip(b"\xf7")
                if raw:
                    hashes.add(hashlib.sha256(raw).hexdigest())
        finally:
            reader.close()
    return hashes


def main() -> int:
    t0 = time.perf_counter()
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--tmp-root", type=Path, default=Path("F:/tmp/blt-rust-ts/v2_1b_topup"))
    p.add_argument("--target-rust-mb", type=float, default=1805.0)
    p.add_argument("--target-ts-mb", type=float, default=1805.0)
    p.add_argument("--target-diff-mb", type=float, default=855.0)
    p.add_argument("--target-docs-mb", type=float, default=285.0)
    p.add_argument("--fim-ratio", type=float, default=0.265)
    p.add_argument("--extra-shards", type=int, default=110)
    p.add_argument("--batch-repos", type=int, default=8)
    p.add_argument("--clone-workers", type=int, default=8)
    p.add_argument("--pack-workers", type=int, default=6)
    p.add_argument("--clone-timeout", type=int, default=240)
    p.add_argument("--seed", type=int, default=2027)
    args = p.parse_args()

    data_root: Path = args.data_root
    manifest_path = data_root / "corpus_manifest.json"
    leak_path = data_root / "leak_check_report.json"
    train_dir = data_root / "shards_raw" / "train"
    val_dir = data_root / "shards_raw" / "val"
    vc_dir = data_root / "shards_raw" / "val_compat"

    cman = json.loads(manifest_path.read_text(encoding="utf-8"))
    lrep = json.loads(leak_path.read_text(encoding="utf-8"))
    train_man = json.loads((train_dir / "manifest.json").read_text(encoding="utf-8"))

    acc_rust_b = int(cman["train_raw_bytes"]["rust_code"])
    acc_ts_b = int(cman["train_raw_bytes"]["typescript_code"])
    acc_diff_b = int(cman["train_raw_bytes"]["git_hunk_diff"])
    acc_docs_b = int(cman["train_raw_bytes"]["docs_markdown"])

    target_rust_b = int(args.target_rust_mb * 1_000_000)
    target_ts_b = int(args.target_ts_mb * 1_000_000)
    target_diff_b = int(args.target_diff_mb * 1_000_000)
    target_docs_b = int(args.target_docs_mb * 1_000_000)

    print(
        f"[topup] Existing raw bytes: total={(acc_rust_b+acc_ts_b+acc_diff_b+acc_docs_b)/1e6:.1f} MB "
        f"(rs={acc_rust_b/1e6:.1f}/{args.target_rust_mb:.0f} ts={acc_ts_b/1e6:.1f}/{args.target_ts_mb:.0f} "
        f"diff={acc_diff_b/1e6:.1f}/{args.target_diff_mb:.0f} docs={acc_docs_b/1e6:.1f}/{args.target_docs_mb:.0f})",
        flush=True,
    )

    guards = build_sextuple_eval_leak_guards(
        existing_eval_jsonl=Path("F:/source/blt-rust-ts/data/phase2_hunk_150m/dataset/eval_heldout.jsonl"),
        hard_eval_jsonl=Path("F:/source/blt-rust-ts/data/phase3b_500m_hard_rlvr/dataset/hard_eval_heldout.jsonl"),
        hard_val_jsonl=Path("F:/source/blt-rust-ts/data/phase3b_500m_hard_rlvr/dataset/hard_val_select.jsonl"),
        p10_t1_gold_jsonl=Path("F:/source/blt-rust-ts/data/v2_1b_prep/refs/p10_t1_gold.jsonl"),
        longfile64_jsonl=Path("F:/source/blt-rust-ts/data/v2_1b_prep/longfile64_eval.jsonl"),
        demo5_dir=Path("F:/source/blt-rust-ts/data/phase5_local_cli_demo/samples"),
        owner_demo4_dir=Path("F:/source/blt-rust-ts/data/phase10_idiomatic_api_rerank/owner_demo4"),
    )

    # Load existing val & val_compat chunk hashes and existing train chunk hashes for strict dedup & zero-leak
    val_chunk_hashes = _load_shard_row_hashes(val_dir) | _load_shard_row_hashes(vc_dir)
    seen_train_chunks = _load_shard_row_hashes(train_dir) | val_chunk_hashes
    print(f"[topup] Loaded {len(seen_train_chunks):,} existing chunk hashes for dedup/val-guard.", flush=True)

    forbidden_hashes: set[str] = set(guards["hashes"])
    forbidden_symbols: set[str] = set(guards["symbols"])
    eval_paths: set[str] = set(guards["paths"])
    existing_repo_names = {r["name"] for r in cman["repos"]}

    tmp_root: Path = args.tmp_root
    repos_dir = tmp_root / "repos"
    buckets_dir = tmp_root / "buckets"
    _force_rmtree(tmp_root)
    repos_dir.mkdir(parents=True, exist_ok=True)
    buckets_dir.mkdir(parents=True, exist_ok=True)

    seq_len = int(cman["static_shape"]["seq_len"])
    max_patches = int(cman["static_shape"]["max_patches"])
    max_patch_len = int(cman["static_shape"]["max_patch_len"])

    num_buckets = max(1, int(args.extra_shards))
    bucket_paths = [buckets_dir / f"bucket_{i:05d}.bin" for i in range(num_buckets)]
    bucket_fps = [open(bp, "wb") for bp in bucket_paths]
    rng_route = np.random.default_rng(args.seed)

    seen_new_file_hashes: set[str] = set()
    new_repos: list[dict[str, Any]] = []
    diff_stats_add: Counter[str] = Counter()
    files_before = 0
    files_dedup = 0
    files_leak = 0
    chunks_before = 0
    chunks_dedup = 0
    added_rows = 0
    rs_std_add = rs_fim_add = ts_std_add = ts_fim_add = doc_std_add = 0

    def _spill(rows: Sequence[bytes]) -> None:
        nonlocal added_rows
        if not rows:
            return
        targets = rng_route.integers(0, num_buckets, size=len(rows))
        for row, b_idx in zip(rows, targets):
            fp = bucket_fps[int(b_idx)]
            fp.write(struct.pack("<I", len(row)))
            fp.write(row)
        added_rows += len(rows)

    # Interleave rust, ts, docs
    rs_q = [s for s in MEGA_TOPUP_CATALOG if s.role == "train_rust" and s.name not in existing_repo_names]
    ts_q = [s for s in MEGA_TOPUP_CATALOG if s.role == "train_ts" and s.name not in existing_repo_names]
    doc_q = [s for s in MEGA_TOPUP_CATALOG if s.role == "train_docs" and s.name not in existing_repo_names]
    interleaved: list[CorpusRepoSpec] = []
    for i in range(max(len(rs_q), len(ts_q), len(doc_q))):
        if i < len(rs_q):
            interleaved.append(rs_q[i])
        if i < len(ts_q):
            interleaved.append(ts_q[i])
        if i < len(doc_q):
            interleaved.append(doc_q[i])

    try:
        for b0 in range(0, len(interleaved), args.batch_repos):
            if (
                acc_rust_b >= target_rust_b
                and acc_ts_b >= target_ts_b
                and acc_diff_b >= target_diff_b
                and acc_docs_b >= target_docs_b
            ):
                print("[topup] All 4 category byte targets reached!", flush=True)
                break

            batch_specs = []
            for spec in interleaved[b0 : b0 + args.batch_repos]:
                need_code = (
                    (spec.role == "train_rust" and acc_rust_b < target_rust_b)
                    or (spec.role == "train_ts" and acc_ts_b < target_ts_b)
                )
                need_docs = acc_docs_b < target_docs_b
                need_diff = spec.extract_diffs and acc_diff_b < target_diff_b
                if need_code or need_docs or need_diff:
                    batch_specs.append(spec)
            if not batch_specs:
                continue

            batch_cloned: list[tuple[CorpusRepoSpec, Path, str]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.clone_workers) as pool:
                futs = [
                    pool.submit(
                        ensure_repo_cloned,
                        spec,
                        repos_dir,
                        existing_raw_repos=Path("F:/source/blt-rust-ts/data/raw_repos"),
                        clone_timeout=args.clone_timeout,
                    )
                    for spec in batch_specs
                ]
                for fut in concurrent.futures.as_completed(futs):
                    spec, path, sha = fut.result()
                    if path is not None and path.is_dir():
                        batch_cloned.append((spec, path, sha))

            diff_results: dict[str, tuple[list[bytes], dict[str, int]]] = {}
            diff_targets = [
                (spec, rpath)
                for spec, rpath, _ in batch_cloned
                if spec.extract_diffs and acc_diff_b < target_diff_b
            ]
            if diff_targets:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(diff_targets))) as pool:
                    fut_map = {
                        pool.submit(
                            extract_git_hunk_diffs_v2,
                            spec,
                            rpath,
                            forbidden_symbols=forbidden_symbols,
                            forbidden_hashes=forbidden_hashes,
                            eval_paths=eval_paths,
                            max_seq_bytes=seq_len - 16,
                            seed=args.seed,
                        ): spec.name
                        for spec, rpath in diff_targets
                    }
                    for fut in concurrent.futures.as_completed(fut_map):
                        diff_results[fut_map[fut]] = fut.result()

            for spec, rpath, sha in batch_cloned:
                if spec.name in FORBIDDEN_TRAIN_REPOS:
                    raise RuntimeError(f"Forbidden repo: {spec.name}")
                need_code = (
                    (spec.role == "train_rust" and acc_rust_b < target_rust_b)
                    or (spec.role == "train_ts" and acc_ts_b < target_ts_b)
                )
                need_docs = acc_docs_b < target_docs_b
                repo_rs: list[tuple[str, str]] = []
                repo_ts: list[tuple[str, str]] = []
                repo_docs: list[tuple[str, str]] = []
                rc_b = rd_b = rdf_b = r_kept = 0

                if need_code or need_docs:
                    code_f, doc_f = collect_repo_files(spec, rpath, include_docs=need_docs)
                    if need_code:
                        for lang, rel, text in code_f:
                            if lang == "rust" and acc_rust_b >= target_rust_b:
                                continue
                            if lang == "typescript" and acc_ts_b >= target_ts_b:
                                continue
                            files_before += 1
                            base = os.path.basename(rel)
                            syms = _extract_symbols(text)
                            if rel in eval_paths or base in eval_paths or (syms & forbidden_symbols):
                                files_leak += 1
                                continue
                            h = _norm_code_hash(text)
                            if h in forbidden_hashes:
                                files_leak += 1
                                continue
                            if h in seen_new_file_hashes:
                                files_dedup += 1
                                continue
                            seen_new_file_hashes.add(h)
                            bl = len(text.encode("utf-8"))
                            if lang == "rust":
                                repo_rs.append((rel, text))
                                acc_rust_b += bl
                            else:
                                repo_ts.append((rel, text))
                                acc_ts_b += bl
                            rc_b += bl
                            r_kept += 1
                    if need_docs:
                        for rel, text in doc_f:
                            if acc_docs_b >= target_docs_b:
                                break
                            files_before += 1
                            if _extract_symbols(text) & forbidden_symbols:
                                files_leak += 1
                                continue
                            h = _norm_code_hash(text)
                            if h in forbidden_hashes:
                                files_leak += 1
                                continue
                            if h in seen_new_file_hashes:
                                files_dedup += 1
                                continue
                            seen_new_file_hashes.add(h)
                            bl = len(text.encode("utf-8"))
                            repo_docs.append((rel, text))
                            acc_docs_b += bl
                            rd_b += bl
                            r_kept += 1

                rseed = args.seed + int(hashlib.sha256(spec.name.encode()).hexdigest()[:8], 16) % 100000
                if repo_rs:
                    sb_l, fb_l, sb, fb = _build_code_and_fim_blobs(repo_rs, fim_ratio=args.fim_ratio, rng=np.random.default_rng(rseed + 1))
                    rs_std_add += sb
                    rs_fim_add += fb
                    r1, cb1, cd1 = _chunk_stream_into_sequences(sb_l, seq_len, seen_chunk_hashes=seen_train_chunks)
                    r2, cb2, cd2 = _chunk_stream_into_sequences(fb_l, seq_len, seen_chunk_hashes=seen_train_chunks)
                    chunks_before += cb1 + cb2
                    chunks_dedup += cd1 + cd2
                    _spill(r1)
                    _spill(r2)
                if repo_ts:
                    sb_l, fb_l, sb, fb = _build_code_and_fim_blobs(repo_ts, fim_ratio=args.fim_ratio, rng=np.random.default_rng(rseed + 2))
                    ts_std_add += sb
                    ts_fim_add += fb
                    r1, cb1, cd1 = _chunk_stream_into_sequences(sb_l, seq_len, seen_chunk_hashes=seen_train_chunks)
                    r2, cb2, cd2 = _chunk_stream_into_sequences(fb_l, seq_len, seen_chunk_hashes=seen_train_chunks)
                    chunks_before += cb1 + cb2
                    chunks_dedup += cd1 + cd2
                    _spill(r1)
                    _spill(r2)
                if repo_docs:
                    sb_l, _, sb, _ = _build_code_and_fim_blobs(repo_docs, fim_ratio=0.0, rng=np.random.default_rng(rseed + 3))
                    doc_std_add += sb
                    r1, cb1, cd1 = _chunk_stream_into_sequences(sb_l, seq_len, seen_chunk_hashes=seen_train_chunks)
                    chunks_before += cb1
                    chunks_dedup += cd1
                    _spill(r1)

                if spec.name in diff_results and acc_diff_b < target_diff_b:
                    d_blobs, d_st = diff_results[spec.name]
                    for k, v in d_st.items():
                        diff_stats_add[k] += v
                    kept_d = []
                    for blob in d_blobs:
                        if acc_diff_b >= target_diff_b:
                            break
                        if _extract_symbols(blob.decode("utf-8", errors="ignore")) & forbidden_symbols:
                            files_leak += 1
                            continue
                        kept_d.append(blob)
                        acc_diff_b += len(blob)
                        rdf_b += len(blob)
                    if kept_d:
                        rd, cbd, cdd = _chunk_stream_into_sequences(kept_d, seq_len, seen_chunk_hashes=seen_train_chunks)
                        chunks_before += cbd
                        chunks_dedup += cdd
                        _spill(rd)

                if r_kept > 0 or rdf_b > 0:
                    new_repos.append(
                        {
                            "name": spec.name,
                            "url": spec.url,
                            "role": spec.role,
                            "license": spec.license,
                            "commit_sha": sha,
                            "files_kept": r_kept,
                            "code_bytes": rc_b,
                            "docs_bytes": rd_b,
                            "diff_bytes": rdf_b,
                        }
                    )
                if rpath.parent == repos_dir:
                    _force_rmtree(rpath)

            tot_mb = (acc_rust_b + acc_ts_b + acc_diff_b + acc_docs_b) / 1e6
            print(
                f"[topup batch {b0:2d}..{min(b0+args.batch_repos, len(interleaved)):2d}] "
                f"new_repos={len(new_repos):2d} | total={tot_mb:6.1f} MB "
                f"(rs={acc_rust_b/1e6:6.1f} ts={acc_ts_b/1e6:6.1f} diff={acc_diff_b/1e6:5.1f} docs={acc_docs_b/1e6:5.1f}) | added_rows={added_rows:,}",
                flush=True,
            )
    finally:
        for fp in bucket_fps:
            fp.close()

    _force_rmtree(repos_dir)

    # Pack new buckets as shard_{next_idx:05d}.bltshard
    start_idx = len(train_man["shards"])
    non_empty = [bp for bp in bucket_paths if bp.exists() and bp.stat().st_size > 0]
    pack_tasks = [
        (
            str(bp),
            str(train_dir / f"shard_{start_idx + i:05d}.bltshard"),
            seq_len,
            max_patches,
            max_patch_len,
            2.6,
            1.5,
            args.seed + 5000 + i,
        )
        for i, bp in enumerate(non_empty)
    ]
    new_details: list[dict[str, Any]] = []
    if pack_tasks:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.pack_workers, len(pack_tasks))) as pool:
            for res in pool.map(_pack_bucket_file_worker, pack_tasks):
                if res.get("num_samples", 0) > 0:
                    new_details.append(res)

    _force_rmtree(tmp_root)

    all_details = sorted([*train_man["shard_details"], *new_details], key=lambda d: d["filename"])
    tot_samples = sum(d["num_samples"] for d in all_details)
    tot_bytes = sum(d["total_valid_bytes"] for d in all_details)
    tot_patches = sum(d["total_valid_patches"] for d in all_details)
    tot_trunc = sum(d["truncated_seqs"] for d in all_details)
    tot_ctrl = sum(d["control_boundary_violations"] for d in all_details)
    obs_max = max((d["observed_max_patch_len"] for d in all_details), default=0)
    if tot_ctrl != 0:
        raise RuntimeError(f"Control violation detected: {tot_ctrl}")

    new_train_man = {
        "shards": [d["filename"] for d in all_details],
        "metadata": {
            "num_shards": len(all_details),
            "num_samples": tot_samples,
            "seq_len": seq_len,
            "max_patches": max_patches,
            "max_patch_len": max_patch_len,
            "total_valid_bytes": tot_bytes,
            "total_valid_patches": tot_patches,
            "mean_patch_len": round(tot_bytes / max(tot_patches, 1), 4),
            "observed_max_patch_len": obs_max,
            "truncated_seq_ratio": round(tot_trunc / max(tot_samples, 1), 6),
            "control_boundary_violations": tot_ctrl,
            "total_shard_disk_bytes": sum(d["file_size_bytes"] for d in all_details),
        },
        "shard_details": all_details,
    }
    (train_dir / "manifest.json").write_text(json.dumps(new_train_man, indent=2), encoding="utf-8")

    # Update corpus_manifest.json and leak_check_report.json
    tot_raw = acc_rust_b + acc_ts_b + acc_diff_b + acc_docs_b
    cman["timestamp_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    cman["static_shape"]["num_train_shards"] = len(all_details)
    cman["train_raw_bytes"] = {
        "total": tot_raw,
        "total_gb_decimal": round(tot_raw / 1e9, 4),
        "total_gib": round(tot_raw / (1024**3), 4),
        "rust_code": acc_rust_b,
        "typescript_code": acc_ts_b,
        "git_hunk_diff": acc_diff_b,
        "docs_markdown": acc_docs_b,
    }
    cman["train_category_ratios"] = {
        "rust_code": round(acc_rust_b / max(tot_raw, 1), 4),
        "typescript_code": round(acc_ts_b / max(tot_raw, 1), 4),
        "git_hunk_diff": round(acc_diff_b / max(tot_raw, 1), 4),
        "docs_markdown": round(acc_docs_b / max(tot_raw, 1), 4),
    }
    for k, v in diff_stats_add.items():
        cman["git_diff_stats"][k] = int(cman["git_diff_stats"].get(k, 0)) + int(v)
    cman["dedup_stats"]["files_before_dedup"] += files_before
    cman["dedup_stats"]["files_dropped_dedup"] += files_dedup
    cman["dedup_stats"]["files_dropped_leak"] += files_leak
    cman["dedup_stats"]["chunks_before_dedup"] += chunks_before
    cman["dedup_stats"]["chunks_dropped_dedup"] += chunks_dedup
    cman["splits"]["train"] = new_train_man["metadata"]
    cman["repos"].extend(new_repos)
    cman["repo_count"] = len(cman["repos"])
    cman["train_repo_count"] = sum(1 for r in cman["repos"] if r["role"].startswith("train"))
    cman["topup_elapsed_s"] = round(time.perf_counter() - t0, 2)
    manifest_path.write_text(json.dumps(cman, indent=2), encoding="utf-8")

    (data_root / "shards_raw" / "manifest.json").write_text(
        json.dumps(
            {
                "splits": ["train", "val", "val_compat"],
                "static_shape": cman["static_shape"],
                "splits_summary": cman["splits"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    lrep["timestamp_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    lrep["files_filtered_out_by_leak_guard"] = int(lrep.get("files_filtered_out_by_leak_guard", 0)) + files_leak
    lrep["topup_repos_audited"] = len(new_repos)
    leak_path.write_text(json.dumps(lrep, indent=2), encoding="utf-8")

    print("\n=== Top-up Complete ===", flush=True)
    print(
        json.dumps(
            {
                "train_raw_bytes": cman["train_raw_bytes"],
                "train_category_ratios": cman["train_category_ratios"],
                "train_repo_count": cman["train_repo_count"],
                "repo_count": cman["repo_count"],
                "train_split": new_train_man["metadata"],
                "zero_leak_passed": lrep["zero_leak_passed"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
