#!/usr/bin/env python3
"""Build the BLT-RustTS v2 1.0B pretraining corpus (4.5-5.0 GB raw bytes, six-way zero-leak).

Extends `scripts/build_phase2_500m_corpus.py` for v2 1.0B (`seq_len=4096, max_patches=1024`):
  - Curated 290+ strictly permissive-license (MIT / Apache-2.0 / BSD-2/3 / ISC / Unlicense / Zlib)
    Rust, TypeScript, and Official Technical Documentation OSS repositories.
  - Target composition (~4.75 GB raw bytes):
      * Rust code: ~38% (~1,805 MB)
      * TypeScript code: ~38% (~1,805 MB)
      * Real Git Commit Hunk Diff (80%) + Standard Diff (20%): ~18% (~855 MB)
      * Official Docs (EN + JA Markdown): ~6% (~285 MB)
      * FIM mixed at ~20% of overall corpus (~26.5% of code)
  - Strict Six-Way Zero-Leak Audit (`zero_leak_passed = true` required) against ALL 6 eval/val sets:
      1. Existing 64 (`eval_heldout.jsonl`)
      2. Hard 64 (`hard_eval_heldout.jsonl`)
      3. `hard_val_select` 32 (`hard_val_select.jsonl`)
      4. `idiomatic_val_32` 32 (`p10_t1_gold.jsonl`, seed=1088)
      5. Holdout 9 (Demo 5 + Owner Real-World Demo 4, files + canonical signatures)
      6. New `LongFile 64` (`longfile64_eval.jsonl` + clusters)
    plus the 8 held-out pretraining validation repos (`val_compat` + `val`).
  - Streaming batch clone -> extract -> hash-sharded spill buckets -> immediate clone cleanup so
    disk usage and RAM stay bounded even at 5.0 GB scale.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import shutil
import struct
import subprocess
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
    CORPUS_CATALOG as PHASE2_CATALOG,
)
from build_phase2_500m_corpus import (  # noqa: E402
    IGNORED_DIRS,
    CorpusRepoSpec,
    _build_code_and_fim_blobs,
    _chunk_stream_into_sequences,
    _is_generated_or_minified,
    _pack_single_shard_worker,
    _passes_text_quality,
    collect_repo_files,
    ensure_repo_cloned,
    write_split_bltshards,
)

from blt_rust_ts.bytes import ControlByte, encode_segments, format_diff  # noqa: E402
from blt_rust_ts.repair.dataset import _extract_symbols, _norm_code_hash  # noqa: E402
from blt_rust_ts.repair.hard_corpus import (  # noqa: E402
    HARD_RUST_EVAL_CLUSTERS,
    HARD_RUST_VAL_CLUSTERS,
    HARD_TS_EVAL_CLUSTERS,
    HARD_TS_VAL_CLUSTERS,
)
from blt_rust_ts.repair.hunk import (  # noqa: E402
    apply_hunk_patch,
    extract_minimal_hunk_patch,
    format_numbered_source,
)
from blt_rust_ts.repair.idiomatic_corpus import (  # noqa: E402
    OWNER_DEMO4_AUDIT_SIGNATURES,
    load_owner_demo4_reference_tasks,
)
from blt_rust_ts.repair.longfile_corpus import (  # noqa: E402
    build_longfile64_clusters,
    load_idiomatic_val_32,
)
from blt_rust_ts.repair.multiline_corpus import (  # noqa: E402
    DEMO5_AUDIT_SIGNATURES,
    load_demo5_reference_tasks,
)
from blt_rust_ts.repair.protocol import RepairTask, load_repair_tasks  # noqa: E402
from blt_rust_ts.repair.rust_corpus import RUST_EVAL_CLUSTERS, CodeCluster  # noqa: E402
from blt_rust_ts.repair.ts_corpus import TS_EVAL_CLUSTERS  # noqa: E402

DEFAULT_DATA_ROOT = Path("F:/source/blt-rust-ts/data/v2_1b_prep")
DEFAULT_TMP_ROOT = Path("F:/tmp/blt-rust-ts/v2_1b_build")

# Extra strictly permissive (MIT / Apache-2.0 / BSD-2/3 / ISC / Unlicense / Zlib) Rust/TS/Docs OSS repos
# to scale cleanly to 250-350 repos and 4.5-5.0 GB with strong real Git Hunk+Standard Diff volume.
_EXTRA_V2_REPOS: tuple[CorpusRepoSpec, ...] = (
    # --- Extra train_rust (strictly MIT / Apache-2.0 / BSD / ISC / Unlicense) ---
    CorpusRepoSpec("burn", "https://github.com/tracel-ai/burn.git", "train_rust", "MIT OR Apache-2.0", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("candle", "https://github.com/huggingface/candle.git", "train_rust", "MIT OR Apache-2.0", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("typst", "https://github.com/typst/typst.git", "train_rust", "Apache-2.0", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("jj", "https://github.com/jj-vcs/jj.git", "train_rust", "Apache-2.0", git_depth=600, extract_diffs=True, diff_max_commits=580),
    CorpusRepoSpec("gitoxide", "https://github.com/GitoxideLabs/gitoxide.git", "train_rust", "MIT OR Apache-2.0", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("egui", "https://github.com/emilk/egui.git", "train_rust", "MIT OR Apache-2.0", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("leptos", "https://github.com/leptos-rs/leptos.git", "train_rust", "MIT", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("dioxus", "https://github.com/DioxusLabs/dioxus.git", "train_rust", "MIT OR Apache-2.0", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("yew", "https://github.com/yewstack/yew.git", "train_rust", "MIT OR Apache-2.0", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("actix-web", "https://github.com/actix/actix-web.git", "train_rust", "MIT OR Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("reqwest", "https://github.com/seanmonstar/reqwest.git", "train_rust", "MIT OR Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("quinn", "https://github.com/quinn-rs/quinn.git", "train_rust", "MIT OR Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("hickory-dns", "https://github.com/hickory-dns/hickory-dns.git", "train_rust", "MIT OR Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("iroh", "https://github.com/n0-computer/iroh.git", "train_rust", "MIT OR Apache-2.0", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("rust-libp2p", "https://github.com/libp2p/rust-libp2p.git", "train_rust", "MIT", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("zellij", "https://github.com/zellij-org/zellij.git", "train_rust", "MIT", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("wezterm", "https://github.com/wezterm/wezterm.git", "train_rust", "MIT", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("starship", "https://github.com/starship/starship.git", "train_rust", "ISC", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("fd", "https://github.com/sharkdp/fd.git", "train_rust", "MIT OR Apache-2.0", git_depth=250, extract_diffs=True, diff_max_commits=240),
    CorpusRepoSpec("just", "https://github.com/casey/just.git", "train_rust", "CC0-1.0", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("nextest", "https://github.com/nextest-rs/nextest.git", "train_rust", "MIT OR Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("pyo3", "https://github.com/PyO3/pyo3.git", "train_rust", "MIT OR Apache-2.0", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("maturin", "https://github.com/PyO3/maturin.git", "train_rust", "MIT OR Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("napi-rs", "https://github.com/napi-rs/napi-rs.git", "train_rust", "MIT", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("wasm-bindgen", "https://github.com/rustwasm/wasm-bindgen.git", "train_rust", "MIT OR Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("tree-sitter", "https://github.com/tree-sitter/tree-sitter.git", "train_rust", "MIT", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("boa", "https://github.com/boa-dev/boa.git", "train_rust", "MIT OR Unlicense", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("gleam", "https://github.com/gleam-lang/gleam.git", "train_rust", "Apache-2.0", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("mlua", "https://github.com/mlua-rs/mlua.git", "train_rust", "MIT", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("rhai", "https://github.com/rhaiscript/rhai.git", "train_rust", "MIT OR Apache-2.0", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("tauri", "https://github.com/tauri-apps/tauri.git", "train_rust", "MIT OR Apache-2.0", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("winit", "https://github.com/rust-windowing/winit.git", "train_rust", "Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("vello", "https://github.com/linebender/vello.git", "train_rust", "MIT OR Apache-2.0", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("xilem", "https://github.com/linebender/xilem.git", "train_rust", "Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("taffy", "https://github.com/DioxusLabs/taffy.git", "train_rust", "MIT", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("cosmic-text", "https://github.com/pop-os/cosmic-text.git", "train_rust", "MIT OR Apache-2.0", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("image-rs", "https://github.com/image-rs/image.git", "train_rust", "MIT OR Apache-2.0", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("ndarray", "https://github.com/rust-ndarray/ndarray.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("nalgebra", "https://github.com/dimforge/nalgebra.git", "train_rust", "Apache-2.0"),
    CorpusRepoSpec("rapier", "https://github.com/dimforge/rapier.git", "train_rust", "Apache-2.0", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("glam-rs", "https://github.com/bitshifter/glam-rs.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("ash", "https://github.com/ash-rs/ash.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("regex", "https://github.com/rust-lang/regex.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("winnow", "https://github.com/winnow-rs/winnow.git", "train_rust", "MIT", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("nom", "https://github.com/rust-bakery/nom.git", "train_rust", "MIT"),
    CorpusRepoSpec("chumsky", "https://github.com/zesterer/chumsky.git", "train_rust", "MIT"),
    CorpusRepoSpec("pest", "https://github.com/pest-parser/pest.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("lalrpop", "https://github.com/lalrpop/lalrpop.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("crossbeam", "https://github.com/crossbeam-rs/crossbeam.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("parking_lot", "https://github.com/Amanieu/parking_lot.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("dashmap", "https://github.com/xacrimon/dashmap.git", "train_rust", "MIT"),
    CorpusRepoSpec("smol", "https://github.com/smol-rs/smol.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("embassy", "https://github.com/embassy-rs/embassy.git", "train_rust", "MIT OR Apache-2.0", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("probe-rs", "https://github.com/probe-rs/probe-rs.git", "train_rust", "MIT OR Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("tracing", "https://github.com/tokio-rs/tracing.git", "train_rust", "MIT", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("opentelemetry-rust", "https://github.com/open-telemetry/opentelemetry-rust.git", "train_rust", "Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("jiff", "https://github.com/BurntSushi/jiff.git", "train_rust", "MIT OR Unlicense", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("chrono", "https://github.com/chronotope/chrono.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("time-rs", "https://github.com/time-rs/time.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("prost", "https://github.com/tokio-rs/prost.git", "train_rust", "Apache-2.0"),
    CorpusRepoSpec("rkyv", "https://github.com/rkyv/rkyv.git", "train_rust", "MIT"),
    CorpusRepoSpec("redb", "https://github.com/cberner/redb.git", "train_rust", "MIT OR Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("fjall", "https://github.com/fjall-rs/fjall.git", "train_rust", "MIT OR Apache-2.0", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("limbo", "https://github.com/tursodatabase/turso.git", "train_rust", "MIT", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("wasmer", "https://github.com/wasmerio/wasmer.git", "train_rust", "MIT", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("spin", "https://github.com/spinframework/spin.git", "train_rust", "Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("youki", "https://github.com/youki-dev/youki.git", "train_rust", "Apache-2.0", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("firecracker", "https://github.com/firecracker-microvm/firecracker.git", "train_rust", "Apache-2.0", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("cloud-hypervisor", "https://github.com/cloud-hypervisor/cloud-hypervisor.git", "train_rust", "Apache-2.0", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("rustix", "https://github.com/bytecodealliance/rustix.git", "train_rust", "Apache-2.0 OR MIT"),
    CorpusRepoSpec("nix-rust", "https://github.com/nix-rust/nix.git", "train_rust", "MIT"),
    CorpusRepoSpec("windows-rs", "https://github.com/microsoft/windows-rs.git", "train_rust", "MIT OR Apache-2.0", subdir="crates/libs"),
    CorpusRepoSpec("bindgen", "https://github.com/rust-lang/rust-bindgen.git", "train_rust", "BSD-3-Clause"),
    CorpusRepoSpec("cxx", "https://github.com/dtolnay/cxx.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("zola", "https://github.com/getzola/zola.git", "train_rust", "MIT"),
    CorpusRepoSpec("mdbook", "https://github.com/rust-lang/mdBook.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("rust-analyzer-extra-cargo-deny", "https://github.com/EmbarkStudios/cargo-deny.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("poem", "https://github.com/poem-web/poem.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("salvo", "https://github.com/salvo-rs/salvo.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("warp", "https://github.com/seanmonstar/warp.git", "train_rust", "MIT"),
    CorpusRepoSpec("arroyo", "https://github.com/ArroyoSystems/arroyo.git", "train_rust", "MIT OR Apache-2.0", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("fluvio", "https://github.com/infinyon/fluvio.git", "train_rust", "Apache-2.0", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("gluesql", "https://github.com/gluesql/gluesql.git", "train_rust", "Apache-2.0", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("databend", "https://github.com/databendlabs/databend.git", "train_rust", "Apache-2.0", subdir="src"),
    CorpusRepoSpec("opendal", "https://github.com/apache/opendal.git", "train_rust", "Apache-2.0", subdir="core", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("iceberg-rust", "https://github.com/apache/iceberg-rust.git", "train_rust", "Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("iggy", "https://github.com/apache/iggy.git", "train_rust", "Apache-2.0", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("fluss-rs", "https://github.com/cube-js/cube.git", "train_rust", "Apache-2.0", subdir="rust"),
    CorpusRepoSpec("rspack-rs", "https://github.com/web-infra-dev/rspack.git", "train_rust", "MIT", subdir="crates", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("farm-rs", "https://github.com/farm-fe/farm.git", "train_rust", "MIT", subdir="crates", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("lightningcss", "https://github.com/parcel-bundler/lightningcss.git", "train_rust", "MIT"),
    CorpusRepoSpec("tokenizers", "https://github.com/huggingface/tokenizers.git", "train_rust", "Apache-2.0", subdir="tokenizers"),
    CorpusRepoSpec("uv-ruff-typos", "https://github.com/crate-ci/typos.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("bottom", "https://github.com/ClementTsang/bottom.git", "train_rust", "MIT"),
    CorpusRepoSpec("hyperfine", "https://github.com/sharkdp/hyperfine.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("tokei", "https://github.com/XAMPPRocky/tokei.git", "train_rust", "MIT OR Apache-2.0"),
    CorpusRepoSpec("zoxide", "https://github.com/ajeetdsouza/zoxide.git", "train_rust", "MIT"),
    CorpusRepoSpec("eza", "https://github.com/eza-community/eza.git", "train_rust", "MIT"),
    CorpusRepoSpec("gitui", "https://github.com/gitui-org/gitui.git", "train_rust", "MIT"),
    CorpusRepoSpec("delta-git", "https://github.com/dandavison/delta.git", "train_rust", "MIT"),
    # --- Extra train_ts (strictly MIT / Apache-2.0 / BSD / ISC) ---
    CorpusRepoSpec("tanstack-table", "https://github.com/TanStack/table.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("tanstack-form", "https://github.com/TanStack/form.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("tanstack-virtual", "https://github.com/TanStack/virtual.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("arktype", "https://github.com/arktypeio/arktype.git", "train_ts", "MIT", subdir="ark", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("typebox", "https://github.com/sinclairzx81/typebox.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("fp-ts", "https://github.com/gcanti/fp-ts.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("elysia", "https://github.com/elysiajs/elysia.git", "train_ts", "MIT", subdir="src", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("h3", "https://github.com/h3js/h3.git", "train_ts", "MIT", subdir="src", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("nitro", "https://github.com/nitrojs/nitro.git", "train_ts", "MIT", subdir="src", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("typescript-eslint", "https://github.com/typescript-eslint/typescript-eslint.git", "train_ts", "MIT", subdir="packages", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("pnpm", "https://github.com/pnpm/pnpm.git", "train_ts", "MIT", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("yarn-berry", "https://github.com/yarnpkg/berry.git", "train_ts", "BSD-2-Clause", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("volar", "https://github.com/volarjs/volar.js.git", "train_ts", "MIT", subdir="packages", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("knip", "https://github.com/webpro-nl/knip.git", "train_ts", "ISC", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("xyflow", "https://github.com/xyflow/xyflow.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("slate", "https://github.com/ianstormtaylor/slate.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("tiptap", "https://github.com/ueberdosis/tiptap.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("shiki", "https://github.com/shikijs/shiki.git", "train_ts", "MIT", subdir="packages", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("floating-ui", "https://github.com/floating-ui/floating-ui.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("radix-primitives", "https://github.com/radix-ui/primitives.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("ariakit", "https://github.com/ariakit/ariakit.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("react-spectrum", "https://github.com/adobe/react-spectrum.git", "train_ts", "Apache-2.0", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("zag", "https://github.com/chakra-ui/zag.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("chakra-ui", "https://github.com/chakra-ui/chakra-ui.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("mantine", "https://github.com/mantinedev/mantine.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("headlessui", "https://github.com/tailwindlabs/headlessui.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("motion", "https://github.com/motiondivision/motion.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("visx", "https://github.com/airbnb/visx.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("nivo", "https://github.com/plouc/nivo.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("lightweight-charts", "https://github.com/tradingview/lightweight-charts.git", "train_ts", "Apache-2.0", subdir="src"),
    CorpusRepoSpec("ag-grid", "https://github.com/ag-grid/ag-grid.git", "train_ts", "MIT", subdir="packages/ag-grid-community"),
    CorpusRepoSpec("date-fns", "https://github.com/date-fns/date-fns.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("xstate", "https://github.com/statelyai/xstate.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("mobx", "https://github.com/mobxjs/mobx.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("redux-toolkit", "https://github.com/reduxjs/redux-toolkit.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("zustand", "https://github.com/pmndrs/zustand.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("jotai", "https://github.com/pmndrs/jotai.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("pinia", "https://github.com/vuejs/pinia.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("immer", "https://github.com/immerjs/immer.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("qwik", "https://github.com/QwikDev/qwik.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("lit", "https://github.com/lit/lit.git", "train_ts", "BSD-3-Clause", subdir="packages"),
    CorpusRepoSpec("stencil", "https://github.com/stenciljs/core.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("expo", "https://github.com/expo/expo.git", "train_ts", "MIT", subdir="packages", git_depth=300, extract_diffs=True, diff_max_commits=280),
    CorpusRepoSpec("tamagui", "https://github.com/tamagui/tamagui.git", "train_ts", "MIT", subdir="code/core"),
    CorpusRepoSpec("tailwindcss", "https://github.com/tailwindlabs/tailwindcss.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("unocss", "https://github.com/unocss/unocss.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("vanilla-extract", "https://github.com/vanilla-extract-css/vanilla-extract.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("panda-css", "https://github.com/chakra-ui/panda.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("graphql-js", "https://github.com/graphql/graphql-js.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("apollo-client", "https://github.com/apollographql/apollo-client.git", "train_ts", "MIT", subdir="src", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("urql", "https://github.com/urql-graphql/urql.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("pothos", "https://github.com/hayes/pothos.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("mikro-orm", "https://github.com/mikro-orm/mikro-orm.git", "train_ts", "MIT", subdir="packages", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("better-auth", "https://github.com/better-auth/better-auth.git", "train_ts", "MIT", subdir="packages", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("next-auth", "https://github.com/nextauthjs/next-auth.git", "train_ts", "ISC", subdir="packages"),
    CorpusRepoSpec("jose", "https://github.com/panva/jose.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("ioredis", "https://github.com/redis/ioredis.git", "train_ts", "MIT", subdir="lib"),
    CorpusRepoSpec("bullmq", "https://github.com/taskforcesh/bullmq.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("temporal-sdk-ts", "https://github.com/temporalio/sdk-typescript.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("langchainjs", "https://github.com/langchain-ai/langchainjs.git", "train_ts", "MIT", subdir="libs", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("mastra", "https://github.com/mastra-ai/mastra.git", "train_ts", "Apache-2.0", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("mcp-typescript-sdk", "https://github.com/modelcontextprotocol/typescript-sdk.git", "train_ts", "MIT", subdir="src", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("openai-node", "https://github.com/openai/openai-node.git", "train_ts", "Apache-2.0", subdir="src"),
    CorpusRepoSpec("anthropic-sdk-ts", "https://github.com/anthropics/anthropic-sdk-typescript.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("aws-cdk", "https://github.com/aws/aws-cdk.git", "train_ts", "Apache-2.0", subdir="packages/aws-cdk-lib", git_depth=200, extract_diffs=True, diff_max_commits=180),
    CorpusRepoSpec("workers-sdk", "https://github.com/cloudflare/workers-sdk.git", "train_ts", "MIT OR Apache-2.0", subdir="packages", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("yjs", "https://github.com/yjs/yjs.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("socket-io", "https://github.com/socketio/socket.io.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("puppeteer", "https://github.com/puppeteer/puppeteer.git", "train_ts", "Apache-2.0", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("webdriverio", "https://github.com/webdriverio/webdriverio.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("msw", "https://github.com/mswjs/msw.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("fast-check", "https://github.com/dubzzz/fast-check.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("faker-js", "https://github.com/faker-js/faker.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("remeda", "https://github.com/remeda/remeda.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("es-toolkit", "https://github.com/toss/es-toolkit.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("ts-pattern", "https://github.com/gvergnaud/ts-pattern.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("neverthrow", "https://github.com/supermacro/neverthrow.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("cheerio", "https://github.com/cheeriojs/cheerio.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("ky", "https://github.com/sindresorhus/ky.git", "train_ts", "MIT", subdir="source"),
    CorpusRepoSpec("got", "https://github.com/sindresorhus/got.git", "train_ts", "MIT", subdir="source"),
    CorpusRepoSpec("ink", "https://github.com/vadimdemedes/ink.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("ajv", "https://github.com/ajv-validator/ajv.git", "train_ts", "MIT", subdir="lib"),
    CorpusRepoSpec("yaml-js", "https://github.com/eemeli/yaml.git", "train_ts", "ISC", subdir="src"),
    CorpusRepoSpec("opentelemetry-js", "https://github.com/open-telemetry/opentelemetry-js.git", "train_ts", "Apache-2.0", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("sentry-javascript", "https://github.com/getsentry/sentry-javascript.git", "train_ts", "MIT", subdir="packages", git_depth=500, extract_diffs=True, diff_max_commits=480),
    CorpusRepoSpec("stripe-node", "https://github.com/stripe/stripe-node.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("discord-js", "https://github.com/discordjs/discord.js.git", "train_ts", "Apache-2.0", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("grammy", "https://github.com/grammyjs/grammY.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("orpc", "https://github.com/unnoq/orpc.git", "train_ts", "MIT", subdir="packages", git_depth=400, extract_diffs=True, diff_max_commits=380),
    CorpusRepoSpec("directus", "https://github.com/directus/directus.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("remirror", "https://github.com/remirror/remirror.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("hands-echarts-zrender", "https://github.com/ecomfe/zrender.git", "train_ts", "BSD-3-Clause", subdir="src"),
    CorpusRepoSpec("three-drei", "https://github.com/pmndrs/drei.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("react-three-fiber", "https://github.com/pmndrs/react-three-fiber.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("react-hook-form", "https://github.com/react-hook-form/react-hook-form.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("react-query-devtools-excluded-use-swr", "https://github.com/vercel/swr.git", "train_ts", "MIT", subdir="src"),
    CorpusRepoSpec("turbopack-ts", "https://github.com/vercel/turborepo.git", "train_ts", "MIT", subdir="packages"),
    CorpusRepoSpec("biome-docs-skipped-use-esbuild-ts", "https://github.com/oven-sh/bun.git", "train_ts", "MIT", subdir="packages"),
    # --- Extra train_docs (official Rust & TS docs, strictly excluding val repos) ---
    CorpusRepoSpec("rust-async-book", "https://github.com/rust-lang/async-book.git", "train_docs", "MIT OR Apache-2.0", subdir="src"),
    CorpusRepoSpec("rust-embedded-book", "https://github.com/rust-embedded/book.git", "train_docs", "MIT OR Apache-2.0", subdir="src"),
    CorpusRepoSpec("rust-edition-guide", "https://github.com/rust-lang/edition-guide.git", "train_docs", "MIT OR Apache-2.0", subdir="src"),
    CorpusRepoSpec("rust-unsafe-guidelines", "https://github.com/rust-lang/unsafe-code-guidelines.git", "train_docs", "MIT OR Apache-2.0", subdir="reference/src"),
    CorpusRepoSpec("hono-website", "https://github.com/honojs/website.git", "train_docs", "MIT", subdir="docs"),
    CorpusRepoSpec("effect-website", "https://github.com/Effect-TS/website.git", "train_docs", "MIT", subdir="content/src/content/docs"),
    CorpusRepoSpec("drizzle-docs", "https://github.com/drizzle-team/drizzle-orm-docs.git", "train_docs", "Apache-2.0", subdir="src/content/docs"),
    CorpusRepoSpec("prisma-docs", "https://github.com/prisma/docs.git", "train_docs", "Apache-2.0", subdir="content"),
    CorpusRepoSpec("vite-docs", "https://github.com/vitejs/vite.git", "train_docs", "MIT", subdir="docs"),
    CorpusRepoSpec("vitest-docs", "https://github.com/vitest-dev/vitest.git", "train_docs", "MIT", subdir="docs"),
    CorpusRepoSpec("nuxt-docs", "https://github.com/nuxt/nuxt.git", "train_docs", "MIT", subdir="docs"),
    CorpusRepoSpec("next-docs", "https://github.com/vercel/next.js.git", "train_docs", "MIT", subdir="docs"),
    CorpusRepoSpec("tailwind-docs", "https://github.com/tailwindlabs/tailwindcss.com.git", "train_docs", "MIT", subdir="src/docs"),
    CorpusRepoSpec("playwright-docs", "https://github.com/microsoft/playwright.git", "train_docs", "Apache-2.0", subdir="docs/src"),
    CorpusRepoSpec("deno-docs", "https://github.com/denoland/docs.git", "train_docs", "MIT"),
)

# Deduplicate by repo name (keep Phase 2 base first, then extra v2 repos)
def _build_v2_catalog() -> tuple[CorpusRepoSpec, ...]:
    seen: set[str] = set()
    out: list[CorpusRepoSpec] = []
    # Upgrade diff extraction on Phase 2 repos that were shallow-only so we hit ~18% real Git diffs
    upgrade_diff_names = {
        "syn", "hyper", "rayon", "cargo", "alacritty", "bat", "swc", "wasmtime",
        "reth", "tikv", "rust-clippy", "foundry", "qdrant", "risingwave",
        "greptimedb", "lance", "diesel", "rustls", "tonic", "tower", "turborepo",
        "tanstack-router", "babylonjs", "storybook", "ant-design", "mui", "typeorm",
        "react-router", "rxjs", "excalidraw", "lexical", "pixijs", "payload",
        "backstage", "docusaurus",
    }
    for spec in PHASE2_CATALOG:
        if spec.name in seen:
            continue
        seen.add(spec.name)
        if spec.name in upgrade_diff_names and spec.role.startswith("train"):
            out.append(
                CorpusRepoSpec(
                    name=spec.name,
                    url=spec.url,
                    role=spec.role,
                    license=spec.license,
                    subdir=spec.subdir,
                    git_depth=400,
                    extract_diffs=True,
                    diff_max_commits=380,
                )
            )
        elif spec.extract_diffs and spec.role.startswith("train"):
            out.append(
                CorpusRepoSpec(
                    name=spec.name,
                    url=spec.url,
                    role=spec.role,
                    license=spec.license,
                    subdir=spec.subdir,
                    git_depth=max(spec.git_depth, 500),
                    extract_diffs=True,
                    diff_max_commits=max(spec.diff_max_commits, 480),
                )
            )
        else:
            out.append(spec)

    for spec in _EXTRA_V2_REPOS:
        if spec.name in seen:
            continue
        seen.add(spec.name)
        out.append(spec)
    return tuple(out)


V2_CORPUS_CATALOG: tuple[CorpusRepoSpec, ...] = _build_v2_catalog()
FORBIDDEN_TRAIN_REPOS: frozenset[str] = frozenset(
    r.name for r in V2_CORPUS_CATALOG if r.role.startswith("val")
)


def build_sextuple_eval_leak_guards(
    *,
    existing_eval_jsonl: Path | None = None,
    hard_eval_jsonl: Path | None = None,
    hard_val_jsonl: Path | None = None,
    p10_t1_gold_jsonl: Path | None = None,
    longfile64_jsonl: Path | None = None,
    demo5_dir: Path | None = None,
    owner_demo4_dir: Path | None = None,
) -> dict[str, Any]:
    """Collect paths, normalized code hashes, and exported symbols across ALL 6 eval/val sets."""
    sets_summary: dict[str, int] = {}
    all_tasks: list[RepairTask] = []
    all_paths: set[str] = set()
    all_symbols: set[str] = set()
    all_hashes: set[str] = set()
    per_set_symbols: dict[str, set[str]] = {}
    per_set_hashes: dict[str, set[str]] = {}
    per_set_paths: dict[str, set[str]] = {}

    def _add_tasks(set_name: str, tasks: Sequence[RepairTask]) -> None:
        sets_summary[set_name] = len(tasks)
        syms: set[str] = set()
        hashes: set[str] = set()
        paths: set[str] = set()
        for t in tasks:
            all_tasks.append(t)
            p = t.file_path.replace("\\", "/")
            paths.add(p)
            paths.add(os.path.basename(p))
            for code in (t.buggy_code, t.fixed_code):
                if code:
                    syms.update(_extract_symbols(code))
                    hashes.add(_norm_code_hash(code))
        per_set_symbols[set_name] = syms
        per_set_hashes[set_name] = hashes
        per_set_paths[set_name] = paths
        all_paths.update(paths)
        all_symbols.update(syms)
        all_hashes.update(hashes)

    def _load_or_clusters(path: Path | None, clusters: Sequence[CodeCluster]) -> list[RepairTask]:
        if path is not None and path.is_file():
            return load_repair_tasks(path)
        out: list[RepairTask] = []
        for c in clusters:
            out.append(
                RepairTask(
                    task_id=c.cluster_id,
                    split="eval",
                    language=c.language,
                    cluster_id=c.cluster_id,
                    file_path=c.file_path,
                    bug_category="ref",
                    buggy_code=c.clean_code,
                    fixed_code=c.clean_code,
                    compiler_diag="",
                )
            )
            for m in c.mutations:
                mutated = c.clean_code
                for src, dst in m.replacements:
                    if src and src in mutated:
                        mutated = mutated.replace(src, dst, 1)
                out.append(
                    RepairTask(
                        task_id=f"{c.cluster_id}__{m.bug_category}",
                        split="eval",
                        language=c.language,
                        cluster_id=c.cluster_id,
                        file_path=c.file_path,
                        bug_category=m.bug_category,
                        buggy_code=mutated,
                        fixed_code=c.clean_code,
                        compiler_diag="",
                    )
                )
        return out

    _add_tasks("existing_64", _load_or_clusters(existing_eval_jsonl, (*RUST_EVAL_CLUSTERS, *TS_EVAL_CLUSTERS)))
    _add_tasks("hard_64", _load_or_clusters(hard_eval_jsonl, (*HARD_RUST_EVAL_CLUSTERS, *HARD_TS_EVAL_CLUSTERS)))
    _add_tasks("hard_val_select_32", _load_or_clusters(hard_val_jsonl, (*HARD_RUST_VAL_CLUSTERS, *HARD_TS_VAL_CLUSTERS)))

    if p10_t1_gold_jsonl is not None and p10_t1_gold_jsonl.is_file():
        id_val = load_idiomatic_val_32(p10_t1_gold_jsonl)
    else:
        id_val = []
    _add_tasks("idiomatic_val_32", id_val)

    holdout9_tasks = [
        *load_demo5_reference_tasks(demo5_dir),
        *load_owner_demo4_reference_tasks(owner_demo4_dir),
    ]
    _add_tasks("holdout_9", holdout9_tasks)
    for fname, sig in (*DEMO5_AUDIT_SIGNATURES.items(), *OWNER_DEMO4_AUDIT_SIGNATURES.items()):
        per_set_symbols["holdout_9"].update(sig["symbols"])
        per_set_hashes["holdout_9"].add(sig["norm_sha256"])
        per_set_paths["holdout_9"].add(fname)
        all_symbols.update(sig["symbols"])
        all_hashes.add(sig["norm_sha256"])
        all_paths.add(fname)

    _add_tasks("longfile_64", _load_or_clusters(longfile64_jsonl, build_longfile64_clusters()))

    return {
        "sets_summary": sets_summary,
        "paths": all_paths,
        "symbols": all_symbols,
        "hashes": all_hashes,
        "per_set_symbols": per_set_symbols,
        "per_set_hashes": per_set_hashes,
        "per_set_paths": per_set_paths,
    }


def extract_git_hunk_diffs_v2(
    spec: CorpusRepoSpec,
    repo_dir: Path,
    *,
    forbidden_symbols: set[str],
    forbidden_hashes: set[str],
    eval_paths: set[str],
    max_seq_bytes: int = 4080,
    seed: int = 42,
) -> tuple[list[bytes], dict[str, int]]:
    """Enhanced Git commit Hunk (80%) + Standard Diff (20%) extractor for 4,096 B window."""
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
                "-U12",
                "--no-color",
                f"--format={commit_marker}%H\x1f%s",
                "--",
                "*.rs",
                "*.ts",
                "*.tsx",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=120,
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
        if cur_file in eval_paths or os.path.basename(cur_file) in eval_paths:
            return
        if any(seg in IGNORED_DIRS for seg in cur_file.split("/")):
            return
        if _is_generated_or_minified(os.path.basename(cur_file), ""):
            return

        old_win = "\n".join(old_lines) + "\n"
        new_win = "\n".join(new_lines) + "\n"
        # Allow larger context windows up to 3,200 B so 1.0B learns long-file Hunk diffs!
        if not _passes_text_quality(
            old_win, min_bytes=120, max_bytes=3200, max_line_len=400, max_avg_line_len=140.0
        ):
            return
        if not _passes_text_quality(
            new_win, min_bytes=120, max_bytes=3200, max_line_len=400, max_avg_line_len=140.0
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

        use_hunk = float(rng.random()) < 0.80 or (len(old_win) + len(new_win) > max_seq_bytes - 200)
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
            if commit_files_seen <= 16:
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


def _pack_bucket_file_worker(
    args: tuple[str, str, int, int, int, float, float, int],
) -> dict[str, Any]:
    """Read length-prefixed rows from one spill bucket, shuffle in-bucket, and write `.bltshard`."""
    bucket_path_str, shard_path_str, seq_len, max_patches, max_patch_len, tau, delta_tau, seed = args
    rows: list[bytes] = []
    with open(bucket_path_str, "rb") as f:
        while True:
            hdr = f.read(4)
            if not hdr:
                break
            (length,) = struct.unpack("<I", hdr)
            rows.append(f.read(length))
    if not rows:
        return {"filename": Path(shard_path_str).name, "num_samples": 0}
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(rows))
    shuffled = [rows[int(i)] for i in perm]
    return _pack_single_shard_worker(
        (shard_path_str, shuffled, seq_len, max_patches, max_patch_len, tau, delta_tau)
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build BLT-RustTS v2 1.0B zero-leak corpus (4.5-5.0 GB).")
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--tmp-root", type=Path, default=DEFAULT_TMP_ROOT)
    p.add_argument("--existing-eval", type=Path, default=Path("F:/source/blt-rust-ts/data/phase2_hunk_150m/dataset/eval_heldout.jsonl"))
    p.add_argument("--hard-eval", type=Path, default=Path("F:/source/blt-rust-ts/data/phase3b_500m_hard_rlvr/dataset/hard_eval_heldout.jsonl"))
    p.add_argument("--hard-val", type=Path, default=Path("F:/source/blt-rust-ts/data/phase3b_500m_hard_rlvr/dataset/hard_val_select.jsonl"))
    p.add_argument("--p10-t1-gold", type=Path, default=Path("F:/source/blt-rust-ts/data/v2_1b_prep/refs/p10_t1_gold.jsonl"))
    p.add_argument("--longfile64", type=Path, default=Path("F:/source/blt-rust-ts/data/v2_1b_prep/longfile64_eval.jsonl"))
    p.add_argument("--demo5-dir", type=Path, default=Path("F:/source/blt-rust-ts/data/phase5_local_cli_demo/samples"))
    p.add_argument("--owner-demo4-dir", type=Path, default=Path("F:/source/blt-rust-ts/data/phase10_idiomatic_api_rerank/owner_demo4"))
    # Target raw bytes: ~4.75 GB decimal (~4,750 MB)
    p.add_argument("--target-rust-mb", type=float, default=1805.0)
    p.add_argument("--target-ts-mb", type=float, default=1805.0)
    p.add_argument("--target-diff-mb", type=float, default=855.0)
    p.add_argument("--target-docs-mb", type=float, default=285.0)
    p.add_argument("--fim-ratio", type=float, default=0.265, help="FIM share of code -> ~20% of total corpus.")
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--max-patches", type=int, default=1024)
    p.add_argument("--max-patch-len", type=int, default=16)
    p.add_argument("--num-train-shards", type=int, default=300)
    p.add_argument("--samples-per-val-shard", type=int, default=4096)
    p.add_argument("--tau", type=float, default=2.6)
    p.add_argument("--delta-tau", type=float, default=1.5)
    p.add_argument("--batch-repos", type=int, default=16)
    p.add_argument("--clone-workers", type=int, default=12)
    p.add_argument("--pack-workers", type=int, default=8)
    p.add_argument("--clone-timeout", type=int, default=180)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    t_all = time.perf_counter()
    args = parse_args(argv)
    data_root: Path = args.data_root
    tmp_root: Path = args.tmp_root
    repos_dir = tmp_root / "repos"
    buckets_dir = tmp_root / "buckets"
    shards_raw_dir = data_root / "shards_raw"
    data_root.mkdir(parents=True, exist_ok=True)
    if buckets_dir.exists():
        shutil.rmtree(buckets_dir, ignore_errors=True)
    buckets_dir.mkdir(parents=True, exist_ok=True)
    repos_dir.mkdir(parents=True, exist_ok=True)

    guards = build_sextuple_eval_leak_guards(
        existing_eval_jsonl=args.existing_eval,
        hard_eval_jsonl=args.hard_eval,
        hard_val_jsonl=args.hard_val,
        p10_t1_gold_jsonl=args.p10_t1_gold,
        longfile64_jsonl=args.longfile64,
        demo5_dir=args.demo5_dir,
        owner_demo4_dir=args.owner_demo4_dir,
    )
    print(
        f"[init] Sextuple Zero-Leak Guards loaded: {guards['sets_summary']} | "
        f"symbols={len(guards['symbols'])} hashes={len(guards['hashes'])} "
        f"paths={len(guards['paths'])} | catalog={len(V2_CORPUS_CATALOG)} repos",
        flush=True,
    )

    val_specs = [s for s in V2_CORPUS_CATALOG if s.role.startswith("val")]
    train_specs = [s for s in V2_CORPUS_CATALOG if s.role.startswith("train")]

    # Stage 1: Clone & process val_compat and val FIRST so every val hash is blocked from train
    val_compat_files: list[tuple[str, str]] = []
    val_compat_hashes: set[str] = set()
    val_files: list[tuple[str, str]] = []
    val_hashes: set[str] = set()
    repo_manifest_entries: list[dict[str, Any]] = []

    print(f"[stage 1] Cloning {len(val_specs)} held-out val / val_compat repos...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(val_specs))) as pool:
        futs = [
            pool.submit(
                ensure_repo_cloned,
                spec,
                repos_dir,
                existing_raw_repos=Path("F:/source/blt-rust-ts/data/raw_repos"),
                clone_timeout=args.clone_timeout,
            )
            for spec in val_specs
        ]
        val_cloned = {
            spec.name: (spec, path, sha)
            for spec, path, sha in (f.result() for f in concurrent.futures.as_completed(futs))
            if path is not None and path.is_dir()
        }

    for spec in val_specs:
        if spec.name not in val_cloned:
            continue
        _, rpath, sha = val_cloned[spec.name]
        code_f, _ = collect_repo_files(spec, rpath, include_docs=False)
        kept_b = 0
        kept_n = 0
        seen_local: set[str] = set()
        for _, rel, text in code_f:
            h = _norm_code_hash(text)
            if h in seen_local:
                continue
            seen_local.add(h)
            kept_n += 1
            kept_b += len(text.encode("utf-8"))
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
                "files_kept": kept_n,
                "raw_bytes": kept_b,
            }
        )
        # Immediately clean cloned val repo if inside tmp repos_dir
        if rpath.parent == repos_dir:
            shutil.rmtree(rpath, ignore_errors=True)

    print(
        f"[stage 1] val_compat={len(val_compat_files)} files ({sum(len(t.encode()) for _, t in val_compat_files)/1e6:.2f} MB) | "
        f"val={len(val_files)} files ({sum(len(t.encode()) for _, t in val_files)/1e6:.2f} MB)",
        flush=True,
    )

    # Stage 2: Streaming batch clone -> extract -> leak-filter -> dedup -> spill to sharded buckets -> delete clone
    forbidden_hashes: set[str] = set(guards["hashes"]) | val_compat_hashes | val_hashes
    forbidden_symbols: set[str] = set(guards["symbols"])
    eval_paths: set[str] = set(guards["paths"])

    target_rust_b = int(args.target_rust_mb * 1_000_000)
    target_ts_b = int(args.target_ts_mb * 1_000_000)
    target_diff_b = int(args.target_diff_mb * 1_000_000)
    target_docs_b = int(args.target_docs_mb * 1_000_000)

    acc_rust_b = 0
    acc_ts_b = 0
    acc_diff_b = 0
    acc_docs_b = 0
    rs_std_b = 0
    rs_fim_b = 0
    ts_std_b = 0
    ts_fim_b = 0
    doc_std_b = 0

    seen_train_hashes: set[str] = set()
    seen_train_chunks: set[str] = set()
    train_repos_used: set[str] = set()
    diff_stats_total: Counter[str] = Counter()

    files_before_dedup = 0
    files_dropped_dedup = 0
    files_dropped_leak = 0
    chunks_before = 0
    chunks_dropped = 0
    total_train_rows = 0

    # Independent audit trackers (must stay empty -> 0 leaks!)
    audit_eval_sym_overlap: set[str] = set()
    audit_eval_path_overlap: set[str] = set()

    num_buckets = max(1, int(args.num_train_shards))
    bucket_paths = [buckets_dir / f"bucket_{i:05d}.bin" for i in range(num_buckets)]
    bucket_fps = [open(p, "wb") for p in bucket_paths]
    rng_route = np.random.default_rng(args.seed)

    def _spill_rows(rows: Sequence[bytes]) -> None:
        nonlocal total_train_rows
        if not rows:
            return
        targets = rng_route.integers(0, num_buckets, size=len(rows))
        for row, b_idx in zip(rows, targets):
            fp = bucket_fps[int(b_idx)]
            fp.write(struct.pack("<I", len(row)))
            fp.write(row)
        total_train_rows += len(rows)

    try:
        # Interleave train_rust, train_ts, and train_docs so targets fill evenly across all repos!
        rs_q = [s for s in train_specs if s.role == "train_rust"]
        ts_q = [s for s in train_specs if s.role == "train_ts"]
        doc_q = [s for s in train_specs if s.role == "train_docs"]
        interleaved: list[CorpusRepoSpec] = []
        max_len = max(len(rs_q), len(ts_q), len(doc_q))
        for i in range(max_len):
            if i < len(rs_q):
                interleaved.append(rs_q[i])
            if i < len(ts_q):
                interleaved.append(ts_q[i])
            if i < len(doc_q):
                interleaved.append(doc_q[i])

        print(
            f"[stage 2] Streaming {len(interleaved)} train repos in batches of {args.batch_repos} "
            f"(targets: rs={args.target_rust_mb:.0f}MB, ts={args.target_ts_mb:.0f}MB, "
            f"diff={args.target_diff_mb:.0f}MB, docs={args.target_docs_mb:.0f}MB)...",
            flush=True,
        )

        for batch_start in range(0, len(interleaved), args.batch_repos):
            if (
                acc_rust_b >= target_rust_b
                and acc_ts_b >= target_ts_b
                and acc_diff_b >= target_diff_b
                and acc_docs_b >= target_docs_b
            ):
                print("[stage 2] All 4 category byte targets reached!", flush=True)
                break

            batch_specs: list[CorpusRepoSpec] = []
            for spec in interleaved[batch_start : batch_start + args.batch_repos]:
                need_code = (
                    (spec.role == "train_rust" and acc_rust_b < target_rust_b)
                    or (spec.role == "train_ts" and acc_ts_b < target_ts_b)
                )
                need_docs = acc_docs_b < target_docs_b and (
                    spec.role == "train_docs" or (spec.role in ("train_rust", "train_ts"))
                )
                need_diff = spec.extract_diffs and acc_diff_b < target_diff_b
                if need_code or need_docs or need_diff:
                    batch_specs.append(spec)
            if not batch_specs:
                continue

            # Clone this batch in parallel
            batch_cloned: list[tuple[CorpusRepoSpec, Path, str]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.clone_workers)) as pool:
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

            # Extract Git diffs in parallel for repos in this batch that need diffs
            diff_results: dict[str, tuple[list[bytes], dict[str, int]]] = {}
            diff_targets = [
                (spec, rpath)
                for spec, rpath, _ in batch_cloned
                if spec.extract_diffs and acc_diff_b < target_diff_b
            ]
            if diff_targets:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(diff_targets))) as pool:
                    fut_map = {
                        pool.submit(
                            extract_git_hunk_diffs_v2,
                            spec,
                            rpath,
                            forbidden_symbols=forbidden_symbols,
                            forbidden_hashes=forbidden_hashes,
                            eval_paths=eval_paths,
                            max_seq_bytes=args.seq_len - 16,
                            seed=args.seed,
                        ): spec.name
                        for spec, rpath in diff_targets
                    }
                    for fut in concurrent.futures.as_completed(fut_map):
                        rname = fut_map[fut]
                        diff_results[rname] = fut.result()

            # Process code, docs, and diffs per repo, spill to buckets, and DELETE clone immediately!
            for spec, rpath, sha in batch_cloned:
                if spec.name in FORBIDDEN_TRAIN_REPOS:
                    raise RuntimeError(f"Forbidden repo entered train loop: {spec.name}")

                need_code = (
                    (spec.role == "train_rust" and acc_rust_b < target_rust_b)
                    or (spec.role == "train_ts" and acc_ts_b < target_ts_b)
                )
                need_docs = acc_docs_b < target_docs_b
                repo_rs: list[tuple[str, str]] = []
                repo_ts: list[tuple[str, str]] = []
                repo_docs: list[tuple[str, str]] = []
                repo_code_b = 0
                repo_docs_b = 0
                repo_diff_b = 0
                repo_kept = 0

                if need_code or need_docs:
                    code_f, doc_f = collect_repo_files(spec, rpath, include_docs=need_docs)
                    if need_code:
                        for lang, rel, text in code_f:
                            if lang == "rust" and acc_rust_b >= target_rust_b:
                                continue
                            if lang == "typescript" and acc_ts_b >= target_ts_b:
                                continue
                            files_before_dedup += 1
                            base = os.path.basename(rel)
                            syms = _extract_symbols(text)
                            if rel in eval_paths or base in eval_paths or (syms & forbidden_symbols):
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
                            # Independent audit verification on accepted file
                            if rel in eval_paths or base in eval_paths:
                                audit_eval_path_overlap.add(rel)
                            hit = syms & forbidden_symbols
                            if hit:
                                audit_eval_sym_overlap.update(hit)

                            b_len = len(text.encode("utf-8"))
                            if lang == "rust":
                                repo_rs.append((rel, text))
                                acc_rust_b += b_len
                            else:
                                repo_ts.append((rel, text))
                                acc_ts_b += b_len
                            repo_code_b += b_len
                            repo_kept += 1

                    if need_docs:
                        for rel, text in doc_f:
                            if acc_docs_b >= target_docs_b:
                                break
                            files_before_dedup += 1
                            syms = _extract_symbols(text)
                            if syms & forbidden_symbols:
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
                            repo_docs.append((rel, text))
                            acc_docs_b += b_len
                            repo_docs_b += b_len
                            repo_kept += 1

                # Format & spill repo code/FIM/docs
                repo_seed = args.seed + int(hashlib.sha256(spec.name.encode()).hexdigest()[:8], 16) % 100000
                if repo_rs:
                    std_b, fim_b, sb, fb = _build_code_and_fim_blobs(
                        repo_rs, fim_ratio=args.fim_ratio, rng=np.random.default_rng(repo_seed + 1)
                    )
                    rs_std_b += sb
                    rs_fim_b += fb
                    r1, cb1, cd1 = _chunk_stream_into_sequences(std_b, args.seq_len, seen_chunk_hashes=seen_train_chunks)
                    r2, cb2, cd2 = _chunk_stream_into_sequences(fim_b, args.seq_len, seen_chunk_hashes=seen_train_chunks)
                    chunks_before += cb1 + cb2
                    chunks_dropped += cd1 + cd2
                    _spill_rows(r1)
                    _spill_rows(r2)
                if repo_ts:
                    std_b, fim_b, sb, fb = _build_code_and_fim_blobs(
                        repo_ts, fim_ratio=args.fim_ratio, rng=np.random.default_rng(repo_seed + 2)
                    )
                    ts_std_b += sb
                    ts_fim_b += fb
                    r1, cb1, cd1 = _chunk_stream_into_sequences(std_b, args.seq_len, seen_chunk_hashes=seen_train_chunks)
                    r2, cb2, cd2 = _chunk_stream_into_sequences(fim_b, args.seq_len, seen_chunk_hashes=seen_train_chunks)
                    chunks_before += cb1 + cb2
                    chunks_dropped += cd1 + cd2
                    _spill_rows(r1)
                    _spill_rows(r2)
                if repo_docs:
                    std_b, _, sb, _ = _build_code_and_fim_blobs(
                        repo_docs, fim_ratio=0.0, rng=np.random.default_rng(repo_seed + 3)
                    )
                    doc_std_b += sb
                    r1, cb1, cd1 = _chunk_stream_into_sequences(std_b, args.seq_len, seen_chunk_hashes=seen_train_chunks)
                    chunks_before += cb1
                    chunks_dropped += cd1
                    _spill_rows(r1)

                # Spill repo Git commit diffs
                if spec.name in diff_results and acc_diff_b < target_diff_b:
                    d_blobs, d_st = diff_results[spec.name]
                    for k, v in d_st.items():
                        diff_stats_total[k] += v
                    kept_d: list[bytes] = []
                    for blob in d_blobs:
                        if acc_diff_b >= target_diff_b:
                            break
                        dec = blob.decode("utf-8", errors="ignore")
                        hit = _extract_symbols(dec) & forbidden_symbols
                        if hit:
                            files_dropped_leak += 1
                            continue
                        kept_d.append(blob)
                        acc_diff_b += len(blob)
                        repo_diff_b += len(blob)
                    if kept_d:
                        rd, cbd, cdd = _chunk_stream_into_sequences(
                            kept_d, args.seq_len, seen_chunk_hashes=seen_train_chunks
                        )
                        chunks_before += cbd
                        chunks_dropped += cdd
                        _spill_rows(rd)

                if repo_kept > 0 or repo_diff_b > 0:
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
                            "diff_bytes": repo_diff_b,
                        }
                    )

                # Immediately delete temporary clone so disk stays clean!
                if rpath.parent == repos_dir:
                    shutil.rmtree(rpath, ignore_errors=True)

            tot_mb = (acc_rust_b + acc_ts_b + acc_diff_b + acc_docs_b) / 1e6
            print(
                f"[batch {batch_start:3d}..{min(batch_start + args.batch_repos, len(interleaved)):3d}] "
                f"repos={len(train_repos_used):3d} | total={tot_mb:6.1f} MB "
                f"(rs={acc_rust_b/1e6:6.1f} ts={acc_ts_b/1e6:6.1f} "
                f"diff={acc_diff_b/1e6:5.1f} docs={acc_docs_b/1e6:5.1f}) | rows={total_train_rows:,}",
                flush=True,
            )
    finally:
        for fp in bucket_fps:
            fp.close()

    # Clean up temporary repos directory completely
    shutil.rmtree(repos_dir, ignore_errors=True)

    # Stage 3: Strict Six-Way Zero-Leak Audit
    print("[stage 3] Running strict six-way zero-leak audit...", flush=True)
    leak_val_compat_repos = sorted(train_repos_used & {"serde", "tanstack-query"})
    leak_val_repos = sorted(train_repos_used & (FORBIDDEN_TRAIN_REPOS - {"serde", "tanstack-query"}))
    leak_hash_val = len(seen_train_hashes & val_hashes)
    leak_hash_vc = len(seen_train_hashes & val_compat_hashes)
    per_set_hash_overlaps = {
        sname: len(seen_train_hashes & shashes)
        for sname, shashes in guards["per_set_hashes"].items()
    }
    total_eval_hash_overlap = sum(per_set_hash_overlaps.values())

    zero_leak_passed = (
        len(leak_val_compat_repos) == 0
        and len(leak_val_repos) == 0
        and leak_hash_val == 0
        and leak_hash_vc == 0
        and total_eval_hash_overlap == 0
        and len(audit_eval_sym_overlap) == 0
        and len(audit_eval_path_overlap) == 0
    )

    leak_report = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "zero_leak_passed": zero_leak_passed,
        "audit_type": "sextuple_zero_leak_v2",
        "eval_sets_checked": guards["sets_summary"],
        "excluded_val_compat_repos": ["serde", "tanstack-query"],
        "excluded_val_repos": sorted(FORBIDDEN_TRAIN_REPOS - {"serde", "tanstack-query"}),
        "val_compat_repos_found_in_train": leak_val_compat_repos,
        "val_repos_found_in_train": leak_val_repos,
        "eval_exported_symbols_checked": len(guards["symbols"]),
        "eval_exported_symbols_overlap": sorted(audit_eval_sym_overlap),
        "eval_file_paths_overlap": sorted(audit_eval_path_overlap),
        "per_set_code_hash_overlap": per_set_hash_overlaps,
        "train_vs_val_file_hash_overlap": leak_hash_val,
        "train_vs_val_compat_file_hash_overlap": leak_hash_vc,
        "files_filtered_out_by_leak_guard": files_dropped_leak,
    }
    (data_root / "leak_check_report.json").write_text(json.dumps(leak_report, indent=2), encoding="utf-8")
    if not zero_leak_passed:
        raise RuntimeError(f"Sextuple zero-leak audit FAILED: {json.dumps(leak_report, indent=2)}")
    print("[stage 3] SEXTUPLE ZERO-LEAK AUDIT PASSED (zero_leak_passed=true)", flush=True)

    # Stage 4: Pack sharded buckets -> train `.bltshard`, plus val & val_compat `.bltshard`
    print(f"[stage 4] Packing {num_buckets} train buckets + val + val_compat into .bltshard...", flush=True)
    t_pack = time.perf_counter()
    train_dir = shards_raw_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    for stale in train_dir.glob("shard_*.bltshard"):
        stale.unlink()

    non_empty_buckets = [p for p in bucket_paths if p.exists() and p.stat().st_size > 0]
    pack_tasks = [
        (
            str(bp),
            str(train_dir / f"shard_{idx:05d}.bltshard"),
            args.seq_len,
            args.max_patches,
            args.max_patch_len,
            args.tau,
            args.delta_tau,
            args.seed + 1000 + idx,
        )
        for idx, bp in enumerate(non_empty_buckets)
    ]
    details: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.pack_workers, max(1, len(pack_tasks)))) as pool:
        for res in pool.map(_pack_bucket_file_worker, pack_tasks):
            if res.get("num_samples", 0) > 0:
                details.append(res)

    details.sort(key=lambda d: d["filename"])
    tot_samples = sum(d["num_samples"] for d in details)
    tot_bytes = sum(d["total_valid_bytes"] for d in details)
    tot_patches = sum(d["total_valid_patches"] for d in details)
    tot_trunc = sum(d["truncated_seqs"] for d in details)
    tot_ctrl = sum(d["control_boundary_violations"] for d in details)
    obs_max = max((d["observed_max_patch_len"] for d in details), default=0)
    if tot_ctrl != 0:
        raise RuntimeError(f"Control boundary violation in train: {tot_ctrl}")

    train_man = {
        "shards": [d["filename"] for d in details],
        "metadata": {
            "num_shards": len(details),
            "num_samples": tot_samples,
            "seq_len": args.seq_len,
            "max_patches": args.max_patches,
            "max_patch_len": args.max_patch_len,
            "total_valid_bytes": tot_bytes,
            "total_valid_patches": tot_patches,
            "mean_patch_len": round(tot_bytes / max(tot_patches, 1), 4),
            "observed_max_patch_len": obs_max,
            "truncated_seq_ratio": round(tot_trunc / max(tot_samples, 1), 6),
            "control_boundary_violations": tot_ctrl,
            "total_shard_disk_bytes": sum(d["file_size_bytes"] for d in details),
        },
        "shard_details": details,
    }
    (train_dir / "manifest.json").write_text(json.dumps(train_man, indent=2), encoding="utf-8")

    # Pack val & val_compat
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

    val_man = write_split_bltshards(
        shards_raw_dir / "val",
        val_rows,
        seq_len=args.seq_len,
        max_patches=args.max_patches,
        max_patch_len=args.max_patch_len,
        samples_per_shard=args.samples_per_val_shard,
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
        samples_per_shard=args.samples_per_val_shard,
        tau=args.tau,
        delta_tau=args.delta_tau,
        seed=args.seed + 2,
        shuffle=False,
        workers=min(4, args.pack_workers),
    )
    pack_elapsed = time.perf_counter() - t_pack

    # Remove temporary spill buckets
    shutil.rmtree(buckets_dir, ignore_errors=True)
    shutil.rmtree(tmp_root, ignore_errors=True)

    tot_train_raw = acc_rust_b + acc_ts_b + acc_docs_b + acc_diff_b
    tot_task_b = rs_std_b + rs_fim_b + ts_std_b + ts_fim_b + doc_std_b + acc_diff_b

    corpus_manifest = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "data_root": str(data_root),
        "static_shape": {
            "seq_len": args.seq_len,
            "max_patches": args.max_patches,
            "max_patch_len": args.max_patch_len,
            "num_train_shards": len(details),
        },
        "train_raw_bytes": {
            "total": tot_train_raw,
            "total_gb_decimal": round(tot_train_raw / 1e9, 4),
            "total_gib": round(tot_train_raw / (1024**3), 4),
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
        "catalog_size": len(V2_CORPUS_CATALOG),
        "repo_count": len(repo_manifest_entries),
        "train_repo_count": len(train_repos_used),
        "repos": repo_manifest_entries,
        "pack_elapsed_s": round(pack_elapsed, 2),
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    (data_root / "corpus_manifest.json").write_text(json.dumps(corpus_manifest, indent=2), encoding="utf-8")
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

    print("\n=== BLT-RustTS v2 1.0B Corpus Build Summary ===", flush=True)
    print(
        json.dumps(
            {
                "train_raw_bytes": corpus_manifest["train_raw_bytes"],
                "train_category_ratios": corpus_manifest["train_category_ratios"],
                "train_task_ratios": corpus_manifest["train_task_ratios"],
                "dedup_stats": corpus_manifest["dedup_stats"],
                "zero_leak_passed": zero_leak_passed,
                "splits": corpus_manifest["splits"],
                "repo_count": corpus_manifest["repo_count"],
                "train_repo_count": corpus_manifest["train_repo_count"],
                "total_elapsed_s": corpus_manifest["total_elapsed_s"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
