# BLT-RustTS

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ChanyaVRC/blt-rust-ts/blob/main/colab/launcher.ipynb)

Hybrid **Rust Core + Python/JAX TPU v6e-1** implementation of a tokenizer-free Byte-Latent Transformer (**BLT**) + **LoomFormer** (arXiv:2611.30634) for Rust & TypeScript code improvement.

## Quickstart: Colab TPU v6e-1 150M Smoke Run (3 Steps)

1. Click the **Open in Colab** badge above ([`colab/launcher.ipynb`](https://colab.research.google.com/github/ChanyaVRC/blt-rust-ts/blob/main/colab/launcher.ipynb)).
2. Select **Runtime → Change runtime type → v6e-1 TPU** (32 GiB HBM).
3. Click **Runtime → Run all** (default **Mode A** runs a zero-setup 20-step 150M synthetic smoke test with `use_remat=true` and `libtpu`-safe setup, then automatically verifies `--resume latest` for +5 steps).

## Hybrid Architecture

- **Rust Core Workspace (`rust/`)** — zero `unsafe`, Edition 2024, `clippy -D warnings` clean:
  - `rust/crates/blt-bytes`: Exact RFC 3629 UTF-8 unused 13-byte control protocol (`0xC0, 0xC1, 0xF5..=0xFF`, fixed 256-byte vocab), `encode_text`, `decode_bytes`, `<|file|>`, FIM, Diff, `<|diag|>`, and `<|tool_call|>`/`<|tool_res|>` formatters.
  - `rust/crates/blt-packer`: Fast Rust/TypeScript source collector & filter (skips `target/`, `node_modules/`, `.git/`, binaries, oversized files), `<|file|>` concatenation, UTF-8-safe FIM/Diff sample builders, XLA static-shape pre-packer (`max_patch_len <= 16`, control-byte forced boundaries, external `f32` entropy or deterministic Phase 0 boundary fallback), and zero-copy `.bltshard` binary shard I/O.
  - `rust/crates/blt-verifier`: Deterministic RLVR verification harness for Rust (`cargo check`, `cargo clippy -- -D warnings`, `cargo test`) and TypeScript (`tsc --noEmit`, `oxlint`, `vitest run`) with timeout handling, diagnostic extraction, `<|diag|>` byte encoding, and deterministic reward scoring.
  - `rust/crates/blt-infer`: Pure safe-Rust (`#![forbid(unsafe_code)]`) CPU inference engine with runtime AVX-512/AVX2+FMA SIMD dispatch (`pulp`), blocked L1-panel Prefill GEMM, fused multi-GEMV, `.bltw` (`bf16`/`f32`) and auto-cached `.bltq` (`Q8_0` INT8 / hybrid `Q4_0` INT4) weight loading (`0.13–0.42s`, `386–1135 MiB` RAM), 30M `ByteEntropyModel` + dynamic patching, and 500M `BLTModel` (`HashEmbed` + `LocalEncoder` + 24L `LoomFormer` + 4L `LocalDecoder` + Horizon-0 LM Head) with `O(1)` incremental KV caching and JAX `fp32`/`bf16` numerical equivalence (`max_abs_diff < 1e-4`).
  - `rust/crates/blt-cli` (binaries `blt-rust-ts` and `blt-cli`): CLI with `pack`, `inspect`, `verify`, and standalone pure-Rust `repair` (no Python/WSL/GPU required).
- **Thin Python/JAX TPU Execution Layer (`src/blt_rust_ts/`)**:
  - `data_pipeline.py`: Zero-copy `.bltshard` reader (`BltShardReader` using `mmap`/`np.frombuffer` locally and `gcsfs` on `gs://`) + cursor-resumable `ResumableBltShardDataset`.
  - `patcher.py`: 30M `ByteEntropyModel` (Flax NNX) and on-device pure-JAX patch gather derivation (`derive_patch_gather_indices_jax`).
  - `model/`: `ByteHashEmbedding` (256-byte + 3–8-gram rolling hash), `LocalEncoder` / `LocalDecoder` (4-byte MTP head), and `LoomFormerTrunk` (default, switchable to `"standard"`).
  - `optim.py` & `train.py`: Newton-Schulz Muon + AdamW + WSD schedule (`bf16` compute / `fp32` master weights) with Orbax local/GCS `--resume latest`.

## `.bltshard` Binary Format (v1)

Fixed 32-byte little-endian header (`<8s6I`) followed immediately by contiguous row-major arrays readable zero-copy from Rust and Python (`np.frombuffer` / `mmap`):

| Offset | Field | Type | Description |
|---|---|---|---|
| `0..8` | `magic` | `[u8; 8]` | `b"BLTSH01\0"` |
| `8..12` | `version` | `u32` LE | `1` |
| `12..16` | `num_samples` | `u32` LE | `N` |
| `16..20` | `l_bytes` | `u32` LE | `L_bytes` |
| `20..24` | `l_patches` | `u32` LE | `L_patches` (`<= 65535`) |
| `24..28` | `max_patch_len` | `u32` LE | Max bytes per patch (`1..=16`, default `16`) |
| `28..32` | `flags` | `u32` LE | Reserved (`0`) |
| `32..` | `byte_ids` | `u8[N, L_bytes]` | Raw bytes padded with `<|pad|>` (`0xF7`) |
| `+N*L_bytes` | `patch_ids` | `u16[N, L_bytes]` LE | Patch index per byte (`0..L_patches`) |
| `+3*N*L_bytes` | `patch_mask` | `u8[N, L_patches]` | Active patch mask (`0` or `1`) |

## Model Configurations (`configs/`)

| Config | Mode | Global Trunk | Exact Params (`jax.eval_shape`) |
|---|---|---|---:|
| `configs/entropy_30m.yaml` | `entropy` | 9L `d=512` Causal Byte LM | 30.06M |
| `configs/smoke_150m.yaml` | `blt` | 16L `d=768` LoomFormer | 151.03M |
| `configs/main_500m.yaml` | `blt` | 24L `d=1280` LoomFormer | 505.44M |
| `configs/main_1b.yaml` | `blt` | 28L `d=1664` LoomFormer | 1,005.41M |

## Local Rust Core Workflow (Pre-Pack & RLVR Verify)

```bash
# Format, lint, test, and build the Rust core
cargo fmt --manifest-path rust/Cargo.toml --all -- --check
cargo clippy --manifest-path rust/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --manifest-path rust/Cargo.toml --workspace
cargo build --manifest-path rust/Cargo.toml --release --bin blt-rust-ts

# Pack Rust/TS repositories into multi-shard .bltshard files with deterministic repo-level train/val split
./rust/target/release/blt-rust-ts pack \
  --input /path/to/raw_repos \
  --output-dir /path/to/phase0 \
  --max-samples-per-shard 512 --val-ratio 0.1 \
  --l-bytes 16384 --l-patches 3072 --max-patch-len 16 --fim-ratio 0.2 --seed 42

# Single-shard output is also supported via --output <file.bltshard>
./rust/target/release/blt-rust-ts pack \
  --input /path/to/repo \
  --output shards/shard_000000.bltshard \
  --l-bytes 16384 --l-patches 3072 --max-patch-len 16 --fim-ratio 0.2 --seed 42

# Verify all XLA static-shape and control-byte boundary invariants (single file or directory)
./rust/target/release/blt-rust-ts inspect /path/to/phase0

# Run RLVR verification (JSON report + <|diag|> output)
./rust/target/release/blt-rust-ts verify --workspace /path/to/project --lang auto
```

## Phase 0 Real Corpus `.bltshard` Pipeline & GCS Upload

Build a reproducible balanced Rust + TypeScript `.bltshard` dataset (MIT / Apache-2.0 OSS repositories) for Phase 0 30M entropy-model training (`configs/entropy_30m.yaml`) using `scripts/build_phase0_shards.py`:

```bash
# Starter corpus (~100 MiB balanced Rust/TS) stored under F:/source/blt-rust-ts/data (gitignored; Cargo target cached on F:/cache)
CARGO_TARGET_DIR=F:/cache/blt-rust-ts/cargo-target \
python scripts/build_phase0_shards.py \
  --data-root F:/source/blt-rust-ts/data \
  --target-mb 100 \
  --val-ratio 0.1 \
  --max-samples-per-shard 512

# Scale up toward 300 MiB–3 GiB with a custom repo list (--repos-config repos.json)
python scripts/build_phase0_shards.py --data-root F:/source/blt-rust-ts/data --target-mb 3000 --repos-config repos.json

# Verify all generated train/ and val/ shards (0 control-byte violations, max_patch_len <= 16)
F:/cache/blt-rust-ts/cargo-target/release/blt-rust-ts inspect F:/source/blt-rust-ts/data/phase0 --json

# Upload Phase 0 train/val shards & manifests to GCS for Colab TPU v6e-1 training
gcloud storage cp -r F:/source/blt-rust-ts/data/phase0/train F:/source/blt-rust-ts/data/phase0/val F:/source/blt-rust-ts/data/phase0/manifest.json \
  gs://<bucket>/blt-rust-ts/shards/phase0/

# Train Phase 0 30M entropy model from GCS shards with Orbax --resume latest
python -m blt_rust_ts.train \
  --config configs/entropy_30m.yaml \
  --shard-dir gs://<bucket>/blt-rust-ts/shards/phase0/train \
  --checkpoint-dir gs://<bucket>/blt-rust-ts/checkpoints/entropy_30m \
  --resume latest
```

## Pure-Rust Native Auto-Repair CLI (`blt-cli`, Global PATH Install & Zero Python / WSL / GPU)

Run 500M BLT-RustTS LoomFormer + 30M ByteEntropyModel code repair from **any directory on your machine** with a standalone native Rust binary (`blt-cli` / `blt-rust-ts`), runtime AVX-512/AVX2+FMA SIMD dispatch, automatic `.bltq` quantization caching (`--quant q8` default, `bf16`, `q4`), **`--preset phase7b`** (default), decoder-side **`--ban-noop`** (Strategy B minimum-margin rollback, default on), **`0.13–0.42s`** weight loading, **`<1.0s`** single-file generation, `0.00s` JIT overhead, **`386–892 MiB` RAM**, and **`0 MiB` VRAM**:

### 1. One-Command Global PATH Installation & Health Check (`install_blt_cli.ps1` + `blt-cli doctor`)

```powershell
# Build release binary (cached under F:\cache\blt-rust-ts\cargo-target), install blt-cli.exe onto User PATH
# (prefers %USERPROFILE%\.local\bin when already on PATH, else F:\tools\blt-cli), sync %APPDATA%\blt-cli\config.toml,
# and run `blt-cli doctor`:
pwsh -File scripts/install_blt_cli.ps1

# Verify binary resolution, weights/.bltq caches, defaults, and rustc/tsc from ANY working directory:
Get-Command blt-cli
blt-cli doctor
blt-cli doctor --json
```

**Automatic Asset Resolution Order** (works from any external directory without CLI path flags or env vars):
1. Explicit CLI arguments: `--weights`, `--entropy-weights`, `--cache-dir` (alias `--fast-weights-dir`)
2. Environment variables: `BLT_CACHE_DIR`, `BLT_WEIGHTS_DIR`, `BLT_RUST_TS_HOME`
3. User configuration file: `%APPDATA%\blt-cli\config.toml` (auto-written by `scripts/install_blt_cli.ps1`)
4. Relative CWD search (`./fast-weights`, `./data/fast-weights`, etc. — 100% backward compatible inside the repo)

### 2. Using `blt-cli repair` from Any Project Directory

```powershell
# Single-file dry-run preview (defaults: --preset phase7b --quant q8 --turns 1 --ban-noop)
blt-cli repair path/to/broken.rs
blt-cli repair path/to/broken.ts --turns 2

# 2-turn <|diag|> compiler-feedback repair + atomic apply + .bak backup (0-cheat verified)
blt-cli repair path/to/broken.rs --turns 2 --apply --backup
blt-cli repair path/to/broken.ts --turns 2 --apply --backup

# Multi-file / directory batch repair (single weight load; skips target/, node_modules/, .git/, .venv/)
blt-cli repair src/a.rs src/b.ts --turns 2 --apply --backup
blt-cli repair path/to/project_dir --k 4 --turns 2 --apply --backup

# Control decoder noop_span ban constraint, preset, quantization, or custom check command
blt-cli repair path/to/file.rs --ban-noop --noop-ban-strategy rollback   # Strategy B (default)
blt-cli repair path/to/file.rs --ban-noop --noop-ban-strategy fsm        # Strategy A (streaming FSM)
blt-cli repair path/to/file.rs --no-ban-noop                             # Unconstrained baseline
blt-cli repair path/to/file.ts --preset phase7 --quant q8 --turns 2 --json
blt-cli repair path/to/file.rs --quant q4 --threads 8 --check-cmd 'rustc --edition=2021 --crate-type=lib {file}'

# Held-out RepairTask JSONL evaluation (pure Rust CPU, 0 MiB VRAM)
blt-cli repair --eval-jsonl path/to/eval_heldout.jsonl --preset phase7b --quant q8 --turns 2 --out-json eval64_q8_t2.json --json
```

### Measured Local Benchmark Comparison (500M `rft-r2`, Ryzen 9 9950X3D + RTX 3090 Ti, `$0.00` Cloud Cost)

| Workload (`k=1`, Warm Cache) | WSL2 RTX 3090 Ti GPU *(Phase 5C)* | Phase 6 Rust `bf16` | **Phase 6B Rust `bf16` *(SIMD/GEMM)*** | **Phase 6B Rust `q8` *(default, `.bltq`)*** | **Phase 6B Rust `q4` *(hybrid, `.bltq`)*** |
|---|---|---|---|---|---|
| Single `rate_quota.rs` (`31B`, byte-exact) | `20.31s` *(gen `1.19s`, `26.0 B/s`, `1199 MiB` VRAM)* | `4.98s` *(gen `2.66s`, `11.65 B/s`)* | **`2.67s`** *(gen **`0.97s`**, `32.1 B/s`, `1135 MiB` RAM)* | **`2.23s`** *(load `0.23s`, gen **`0.67s`**, **`46.1 B/s`**, `666 MiB` RAM)* | **`2.07s`** *(load **`0.13s`**, gen **`0.58s`**, **`53.1 B/s`**, **`420 MiB` RAM**)* |
| Single `normalize_tag.ts` (`57B`) | `21.11s` *(gen `1.49s`, `38.3 B/s`, `1196 MiB` VRAM)* | `5.05s` *(gen `2.58s`, `22.08 B/s`)* | **`3.08s`** *(gen `1.22s`, `46.7 B/s`, `1110 MiB` RAM)* | **`2.67s`** *(gen **`0.93s`**, `61.6 B/s`, `628 MiB` RAM)* | **`2.37s`** *(gen **`0.74s`**, **`77.4 B/s`**, **`386 MiB` RAM**)* |
| 5-file batch (`loads=1`) | `28.92s` (`5.78s/file`, `1209 MiB` VRAM) | `28.12s` (`5.62s/file`) | **`16.11s`** (`3.22s/file`, `1193 MiB` RAM) | **`14.38s`** (`2.88s/file`, `730 MiB` RAM) | **`12.46s`** (**`2.49s/file`**, **`482 MiB` RAM**) |
| Mixed dir `--apply --backup` (4 targets + `target/` skip) | `27.14s` *(rerun `0.776s`)* | `13.50s` *(rerun `0.534s`)* | — | — | **`7.23s`** *(rerun 3 ok: **`0.511s`**, single Rust: **`0.081s`**)* |
| **Existing 64 (`rft-r2`, `k=1`, `max_new=128`)** | `~67.2s` *(`bs=4`, Apply `70.3%` [45/64], Pass@1 `50.0%` [32/64], `2435 MiB` VRAM)* | `212.09s` *(`15.6 B/s`, Apply `71.9%` [46/64], Pass@1 `51.6%` [33/64])* | **`128.36s`** *(`32.2 B/s`, Apply `68.8%` [44/64], Pass@1 `48.4%` [31/64: R 16/32, TS 15/32], Cheat `0/64`, `1169 MiB` RAM)* | **`104.54s`** *(**`51.9 B/s`**, `39.8 tasks/min`, Apply `68.8%` [44/64], Pass@1 **`48.4%`** [31/64: R 16/32, TS 15/32, **64/64 agree vs `bf16`**], Cheat **`0/64`**, **`707 MiB` RAM**)* | **`114.59s`** *(`49.6 B/s`, Apply `67.2%` [43/64], Pass@1 `45.3%` [29/64: R 14/32, TS 15/32], Cheat **`0/64`**, **`459 MiB` RAM**)* |

## Local Auto-Repair CLI (`blt-repair`, Python/JAX)

Run local single-file, multi-file, or directory Rust (`.rs`) and TypeScript (`.ts`) automatic code repair using the trained 500M BLT-RustTS LoomFormer + 30M ByteEntropyModel weights (zero cloud cost, dry-run by default):

```bash
# Dry-run preview (default): diagnoses with rustc/tsc, generates Hunk Diff, verifies 0-cheat + re-compile
# On Windows, --backend auto delegates generation to WSL2 RTX GPU if F:/cache/blt-rust-ts/wsl-gpu-venv exists (else CPU)
blt-repair path/to/file.rs
python -m blt_rust_ts.cli_repair path/to/file.ts --preset surgery --backend wsl-gpu

# Multi-file or recursive directory batch repair (1 model load, skips ALREADY_OK and target/node_modules/.git/.venv)
blt-repair src/a.rs src/b.ts --backend wsl-gpu --apply --backup
blt-repair path/to/project_dir --backend wsl-gpu --json

# Force CPU, customize uncompressed mmap fast-weights cache, or disable caches
blt-repair path/to/file.rs --backend cpu --cache-dir F:/cache/blt-rust-ts/jax-cache
blt-repair path/to/file.rs --fast-weights-dir F:/cache/blt-rust-ts/fast-weights
blt-repair path/to/file.rs --no-fast-weights --no-cache

# Best-of-4 Verifier-Rerank (1 greedy + 3 sampled candidates in parallel on GPU) and atomic write with .bak backup
blt-repair path/to/file.rs --preset rft-r2 --backend wsl-gpu --k 4 --apply --backup

# Machine-readable JSON output or custom compiler command ('{file}' is replaced with checked temp copy)
blt-repair path/to/file.ts --json --check-cmd "tsc --noEmit --strict {file}"
```

### Presets (`--preset`, auto-discovered under `BLT_DATA_ROOT` / `F:/source/blt-rust-ts/data` or `blt-cli` cache dir)

| Preset | Weights | Held-out Highlights (0-cheat) |
|---|---|---|
| `phase7b` *(default)* | `phase7b_500m_caseb_onpolicy_t2/blt_500m_phase7b_onpolicy_t2_weights.npz` | 128-task 2T Full Behavioral `53.9%` (`69/128`, local Rust `q8` + `--ban-noop`), Existing64 `56.2%`, Hard64 `51.6%`, best Comp BPB `0.2370` |
| `phase7` | `phase7_500m_diag_rft3/blt_500m_phase7_diag_rft3_weights.npz` | Phase 7 RFT3 + 2-Turn `<|diag|>` SFT (`3/5` unseen local demos, Comp BPB `0.2434`/`0.2151`) |
| `rft-r2` | `phase4_500m_rft/blt_500m_phase4_rft_weights.npz` | Existing64 `pass@1 48.4%` / `pass@4 54.7%`, Rust `53.1%` |
| `surgery` | `phase4b_500m_surgery/blt_500m_phase4b_ta_r2_p3c_rloo_weights.npz` | Hard64 `pass@1 42.2%`, highest mean reward on both benches |
| `ortho` | `phase4b_500m_surgery/blt_500m_phase4b_ortho_r2_r1_p3c_rloo_weights.npz` | Existing64 `apply@1 79.7%`, best Val BPB (`0.3476`) |

- Arbitrary weights and configs are also supported via `--weights`, `--entropy-weights`, and `--config` (defaults to `configs/main_500m.yaml` and `phase0/entropy_30m_weights.npz`).
- **Safety, Batch Mode & On-Demand GPU Execution**: `--dry-run` is the default; `--apply` atomically replaces a file **only** when a candidate applies cleanly, compiles with zero errors, and passes all anti-cheat checks (no `todo!()`, `#[allow(...)]`, `any`, `@ts-ignore`, or destructive deletion). Multi-file/directory runs pre-check every file locally, skip `ALREADY_OK` files (exiting in `<0.8s` with 0 model loads if all pass), load weights **once** for failing files only, and apply fixes per file without touching unresolved files. `--backend wsl-gpu` runs a single-shot WSL2 CUDA worker (`XLA_PYTHON_CLIENT_PREALLOCATE=false`) that exits immediately, leaving `0` resident GPU processes/VRAM.
- **Fast Uncompressed `mmap` Weight Cache & Inference Speedups**: Automatically builds a 64B-aligned uncompressed `.bltw` `mmap` cache under `F:/cache/blt-rust-ts/fast-weights` (`/mnt/f/cache/blt-rust-ts/fast-weights`, verified against source `.npz` size/mtime/edge-SHA256 without modifying `.npz`; stores `.kernel`/`.embedding` in `bf16` and norms/biases in `fp32` for bit-exact `bf16` inference, falling back to `.npz` for `fp32` or `--no-fast-weights`). Combined with deferred training/cloud/eval imports, persistent XLA/JAX compilation cache (`F:/cache/blt-rust-ts/jax-cache`), intra-patch GlobalTrunk caching, Horizon-0 single-position LM head, zero-alloc `nnx.eval_shape` init, and dynamic shape buckets (`256/384/512/768/1024/...`).
- **Measured Local Throughput (500M LoomFormer + 30M Entropy, `bf16`, JAX `0.12.1`)**:
  - **Windows CPU (Warm Cache + `.bltw` mmap)**: weight load **`0.80–0.82s`** (down from `5.53–5.62s`, **`6.9×`**), JIT **`0.96–0.98s`**, generation **`2.61 B/s`** (`normalize_tag.ts`, total **`25.69s`**) and **`1.15 B/s`** (`rate_quota.rs`, total **`30.27s`**).
  - **WSL2 RTX 3090 Ti GPU (`--backend wsl-gpu`, Warm Cache + `.bltw` mmap)**: single-shot **`20.31–21.11s`** (down from `31.11–31.16s`, **`-32–35%`**), weight load **`6.75–6.93s`** (raw 500M mmap+H2D `3.13s`, down from `11.40s`), JIT **`0.88–0.92s`**, generation **`26.0–64.1 B/s`**, Peak VRAM **`1.20 GiB`** (down from `2.32 GiB`, **`-48%`**), post-exit residual GPU processes **`0`**.
  - **WSL2 GPU Multi-File Batch (`5` files, 1 model load, `k=1`)**: **`28.92s` total (`5.78s/file`**, **`5.38×`** faster than 5× Phase 5B single-shot, Peak VRAM **`1209 MiB`**, `0` residual GPU processes). Full 64-task Existing64 batch (`bs=4`, `1024/512`) completes in **`45.84s`** (`83.8 tasks/min`, `0` cloud cost).

## Local Python/JAX Setup & Tests

```bash
# Create an isolated Python 3.11/3.12 virtualenv
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"   # Windows: .venv\Scripts\python.exe

# Lint and run all CPU + Rust-to-Python cross-language integration tests
.venv/bin/ruff check src tests scripts                 # Windows: .venv\Scripts\ruff.exe check src tests scripts
.venv/bin/pytest -v                                    # Windows: .venv\Scripts\pytest.exe -v

# Quick synthetic smoke training run on CPU
.venv/bin/python -m blt_rust_ts.train --config configs/smoke_150m.yaml --synthetic-data --max-steps 2
```

## Colab TPU v6e-1 Execution

- **Mode A (Zero-Setup 150M Smoke — default in [`colab/launcher.ipynb`](colab/launcher.ipynb)):** Keep `USE_GCS = False`, `SYNTHETIC_DATA = True`, `CONFIG = "configs/smoke_150m.yaml"`, `MAX_STEPS = 20`, `CKPT_DIR = "/content/blt-ckpt"` and run all cells. Preinstalled `jax`/`jaxlib`/`libtpu` binaries are preserved automatically (`pip install --no-deps -e .`), and Cell 7 verifies `--resume latest` (+5 steps).
- **Mode B (Production GCS Resume):**
  1. Pre-pack `.bltshard` shards locally with `blt-rust-ts pack` and upload them to GCS.
  2. Open [`colab/launcher.ipynb`](https://colab.research.google.com/github/ChanyaVRC/blt-rust-ts/blob/main/colab/launcher.ipynb) on **TPU v6e-1**.
  3. Toggle `USE_GCS = True`, `SYNTHETIC_DATA = False`, set `GCS_BUCKET = "gs://<your-bucket>"`, and run all cells — equivalent CLI:

```bash
python -m blt_rust_ts.train \
  --config configs/smoke_150m.yaml \
  --shard-dir gs://<bucket>/blt-rust-ts/shards/phase1 \
  --checkpoint-dir gs://<bucket>/blt-rust-ts/checkpoints/smoke_150m \
  --resume latest
```

## Autonomous Multi-Session GCS Relay Training (`scripts/gcs_relay.py`)

For unattended multi-session Colab L4/T4/TPU relay training backed by Google Cloud Storage (`gs://<bucket>/...`), `data_pipeline.py` transparently caches `gs://` `.bltshard` files once onto local SSD (`BLT_SHARD_CACHE_DIR` or `<tempdir>/blt_shard_cache`) with atomic writes and native local `mmap`, while `train.py` supports `--session-steps`, `--init-weights` (skipped automatically once an Orbax checkpoint exists), and `--export-npz`:

```bash
# 1. Idempotently upload local shards or weights to GCS
python scripts/gcs_relay.py upload-dir \
  --local-dir /path/to/phase0 \
  --gcs-uri gs://<bucket>/blt-rust-ts/shards/phase0

# 2. Repack train/ and val/ splits once with the 30M entropy model and upload to GCS
python scripts/gcs_relay.py repack-to-gcs \
  --src-shards gs://<bucket>/blt-rust-ts/shards/phase0 \
  --entropy-weights gs://<bucket>/blt-rust-ts/weights/entropy_30m_weights.npz \
  --entropy-config configs/entropy_30m.yaml \
  --dst-gcs-dir gs://<bucket>/blt-rust-ts/shards/phase1 \
  --tau 2.6 --delta-tau 1.5

# 3. Run one bounded relay leg (+ val BPB evaluation, ByteGenerator probes, JSON report)
python scripts/gcs_relay.py train-leg \
  --config configs/smoke_150m.yaml \
  --train-shards gs://<bucket>/blt-rust-ts/shards/phase1/train \
  --val-shards gs://<bucket>/blt-rust-ts/shards/phase1/val \
  --ckpt-dir gs://<bucket>/blt-rust-ts/checkpoints/smoke_150m \
  --init-weights gs://<bucket>/blt-rust-ts/weights/smoke_150m_init.npz \
  --resume latest \
  --session-steps 500 \
  --export-npz gs://<bucket>/blt-rust-ts/weights/smoke_150m_latest.npz \
  --report-gcs-dir gs://<bucket>/blt-rust-ts/reports/smoke_150m
```
