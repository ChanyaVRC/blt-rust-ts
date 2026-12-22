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
  - `rust/crates/blt-cli` (binary `blt-rust-ts`): CLI with `pack`, `inspect`, and `verify` subcommands.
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
