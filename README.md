# BLT-RustTS

Byte-Latent Transformer (**BLT**) + **LoomFormer** (arXiv:2611.30634) built from scratch in **JAX / Flax NNX** for Rust & TypeScript code improvement on **Colab TPU v6e-1**.

## Architecture Highlights

- **Tokenizer-free UTF-8 13-byte Control Protocol** (`src/blt_rust_ts/bytes.py`): Fixed 256-byte vocabulary using the 13 RFC 3629 invalid UTF-8 bytes (`0xC0, 0xC1, 0xF5–0xFF`) for `<|bos|>`, `<|eos|>`, `<|pad|>`, `<|file|>`, FIM, Diff, Diagnostics, Think, and Tool tokens. Every control byte forces a patch boundary.
- **30M Entropy Model & XLA Static-Shape Pre-Packer** (`src/blt_rust_ts/patcher.py`): Pre-computes entropy-guided patches (`max_patch_len = 16`) into fixed-shape tensors (`byte_ids`, `patch_ids`, `patch_mask`, `patch_byte_indices`, `patch_byte_mask`) for high TPU MFU.
- **BLT + LoomFormer Global Trunk** (`src/blt_rust_ts/model/`):
  - `ByteHashEmbedding`: 256-byte embedding + 3–8-gram rolling-hash tables.
  - `LocalEncoder` / `LocalDecoder`: sliding-window causal byte blocks, fixed-width patch Cross-Attention pooling, strictly causal shifted patch decoding, and a **4-byte Multi-Token Prediction (MTP)** head.
  - `LoomFormerTrunk` (default, switchable to `"standard"`): pure-JAX / Flax NNX dual-stream `(x, M)` architecture with `MShift`, whole-matrix `m_norm`, vertical normalized & gated linear attention (`MRead` / `MWrite`), and strictly causal horizontal attention + local `o_m` bypass.
- **Muon + AdamW + WSD & Orbax Auto-Resume** (`src/blt_rust_ts/optim.py`, `src/blt_rust_ts/train.py`): Newton-Schulz orthogonalized Muon for 2D `global_trunk` kernels, AdamW for remaining parameters, Warmup–Stable–Decay schedule, and `bf16` compute / `fp32` master weights with Orbax local/GCS `--resume latest`.

## Model Configurations (`configs/`)

| Config | Mode | Global Trunk | Exact Params (`jax.eval_shape`) |
|---|---|---|---:|
| `configs/entropy_30m.yaml` | `entropy` | 9L `d=512` Causal Byte LM | 30.06M |
| `configs/smoke_150m.yaml` | `blt` | 16L `d=768` LoomFormer | 151.03M |
| `configs/main_500m.yaml` | `blt` | 24L `d=1280` LoomFormer | 505.44M |
| `configs/main_1b.yaml` | `blt` | 28L `d=1664` LoomFormer | 1,005.41M |

## Local CPU Setup & Unit Tests

```bash
# Create an isolated Python 3.11/3.12 virtualenv
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"   # Windows: .venv\Scripts\python.exe

# Run all CPU unit tests
.venv/bin/pytest -v                                    # Windows: .venv\Scripts\pytest.exe -v

# Quick synthetic smoke training run on CPU
.venv/bin/python -m blt_rust_ts.train --config configs/smoke_150m.yaml --synthetic-data --max-steps 2
```

## Colab TPU v6e-1 Execution

1. Open [`colab/launcher.ipynb`](colab/launcher.ipynb) in Google Colab and select **TPU v6e-1**.
2. Set `REPO_URL`, `GCS_BUCKET`, and `CONFIG_PATH` (e.g. `configs/smoke_150m.yaml`).
3. Run all cells — the launcher authenticates GCS, runs `git pull`, installs `.[tpu]`, and executes:

```bash
python -m blt_rust_ts.train \
  --config configs/smoke_150m.yaml \
  --shard-dir gs://<bucket>/blt-rust-ts/shards/phase1 \
  --checkpoint-dir gs://<bucket>/blt-rust-ts/checkpoints/smoke_150m \
  --resume latest
```
