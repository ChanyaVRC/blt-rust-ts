"""Byte embedding (256 x d_local) + 3..8-gram rolling-hash embeddings in Flax NNX."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

from blt_rust_ts.model.config import HashEmbedConfig
from blt_rust_ts.model.layers import parse_dtype

Array = jax.Array

# Distinct odd 32-bit FNV/polynomial multipliers for 3..8-gram rolling hashes.
_NGRAM_PRIMES: tuple[int, ...] = (
    2654435761,
    2246822519,
    3266489917,
    668265263,
    374761393,
    16777619,
    2166136261,
    1099511627,
)


def compute_ngram_hashes(
    byte_ids: Array,
    ngram_size: int,
    num_buckets: int,
    multiplier: int,
) -> Array:
    """Vectorized pure-JAX rolling polynomial hash for byte n-grams ending at position `t`.

    Args:
        byte_ids: `[B, L]` integer byte IDs in `[0, 255]`.
        ngram_size: Window length `n` (e.g., 3..8).
        num_buckets: Hash table size.
        multiplier: Odd uint32 rolling multiplier.

    Returns:
        `[B, L]` int32 bucket indices in `[0, num_buckets - 1]`.
    """
    b, seq_len = byte_ids.shape
    padded = jnp.pad(
        byte_ids.astype(jnp.uint32) + jnp.uint32(1),
        ((0, 0), (ngram_size - 1, 0)),
        mode="constant",
        constant_values=jnp.uint32(0),
    )
    h = jnp.zeros((b, seq_len), dtype=jnp.uint32)
    mult = jnp.uint32(multiplier)
    for offset in range(ngram_size):
        chunk = padded[:, offset : offset + seq_len]
        h = h * mult + chunk
    # Final avalanche mix (Murmur3-style) for uniform bucket distribution.
    h = h ^ (h >> jnp.uint32(16))
    h = h * jnp.uint32(0x85EBCA6B)
    h = h ^ (h >> jnp.uint32(13))
    return (h % jnp.uint32(num_buckets)).astype(jnp.int32)


class ByteHashEmbedding(nnx.Module):
    """Combines 256-entry byte embeddings with 3..8-gram rolling-hash n-gram embeddings."""

    def __init__(self, cfg: HashEmbedConfig, *, rngs: nnx.Rngs):
        self.cfg = cfg
        self.dtype = parse_dtype(cfg.dtype)
        self.param_dtype = parse_dtype(cfg.param_dtype)
        self.ngram_sizes = tuple(cfg.ngram_sizes)
        self.num_buckets = cfg.num_buckets

        self.byte_embed = nnx.Embed(
            num_embeddings=cfg.vocab_size,
            features=cfg.d_local,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            embedding_init=nnx.initializers.normal(stddev=0.02),
            rngs=rngs,
        )

        self.hash_tables = nnx.List(
            [
                nnx.Embed(
                    num_embeddings=cfg.num_buckets,
                    features=cfg.hash_dim,
                    dtype=self.dtype,
                    param_dtype=self.param_dtype,
                    embedding_init=nnx.initializers.normal(stddev=0.01),
                    rngs=rngs,
                )
                for _ in self.ngram_sizes
            ]
        )

        total_hash_dim = len(self.ngram_sizes) * cfg.hash_dim
        self.hash_proj = nnx.Linear(
            total_hash_dim,
            cfg.d_local,
            use_bias=False,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            kernel_init=nnx.initializers.normal(stddev=0.02),
            rngs=rngs,
        )

    def __call__(self, byte_ids: Array) -> Array:
        """Map `[B, L_bytes]` byte IDs to `[B, L_bytes, d_local]` embeddings."""
        x = self.byte_embed(byte_ids.astype(jnp.int32))
        if not self.ngram_sizes:
            return x

        ngram_vecs: list[Array] = []
        for idx, n in enumerate(self.ngram_sizes):
            prime = _NGRAM_PRIMES[idx % len(_NGRAM_PRIMES)]
            buckets = compute_ngram_hashes(byte_ids, n, self.num_buckets, prime)
            ngram_vecs.append(self.hash_tables[idx](buckets))

        concat_hashes = jnp.concatenate(ngram_vecs, axis=-1)
        return (x + self.hash_proj(concat_hashes)).astype(self.dtype)
