//! Byte embedding (`256 x d_local`) + 3..8-gram rolling polynomial hash embeddings.

use blt_bytes::VOCAB_SIZE;

use crate::bltw::BltwError;
use crate::ops::{EmbeddingTable, WeightMatrix, gemm, gemv, maybe_round_bf16, round_bf16};
use crate::quant::WeightReader;

/// Distinct odd 32-bit FNV/polynomial multipliers matching `model/hash_embed.py::_NGRAM_PRIMES`.
const NGRAM_PRIMES: [u32; 8] = [
    2_654_435_761,
    2_246_822_519,
    3_266_489_917,
    668_265_263,
    374_761_393,
    16_777_619,
    2_166_136_261,
    1_099_511_627,
];

/// Configuration for `ByteHashEmbedding`.
#[derive(Debug, Clone)]
pub struct HashEmbedConfig {
    pub vocab_size: usize,
    pub d_local: usize,
    pub ngram_sizes: Vec<usize>,
    pub num_buckets: usize,
    pub hash_dim: usize,
}

impl HashEmbedConfig {
    /// Phase 2-6 500M `BLTModel` hash embedding config (`configs/main_500m.yaml`).
    pub fn default_500m() -> Self {
        Self {
            vocab_size: VOCAB_SIZE,
            d_local: 512,
            ngram_sizes: vec![3, 4, 5, 6, 7, 8],
            num_buckets: 65_536,
            hash_dim: 32,
        }
    }
}

/// Exact Murmur3-avalanche rolling polynomial hash for byte n-gram ending at `pos` in `bytes`.
#[inline]
pub fn compute_ngram_hash_at(
    bytes: &[u8],
    pos: usize,
    ngram_size: usize,
    num_buckets: usize,
    multiplier: u32,
) -> usize {
    let mut h = 0u32;
    let lead_pad = ngram_size - 1;
    for offset in 0..ngram_size {
        let sum = pos + offset;
        let val = if sum < lead_pad {
            0u32
        } else {
            u32::from(bytes[sum - lead_pad]) + 1
        };
        h = h.wrapping_mul(multiplier).wrapping_add(val);
    }
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    (h % (num_buckets as u32)) as usize
}

/// Byte + 3..8-gram rolling-hash embedding layer.
#[derive(Debug, Clone)]
pub struct ByteHashEmbedding {
    pub cfg: HashEmbedConfig,
    pub bf16_act: bool,
    pub byte_embed: EmbeddingTable,
    pub hash_tables: Vec<EmbeddingTable>,
    pub hash_proj: WeightMatrix,
}

impl ByteHashEmbedding {
    pub fn from_archive(
        archive: &mut impl WeightReader,
        cfg: HashEmbedConfig,
    ) -> Result<Self, BltwError> {
        let byte_embed = archive.read_embedding(
            "hash_embed.byte_embed.embedding",
            cfg.vocab_size,
            cfg.d_local,
        )?;
        let mut hash_tables = Vec::with_capacity(cfg.ngram_sizes.len());
        for idx in 0..cfg.ngram_sizes.len() {
            let key = format!("hash_embed.hash_tables.{idx}.embedding");
            hash_tables.push(archive.read_embedding(&key, cfg.num_buckets, cfg.hash_dim)?);
        }
        let total_hash_dim = cfg.ngram_sizes.len() * cfg.hash_dim;
        let bf16_act = archive.storage_mode() == "bf16";
        let hash_proj =
            archive.read_linear("hash_embed.hash_proj.kernel", total_hash_dim, cfg.d_local)?;
        Ok(Self {
            cfg,
            bf16_act,
            byte_embed,
            hash_tables,
            hash_proj,
        })
    }

    /// Embed all bytes in `bytes` into a flat `[bytes.len(), d_local]` buffer.
    pub fn embed_batch(&self, bytes: &[u8]) -> Vec<f32> {
        let seq_len = bytes.len();
        let d_local = self.cfg.d_local;
        let mut out = vec![0.0f32; seq_len * d_local];
        for (t, &b) in bytes.iter().enumerate() {
            self.byte_embed
                .lookup_into(usize::from(b), &mut out[t * d_local..(t + 1) * d_local]);
        }
        if self.cfg.ngram_sizes.is_empty() || seq_len == 0 {
            return out;
        }

        let hash_dim = self.cfg.hash_dim;
        let total_hash_dim = self.cfg.ngram_sizes.len() * hash_dim;
        let mut concat = vec![0.0f32; seq_len * total_hash_dim];
        for t in 0..seq_len {
            let row_base = t * total_hash_dim;
            for (idx, &n) in self.cfg.ngram_sizes.iter().enumerate() {
                let prime = NGRAM_PRIMES[idx % NGRAM_PRIMES.len()];
                let bucket = compute_ngram_hash_at(bytes, t, n, self.cfg.num_buckets, prime);
                let col_start = row_base + idx * hash_dim;
                self.hash_tables[idx]
                    .lookup_into(bucket, &mut concat[col_start..col_start + hash_dim]);
            }
        }
        let mut proj = vec![0.0f32; seq_len * d_local];
        gemm(&concat, seq_len, &self.hash_proj, &mut proj);
        maybe_round_bf16(&mut proj, self.bf16_act);
        for (dst, &p) in out.iter_mut().zip(&proj) {
            let sum = *dst + p;
            *dst = if self.bf16_act { round_bf16(sum) } else { sum };
        }
        out
    }

    /// Embed the last byte `bytes[bytes.len() - 1]` into `out[d_local]` with zero heap allocations.
    pub fn embed_last(
        &self,
        bytes: &[u8],
        out: &mut [f32],
        concat_scratch: &mut [f32],
        proj_scratch: &mut [f32],
    ) {
        let pos = bytes.len() - 1;
        self.byte_embed.lookup_into(usize::from(bytes[pos]), out);
        if self.cfg.ngram_sizes.is_empty() {
            return;
        }
        let hash_dim = self.cfg.hash_dim;
        for (idx, &n) in self.cfg.ngram_sizes.iter().enumerate() {
            let prime = NGRAM_PRIMES[idx % NGRAM_PRIMES.len()];
            let bucket = compute_ngram_hash_at(bytes, pos, n, self.cfg.num_buckets, prime);
            let col_start = idx * hash_dim;
            self.hash_tables[idx]
                .lookup_into(bucket, &mut concat_scratch[col_start..col_start + hash_dim]);
        }
        gemv(concat_scratch, &self.hash_proj, proj_scratch);
        maybe_round_bf16(proj_scratch, self.bf16_act);
        for (dst, &p) in out.iter_mut().zip(proj_scratch.iter()) {
            let sum = *dst + p;
            *dst = if self.bf16_act { round_bf16(sum) } else { sum };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_hash_matches_known_polynomial_avalanche() {
        let bytes = b"fn main() {}";
        let h0 = compute_ngram_hash_at(bytes, 0, 3, 65_536, NGRAM_PRIMES[0]);
        let h5 = compute_ngram_hash_at(bytes, 5, 3, 65_536, NGRAM_PRIMES[0]);
        assert!(h0 < 65_536);
        assert!(h5 < 65_536);
        assert_ne!(h0, h5);
        // Deterministic for identical 3-gram suffix
        let b2 = b"xxmain";
        let h_a = compute_ngram_hash_at(bytes, 6, 3, 65_536, NGRAM_PRIMES[0]); // "ain"
        let h_b = compute_ngram_hash_at(b2, 5, 3, 65_536, NGRAM_PRIMES[0]); // "ain"
        assert_eq!(h_a, h_b);
    }
}
