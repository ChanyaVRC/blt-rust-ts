//! 30M `ByteEntropyModel` (with `O(1)` incremental KV cache) and dynamic BLT byte patcher.

use std::path::Path;

use blt_bytes::{PAD_BYTE, VOCAB_SIZE, is_control_byte};

use crate::bltw::{BltwError, BltwFile};
use crate::ops::{
    EmbeddingTable, RopeFreqs, WeightMatrix, gemv, maybe_round_bf16, nll_at_target, rms_norm,
};
use crate::quant::{BltqFile, QuantMode, WeightReader, ensure_bltq_cache};
use crate::transformer::{CausalBlock, LayerKvCache, StepScratch};

/// Configuration for `ByteEntropyModel` (defaults match `configs/entropy_30m.yaml`).
#[derive(Debug, Clone)]
pub struct EntropyModelConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub mlp_dim: usize,
    pub window_size: usize,
    pub rope_base: f32,
    pub norm_eps: f32,
}

impl Default for EntropyModelConfig {
    fn default() -> Self {
        Self::default_30m()
    }
}

impl EntropyModelConfig {
    /// Phase 0 30M `ByteEntropyModel` configuration (`configs/entropy_30m.yaml`).
    pub const fn default_30m() -> Self {
        Self {
            vocab_size: VOCAB_SIZE,
            d_model: 512,
            num_layers: 9,
            num_heads: 8,
            mlp_dim: 1472,
            window_size: 512,
            rope_base: 10_000.0,
            norm_eps: 1e-6,
        }
    }
}

/// Dynamic byte-to-patch boundary rules (`tau=2.6, delta_tau=1.5, max_patch_len=16`).
#[derive(Debug, Clone, Copy)]
pub struct PatcherConfig {
    pub entropy_threshold: f64,
    pub delta_threshold: f64,
    pub max_patch_len: usize,
}

impl Default for PatcherConfig {
    fn default() -> Self {
        Self {
            entropy_threshold: 2.6,
            delta_threshold: 1.5,
            max_patch_len: 16,
        }
    }
}

/// Pure safe-Rust `ByteEntropyModel` loaded from a `.bltw` archive.
#[derive(Debug, Clone)]
pub struct ByteEntropyModel {
    pub cfg: EntropyModelConfig,
    pub bf16_act: bool,
    pub embed: EmbeddingTable,
    pub layers: Vec<CausalBlock>,
    pub norm_scale: Vec<f32>,
    pub lm_head: WeightMatrix,
    pub rope: RopeFreqs,
}

/// Incremental KV-cached state for `ByteEntropyModel`.
#[derive(Debug, Clone)]
pub struct EntropyKvCache {
    pub layers: Vec<LayerKvCache>,
    pub pos: usize,
    /// Next-byte logits computed at the most recent byte position (`pos - 1`), ready to score the next byte.
    pub last_logits: Vec<f32>,
    /// Entropy `H[pos - 1]` of the most recently processed byte (for monotonic `delta_tau` check).
    pub last_entropy: f32,
    scratch: StepScratch,
    x_buf: Vec<f32>,
    norm_buf: Vec<f32>,
}

impl EntropyKvCache {
    pub fn new(cfg: &EntropyModelConfig, capacity: usize) -> Self {
        let layers = (0..cfg.num_layers)
            .map(|_| LayerKvCache::with_capacity(capacity, cfg.d_model, cfg.d_model))
            .collect();
        Self {
            layers,
            pos: 0,
            last_logits: vec![0.0; cfg.vocab_size],
            last_entropy: 0.0,
            scratch: StepScratch::new(cfg.d_model, cfg.mlp_dim, cfg.window_size),
            x_buf: vec![0.0; cfg.d_model],
            norm_buf: vec![0.0; cfg.d_model],
        }
    }
}

impl ByteEntropyModel {
    /// Load `ByteEntropyModel` weights directly from a `.bltw` file.
    pub fn load_bltw(path: impl AsRef<Path>, cfg: EntropyModelConfig) -> Result<Self, BltwError> {
        let mut archive = BltwFile::open(path)?;
        Self::from_archive(&mut archive, cfg)
    }

    /// Load `ByteEntropyModel` with requested [`QuantMode`], auto-building/reusing a sibling `.bltq` cache when quantized.
    pub fn load_quantized(
        bltw_path: impl AsRef<Path>,
        cfg: EntropyModelConfig,
        quant: QuantMode,
    ) -> Result<Self, BltwError> {
        match quant {
            QuantMode::Bf16 => Self::load_bltw(bltw_path, cfg),
            QuantMode::Q8 | QuantMode::Q4 => {
                let (bltq_path, _) = ensure_bltq_cache(bltw_path.as_ref(), quant)?;
                let mut archive = BltqFile::open(&bltq_path)?;
                Self::from_archive(&mut archive, cfg)
            }
        }
    }

    /// Load from an already-opened `.bltw` or `.bltq` archive.
    pub fn from_archive(
        archive: &mut impl WeightReader,
        cfg: EntropyModelConfig,
    ) -> Result<Self, BltwError> {
        assert_eq!(cfg.d_model % cfg.num_heads, 0);
        let head_dim = cfg.d_model / cfg.num_heads;
        let bf16_act = archive.storage_mode() == "bf16";
        let embed = archive.read_embedding("embed.embedding", cfg.vocab_size, cfg.d_model)?;
        let layers = CausalBlock::load_stacked(
            archive,
            "",
            cfg.num_layers,
            cfg.d_model,
            cfg.num_heads,
            cfg.mlp_dim,
            cfg.window_size,
            cfg.norm_eps,
        )?;
        let norm_scale = archive.read_f32("norm.scale", &[cfg.d_model])?;
        let lm_head = archive.read_linear("lm_head.kernel", cfg.d_model, cfg.vocab_size)?;
        archive.shrink_staging();
        let rope = RopeFreqs::new(head_dim, cfg.rope_base, false, 1.0);
        Ok(Self {
            cfg,
            bf16_act,
            embed,
            layers,
            norm_scale,
            lm_head,
            rope,
        })
    }

    /// Prefill a prompt byte slice, populating `cache` and returning per-byte entropies `H[0..bytes.len()]` in nats.
    ///
    /// Matches `ByteEntropyModel.compute_entropies(byte_ids, in_bits=False)`:
    /// `H[0] = 0.0` and `H[t] = -log_softmax(logits[t - 1])[bytes[t]]` for `t >= 1`.
    pub fn prefill(&self, bytes: &[u8], cache: &mut EntropyKvCache) -> Vec<f32> {
        let seq_len = bytes.len();
        if seq_len == 0 {
            return Vec::new();
        }
        let d = self.cfg.d_model;
        let mut x = vec![0.0f32; seq_len * d];
        for (t, &b) in bytes.iter().enumerate() {
            self.embed
                .lookup_into(usize::from(b), &mut x[t * d..(t + 1) * d]);
        }
        let start_pos = cache.pos;
        for (layer, kv) in self.layers.iter().zip(cache.layers.iter_mut()) {
            layer.forward_prefill(&mut x, seq_len, start_pos, &self.rope, kv);
        }
        cache.pos += seq_len;

        let mut entropies = vec![0.0f32; seq_len];
        let mut normed = vec![0.0f32; d];
        let mut logits = vec![0.0f32; self.cfg.vocab_size];

        // If continuing from an existing cache, score bytes[0] using previous last_logits.
        if start_pos > 0 && bytes[0] != PAD_BYTE {
            entropies[0] = nll_at_target(&cache.last_logits, usize::from(bytes[0]));
        }

        for t in 0..seq_len {
            rms_norm(
                &x[t * d..(t + 1) * d],
                &self.norm_scale,
                self.cfg.norm_eps,
                &mut normed,
            );
            maybe_round_bf16(&mut normed, self.bf16_act);
            gemv(&normed, &self.lm_head, &mut logits);
            maybe_round_bf16(&mut logits, self.bf16_act);
            if t + 1 < seq_len {
                if bytes[t] != PAD_BYTE && bytes[t + 1] != PAD_BYTE {
                    entropies[t + 1] = nll_at_target(&logits, usize::from(bytes[t + 1]));
                }
            } else {
                cache.last_logits.copy_from_slice(&logits);
            }
        }
        cache.last_entropy = *entropies.last().unwrap_or(&0.0);
        entropies
    }

    /// Compute full `[seq_len, vocab_size]` logits (used for JAX numerical equivalence testing).
    pub fn forward_logits(&self, bytes: &[u8]) -> Vec<f32> {
        let seq_len = bytes.len();
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;
        let mut x = vec![0.0f32; seq_len * d];
        for (t, &b) in bytes.iter().enumerate() {
            self.embed
                .lookup_into(usize::from(b), &mut x[t * d..(t + 1) * d]);
        }
        let mut cache = EntropyKvCache::new(&self.cfg, seq_len);
        for (layer, kv) in self.layers.iter().zip(cache.layers.iter_mut()) {
            layer.forward_prefill(&mut x, seq_len, 0, &self.rope, kv);
        }
        let mut all_logits = vec![0.0f32; seq_len * v];
        let mut normed = vec![0.0f32; d];
        for t in 0..seq_len {
            rms_norm(
                &x[t * d..(t + 1) * d],
                &self.norm_scale,
                self.cfg.norm_eps,
                &mut normed,
            );
            maybe_round_bf16(&mut normed, self.bf16_act);
            gemv(&normed, &self.lm_head, &mut all_logits[t * v..(t + 1) * v]);
            maybe_round_bf16(&mut all_logits[t * v..(t + 1) * v], self.bf16_act);
        }
        all_logits
    }

    /// Score a newly appended byte `b` using cached `last_logits` (`O(1)`), then advance KV cache by 1 step.
    ///
    /// Returns `H(b | b_<pos)` in nats.
    pub fn step(&self, byte: u8, cache: &mut EntropyKvCache) -> f32 {
        let pos = cache.pos;
        let entropy = if pos == 0 || byte == PAD_BYTE {
            0.0
        } else {
            nll_at_target(&cache.last_logits, usize::from(byte))
        };

        self.embed.lookup_into(usize::from(byte), &mut cache.x_buf);
        for (layer, kv) in self.layers.iter().zip(cache.layers.iter_mut()) {
            layer.forward_step(&mut cache.x_buf, pos, &self.rope, kv, &mut cache.scratch);
        }
        rms_norm(
            &cache.x_buf,
            &self.norm_scale,
            self.cfg.norm_eps,
            &mut cache.norm_buf,
        );
        maybe_round_bf16(&mut cache.norm_buf, self.bf16_act);
        gemv(&cache.norm_buf, &self.lm_head, &mut cache.last_logits);
        maybe_round_bf16(&mut cache.last_logits, self.bf16_act);
        cache.pos += 1;
        cache.last_entropy = entropy;
        entropy
    }
}

/// Fast deterministic heuristic entropy surrogate matching `patcher.heuristic_byte_entropies`.
pub fn heuristic_byte_entropies(bytes: &[u8]) -> Vec<f32> {
    let n = bytes.len();
    let mut ent = vec![0.5f32; n];
    if n == 0 {
        return ent;
    }
    ent[0] = 0.0;
    for i in 1..n {
        ent[i] = heuristic_step_entropy(bytes[i - 1], bytes[i]);
    }
    ent
}

/// Incremental heuristic entropy for `cur_b` following `prev_b`.
#[inline]
pub fn heuristic_step_entropy(prev_b: u8, cur_b: u8) -> f32 {
    if cur_b == PAD_BYTE {
        return 0.0;
    }
    let prev_delim = is_delimiter(prev_b);
    let cur_delim = is_delimiter(cur_b);
    if cur_delim && !prev_delim {
        2.0
    } else if prev_delim && !cur_delim {
        2.2
    } else if cur_b == b'\n' {
        2.5
    } else {
        0.5
    }
}

#[inline]
const fn is_delimiter(b: u8) -> bool {
    matches!(
        b,
        b' ' | b'\t'
            | b'\n'
            | b'\r'
            | b'('
            | b')'
            | b'['
            | b']'
            | b'{'
            | b'}'
            | b'.'
            | b','
            | b';'
            | b':'
            | b'+'
            | b'-'
            | b'*'
            | b'/'
            | b'='
            | b'<'
            | b'>'
            | b'!'
            | b'&'
            | b'|'
            | b'^'
            | b'~'
            | b'"'
            | b'\''
            | b'`'
    )
}

/// Incremental dynamic patcher matching `repack_sequence_from_entropies` bit-for-bit.
#[derive(Debug, Clone)]
pub struct DynamicPatcher {
    pub cfg: PatcherConfig,
    pub patch_ids: Vec<usize>,
    pub cur_patch: Option<usize>,
    pub cur_len: usize,
    pub last_entropy: f64,
    pub last_byte: u8,
}

impl DynamicPatcher {
    pub fn new(cfg: PatcherConfig) -> Self {
        Self {
            cfg,
            patch_ids: Vec::new(),
            cur_patch: None,
            cur_len: 0,
            last_entropy: 0.0,
            last_byte: 0,
        }
    }

    /// Push one byte with its computed entropy `h_t` (nats).
    ///
    /// Returns `(patch_id, started_new_patch)`.
    pub fn push(&mut self, byte: u8, entropy: f32) -> (usize, bool) {
        let h_t = f64::from(entropy);
        let start_new = match self.cur_patch {
            None => true,
            Some(_) => {
                is_control_byte(byte)
                    || self.cur_len >= self.cfg.max_patch_len
                    || h_t > self.cfg.entropy_threshold
                    || (h_t - self.last_entropy) > self.cfg.delta_threshold
            }
        };

        let pid = if start_new {
            let next = self.cur_patch.map_or(0, |p| p + 1);
            self.cur_patch = Some(next);
            self.cur_len = 1;
            next
        } else {
            self.cur_len += 1;
            self.cur_patch.unwrap_or(0)
        };

        self.patch_ids.push(pid);
        self.last_entropy = h_t;
        self.last_byte = byte;
        (pid, start_new)
    }

    /// Batch-assign patch IDs for a byte slice and corresponding entropies.
    pub fn assign_all(bytes: &[u8], entropies: &[f32], cfg: PatcherConfig) -> Vec<usize> {
        debug_assert_eq!(bytes.len(), entropies.len());
        let mut patcher = Self::new(cfg);
        patcher.patch_ids.reserve(bytes.len());
        for (&b, &h) in bytes.iter().zip(entropies) {
            if b == PAD_BYTE {
                break;
            }
            patcher.push(b, h);
        }
        patcher.patch_ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::WeightStorage;
    use blt_bytes::{BOS_BYTE, DIFF_NEW_BYTE, FILE_BYTE};

    fn make_synthetic_entropy_model(cfg: EntropyModelConfig) -> ByteEntropyModel {
        let d = cfg.d_model;
        let m = cfg.mlp_dim;
        let v = cfg.vocab_size;
        let make_mat = |in_d: usize, out_d: usize, seed: usize| {
            let mut vals = Vec::with_capacity(out_d * in_d);
            for o in 0..out_d {
                for i in 0..in_d {
                    let x = (((o * 31 + i * 17 + seed * 13) % 97) as f32 - 48.0) * 0.01;
                    vals.push(x);
                }
            }
            WeightMatrix::new(in_d, out_d, WeightStorage::F32(vals))
        };
        let emb_vals: Vec<f32> = (0..v * d)
            .map(|k| (((k * 29 + 7) % 89) as f32 - 44.0) * 0.02)
            .collect();
        let embed = EmbeddingTable::new(v, d, WeightStorage::F32(emb_vals));

        let head_dim = d / cfg.num_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let layers = (0..cfg.num_layers)
            .map(|l| CausalBlock {
                d_model: d,
                num_heads: cfg.num_heads,
                head_dim,
                mlp_dim: m,
                window_size: cfg.window_size,
                norm_eps: cfg.norm_eps,
                scale,
                bf16_act: false,
                ln1: vec![1.0; d],
                q_proj: make_mat(d, d, l * 7 + 1),
                k_proj: make_mat(d, d, l * 7 + 2),
                v_proj: make_mat(d, d, l * 7 + 3),
                o_proj: make_mat(d, d, l * 7 + 4),
                ln2: vec![1.0; d],
                gate_proj: make_mat(d, m, l * 7 + 5),
                up_proj: make_mat(d, m, l * 7 + 6),
                down_proj: make_mat(m, d, l * 7 + 7),
            })
            .collect();

        ByteEntropyModel {
            rope: RopeFreqs::new(head_dim, cfg.rope_base, false, 1.0),
            bf16_act: false,
            embed,
            layers,
            norm_scale: vec![1.0; d],
            lm_head: make_mat(d, v, 99),
            cfg,
        }
    }

    #[test]
    fn entropy_incremental_kv_cache_matches_full_prefill() {
        let cfg = EntropyModelConfig {
            vocab_size: 256,
            d_model: 32,
            num_layers: 2,
            num_heads: 4,
            mlp_dim: 48,
            window_size: 8,
            rope_base: 10_000.0,
            norm_eps: 1e-6,
        };
        let model = make_synthetic_entropy_model(cfg.clone());
        let seq = b"fn consume_quota(x: u64) -> u64 { x + 1 }";

        // 1. Full prefill
        let mut full_cache = EntropyKvCache::new(&cfg, seq.len());
        let full_ent = model.prefill(seq, &mut full_cache);

        // 2. Prefill prefix then step byte-by-byte (crossing window_size=8 multiple times!)
        let split = 12;
        let mut inc_cache = EntropyKvCache::new(&cfg, seq.len());
        let mut inc_ent = model.prefill(&seq[..split], &mut inc_cache);
        for &b in &seq[split..] {
            inc_ent.push(model.step(b, &mut inc_cache));
        }

        assert_eq!(full_ent.len(), inc_ent.len());
        let mut max_diff = 0.0f32;
        for (a, b) in full_ent.iter().zip(&inc_ent) {
            max_diff = max_diff.max((a - b).abs());
        }
        assert!(
            max_diff < 1e-5,
            "entropy prefill vs incremental KV mismatch: max_diff={max_diff}"
        );
        let mut logit_diff = 0.0f32;
        for (a, b) in full_cache.last_logits.iter().zip(&inc_cache.last_logits) {
            logit_diff = logit_diff.max((a - b).abs());
        }
        assert!(
            logit_diff < 1e-5,
            "last_logits prefill vs incremental mismatch: {logit_diff}"
        );
    }

    #[test]
    fn dynamic_patcher_enforces_control_bytes_max_len_and_thresholds() {
        let cfg = PatcherConfig {
            entropy_threshold: 2.6,
            delta_threshold: 1.5,
            max_patch_len: 4,
        };
        let bytes = [
            BOS_BYTE,
            FILE_BYTE,
            b'a',
            b'b',
            b'c',
            b'd',
            b'e',
            b'f',
            b'g',
            DIFF_NEW_BYTE,
            b'x',
        ];
        // Entropies: spike > 2.6 at index 3, delta > 1.5 at index 8 (0.2 -> 1.8)
        let ent = [0.0, 0.1, 0.1, 2.7, 0.2, 0.2, 0.2, 0.2, 1.8, 0.1, 0.1];
        let pids = DynamicPatcher::assign_all(&bytes, &ent, cfg);
        // idx 0 (BOS): p0
        // idx 1 (FILE, control): p1
        // idx 2 ('a'): p1 (len 2)
        // idx 3 ('b', H=2.7 > 2.6): p2 (len 1)
        // idx 4 ('c'): p2 (len 2)
        // idx 5 ('d'): p2 (len 3)
        // idx 6 ('e'): p2 (len 4)
        // idx 7 ('f', max_patch_len=4 reached): p3 (len 1)
        // idx 8 ('g', delta=1.6 > 1.5): p4 (len 1)
        // idx 9 (DIFF_NEW, control): p5 (len 1)
        // idx 10 ('x'): p5 (len 2)
        assert_eq!(pids, vec![0, 1, 1, 2, 2, 2, 2, 3, 4, 5, 5]);
    }
}
