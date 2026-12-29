//! Local byte-level Encoder (`PatchCrossAttentionPool`), Local Decoder (causal patch Cross-Attn), and Horizon-0 LM Head.

use blt_bytes::VOCAB_SIZE;
use rayon::prelude::*;

use crate::bltw::{BltwError, BltwFile};
use crate::ops::{
    RopeFreqs, WeightMatrix, add_residual, dot_f32_slice, gemm, gemv, maybe_round_bf16, rms_norm,
    round_bf16, softmax_inplace, swiglu_inplace,
};
use crate::transformer::{CausalBlock, LayerKvCache, StepScratch};

/// Configuration for `LocalEncoder` & `LocalDecoder`.
#[derive(Debug, Clone)]
pub struct LocalCodecConfig {
    pub d_local: usize,
    pub d_global: usize,
    pub encoder_layers: usize,
    pub decoder_layers: usize,
    pub num_heads: usize,
    pub mlp_dim: usize,
    pub window_size: usize,
    pub max_patch_len: usize,
    pub rope_base: f32,
    pub is_rirope: bool,
    pub rope_scale: f32,
    pub norm_eps: f32,
}

impl LocalCodecConfig {
    /// Phase 2-6 500M `BLTModel` local codec config (`configs/main_500m.yaml`).
    pub const fn default_500m() -> Self {
        Self {
            d_local: 512,
            d_global: 1280,
            encoder_layers: 4,
            decoder_layers: 4,
            num_heads: 8,
            mlp_dim: 3072,
            window_size: 512,
            max_patch_len: 16,
            rope_base: 10_000.0,
            is_rirope: false,
            rope_scale: 1.0,
            norm_eps: 1e-6,
        }
    }
}

/// Patch Cross-Attention pooling (`[count, d_local] -> [d_global]`).
#[derive(Debug, Clone)]
pub struct PatchCrossAttentionPool {
    pub d_local: usize,
    pub d_global: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub scale: f32,
    pub norm_eps: f32,
    pub bf16_act: bool,
    pub norm_q: Vec<f32>,
    pub norm_kv: Vec<f32>,
    pub q_proj: WeightMatrix,
    pub k_proj: WeightMatrix,
    pub v_proj: WeightMatrix,
    pub o_proj: WeightMatrix,
    pub norm_out: Vec<f32>,
    pub to_global: WeightMatrix,
}

/// Reusable scratch buffers for single-patch pooling.
#[derive(Debug, Clone)]
pub struct PoolScratch {
    p_init: Vec<f32>,
    norm_q_buf: Vec<f32>,
    q_buf: Vec<f32>,
    kv_in: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    pooled: Vec<f32>,
    proj: Vec<f32>,
    scores: Vec<f32>,
}

impl PoolScratch {
    pub fn new(d_local: usize, max_patch_len: usize) -> Self {
        Self {
            p_init: vec![0.0; d_local],
            norm_q_buf: vec![0.0; d_local],
            q_buf: vec![0.0; d_local],
            kv_in: vec![0.0; max_patch_len * d_local],
            k_buf: vec![0.0; max_patch_len * d_local],
            v_buf: vec![0.0; max_patch_len * d_local],
            pooled: vec![0.0; d_local],
            proj: vec![0.0; d_local],
            scores: vec![0.0; max_patch_len],
        }
    }
}

impl PatchCrossAttentionPool {
    pub fn from_archive(archive: &mut BltwFile, cfg: &LocalCodecConfig) -> Result<Self, BltwError> {
        let d_local = cfg.d_local;
        let d_global = cfg.d_global;
        let head_dim = d_local / cfg.num_heads;
        let bf16_act = archive.storage_mode() == "bf16";
        let p = |s: &str| format!("local_encoder.patch_pool.{s}");
        Ok(Self {
            d_local,
            d_global,
            num_heads: cfg.num_heads,
            head_dim,
            scale: 1.0f32 / (head_dim as f32).sqrt(),
            norm_eps: cfg.norm_eps,
            bf16_act,
            norm_q: archive.read_f32(&p("norm_q.scale"), &[d_local])?,
            norm_kv: archive.read_f32(&p("norm_kv.scale"), &[d_local])?,
            q_proj: archive.read_linear(&p("q_proj.kernel"), d_local, d_local)?,
            k_proj: archive.read_linear(&p("k_proj.kernel"), d_local, d_local)?,
            v_proj: archive.read_linear(&p("v_proj.kernel"), d_local, d_local)?,
            o_proj: archive.read_linear(&p("o_proj.kernel"), d_local, d_local)?,
            norm_out: archive.read_f32(&p("norm_out.scale"), &[d_local])?,
            to_global: archive.read_linear(&p("to_global.kernel"), d_local, d_global)?,
        })
    }

    /// Pool `count` consecutive byte hidden states (`[count * d_local]`) into `out_global[d_global]`.
    pub fn pool_one(
        &self,
        byte_hiddens: &[f32],
        count: usize,
        out_global: &mut [f32],
        sc: &mut PoolScratch,
    ) {
        let d_local = self.d_local;
        let num_heads = self.num_heads;
        let head_dim = self.head_dim;
        debug_assert!(count > 0);
        debug_assert_eq!(byte_hiddens.len(), count * d_local);
        debug_assert_eq!(out_global.len(), self.d_global);

        sc.p_init.fill(0.0);
        for w in 0..count {
            let row = &byte_hiddens[w * d_local..(w + 1) * d_local];
            for j in 0..d_local {
                sc.p_init[j] += row[j];
            }
        }
        let inv_count = 1.0f32 / (count as f32);
        let bf16 = self.bf16_act;
        for v in &mut sc.p_init {
            *v *= inv_count;
            if bf16 {
                *v = round_bf16(*v);
            }
        }

        rms_norm(&sc.p_init, &self.norm_q, self.norm_eps, &mut sc.norm_q_buf);
        maybe_round_bf16(&mut sc.norm_q_buf, bf16);
        gemv(&sc.norm_q_buf, &self.q_proj, &mut sc.q_buf);
        maybe_round_bf16(&mut sc.q_buf, bf16);

        let kv_slice = &mut sc.kv_in[..count * d_local];
        for w in 0..count {
            rms_norm(
                &byte_hiddens[w * d_local..(w + 1) * d_local],
                &self.norm_kv,
                self.norm_eps,
                &mut kv_slice[w * d_local..(w + 1) * d_local],
            );
        }
        maybe_round_bf16(kv_slice, bf16);
        gemm(
            kv_slice,
            count,
            &self.k_proj,
            &mut sc.k_buf[..count * d_local],
        );
        gemm(
            kv_slice,
            count,
            &self.v_proj,
            &mut sc.v_buf[..count * d_local],
        );
        maybe_round_bf16(&mut sc.k_buf[..count * d_local], bf16);
        maybe_round_bf16(&mut sc.v_buf[..count * d_local], bf16);

        sc.pooled.fill(0.0);
        for head in 0..num_heads {
            let h_off = head * head_dim;
            let q_h = &sc.q_buf[h_off..h_off + head_dim];
            for w in 0..count {
                let k_h = &sc.k_buf[w * d_local + h_off..w * d_local + h_off + head_dim];
                sc.scores[w] = dot_f32_slice(q_h, k_h) * self.scale;
            }
            softmax_inplace(&mut sc.scores[..count]);
            maybe_round_bf16(&mut sc.scores[..count], bf16);
            let out_h = &mut sc.pooled[h_off..h_off + head_dim];
            for w in 0..count {
                let prob = sc.scores[w];
                let v_h = &sc.v_buf[w * d_local + h_off..w * d_local + h_off + head_dim];
                for j in 0..head_dim {
                    out_h[j] += prob * v_h[j];
                }
            }
        }
        maybe_round_bf16(&mut sc.pooled, bf16);

        gemv(&sc.pooled, &self.o_proj, &mut sc.proj);
        for j in 0..d_local {
            let sum = sc.p_init[j]
                + if bf16 {
                    round_bf16(sc.proj[j])
                } else {
                    sc.proj[j]
                };
            sc.p_init[j] = if bf16 { round_bf16(sum) } else { sum };
        }
        rms_norm(
            &sc.p_init,
            &self.norm_out,
            self.norm_eps,
            &mut sc.norm_q_buf,
        );
        maybe_round_bf16(&mut sc.norm_q_buf, bf16);
        gemv(&sc.norm_q_buf, &self.to_global, out_global);
        maybe_round_bf16(out_global, bf16);
    }
}

/// Byte-level Local Encoder: causal sliding-window blocks + Patch Cross-Attention pooling.
#[derive(Debug, Clone)]
pub struct LocalEncoder {
    pub cfg: LocalCodecConfig,
    pub layers: Vec<CausalBlock>,
    pub patch_pool: PatchCrossAttentionPool,
    pub rope: RopeFreqs,
}

/// Incremental KV cache for `LocalEncoder`.
#[derive(Debug, Clone)]
pub struct LocalEncoderCache {
    pub layers: Vec<LayerKvCache>,
    pub pos: usize,
    scratch: StepScratch,
    pub pool_scratch: PoolScratch,
}

impl LocalEncoderCache {
    pub fn new(cfg: &LocalCodecConfig, capacity: usize) -> Self {
        let layers = (0..cfg.encoder_layers)
            .map(|_| LayerKvCache::with_capacity(capacity, cfg.d_local, cfg.d_local))
            .collect();
        Self {
            layers,
            pos: 0,
            scratch: StepScratch::new(cfg.d_local, cfg.mlp_dim, cfg.window_size),
            pool_scratch: PoolScratch::new(cfg.d_local, cfg.max_patch_len),
        }
    }
}

impl LocalEncoder {
    pub fn from_archive(archive: &mut BltwFile, cfg: LocalCodecConfig) -> Result<Self, BltwError> {
        let head_dim = cfg.d_local / cfg.num_heads;
        let layers = CausalBlock::load_stacked(
            archive,
            "local_encoder.",
            cfg.encoder_layers,
            cfg.d_local,
            cfg.num_heads,
            cfg.mlp_dim,
            cfg.window_size,
            cfg.norm_eps,
        )?;
        let patch_pool = PatchCrossAttentionPool::from_archive(archive, &cfg)?;
        let rope = RopeFreqs::new(head_dim, cfg.rope_base, cfg.is_rirope, cfg.rope_scale);
        Ok(Self {
            cfg,
            layers,
            patch_pool,
            rope,
        })
    }

    pub fn prefill_bytes(
        &self,
        byte_embeds: &mut [f32],
        seq_len: usize,
        cache: &mut LocalEncoderCache,
    ) {
        let start_pos = cache.pos;
        for (layer, kv) in self.layers.iter().zip(cache.layers.iter_mut()) {
            layer.forward_prefill(byte_embeds, seq_len, start_pos, &self.rope, kv);
        }
        cache.pos += seq_len;
    }

    pub fn step_byte(&self, x: &mut [f32], cache: &mut LocalEncoderCache) {
        let pos = cache.pos;
        for (layer, kv) in self.layers.iter().zip(cache.layers.iter_mut()) {
            layer.forward_step(x, pos, &self.rope, kv, &mut cache.scratch);
        }
        cache.pos += 1;
    }
}

/// Single Local Decoder block: causal 2-slot Patch Cross-Attn + sliding-window Self-Attn + `SwiGLU`.
#[derive(Debug, Clone)]
pub struct LocalDecoderBlock {
    pub d_local: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub mlp_dim: usize,
    pub window_size: usize,
    pub norm_eps: f32,
    pub scale: f32,
    pub bf16_act: bool,
    pub ln_cross_q: Vec<f32>,
    pub ln_cross_kv: Vec<f32>,
    pub cross_q: WeightMatrix,
    pub cross_k: WeightMatrix,
    pub cross_v: WeightMatrix,
    pub cross_o: WeightMatrix,
    pub ln_self: Vec<f32>,
    pub q_proj: WeightMatrix,
    pub k_proj: WeightMatrix,
    pub v_proj: WeightMatrix,
    pub o_proj: WeightMatrix,
    pub ln_mlp: Vec<f32>,
    pub gate_proj: WeightMatrix,
    pub up_proj: WeightMatrix,
    pub down_proj: WeightMatrix,
}

/// Per-layer KV cache + cached 2-slot cross-attention K/V for the current active patch.
#[derive(Debug, Clone)]
pub struct DecoderLayerCache {
    pub self_kv: LayerKvCache,
    pub cached_patch_id: Option<usize>,
    pub ck0: Vec<f32>,
    pub cv0: Vec<f32>,
    pub ck1: Vec<f32>,
    pub cv1: Vec<f32>,
}

impl DecoderLayerCache {
    pub fn new(d_local: usize, capacity: usize) -> Self {
        Self {
            self_kv: LayerKvCache::with_capacity(capacity, d_local, d_local),
            cached_patch_id: None,
            ck0: vec![0.0; d_local],
            cv0: vec![0.0; d_local],
            ck1: vec![0.0; d_local],
            cv1: vec![0.0; d_local],
        }
    }
}

impl LocalDecoderBlock {
    fn load_stacked(
        archive: &mut BltwFile,
        cfg: &LocalCodecConfig,
    ) -> Result<Vec<Self>, BltwError> {
        let nl = cfg.decoder_layers;
        if nl == 0 {
            return Ok(Vec::new());
        }
        let d = cfg.d_local;
        let m = cfg.mlp_dim;
        let head_dim = d / cfg.num_heads;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let bf16_act = archive.storage_mode() == "bf16";
        let k = |s: &str| format!("local_decoder.scan_layers.{s}");

        let mut ln_cq = archive.read_stacked_f32(&k("ln_cross_q.scale"), nl, &[d])?;
        let mut ln_ckv = archive.read_stacked_f32(&k("ln_cross_kv.scale"), nl, &[d])?;
        let mut cq = archive.read_stacked_linear(&k("cross_q.kernel"), nl, d, d)?;
        let mut ck = archive.read_stacked_linear(&k("cross_k.kernel"), nl, d, d)?;
        let mut cv = archive.read_stacked_linear(&k("cross_v.kernel"), nl, d, d)?;
        let mut co = archive.read_stacked_linear(&k("cross_o.kernel"), nl, d, d)?;

        let mut ln_s = archive.read_stacked_f32(&k("ln_self.scale"), nl, &[d])?;
        let mut qs = archive.read_stacked_linear(&k("q_proj.kernel"), nl, d, d)?;
        let mut ks = archive.read_stacked_linear(&k("k_proj.kernel"), nl, d, d)?;
        let mut vs = archive.read_stacked_linear(&k("v_proj.kernel"), nl, d, d)?;
        let mut os = archive.read_stacked_linear(&k("o_proj.kernel"), nl, d, d)?;

        let mut ln_m = archive.read_stacked_f32(&k("ln_mlp.scale"), nl, &[d])?;
        let mut gates = archive.read_stacked_linear(&k("mlp.gate_proj.kernel"), nl, d, m)?;
        let mut ups = archive.read_stacked_linear(&k("mlp.up_proj.kernel"), nl, d, m)?;
        let mut downs = archive.read_stacked_linear(&k("mlp.down_proj.kernel"), nl, m, d)?;

        let mut layers = Vec::with_capacity(nl);
        for _ in 0..nl {
            layers.push(Self {
                d_local: d,
                num_heads: cfg.num_heads,
                head_dim,
                mlp_dim: m,
                window_size: cfg.window_size,
                norm_eps: cfg.norm_eps,
                scale,
                bf16_act,
                ln_cross_q: ln_cq.remove(0),
                ln_cross_kv: ln_ckv.remove(0),
                cross_q: cq.remove(0),
                cross_k: ck.remove(0),
                cross_v: cv.remove(0),
                cross_o: co.remove(0),
                ln_self: ln_s.remove(0),
                q_proj: qs.remove(0),
                k_proj: ks.remove(0),
                v_proj: vs.remove(0),
                o_proj: os.remove(0),
                ln_mlp: ln_m.remove(0),
                gate_proj: gates.remove(0),
                up_proj: ups.remove(0),
                down_proj: downs.remove(0),
            });
        }
        Ok(layers)
    }

    /// Prefill `seq_len` bytes using unique projected patch table `padded_proj = [bos_0, bos_1, proj_0, ...]`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn forward_prefill(
        &self,
        hidden: &mut [f32],
        seq_len: usize,
        start_pos: usize,
        patch_ids: &[usize],
        padded_proj: &[f32],
        num_padded_patches: usize,
        rope: &RopeFreqs,
        cache: &mut DecoderLayerCache,
    ) {
        if seq_len == 0 {
            return;
        }
        let d_local = self.d_local;
        let num_heads = self.num_heads;
        let head_dim = self.head_dim;
        let bf16 = self.bf16_act;

        // 1. Precompute cross K/V ONCE per unique patch slot in padded_proj (`[bos_0, bos_1, proj_0..]`).
        let mut kv_norm = vec![0.0f32; num_padded_patches * d_local];
        for p in 0..num_padded_patches {
            rms_norm(
                &padded_proj[p * d_local..(p + 1) * d_local],
                &self.ln_cross_kv,
                self.norm_eps,
                &mut kv_norm[p * d_local..(p + 1) * d_local],
            );
        }
        maybe_round_bf16(&mut kv_norm, bf16);
        let mut cross_keys = vec![0.0f32; num_padded_patches * d_local];
        let mut cross_vals = vec![0.0f32; num_padded_patches * d_local];
        gemm(&kv_norm, num_padded_patches, &self.cross_k, &mut cross_keys);
        gemm(&kv_norm, num_padded_patches, &self.cross_v, &mut cross_vals);
        maybe_round_bf16(&mut cross_keys, bf16);
        maybe_round_bf16(&mut cross_vals, bf16);

        // Cache the last patch's ck0/cv0/ck1/cv1 so subsequent intra-patch decode steps skip 4 GEMVs!
        if let Some(&last_pid) = patch_ids.last() {
            let i0 = last_pid.min(num_padded_patches - 2);
            let i1 = i0 + 1;
            cache
                .ck0
                .copy_from_slice(&cross_keys[i0 * d_local..(i0 + 1) * d_local]);
            cache
                .cv0
                .copy_from_slice(&cross_vals[i0 * d_local..(i0 + 1) * d_local]);
            cache
                .ck1
                .copy_from_slice(&cross_keys[i1 * d_local..(i1 + 1) * d_local]);
            cache
                .cv1
                .copy_from_slice(&cross_vals[i1 * d_local..(i1 + 1) * d_local]);
            cache.cached_patch_id = Some(last_pid);
        }

        // Cross-attention queries across all seq_len bytes
        let mut h_buf = vec![0.0f32; seq_len * d_local];
        for t in 0..seq_len {
            rms_norm(
                &hidden[t * d_local..(t + 1) * d_local],
                &self.ln_cross_q,
                self.norm_eps,
                &mut h_buf[t * d_local..(t + 1) * d_local],
            );
        }
        maybe_round_bf16(&mut h_buf, bf16);
        let mut cq_buf = vec![0.0f32; seq_len * d_local];
        gemm(&h_buf, seq_len, &self.cross_q, &mut cq_buf);
        maybe_round_bf16(&mut cq_buf, bf16);

        let mut c_out = vec![0.0f32; seq_len * d_local];
        for t in 0..seq_len {
            let pid = patch_ids[t];
            let i0 = pid.min(num_padded_patches - 2);
            let i1 = i0 + 1;
            let q_row = &cq_buf[t * d_local..(t + 1) * d_local];
            let k0_row = &cross_keys[i0 * d_local..(i0 + 1) * d_local];
            let k1_row = &cross_keys[i1 * d_local..(i1 + 1) * d_local];
            let v0_row = &cross_vals[i0 * d_local..(i0 + 1) * d_local];
            let v1_row = &cross_vals[i1 * d_local..(i1 + 1) * d_local];
            let out_row = &mut c_out[t * d_local..(t + 1) * d_local];
            for head in 0..num_heads {
                let off = head * head_dim;
                let l0 = dot_f32_slice(&q_row[off..off + head_dim], &k0_row[off..off + head_dim])
                    * self.scale;
                let l1 = dot_f32_slice(&q_row[off..off + head_dim], &k1_row[off..off + head_dim])
                    * self.scale;
                let m = l0.max(l1);
                let e0 = (l0 - m).exp();
                let e1 = (l1 - m).exp();
                let inv = 1.0f32 / (e0 + e1);
                let p0 = if bf16 { round_bf16(e0 * inv) } else { e0 * inv };
                let p1 = if bf16 { round_bf16(e1 * inv) } else { e1 * inv };
                for j in 0..head_dim {
                    out_row[off + j] = p0 * v0_row[off + j] + p1 * v1_row[off + j];
                }
            }
        }
        maybe_round_bf16(&mut c_out, bf16);
        let mut proj = vec![0.0f32; seq_len * d_local];
        gemm(&c_out, seq_len, &self.cross_o, &mut proj);
        for (xi, &pi) in hidden.iter_mut().zip(&proj) {
            let sum = *xi + if bf16 { round_bf16(pi) } else { pi };
            *xi = if bf16 { round_bf16(sum) } else { sum };
        }

        // 2. Sliding-window causal self-attention over bytes
        for t in 0..seq_len {
            rms_norm(
                &hidden[t * d_local..(t + 1) * d_local],
                &self.ln_self,
                self.norm_eps,
                &mut h_buf[t * d_local..(t + 1) * d_local],
            );
        }
        maybe_round_bf16(&mut h_buf, bf16);
        let mut q_buf = vec![0.0f32; seq_len * d_local];
        let mut k_buf = vec![0.0f32; seq_len * d_local];
        let mut v_buf = vec![0.0f32; seq_len * d_local];
        gemm(&h_buf, seq_len, &self.q_proj, &mut q_buf);
        gemm(&h_buf, seq_len, &self.k_proj, &mut k_buf);
        gemm(&h_buf, seq_len, &self.v_proj, &mut v_buf);
        maybe_round_bf16(&mut q_buf, bf16);
        maybe_round_bf16(&mut k_buf, bf16);
        maybe_round_bf16(&mut v_buf, bf16);
        for t in 0..seq_len {
            let pos = start_pos + t;
            rope.apply_heads_inplace(&mut q_buf[t * d_local..(t + 1) * d_local], num_heads, pos);
            rope.apply_heads_inplace(&mut k_buf[t * d_local..(t + 1) * d_local], num_heads, pos);
        }
        maybe_round_bf16(&mut q_buf, bf16);
        maybe_round_bf16(&mut k_buf, bf16);
        for v in &mut q_buf {
            *v *= self.scale;
        }
        maybe_round_bf16(&mut q_buf, bf16);

        let kv_base = cache.self_kv.len;
        cache.self_kv.extend_batch(&k_buf, &v_buf, seq_len);

        let mut attn = vec![0.0f32; seq_len * d_local];
        let win = self.window_size;
        let k_all = &cache.self_kv.k;
        let v_all = &cache.self_kv.v;

        let compute_row = |t: usize, out_row: &mut [f32]| {
            let cur_pos = kv_base + t;
            let win_start = if win > 0 {
                cur_pos.saturating_sub(win - 1)
            } else {
                0
            };
            let win_len = cur_pos - win_start + 1;
            let mut scores = vec![0.0f32; win_len];
            let q_row = &q_buf[t * d_local..(t + 1) * d_local];
            for head in 0..num_heads {
                let off = head * head_dim;
                let q_h = &q_row[off..off + head_dim];
                for (idx, src) in (win_start..=cur_pos).enumerate() {
                    let k_h = &k_all[src * d_local + off..src * d_local + off + head_dim];
                    scores[idx] = dot_f32_slice(q_h, k_h);
                }
                softmax_inplace(&mut scores);
                maybe_round_bf16(&mut scores, bf16);
                let out_h = &mut out_row[off..off + head_dim];
                out_h.fill(0.0);
                for (idx, src) in (win_start..=cur_pos).enumerate() {
                    let weight = scores[idx];
                    let v_h = &v_all[src * d_local + off..src * d_local + off + head_dim];
                    for j in 0..head_dim {
                        out_h[j] += weight * v_h[j];
                    }
                }
            }
            maybe_round_bf16(out_row, bf16);
        };

        if seq_len >= 16 {
            attn.par_chunks_exact_mut(d_local)
                .enumerate()
                .for_each(|(t, out_row)| compute_row(t, out_row));
        } else {
            for (t, out_row) in attn.chunks_exact_mut(d_local).enumerate() {
                compute_row(t, out_row);
            }
        }

        gemm(&attn, seq_len, &self.o_proj, &mut proj);
        for (xi, &pi) in hidden.iter_mut().zip(&proj) {
            let sum = *xi + if bf16 { round_bf16(pi) } else { pi };
            *xi = if bf16 { round_bf16(sum) } else { sum };
        }

        // 3. SwiGLU FFN
        for t in 0..seq_len {
            rms_norm(
                &hidden[t * d_local..(t + 1) * d_local],
                &self.ln_mlp,
                self.norm_eps,
                &mut h_buf[t * d_local..(t + 1) * d_local],
            );
        }
        maybe_round_bf16(&mut h_buf, bf16);
        let mut gate = vec![0.0f32; seq_len * self.mlp_dim];
        let mut up = vec![0.0f32; seq_len * self.mlp_dim];
        gemm(&h_buf, seq_len, &self.gate_proj, &mut gate);
        gemm(&h_buf, seq_len, &self.up_proj, &mut up);
        maybe_round_bf16(&mut gate, bf16);
        maybe_round_bf16(&mut up, bf16);
        swiglu_inplace(&mut gate, &up, 0.0, 0.0);
        maybe_round_bf16(&mut gate, bf16);
        gemm(&gate, seq_len, &self.down_proj, &mut proj);
        for (xi, &pi) in hidden.iter_mut().zip(&proj) {
            let sum = *xi + if bf16 { round_bf16(pi) } else { pi };
            *xi = if bf16 { round_bf16(sum) } else { sum };
        }
    }

    /// Single-byte incremental decode step (zero heap allocations; reuses cached cross K/V within a patch).
    #[allow(clippy::too_many_arguments)]
    fn forward_step(
        &self,
        x: &mut [f32],
        pos: usize,
        patch_id: usize,
        prev2: &[f32],
        prev1: &[f32],
        rope: &RopeFreqs,
        cache: &mut DecoderLayerCache,
        sc: &mut StepScratch,
    ) {
        let d_local = self.d_local;
        let num_heads = self.num_heads;
        let head_dim = self.head_dim;
        let bf16 = self.bf16_act;

        // 1. Cross-attention to [prev2, prev1] (cached across all bytes in the same patch!)
        if cache.cached_patch_id != Some(patch_id) {
            rms_norm(prev2, &self.ln_cross_kv, self.norm_eps, &mut sc.h);
            maybe_round_bf16(&mut sc.h, bf16);
            gemv(&sc.h, &self.cross_k, &mut cache.ck0);
            gemv(&sc.h, &self.cross_v, &mut cache.cv0);
            maybe_round_bf16(&mut cache.ck0, bf16);
            maybe_round_bf16(&mut cache.cv0, bf16);
            rms_norm(prev1, &self.ln_cross_kv, self.norm_eps, &mut sc.h);
            maybe_round_bf16(&mut sc.h, bf16);
            gemv(&sc.h, &self.cross_k, &mut cache.ck1);
            gemv(&sc.h, &self.cross_v, &mut cache.cv1);
            maybe_round_bf16(&mut cache.ck1, bf16);
            maybe_round_bf16(&mut cache.cv1, bf16);
            cache.cached_patch_id = Some(patch_id);
        }

        rms_norm(x, &self.ln_cross_q, self.norm_eps, &mut sc.h);
        maybe_round_bf16(&mut sc.h, bf16);
        gemv(&sc.h, &self.cross_q, &mut sc.q);
        maybe_round_bf16(&mut sc.q, bf16);
        for head in 0..num_heads {
            let off = head * head_dim;
            let q_h = &sc.q[off..off + head_dim];
            let l0 = dot_f32_slice(q_h, &cache.ck0[off..off + head_dim]) * self.scale;
            let l1 = dot_f32_slice(q_h, &cache.ck1[off..off + head_dim]) * self.scale;
            let m = l0.max(l1);
            let e0 = (l0 - m).exp();
            let e1 = (l1 - m).exp();
            let inv = 1.0f32 / (e0 + e1);
            let p0 = if bf16 { round_bf16(e0 * inv) } else { e0 * inv };
            let p1 = if bf16 { round_bf16(e1 * inv) } else { e1 * inv };
            for j in 0..head_dim {
                sc.attn[off + j] = p0 * cache.cv0[off + j] + p1 * cache.cv1[off + j];
            }
        }
        maybe_round_bf16(&mut sc.attn, bf16);
        gemv(&sc.attn, &self.cross_o, &mut sc.proj);
        add_residual(x, &sc.proj, bf16);

        // 2. Sliding-window causal self-attention
        rms_norm(x, &self.ln_self, self.norm_eps, &mut sc.h);
        maybe_round_bf16(&mut sc.h, bf16);
        gemv(&sc.h, &self.q_proj, &mut sc.q);
        gemv(&sc.h, &self.k_proj, &mut sc.k);
        gemv(&sc.h, &self.v_proj, &mut sc.v);
        maybe_round_bf16(&mut sc.q, bf16);
        maybe_round_bf16(&mut sc.k, bf16);
        maybe_round_bf16(&mut sc.v, bf16);
        rope.apply_heads_inplace(&mut sc.q, num_heads, pos);
        rope.apply_heads_inplace(&mut sc.k, num_heads, pos);
        maybe_round_bf16(&mut sc.q, bf16);
        maybe_round_bf16(&mut sc.k, bf16);
        for v in &mut sc.q {
            *v *= self.scale;
        }
        maybe_round_bf16(&mut sc.q, bf16);
        cache.self_kv.push(&sc.k, &sc.v);

        let cur_pos = cache.self_kv.len - 1;
        let win_start = if self.window_size > 0 {
            cur_pos.saturating_sub(self.window_size - 1)
        } else {
            0
        };
        let win_len = cur_pos - win_start + 1;
        sc.scores.resize(win_len, 0.0);

        for head in 0..num_heads {
            let off = head * head_dim;
            let q_h = &sc.q[off..off + head_dim];
            for (idx, src) in (win_start..=cur_pos).enumerate() {
                let k_h = &cache.self_kv.k[src * d_local + off..src * d_local + off + head_dim];
                sc.scores[idx] = dot_f32_slice(q_h, k_h);
            }
            softmax_inplace(&mut sc.scores[..win_len]);
            maybe_round_bf16(&mut sc.scores[..win_len], bf16);
            let out_h = &mut sc.attn[off..off + head_dim];
            out_h.fill(0.0);
            for (idx, src) in (win_start..=cur_pos).enumerate() {
                let prob = sc.scores[idx];
                let v_h = &cache.self_kv.v[src * d_local + off..src * d_local + off + head_dim];
                for j in 0..head_dim {
                    out_h[j] += prob * v_h[j];
                }
            }
        }
        maybe_round_bf16(&mut sc.attn, bf16);
        gemv(&sc.attn, &self.o_proj, &mut sc.proj);
        add_residual(x, &sc.proj, bf16);

        // 3. SwiGLU FFN
        rms_norm(x, &self.ln_mlp, self.norm_eps, &mut sc.h);
        maybe_round_bf16(&mut sc.h, bf16);
        gemv(&sc.h, &self.gate_proj, &mut sc.gate);
        gemv(&sc.h, &self.up_proj, &mut sc.up);
        maybe_round_bf16(&mut sc.gate, bf16);
        maybe_round_bf16(&mut sc.up, bf16);
        swiglu_inplace(&mut sc.gate, &sc.up, 0.0, 0.0);
        maybe_round_bf16(&mut sc.gate, bf16);
        gemv(&sc.gate, &self.down_proj, &mut sc.proj);
        add_residual(x, &sc.proj, bf16);
    }
}

/// Byte-level Local Decoder with strictly causal shifted Patch Cross-Attn + Horizon-0 LM Head.
#[derive(Debug, Clone)]
pub struct LocalDecoder {
    pub cfg: LocalCodecConfig,
    pub bf16_act: bool,
    pub from_global: WeightMatrix,
    pub bos_patches: [Vec<f32>; 2],
    pub layers: Vec<LocalDecoderBlock>,
    pub head_norm: Vec<f32>,
    pub lm_head: WeightMatrix,
    pub rope: RopeFreqs,
}

/// Incremental KV cache for `LocalDecoder`.
#[derive(Debug, Clone)]
pub struct LocalDecoderCache {
    pub layers: Vec<DecoderLayerCache>,
    pub pos: usize,
    scratch: StepScratch,
    norm_buf: Vec<f32>,
}

impl LocalDecoderCache {
    pub fn new(cfg: &LocalCodecConfig, capacity: usize) -> Self {
        let layers = (0..cfg.decoder_layers)
            .map(|_| DecoderLayerCache::new(cfg.d_local, capacity))
            .collect();
        Self {
            layers,
            pos: 0,
            scratch: StepScratch::new(cfg.d_local, cfg.mlp_dim, cfg.window_size),
            norm_buf: vec![0.0; cfg.d_local],
        }
    }
}

impl LocalDecoder {
    pub fn from_archive(archive: &mut BltwFile, cfg: LocalCodecConfig) -> Result<Self, BltwError> {
        let d_local = cfg.d_local;
        let d_global = cfg.d_global;
        let head_dim = d_local / cfg.num_heads;
        let bf16_act = archive.storage_mode() == "bf16";

        let from_global =
            archive.read_linear("local_decoder.from_global.kernel", d_global, d_local)?;
        let mut bos_flat = archive.read_f32("local_decoder.bos_patches", &[2, d_local])?;
        maybe_round_bf16(&mut bos_flat, bf16_act);
        let bos_patches = [bos_flat[..d_local].to_vec(), bos_flat[d_local..].to_vec()];
        let layers = LocalDecoderBlock::load_stacked(archive, &cfg)?;
        let head_norm = archive.read_f32("local_decoder.mtp_head.norm.scale", &[d_local])?;
        let lm_head =
            archive.read_linear("local_decoder.mtp_head.lm_head.kernel", d_local, VOCAB_SIZE)?;
        let rope = RopeFreqs::new(head_dim, cfg.rope_base, cfg.is_rirope, cfg.rope_scale);

        Ok(Self {
            cfg,
            bf16_act,
            from_global,
            bos_patches,
            layers,
            head_norm,
            lm_head,
            rope,
        })
    }

    /// Project completed global latents `[num_patches, d_global]` -> `[num_patches, d_local]`.
    pub fn project_global_batch(&self, global_latents: &[f32], num_patches: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; num_patches * self.cfg.d_local];
        gemm(global_latents, num_patches, &self.from_global, &mut out);
        maybe_round_bf16(&mut out, self.bf16_act);
        out
    }

    /// Project a single completed global latent `[d_global]` -> `[d_local]`.
    pub fn project_global_one(&self, global_latent: &[f32], out: &mut [f32]) {
        gemv(global_latent, &self.from_global, out);
        maybe_round_bf16(out, self.bf16_act);
    }

    /// Prefill `seq_len` bytes, returning hidden states `[seq_len, d_local]` and writing final logits `[256]`.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill(
        &self,
        byte_hidden: &[f32],
        seq_len: usize,
        patch_ids: &[usize],
        padded_proj: &[f32],
        num_padded_patches: usize,
        cache: &mut LocalDecoderCache,
        last_logits: &mut [f32],
    ) -> Vec<f32> {
        let d_local = self.cfg.d_local;
        let mut hidden = byte_hidden.to_vec();
        let start_pos = cache.pos;
        for (layer, lcache) in self.layers.iter().zip(cache.layers.iter_mut()) {
            layer.forward_prefill(
                &mut hidden,
                seq_len,
                start_pos,
                patch_ids,
                padded_proj,
                num_padded_patches,
                &self.rope,
                lcache,
            );
        }
        cache.pos += seq_len;
        if seq_len > 0 {
            let last_h = &hidden[(seq_len - 1) * d_local..seq_len * d_local];
            rms_norm(
                last_h,
                &self.head_norm,
                self.cfg.norm_eps,
                &mut cache.norm_buf,
            );
            maybe_round_bf16(&mut cache.norm_buf, self.bf16_act);
            gemv(&cache.norm_buf, &self.lm_head, last_logits);
            maybe_round_bf16(last_logits, self.bf16_act);
        }
        hidden
    }

    /// Compute Horizon-0 logits `[seq_len, 256]` from decoded hidden states `[seq_len, d_local]`.
    pub fn logits_h0_batch(&self, decoded_hidden: &[f32], seq_len: usize) -> Vec<f32> {
        let d_local = self.cfg.d_local;
        let mut normed = vec![0.0f32; seq_len * d_local];
        for t in 0..seq_len {
            rms_norm(
                &decoded_hidden[t * d_local..(t + 1) * d_local],
                &self.head_norm,
                self.cfg.norm_eps,
                &mut normed[t * d_local..(t + 1) * d_local],
            );
        }
        maybe_round_bf16(&mut normed, self.bf16_act);
        let mut logits = vec![0.0f32; seq_len * VOCAB_SIZE];
        gemm(&normed, seq_len, &self.lm_head, &mut logits);
        maybe_round_bf16(&mut logits, self.bf16_act);
        logits
    }

    /// Single-byte incremental decode step returning next-byte Horizon-0 logits in `out_logits[256]`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_byte(
        &self,
        byte_hidden: &[f32],
        patch_id: usize,
        prev2: &[f32],
        prev1: &[f32],
        cache: &mut LocalDecoderCache,
        x_buf: &mut [f32],
        out_logits: &mut [f32],
    ) {
        x_buf.copy_from_slice(byte_hidden);
        let pos = cache.pos;
        for (layer, lcache) in self.layers.iter().zip(cache.layers.iter_mut()) {
            layer.forward_step(
                x_buf,
                pos,
                patch_id,
                prev2,
                prev1,
                &self.rope,
                lcache,
                &mut cache.scratch,
            );
        }
        cache.pos += 1;
        rms_norm(
            x_buf,
            &self.head_norm,
            self.cfg.norm_eps,
            &mut cache.norm_buf,
        );
        maybe_round_bf16(&mut cache.norm_buf, self.bf16_act);
        gemv(&cache.norm_buf, &self.lm_head, out_logits);
        maybe_round_bf16(out_logits, self.bf16_act);
    }
}
