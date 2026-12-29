//! Shared sliding-window causal Transformer block (`ByteEntropyModel` and `LocalEncoder`) with KV cache.

use rayon::prelude::*;

use crate::bltw::{BltwError, BltwFile};
use crate::ops::{
    RopeFreqs, WeightMatrix, add_residual, dot_f32_slice, gemm, gemv, maybe_round_bf16, rms_norm,
    round_bf16, softmax_inplace, swiglu_inplace,
};

/// KV cache for a single causal self-attention layer (`[seq_len, num_heads, head_dim]`).
#[derive(Debug, Clone)]
pub struct LayerKvCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub len: usize,
    pub qk_stride: usize,
    pub v_stride: usize,
}

impl LayerKvCache {
    pub fn with_capacity(max_seq: usize, qk_stride: usize, v_stride: usize) -> Self {
        Self {
            k: Vec::with_capacity(max_seq * qk_stride),
            v: Vec::with_capacity(max_seq * v_stride),
            len: 0,
            qk_stride,
            v_stride,
        }
    }

    pub fn clear(&mut self) {
        self.k.clear();
        self.v.clear();
        self.len = 0;
    }

    #[inline]
    pub fn push(&mut self, k_pos: &[f32], v_pos: &[f32]) {
        debug_assert_eq!(k_pos.len(), self.qk_stride);
        debug_assert_eq!(v_pos.len(), self.v_stride);
        self.k.extend_from_slice(k_pos);
        self.v.extend_from_slice(v_pos);
        self.len += 1;
    }

    #[inline]
    pub fn extend_batch(&mut self, k_batch: &[f32], v_batch: &[f32], count: usize) {
        debug_assert_eq!(k_batch.len(), count * self.qk_stride);
        debug_assert_eq!(v_batch.len(), count * self.v_stride);
        self.k.extend_from_slice(k_batch);
        self.v.extend_from_slice(v_batch);
        self.len += count;
    }
}

/// Reusable zero-allocation scratch buffers for single-token `CausalBlock` steps.
#[derive(Debug, Clone)]
pub struct StepScratch {
    pub h: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn: Vec<f32>,
    pub proj: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub scores: Vec<f32>,
}

impl StepScratch {
    pub fn new(d_model: usize, mlp_dim: usize, window_size: usize) -> Self {
        Self {
            h: vec![0.0; d_model],
            q: vec![0.0; d_model],
            k: vec![0.0; d_model],
            v: vec![0.0; d_model],
            attn: vec![0.0; d_model],
            proj: vec![0.0; d_model],
            gate: vec![0.0; mlp_dim],
            up: vec![0.0; mlp_dim],
            scores: Vec::with_capacity(window_size.max(64)),
        }
    }
}

/// Pre-norm sliding-window causal Transformer block (`RMSNorm` + MHA + `RoPE` + `SwiGLU`).
#[derive(Debug, Clone)]
pub struct CausalBlock {
    pub d_model: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub mlp_dim: usize,
    pub window_size: usize,
    pub norm_eps: f32,
    pub scale: f32,
    pub bf16_act: bool,
    pub ln1: Vec<f32>,
    pub q_proj: WeightMatrix,
    pub k_proj: WeightMatrix,
    pub v_proj: WeightMatrix,
    pub o_proj: WeightMatrix,
    pub ln2: Vec<f32>,
    pub gate_proj: WeightMatrix,
    pub up_proj: WeightMatrix,
    pub down_proj: WeightMatrix,
}

impl CausalBlock {
    /// Load `num_layers` stacked `scan_layers` blocks from `.bltw` with the given key prefix
    /// (e.g. `""` for `ByteEntropyModel`, `"local_encoder."` for `LocalEncoder`).
    #[allow(clippy::too_many_arguments)]
    pub fn load_stacked(
        archive: &mut BltwFile,
        prefix: &str,
        num_layers: usize,
        d_model: usize,
        num_heads: usize,
        mlp_dim: usize,
        window_size: usize,
        norm_eps: f32,
    ) -> Result<Vec<Self>, BltwError> {
        if num_layers == 0 {
            return Ok(Vec::new());
        }
        assert_eq!(d_model % num_heads, 0);
        let head_dim = d_model / num_heads;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let bf16_act = archive.storage_mode() == "bf16";

        let k = |suffix: &str| format!("{prefix}scan_layers.{suffix}");
        let mut ln1s = archive.read_stacked_f32(&k("ln1.scale"), num_layers, &[d_model])?;
        let mut qs =
            archive.read_stacked_linear(&k("q_proj.kernel"), num_layers, d_model, d_model)?;
        let mut ks =
            archive.read_stacked_linear(&k("k_proj.kernel"), num_layers, d_model, d_model)?;
        let mut vs =
            archive.read_stacked_linear(&k("v_proj.kernel"), num_layers, d_model, d_model)?;
        let mut os =
            archive.read_stacked_linear(&k("o_proj.kernel"), num_layers, d_model, d_model)?;
        let mut ln2s = archive.read_stacked_f32(&k("ln2.scale"), num_layers, &[d_model])?;
        let mut gates = archive.read_stacked_linear(
            &k("mlp.gate_proj.kernel"),
            num_layers,
            d_model,
            mlp_dim,
        )?;
        let mut ups =
            archive.read_stacked_linear(&k("mlp.up_proj.kernel"), num_layers, d_model, mlp_dim)?;
        let mut downs = archive.read_stacked_linear(
            &k("mlp.down_proj.kernel"),
            num_layers,
            mlp_dim,
            d_model,
        )?;

        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layers.push(Self {
                d_model,
                num_heads,
                head_dim,
                mlp_dim,
                window_size,
                norm_eps,
                scale,
                bf16_act,
                ln1: ln1s.remove(0),
                q_proj: qs.remove(0),
                k_proj: ks.remove(0),
                v_proj: vs.remove(0),
                o_proj: os.remove(0),
                ln2: ln2s.remove(0),
                gate_proj: gates.remove(0),
                up_proj: ups.remove(0),
                down_proj: downs.remove(0),
            });
        }
        Ok(layers)
    }

    /// Single-position incremental step updating `x` in-place and appending to `kv` (zero heap allocations).
    pub fn forward_step(
        &self,
        x: &mut [f32],
        pos: usize,
        rope: &RopeFreqs,
        kv: &mut LayerKvCache,
        sc: &mut StepScratch,
    ) {
        let d = self.d_model;
        let nh = self.num_heads;
        let hd = self.head_dim;
        let bf16 = self.bf16_act;

        rms_norm(x, &self.ln1, self.norm_eps, &mut sc.h);
        maybe_round_bf16(&mut sc.h, bf16);
        gemv(&sc.h, &self.q_proj, &mut sc.q);
        gemv(&sc.h, &self.k_proj, &mut sc.k);
        gemv(&sc.h, &self.v_proj, &mut sc.v);
        maybe_round_bf16(&mut sc.q, bf16);
        maybe_round_bf16(&mut sc.k, bf16);
        maybe_round_bf16(&mut sc.v, bf16);

        rope.apply_heads_inplace(&mut sc.q, nh, pos);
        rope.apply_heads_inplace(&mut sc.k, nh, pos);
        maybe_round_bf16(&mut sc.q, bf16);
        maybe_round_bf16(&mut sc.k, bf16);
        for v in &mut sc.q {
            *v *= self.scale;
        }
        maybe_round_bf16(&mut sc.q, bf16);
        kv.push(&sc.k, &sc.v);

        let cur_pos = kv.len - 1;
        let win_start = if self.window_size > 0 {
            cur_pos.saturating_sub(self.window_size - 1)
        } else {
            0
        };
        let win_len = cur_pos - win_start + 1;
        sc.scores.resize(win_len, 0.0);

        for h in 0..nh {
            let h_off = h * hd;
            let q_h = &sc.q[h_off..h_off + hd];
            for (idx, s) in (win_start..=cur_pos).enumerate() {
                let k_h = &kv.k[s * d + h_off..s * d + h_off + hd];
                sc.scores[idx] = dot_f32_slice(q_h, k_h);
            }
            softmax_inplace(&mut sc.scores[..win_len]);
            maybe_round_bf16(&mut sc.scores[..win_len], bf16);

            let out_h = &mut sc.attn[h_off..h_off + hd];
            out_h.fill(0.0);
            for (idx, s) in (win_start..=cur_pos).enumerate() {
                let p = sc.scores[idx];
                let v_h = &kv.v[s * d + h_off..s * d + h_off + hd];
                for j in 0..hd {
                    out_h[j] += p * v_h[j];
                }
            }
        }
        maybe_round_bf16(&mut sc.attn, bf16);

        gemv(&sc.attn, &self.o_proj, &mut sc.proj);
        for (xi, &pi) in x.iter_mut().zip(&sc.proj) {
            let sum = *xi + if bf16 { round_bf16(pi) } else { pi };
            *xi = if bf16 { round_bf16(sum) } else { sum };
        }

        rms_norm(x, &self.ln2, self.norm_eps, &mut sc.h);
        maybe_round_bf16(&mut sc.h, bf16);
        gemv(&sc.h, &self.gate_proj, &mut sc.gate);
        gemv(&sc.h, &self.up_proj, &mut sc.up);
        maybe_round_bf16(&mut sc.gate, bf16);
        maybe_round_bf16(&mut sc.up, bf16);
        swiglu_inplace(&mut sc.gate, &sc.up, 0.0, 0.0);
        maybe_round_bf16(&mut sc.gate, bf16);
        gemv(&sc.gate, &self.down_proj, &mut sc.proj);
        for (xi, &pi) in x.iter_mut().zip(&sc.proj) {
            let sum = *xi + if bf16 { round_bf16(pi) } else { pi };
            *xi = if bf16 { round_bf16(sum) } else { sum };
        }
    }

    /// Batched prompt prefill over `seq_len` positions starting at `start_pos`, appending all K/V to `kv`.
    pub fn forward_prefill(
        &self,
        hidden: &mut [f32],
        seq_len: usize,
        start_pos: usize,
        rope: &RopeFreqs,
        kv: &mut LayerKvCache,
    ) {
        if seq_len == 0 {
            return;
        }
        let d_model = self.d_model;
        let num_heads = self.num_heads;
        let head_dim = self.head_dim;
        let bf16 = self.bf16_act;

        let mut h_buf = vec![0.0f32; seq_len * d_model];
        let norm_rows = |src: &[f32], weight: &[f32], dst: &mut [f32]| {
            for t in 0..seq_len {
                let r = t * d_model..(t + 1) * d_model;
                rms_norm(&src[r.clone()], weight, self.norm_eps, &mut dst[r]);
            }
            maybe_round_bf16(dst, bf16);
        };
        norm_rows(hidden, &self.ln1, &mut h_buf);

        let mut q_buf = vec![0.0f32; seq_len * d_model];
        let mut k_buf = vec![0.0f32; seq_len * d_model];
        let mut v_buf = vec![0.0f32; seq_len * d_model];
        gemm(&h_buf, seq_len, &self.q_proj, &mut q_buf);
        gemm(&h_buf, seq_len, &self.k_proj, &mut k_buf);
        gemm(&h_buf, seq_len, &self.v_proj, &mut v_buf);
        maybe_round_bf16(&mut q_buf, bf16);
        maybe_round_bf16(&mut k_buf, bf16);
        maybe_round_bf16(&mut v_buf, bf16);

        for t in 0..seq_len {
            let pos = start_pos + t;
            rope.apply_heads_inplace(&mut q_buf[t * d_model..(t + 1) * d_model], num_heads, pos);
            rope.apply_heads_inplace(&mut k_buf[t * d_model..(t + 1) * d_model], num_heads, pos);
        }
        maybe_round_bf16(&mut q_buf, bf16);
        maybe_round_bf16(&mut k_buf, bf16);
        for v in &mut q_buf {
            *v *= self.scale;
        }
        maybe_round_bf16(&mut q_buf, bf16);

        let kv_base = kv.len;
        kv.extend_batch(&k_buf, &v_buf, seq_len);

        let mut attn = vec![0.0f32; seq_len * d_model];
        let win = self.window_size;
        let k_all = &kv.k;
        let v_all = &kv.v;

        let compute_row = |t: usize, out_row: &mut [f32]| {
            let cur_pos = kv_base + t;
            let win_start = if win > 0 {
                cur_pos.saturating_sub(win - 1)
            } else {
                0
            };
            let win_len = cur_pos - win_start + 1;
            let mut scores = vec![0.0f32; win_len];
            let q_row = &q_buf[t * d_model..(t + 1) * d_model];
            for head in 0..num_heads {
                let h_off = head * head_dim;
                let q_h = &q_row[h_off..h_off + head_dim];
                for (idx, src) in (win_start..=cur_pos).enumerate() {
                    let k_h = &k_all[src * d_model + h_off..src * d_model + h_off + head_dim];
                    scores[idx] = dot_f32_slice(q_h, k_h);
                }
                softmax_inplace(&mut scores);
                maybe_round_bf16(&mut scores, bf16);
                let out_h = &mut out_row[h_off..h_off + head_dim];
                out_h.fill(0.0);
                for (idx, src) in (win_start..=cur_pos).enumerate() {
                    let prob = scores[idx];
                    let v_h = &v_all[src * d_model + h_off..src * d_model + h_off + head_dim];
                    for j in 0..head_dim {
                        out_h[j] += prob * v_h[j];
                    }
                }
            }
            maybe_round_bf16(out_row, bf16);
        };

        if seq_len >= 16 {
            attn.par_chunks_exact_mut(d_model)
                .enumerate()
                .for_each(|(t, out_row)| compute_row(t, out_row));
        } else {
            for (t, out_row) in attn.chunks_exact_mut(d_model).enumerate() {
                compute_row(t, out_row);
            }
        }

        let mut proj = vec![0.0f32; seq_len * d_model];
        gemm(&attn, seq_len, &self.o_proj, &mut proj);
        add_residual(hidden, &proj, bf16);

        norm_rows(hidden, &self.ln2, &mut h_buf);

        let mut gate = vec![0.0f32; seq_len * self.mlp_dim];
        let mut up = vec![0.0f32; seq_len * self.mlp_dim];
        gemm(&h_buf, seq_len, &self.gate_proj, &mut gate);
        gemm(&h_buf, seq_len, &self.up_proj, &mut up);
        maybe_round_bf16(&mut gate, bf16);
        maybe_round_bf16(&mut up, bf16);
        swiglu_inplace(&mut gate, &up, 0.0, 0.0);
        maybe_round_bf16(&mut gate, bf16);
        gemm(&gate, seq_len, &self.down_proj, &mut proj);
        add_residual(hidden, &proj, bf16);
    }
}
