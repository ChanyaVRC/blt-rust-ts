//! Dual-stream `LoomFormer` Global Latent Trunk (24L, arXiv:2611.30634) with `O(1)` incremental KV + matrix-memory cache.

use rayon::prelude::*;

use crate::bltw::{BltwError, BltwFile};
use crate::ops::{
    RopeFreqs, WeightMatrix, dot_f32_slice, gelu_approx, gemm, gemv, maybe_round_bf16, rms_norm,
    rms_norm_unit, rms_norm_unit_inplace, round_bf16, sigmoid, softmax_inplace, swiglu_inplace,
};
use crate::transformer::LayerKvCache;

/// `LoomFormer`-specific dual-stream matrix-memory hyperparameters.
#[derive(Debug, Clone)]
pub struct LoomHyperParams {
    pub d_k: usize,
    pub d_r: usize,
    pub rope_dim: usize,
    pub ffn_m_dim: usize,
    pub last_ffn_x_dim: usize,
    pub static_read_gate_init: f32,
    pub read_key_scale: f32,
    pub read_key_eps: f32,
    pub write_eps: Option<f32>,
    pub embed_write_divisor: Option<f32>,
    pub qk_scale_uses_head_dim: bool,
    pub situ_beta1: f32,
    pub situ_beta2: f32,
}

impl LoomHyperParams {
    /// Phase 2-6 500M `LoomFormer` hyperparameters (`configs/main_500m.yaml`).
    pub const fn default_500m() -> Self {
        Self {
            d_k: 32,
            d_r: 256,
            rope_dim: 20,
            ffn_m_dim: 1088,
            last_ffn_x_dim: 3584,
            static_read_gate_init: 0.99,
            read_key_scale: 0.1,
            read_key_eps: 1e-4,
            write_eps: None,
            embed_write_divisor: None,
            qk_scale_uses_head_dim: true,
            situ_beta1: 0.0,
            situ_beta2: 0.0,
        }
    }
}

/// Global Latent Trunk configuration (`configs/main_500m.yaml`).
#[derive(Debug, Clone)]
pub struct GlobalTrunkConfig {
    pub d_model: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub mlp_dim: usize,
    pub rope_base: f32,
    pub is_rirope: bool,
    pub rope_scale: f32,
    pub norm_eps: f32,
    pub loom: LoomHyperParams,
}

impl GlobalTrunkConfig {
    /// Phase 2-6 500M `LoomFormer` Global Trunk config (`configs/main_500m.yaml`).
    pub const fn default_500m() -> Self {
        Self {
            d_model: 1280,
            num_layers: 24,
            num_heads: 16,
            mlp_dim: 2496,
            rope_base: 10_000.0,
            is_rirope: true,
            rope_scale: 1.0,
            norm_eps: 1e-6,
            loom: LoomHyperParams::default_500m(),
        }
    }

    #[inline]
    pub const fn head_dim(&self) -> usize {
        self.d_model / self.num_heads
    }

    #[inline]
    pub fn write_eps(&self) -> f32 {
        self.loom.write_eps.unwrap_or(self.norm_eps)
    }

    #[inline]
    pub fn attn_scale(&self) -> f32 {
        let denom = if self.loom.qk_scale_uses_head_dim {
            self.head_dim()
        } else {
            self.head_dim() + self.loom.rope_dim
        };
        1.0f32 / (denom as f32).sqrt()
    }
}

#[derive(Debug, Clone)]
struct MShift {
    w_sg: WeightMatrix,
    b_sg: Vec<f32>,
}

#[derive(Debug, Clone)]
struct MRead {
    w_r2: WeightMatrix,
    b_r2: Vec<f32>,
    w_rg: WeightMatrix,
    b_rg: Vec<f32>,
    w_rg_bar: WeightMatrix,
    b_rg_bar: Vec<f32>,
    q_bar: Vec<f32>, // [num_heads * d_k]
}

#[derive(Debug, Clone)]
struct MWrite {
    w_w2: WeightMatrix,
    b_w2: Vec<f32>,
    w_wg: WeightMatrix,
    b_wg: Vec<f32>,
}

#[derive(Debug, Clone)]
struct LoomEmbedWrite {
    w_e: WeightMatrix,
    w_w1: WeightMatrix,
    m_write: MWrite,
}

#[derive(Debug, Clone)]
struct LoomMha {
    m_shift: MShift,
    w_r1: WeightMatrix,
    read_q: MRead,
    read_k: MRead,
    read_o: MRead,
    read_v: MRead,
    c_qk: f32,
    c_vo: f32,
    w_q: WeightMatrix,
    w_k: WeightMatrix,
    w_o: WeightMatrix,
    w_w1: Option<WeightMatrix>,
    m_write: Option<MWrite>,
}

#[derive(Debug, Clone)]
struct SwiGluWeights {
    gate: WeightMatrix,
    up: WeightMatrix,
    down: WeightMatrix,
}

#[derive(Debug, Clone)]
struct LoomLayer {
    write_m: bool,
    ln_1: Vec<f32>,
    loom_mha: LoomMha,
    ln_2: Vec<f32>,
    ffn_x: SwiGluWeights,
    ffn_m: Option<SwiGluWeights>,
    ffn_w_w1: Option<WeightMatrix>,
    ffn_m_write: Option<MWrite>,
}

/// Complete `LoomFormer` Global Latent Trunk (24 layers for 500M).
#[derive(Debug, Clone)]
pub struct LoomFormerTrunk {
    pub cfg: GlobalTrunkConfig,
    pub bf16_act: bool,
    embed_write: LoomEmbedWrite,
    layers: Vec<LoomLayer>,
    final_norm: Vec<f32>,
    rope: RopeFreqs,
    attn_scale: f32,
    write_eps: f32,
    static_gate_mult: f32,
}

/// Reusable zero-allocation scratch buffers for single-patch `LoomFormer` decode steps.
#[derive(Debug, Clone)]
struct LoomStepScratch {
    x_cur: Vec<f32>,
    m_cur: Vec<f32>,
    m_tilde: Vec<f32>,
    h1: Vec<f32>,
    h2: Vec<f32>,
    xr: Vec<f32>,
    xw: Vec<f32>,
    sg_logits: Vec<f32>,
    qm_raw: Vec<f32>,
    dyn_logits: Vec<f32>,
    stat_logits: Vec<f32>,
    qm_buf: Vec<f32>,
    q_tilde: Vec<f32>,
    k_tilde: Vec<f32>,
    o_m: Vec<f32>,
    v_cur: Vec<f32>,
    qr: Vec<f32>,
    kr: Vec<f32>,
    q_full: Vec<f32>,
    k_full: Vec<f32>,
    o_buf: Vec<f32>,
    dx: Vec<f32>,
    dm_attn: Vec<f32>,
    dm_ffn: Vec<f32>,
    o_norm: Vec<f32>,
    o_ffn: Vec<f32>,
    km_raw: Vec<f32>,
    wg_logits: Vec<f32>,
    ffn_gate: Vec<f32>,
    ffn_up: Vec<f32>,
    scores: Vec<f32>,
}

impl LoomStepScratch {
    fn new(cfg: &GlobalTrunkConfig) -> Self {
        let d = cfg.d_model;
        let nh = cfg.num_heads;
        let hd = cfg.head_dim();
        let dk = cfg.loom.d_k;
        let dr = cfg.loom.d_r;
        let rdim = cfg.loom.rope_dim;
        let max_ffn = cfg
            .mlp_dim
            .max(cfg.loom.last_ffn_x_dim)
            .max(cfg.loom.ffn_m_dim);
        Self {
            x_cur: vec![0.0; d],
            m_cur: vec![0.0; dk * hd],
            m_tilde: vec![0.0; dk * hd],
            h1: vec![0.0; d],
            h2: vec![0.0; d],
            xr: vec![0.0; dr],
            xw: vec![0.0; dr],
            sg_logits: vec![0.0; dk],
            qm_raw: vec![0.0; nh * dk],
            dyn_logits: vec![0.0; nh],
            stat_logits: vec![0.0; nh],
            qm_buf: vec![0.0; nh * dk],
            q_tilde: vec![0.0; d],
            k_tilde: vec![0.0; d],
            o_m: vec![0.0; d],
            v_cur: vec![0.0; d],
            qr: vec![0.0; nh * rdim],
            kr: vec![0.0; nh * rdim],
            q_full: vec![0.0; nh * (hd + rdim)],
            k_full: vec![0.0; nh * (hd + rdim)],
            o_buf: vec![0.0; d],
            dx: vec![0.0; d],
            dm_attn: vec![0.0; dk * hd],
            dm_ffn: vec![0.0; dk * hd],
            o_norm: vec![0.0; d],
            o_ffn: vec![0.0; d],
            km_raw: vec![0.0; nh * dk],
            wg_logits: vec![0.0; nh],
            ffn_gate: vec![0.0; max_ffn],
            ffn_up: vec![0.0; max_ffn],
            scores: Vec::with_capacity(256),
        }
    }
}

/// Incremental state for `LoomFormerTrunk`: per-layer KV cache + previous-patch matrix memory `M[t-1]`.
#[derive(Debug, Clone)]
pub struct LoomTrunkCache {
    pub kv_layers: Vec<LayerKvCache>,
    pub prev_m: Vec<Option<Vec<f32>>>,
    pub pos: usize,
    scratch: LoomStepScratch,
}

impl LoomTrunkCache {
    pub fn new(cfg: &GlobalTrunkConfig, patch_capacity: usize) -> Self {
        let qk_stride = cfg.num_heads * (cfg.head_dim() + cfg.loom.rope_dim);
        let v_stride = cfg.d_model;
        let kv_layers = (0..cfg.num_layers)
            .map(|_| LayerKvCache::with_capacity(patch_capacity, qk_stride, v_stride))
            .collect();
        let prev_m = vec![None; cfg.num_layers];
        Self {
            kv_layers,
            prev_m,
            pos: 0,
            scratch: LoomStepScratch::new(cfg),
        }
    }
}

fn load_single_mread(
    archive: &mut BltwFile,
    prefix: &str,
    d_model: usize,
    num_heads: usize,
    d_r: usize,
    d_k: usize,
) -> Result<MRead, BltwError> {
    let k = |s: &str| format!("{prefix}.{s}");
    Ok(MRead {
        w_r2: archive.read_linear(&k("W_r2.kernel"), d_r, num_heads * d_k)?,
        b_r2: archive.read_f32(&k("W_r2.bias"), &[num_heads * d_k])?,
        w_rg: archive.read_linear(&k("W_rg.kernel"), d_model, num_heads)?,
        b_rg: archive.read_f32(&k("b_rg"), &[num_heads])?,
        w_rg_bar: archive.read_linear(&k("W_rg_bar.kernel"), d_model, num_heads)?,
        b_rg_bar: archive.read_f32(&k("b_rg_bar"), &[num_heads])?,
        q_bar: archive.read_f32(&k("q_bar"), &[num_heads, d_k])?,
    })
}

#[allow(clippy::similar_names)]
fn load_stacked_mread(
    archive: &mut BltwFile,
    prefix: &str,
    nl: usize,
    d_model: usize,
    num_heads: usize,
    d_r: usize,
    d_k: usize,
) -> Result<Vec<MRead>, BltwError> {
    let k = |s: &str| format!("{prefix}.{s}");
    let mut w_r2s = archive.read_stacked_linear(&k("W_r2.kernel"), nl, d_r, num_heads * d_k)?;
    let mut b_r2s = archive.read_stacked_f32(&k("W_r2.bias"), nl, &[num_heads * d_k])?;
    let mut w_rgs = archive.read_stacked_linear(&k("W_rg.kernel"), nl, d_model, num_heads)?;
    let mut b_rgs = archive.read_stacked_f32(&k("b_rg"), nl, &[num_heads])?;
    let mut w_rg_bars =
        archive.read_stacked_linear(&k("W_rg_bar.kernel"), nl, d_model, num_heads)?;
    let mut b_rg_bars = archive.read_stacked_f32(&k("b_rg_bar"), nl, &[num_heads])?;
    let mut q_bars = archive.read_stacked_f32(&k("q_bar"), nl, &[num_heads, d_k])?;

    let mut out = Vec::with_capacity(nl);
    for _ in 0..nl {
        out.push(MRead {
            w_r2: w_r2s.remove(0),
            b_r2: b_r2s.remove(0),
            w_rg: w_rgs.remove(0),
            b_rg: b_rgs.remove(0),
            w_rg_bar: w_rg_bars.remove(0),
            b_rg_bar: b_rg_bars.remove(0),
            q_bar: q_bars.remove(0),
        });
    }
    Ok(out)
}

fn load_single_mwrite(
    archive: &mut BltwFile,
    prefix: &str,
    d_model: usize,
    num_heads: usize,
    d_r: usize,
    d_k: usize,
) -> Result<MWrite, BltwError> {
    let k = |s: &str| format!("{prefix}.{s}");
    Ok(MWrite {
        w_w2: archive.read_linear(&k("W_w2.kernel"), d_r, num_heads * d_k)?,
        b_w2: archive.read_f32(&k("W_w2.bias"), &[num_heads * d_k])?,
        w_wg: archive.read_linear(&k("W_wg.kernel"), d_model, num_heads)?,
        b_wg: archive.read_f32(&k("b_wg"), &[num_heads])?,
    })
}

#[allow(clippy::similar_names)]
fn load_stacked_mwrite(
    archive: &mut BltwFile,
    prefix: &str,
    nl: usize,
    d_model: usize,
    num_heads: usize,
    d_r: usize,
    d_k: usize,
) -> Result<Vec<MWrite>, BltwError> {
    let k = |s: &str| format!("{prefix}.{s}");
    let mut w_w2s = archive.read_stacked_linear(&k("W_w2.kernel"), nl, d_r, num_heads * d_k)?;
    let mut b_w2s = archive.read_stacked_f32(&k("W_w2.bias"), nl, &[num_heads * d_k])?;
    let mut w_wgs = archive.read_stacked_linear(&k("W_wg.kernel"), nl, d_model, num_heads)?;
    let mut b_wgs = archive.read_stacked_f32(&k("b_wg"), nl, &[num_heads])?;

    let mut out = Vec::with_capacity(nl);
    for _ in 0..nl {
        out.push(MWrite {
            w_w2: w_w2s.remove(0),
            b_w2: b_w2s.remove(0),
            w_wg: w_wgs.remove(0),
            b_wg: b_wgs.remove(0),
        });
    }
    Ok(out)
}

impl LoomFormerTrunk {
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    pub fn from_archive(archive: &mut BltwFile, cfg: GlobalTrunkConfig) -> Result<Self, BltwError> {
        assert!(cfg.num_layers >= 1);
        let d = cfg.d_model;
        let nh = cfg.num_heads;
        let dk = cfg.loom.d_k;
        let dr = cfg.loom.d_r;
        let rdim = cfg.loom.rope_dim;

        let embed_write = LoomEmbedWrite {
            w_e: archive.read_linear("global_trunk.embed_write.W_e.kernel", d, d)?,
            w_w1: archive.read_linear("global_trunk.embed_write.W_w1.kernel", d, dr)?,
            m_write: load_single_mwrite(
                archive,
                "global_trunk.embed_write.m_write",
                d,
                nh,
                dr,
                dk,
            )?,
        };

        let mut layers = Vec::with_capacity(cfg.num_layers);
        let n_scan = cfg.num_layers - 1;
        if n_scan > 0 {
            let k = |s: &str| format!("global_trunk.scan_layers.{s}");
            let mut ln1s = archive.read_stacked_f32(&k("ln_1.scale"), n_scan, &[d])?;
            let mut ln2s = archive.read_stacked_f32(&k("ln_2.scale"), n_scan, &[d])?;

            let mut w_sgs =
                archive.read_stacked_linear(&k("loom_mha.m_shift.W_sg.kernel"), n_scan, d, dk)?;
            let mut b_sgs = archive.read_stacked_f32(&k("loom_mha.m_shift.b_sg"), n_scan, &[dk])?;
            let mut w_r1s =
                archive.read_stacked_linear(&k("loom_mha.W_r1.kernel"), n_scan, d, dr)?;
            let mut rq = load_stacked_mread(archive, &k("loom_mha.read_q"), n_scan, d, nh, dr, dk)?;
            let mut rk = load_stacked_mread(archive, &k("loom_mha.read_k"), n_scan, d, nh, dr, dk)?;
            let mut ro = load_stacked_mread(archive, &k("loom_mha.read_o"), n_scan, d, nh, dr, dk)?;
            let mut rv = load_stacked_mread(archive, &k("loom_mha.read_v"), n_scan, d, nh, dr, dk)?;
            let mut c_qks = archive.read_stacked_f32(&k("loom_mha.c_qk"), n_scan, &[1])?;
            let mut c_vos = archive.read_stacked_f32(&k("loom_mha.c_vo"), n_scan, &[1])?;
            let mut w_qs =
                archive.read_stacked_linear(&k("loom_mha.W_q.kernel"), n_scan, d, nh * rdim)?;
            let mut w_ks =
                archive.read_stacked_linear(&k("loom_mha.W_k.kernel"), n_scan, d, nh * rdim)?;
            let mut w_os = archive.read_stacked_linear(&k("loom_mha.W_o.kernel"), n_scan, d, d)?;
            let mut w_w1s =
                archive.read_stacked_linear(&k("loom_mha.W_w1.kernel"), n_scan, d, dr)?;
            let mut mws =
                load_stacked_mwrite(archive, &k("loom_mha.m_write"), n_scan, d, nh, dr, dk)?;

            let mut fx_g = archive.read_stacked_linear(
                &k("ffn_x.gate_proj.kernel"),
                n_scan,
                d,
                cfg.mlp_dim,
            )?;
            let mut fx_u =
                archive.read_stacked_linear(&k("ffn_x.up_proj.kernel"), n_scan, d, cfg.mlp_dim)?;
            let mut fx_d = archive.read_stacked_linear(
                &k("ffn_x.down_proj.kernel"),
                n_scan,
                cfg.mlp_dim,
                d,
            )?;

            let fm_dim = cfg.loom.ffn_m_dim;
            let mut fm_g =
                archive.read_stacked_linear(&k("ffn_m.gate_proj.kernel"), n_scan, d, fm_dim)?;
            let mut fm_u =
                archive.read_stacked_linear(&k("ffn_m.up_proj.kernel"), n_scan, d, fm_dim)?;
            let mut fm_d =
                archive.read_stacked_linear(&k("ffn_m.down_proj.kernel"), n_scan, fm_dim, d)?;
            let mut ffn_w_w1s =
                archive.read_stacked_linear(&k("ffn_W_w1.kernel"), n_scan, d, dr)?;
            let mut ffn_mws =
                load_stacked_mwrite(archive, &k("ffn_m_write"), n_scan, d, nh, dr, dk)?;

            for _ in 0..n_scan {
                layers.push(LoomLayer {
                    write_m: true,
                    ln_1: ln1s.remove(0),
                    loom_mha: LoomMha {
                        m_shift: MShift {
                            w_sg: w_sgs.remove(0),
                            b_sg: b_sgs.remove(0),
                        },
                        w_r1: w_r1s.remove(0),
                        read_q: rq.remove(0),
                        read_k: rk.remove(0),
                        read_o: ro.remove(0),
                        read_v: rv.remove(0),
                        c_qk: c_qks.remove(0)[0],
                        c_vo: c_vos.remove(0)[0],
                        w_q: w_qs.remove(0),
                        w_k: w_ks.remove(0),
                        w_o: w_os.remove(0),
                        w_w1: Some(w_w1s.remove(0)),
                        m_write: Some(mws.remove(0)),
                    },
                    ln_2: ln2s.remove(0),
                    ffn_x: SwiGluWeights {
                        gate: fx_g.remove(0),
                        up: fx_u.remove(0),
                        down: fx_d.remove(0),
                    },
                    ffn_m: Some(SwiGluWeights {
                        gate: fm_g.remove(0),
                        up: fm_u.remove(0),
                        down: fm_d.remove(0),
                    }),
                    ffn_w_w1: Some(ffn_w_w1s.remove(0)),
                    ffn_m_write: Some(ffn_mws.remove(0)),
                });
            }
        }

        // Last layer (write_m = false)
        let kl = |s: &str| format!("global_trunk.last_layer.{s}");
        let last_dim = cfg.loom.last_ffn_x_dim;
        let last_layer = LoomLayer {
            write_m: false,
            ln_1: archive.read_f32(&kl("ln_1.scale"), &[d])?,
            loom_mha: LoomMha {
                m_shift: MShift {
                    w_sg: archive.read_linear(&kl("loom_mha.m_shift.W_sg.kernel"), d, dk)?,
                    b_sg: archive.read_f32(&kl("loom_mha.m_shift.b_sg"), &[dk])?,
                },
                w_r1: archive.read_linear(&kl("loom_mha.W_r1.kernel"), d, dr)?,
                read_q: load_single_mread(archive, &kl("loom_mha.read_q"), d, nh, dr, dk)?,
                read_k: load_single_mread(archive, &kl("loom_mha.read_k"), d, nh, dr, dk)?,
                read_o: load_single_mread(archive, &kl("loom_mha.read_o"), d, nh, dr, dk)?,
                read_v: load_single_mread(archive, &kl("loom_mha.read_v"), d, nh, dr, dk)?,
                c_qk: archive.read_f32(&kl("loom_mha.c_qk"), &[1])?[0],
                c_vo: archive.read_f32(&kl("loom_mha.c_vo"), &[1])?[0],
                w_q: archive.read_linear(&kl("loom_mha.W_q.kernel"), d, nh * rdim)?,
                w_k: archive.read_linear(&kl("loom_mha.W_k.kernel"), d, nh * rdim)?,
                w_o: archive.read_linear(&kl("loom_mha.W_o.kernel"), d, d)?,
                w_w1: None,
                m_write: None,
            },
            ln_2: archive.read_f32(&kl("ln_2.scale"), &[d])?,
            ffn_x: SwiGluWeights {
                gate: archive.read_linear(&kl("ffn_x.gate_proj.kernel"), d, last_dim)?,
                up: archive.read_linear(&kl("ffn_x.up_proj.kernel"), d, last_dim)?,
                down: archive.read_linear(&kl("ffn_x.down_proj.kernel"), last_dim, d)?,
            },
            ffn_m: None,
            ffn_w_w1: None,
            ffn_m_write: None,
        };
        layers.push(last_layer);

        let final_norm = archive.read_f32("global_trunk.final_norm.scale", &[d])?;
        let rope = RopeFreqs::new(rdim, cfg.rope_base, cfg.is_rirope, cfg.rope_scale);
        let attn_scale = cfg.attn_scale();
        let write_eps = cfg.write_eps();
        let static_gate_mult = 1.1f32 / cfg.loom.static_read_gate_init;
        let bf16_act = archive.storage_mode() == "bf16";

        Ok(Self {
            cfg,
            bf16_act,
            embed_write,
            layers,
            final_norm,
            rope,
            attn_scale,
            write_eps,
            static_gate_mult,
        })
    }

    /// Single-patch `MRead`: contract `qm[nh, dk]` with `m_tilde[dk, hd]` and scale.
    #[allow(clippy::too_many_arguments)]
    fn m_read_step(
        &self,
        read: &MRead,
        m_tilde: &[f32],
        x: &[f32],
        xr: &[f32],
        scale: f32,
        out: &mut [f32],
        qm_raw: &mut [f32],
        dyn_logits: &mut [f32],
        stat_logits: &mut [f32],
        qm_buf: &mut [f32],
    ) {
        let nh = self.cfg.num_heads;
        let hd = self.cfg.head_dim();
        let dk = self.cfg.loom.d_k;
        let key_scale = self.cfg.loom.read_key_scale;
        let key_eps = self.cfg.loom.read_key_eps;
        let bf16 = self.bf16_act;

        gemv(xr, &read.w_r2, qm_raw);
        maybe_round_bf16(qm_raw, bf16);
        for (dst, &b) in qm_raw.iter_mut().zip(&read.b_r2) {
            let sum = *dst + if bf16 { round_bf16(b) } else { b };
            *dst = if bf16 { round_bf16(sum) } else { sum };
        }
        gemv(x, &read.w_rg, dyn_logits);
        maybe_round_bf16(dyn_logits, bf16);
        for (dst, &b) in dyn_logits.iter_mut().zip(&read.b_rg) {
            *dst += b;
        }
        gemv(x, &read.w_rg_bar, stat_logits);
        maybe_round_bf16(stat_logits, bf16);
        for (dst, &b) in stat_logits.iter_mut().zip(&read.b_rg_bar) {
            *dst += b;
        }

        for h in 0..nh {
            let g = sigmoid(dyn_logits[h]);
            let g_bar = self.static_gate_mult * sigmoid(stat_logits[h]);
            let base = h * dk;
            rms_norm_unit(
                &qm_raw[base..base + dk],
                key_eps,
                &mut qm_buf[base..base + dk],
            );
            maybe_round_bf16(&mut qm_buf[base..base + dk], bf16);
            for k in 0..dk {
                let qv = key_scale * g * qm_buf[base + k] + read.q_bar[base + k] * g_bar;
                qm_buf[base + k] = if bf16 { round_bf16(qv) } else { qv };
            }
            let out_h = &mut out[h * hd..(h + 1) * hd];
            out_h.fill(0.0);
            for k in 0..dk {
                let q_val = qm_buf[base + k];
                let m_row = &m_tilde[k * hd..(k + 1) * hd];
                for j in 0..hd {
                    out_h[j] += q_val * m_row[j];
                }
            }
            for v in out_h.iter_mut() {
                *v *= scale;
                if bf16 {
                    *v = round_bf16(*v);
                }
            }
        }
    }

    /// Single-patch `MWrite`: outer product `sum_h km[h, k] * o[h, d]` -> `dm[dk, hd]`.
    #[allow(clippy::too_many_arguments)]
    fn m_write_step(
        &self,
        write: &MWrite,
        o: &[f32],
        x: &[f32],
        xw: &[f32],
        dm: &mut [f32],
        km_raw: &mut [f32],
        wg_logits: &mut [f32],
    ) {
        let nh = self.cfg.num_heads;
        let hd = self.cfg.head_dim();
        let dk = self.cfg.loom.d_k;
        let bf16 = self.bf16_act;

        gemv(xw, &write.w_w2, km_raw);
        maybe_round_bf16(km_raw, bf16);
        for (dst, &b) in km_raw.iter_mut().zip(&write.b_w2) {
            let sum = *dst + if bf16 { round_bf16(b) } else { b };
            *dst = if bf16 { round_bf16(sum) } else { sum };
        }
        gemv(x, &write.w_wg, wg_logits);
        maybe_round_bf16(wg_logits, bf16);
        for (dst, &b) in wg_logits.iter_mut().zip(&write.b_wg) {
            *dst += b;
        }

        dm.fill(0.0);
        for h in 0..nh {
            let base = h * dk;
            rms_norm_unit_inplace(&mut km_raw[base..base + dk], self.write_eps);
            maybe_round_bf16(&mut km_raw[base..base + dk], bf16);
            let wg = sigmoid(wg_logits[h]);
            let o_h = &o[h * hd..(h + 1) * hd];
            for k in 0..dk {
                let km = if bf16 {
                    round_bf16(km_raw[base + k] * wg)
                } else {
                    km_raw[base + k] * wg
                };
                let dm_row = &mut dm[k * hd..(k + 1) * hd];
                for j in 0..hd {
                    dm_row[j] += km * o_h[j];
                }
            }
        }
        maybe_round_bf16(dm, bf16);
    }

    /// Batched `MRead` over `num_patches` patches (`m_tilde: [T, dk, hd]`, `x: [T, D]`, `xr: [T, dr]`).
    fn m_read_batch(
        &self,
        read: &MRead,
        m_tilde: &[f32],
        x: &[f32],
        xr: &[f32],
        num_patches: usize,
        scale: f32,
    ) -> Vec<f32> {
        let nh = self.cfg.num_heads;
        let hd = self.cfg.head_dim();
        let dk = self.cfg.loom.d_k;
        let d_model = self.cfg.d_model;
        let key_scale = self.cfg.loom.read_key_scale;
        let key_eps = self.cfg.loom.read_key_eps;
        let bf16 = self.bf16_act;

        let mut qm_raw = vec![0.0f32; num_patches * nh * dk];
        let mut dyn_logits = vec![0.0f32; num_patches * nh];
        let mut stat_logits = vec![0.0f32; num_patches * nh];
        gemm(xr, num_patches, &read.w_r2, &mut qm_raw);
        maybe_round_bf16(&mut qm_raw, bf16);
        for row in qm_raw.chunks_exact_mut(read.b_r2.len()) {
            for (dst, &b) in row.iter_mut().zip(&read.b_r2) {
                let sum = *dst + if bf16 { round_bf16(b) } else { b };
                *dst = if bf16 { round_bf16(sum) } else { sum };
            }
        }
        gemm(x, num_patches, &read.w_rg, &mut dyn_logits);
        maybe_round_bf16(&mut dyn_logits, bf16);
        for row in dyn_logits.chunks_exact_mut(read.b_rg.len()) {
            for (dst, &b) in row.iter_mut().zip(&read.b_rg) {
                *dst += b;
            }
        }
        gemm(x, num_patches, &read.w_rg_bar, &mut stat_logits);
        maybe_round_bf16(&mut stat_logits, bf16);
        for row in stat_logits.chunks_exact_mut(read.b_rg_bar.len()) {
            for (dst, &b) in row.iter_mut().zip(&read.b_rg_bar) {
                *dst += b;
            }
        }

        let mut out = vec![0.0f32; num_patches * d_model];
        let m_stride = dk * hd;
        let q_bar = &read.q_bar;
        let static_mult = self.static_gate_mult;

        let run_one = |t: usize, out_t: &mut [f32]| {
            let m_t = &m_tilde[t * m_stride..(t + 1) * m_stride];
            let mut qm_h = vec![0.0f32; dk];
            for h in 0..nh {
                let g = sigmoid(dyn_logits[t * nh + h]);
                let g_bar = static_mult * sigmoid(stat_logits[t * nh + h]);
                let raw_off = (t * nh + h) * dk;
                rms_norm_unit(&qm_raw[raw_off..raw_off + dk], key_eps, &mut qm_h);
                maybe_round_bf16(&mut qm_h, bf16);
                let qb_off = h * dk;
                for k in 0..dk {
                    let qv = key_scale * g * qm_h[k] + q_bar[qb_off + k] * g_bar;
                    qm_h[k] = if bf16 { round_bf16(qv) } else { qv };
                }
                let out_h = &mut out_t[h * hd..(h + 1) * hd];
                out_h.fill(0.0);
                for k in 0..dk {
                    let qv = qm_h[k];
                    let m_row = &m_t[k * hd..(k + 1) * hd];
                    for j in 0..hd {
                        out_h[j] += qv * m_row[j];
                    }
                }
                for v in out_h.iter_mut() {
                    *v *= scale;
                    if bf16 {
                        *v = round_bf16(*v);
                    }
                }
            }
        };

        if num_patches >= 16 {
            out.par_chunks_exact_mut(d_model)
                .enumerate()
                .for_each(|(t, out_t)| run_one(t, out_t));
        } else {
            for (t, out_t) in out.chunks_exact_mut(d_model).enumerate() {
                run_one(t, out_t);
            }
        }
        out
    }

    /// Batched `MWrite` over `num_patches` patches -> `[num_patches, dk * hd]`.
    fn m_write_batch(
        &self,
        write: &MWrite,
        o: &[f32],
        x: &[f32],
        xw: &[f32],
        num_patches: usize,
    ) -> Vec<f32> {
        let nh = self.cfg.num_heads;
        let hd = self.cfg.head_dim();
        let dk = self.cfg.loom.d_k;
        let d_model = self.cfg.d_model;
        let m_stride = dk * hd;
        let bf16 = self.bf16_act;

        let mut km_raw = vec![0.0f32; num_patches * nh * dk];
        let mut wg_logits = vec![0.0f32; num_patches * nh];
        gemm(xw, num_patches, &write.w_w2, &mut km_raw);
        maybe_round_bf16(&mut km_raw, bf16);
        for row in km_raw.chunks_exact_mut(write.b_w2.len()) {
            for (dst, &b) in row.iter_mut().zip(&write.b_w2) {
                let sum = *dst + if bf16 { round_bf16(b) } else { b };
                *dst = if bf16 { round_bf16(sum) } else { sum };
            }
        }
        gemm(x, num_patches, &write.w_wg, &mut wg_logits);
        maybe_round_bf16(&mut wg_logits, bf16);
        for row in wg_logits.chunks_exact_mut(write.b_wg.len()) {
            for (dst, &b) in row.iter_mut().zip(&write.b_wg) {
                *dst += b;
            }
        }

        let mut dm = vec![0.0f32; num_patches * m_stride];
        let write_eps = self.write_eps;

        let run_one = |t: usize, dm_t: &mut [f32]| {
            let o_t = &o[t * d_model..(t + 1) * d_model];
            let mut km_h = vec![0.0f32; dk];
            for h in 0..nh {
                let raw_off = (t * nh + h) * dk;
                rms_norm_unit(&km_raw[raw_off..raw_off + dk], write_eps, &mut km_h);
                maybe_round_bf16(&mut km_h, bf16);
                let wg = sigmoid(wg_logits[t * nh + h]);
                let o_h = &o_t[h * hd..(h + 1) * hd];
                for k in 0..dk {
                    let kv = if bf16 {
                        round_bf16(km_h[k] * wg)
                    } else {
                        km_h[k] * wg
                    };
                    let row = &mut dm_t[k * hd..(k + 1) * hd];
                    for j in 0..hd {
                        row[j] += kv * o_h[j];
                    }
                }
            }
            maybe_round_bf16(dm_t, bf16);
        };

        if num_patches >= 16 {
            dm.par_chunks_exact_mut(m_stride)
                .enumerate()
                .for_each(|(t, dm_t)| run_one(t, dm_t));
        } else {
            for (t, dm_t) in dm.chunks_exact_mut(m_stride).enumerate() {
                run_one(t, dm_t);
            }
        }
        dm
    }

    /// Batched prompt prefill over `num_patches` completed patches, populating `cache`.
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    pub fn prefill(
        &self,
        patch_latents: &[f32],
        num_patches: usize,
        cache: &mut LoomTrunkCache,
    ) -> Vec<f32> {
        if num_patches == 0 {
            return Vec::new();
        }
        let d_model = self.cfg.d_model;
        let nh = self.cfg.num_heads;
        let hd = self.cfg.head_dim();
        let dk = self.cfg.loom.d_k;
        let dr = self.cfg.loom.d_r;
        let rdim = self.cfg.loom.rope_dim;
        let qk_dim = hd + rdim;
        let qk_stride = nh * qk_dim;
        let m_stride = dk * hd;
        let start_pos = cache.pos;
        let bf16 = self.bf16_act;

        let mut x = patch_latents.to_vec();
        maybe_round_bf16(&mut x, bf16);

        // 1. LoomEmbedWrite: initialize matrix memory M[0..num_patches]
        let mut o_emb = vec![0.0f32; num_patches * d_model];
        gemm(&x, num_patches, &self.embed_write.w_e, &mut o_emb);
        maybe_round_bf16(&mut o_emb, bf16);
        if let Some(div) = self.cfg.loom.embed_write_divisor {
            let inv = 1.0f32 / div;
            for v in &mut o_emb {
                *v *= inv;
            }
        } else {
            for chunk in o_emb.chunks_exact_mut(hd) {
                rms_norm_unit_inplace(chunk, self.write_eps);
            }
        }
        maybe_round_bf16(&mut o_emb, bf16);
        let mut xw_emb = vec![0.0f32; num_patches * dr];
        gemm(&x, num_patches, &self.embed_write.w_w1, &mut xw_emb);
        maybe_round_bf16(&mut xw_emb, bf16);
        for v in &mut xw_emb {
            *v = gelu_approx(*v);
        }
        maybe_round_bf16(&mut xw_emb, bf16);
        let mut m_mem =
            self.m_write_batch(&self.embed_write.m_write, &o_emb, &x, &xw_emb, num_patches);

        let mut h1 = vec![0.0f32; num_patches * d_model];
        let mut h2 = vec![0.0f32; num_patches * d_model];

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let kv = &mut cache.kv_layers[layer_idx];
            let mha = &layer.loom_mha;

            for t in 0..num_patches {
                rms_norm(
                    &x[t * d_model..(t + 1) * d_model],
                    &layer.ln_1,
                    self.cfg.norm_eps,
                    &mut h1[t * d_model..(t + 1) * d_model],
                );
            }
            maybe_round_bf16(&mut h1, bf16);

            // MShift + m_norm
            let mut sg_logits = vec![0.0f32; num_patches * dk];
            gemm(&h1, num_patches, &mha.m_shift.w_sg, &mut sg_logits);
            maybe_round_bf16(&mut sg_logits, bf16);
            for row in sg_logits.chunks_exact_mut(dk) {
                for (dst, &b) in row.iter_mut().zip(&mha.m_shift.b_sg) {
                    *dst += b;
                }
            }
            let mut m_tilde = vec![0.0f32; num_patches * m_stride];
            for t in 0..num_patches {
                let m_cur = &m_mem[t * m_stride..(t + 1) * m_stride];
                let dst = &mut m_tilde[t * m_stride..(t + 1) * m_stride];
                let prev_opt: Option<&[f32]> = if t > 0 {
                    Some(&m_mem[(t - 1) * m_stride..t * m_stride])
                } else {
                    cache.prev_m[layer_idx].as_deref()
                };
                if let Some(m_prev) = prev_opt {
                    for k in 0..dk {
                        let z = sigmoid(sg_logits[t * dk + k]);
                        let one_m_z = 1.0 - z;
                        for j in 0..hd {
                            let idx = k * hd + j;
                            let mixed = z * m_prev[idx] + one_m_z * m_cur[idx];
                            dst[idx] = if bf16 { round_bf16(mixed) } else { mixed };
                        }
                    }
                } else {
                    dst.copy_from_slice(m_cur);
                }
                rms_norm_unit_inplace(dst, self.cfg.norm_eps);
                maybe_round_bf16(dst, bf16);
            }
            // Save M_in of the last patch in this batch for the next incremental step!
            let last_m_slice = &m_mem[(num_patches - 1) * m_stride..num_patches * m_stride];
            cache.prev_m[layer_idx] = Some(last_m_slice.to_vec());

            let mut xr = vec![0.0f32; num_patches * dr];
            gemm(&h1, num_patches, &mha.w_r1, &mut xr);
            maybe_round_bf16(&mut xr, bf16);
            for v in &mut xr {
                *v = gelu_approx(*v);
            }
            maybe_round_bf16(&mut xr, bf16);

            let q_tilde = self.m_read_batch(&mha.read_q, &m_tilde, &h1, &xr, num_patches, mha.c_qk);
            let k_tilde = self.m_read_batch(&mha.read_k, &m_tilde, &h1, &xr, num_patches, mha.c_qk);
            let o_m = self.m_read_batch(&mha.read_o, &m_tilde, &h1, &xr, num_patches, mha.c_vo);
            let v_batch = self.m_read_batch(&mha.read_v, &m_tilde, &h1, &xr, num_patches, mha.c_vo);

            let mut qr = vec![0.0f32; num_patches * nh * rdim];
            let mut kr = vec![0.0f32; num_patches * nh * rdim];
            gemm(&h1, num_patches, &mha.w_q, &mut qr);
            gemm(&h1, num_patches, &mha.w_k, &mut kr);
            maybe_round_bf16(&mut qr, bf16);
            maybe_round_bf16(&mut kr, bf16);
            for t in 0..num_patches {
                let pos = start_pos + t;
                self.rope
                    .apply_heads_inplace(&mut qr[t * nh * rdim..(t + 1) * nh * rdim], nh, pos);
                self.rope
                    .apply_heads_inplace(&mut kr[t * nh * rdim..(t + 1) * nh * rdim], nh, pos);
            }
            maybe_round_bf16(&mut qr, bf16);
            maybe_round_bf16(&mut kr, bf16);

            // Concatenate [q_tilde, qr] and [k_tilde, kr] -> [num_patches, nh, hd + rdim]
            let mut q_full = vec![0.0f32; num_patches * qk_stride];
            let mut k_full = vec![0.0f32; num_patches * qk_stride];
            for t in 0..num_patches {
                for h in 0..nh {
                    let dst_off = t * qk_stride + h * qk_dim;
                    let qt_off = t * d_model + h * hd;
                    let qr_off = (t * nh + h) * rdim;
                    q_full[dst_off..dst_off + hd].copy_from_slice(&q_tilde[qt_off..qt_off + hd]);
                    q_full[dst_off + hd..dst_off + qk_dim]
                        .copy_from_slice(&qr[qr_off..qr_off + rdim]);
                    k_full[dst_off..dst_off + hd].copy_from_slice(&k_tilde[qt_off..qt_off + hd]);
                    k_full[dst_off + hd..dst_off + qk_dim]
                        .copy_from_slice(&kr[qr_off..qr_off + rdim]);
                }
            }

            for v in &mut q_full {
                *v *= self.attn_scale;
            }
            maybe_round_bf16(&mut q_full, bf16);

            let kv_base = kv.len;
            kv.extend_batch(&k_full, &v_batch, num_patches);

            // Strictly causal horizontal attention (s < cur_pos) + local bypass o_m
            let mut o_batch = o_m;
            let k_all = &kv.k;
            let v_all = &kv.v;

            let add_horiz = |t: usize, o_row: &mut [f32]| {
                let cur_pos = kv_base + t;
                if cur_pos == 0 {
                    return;
                }
                let q_row = &q_full[t * qk_stride..(t + 1) * qk_stride];
                let mut scores = vec![0.0f32; cur_pos];
                let mut horiz_h = vec![0.0f32; hd];
                for h in 0..nh {
                    let q_h = &q_row[h * qk_dim..(h + 1) * qk_dim];
                    for src in 0..cur_pos {
                        let k_h = &k_all
                            [src * qk_stride + h * qk_dim..src * qk_stride + (h + 1) * qk_dim];
                        scores[src] = dot_f32_slice(q_h, k_h);
                    }
                    softmax_inplace(&mut scores);
                    maybe_round_bf16(&mut scores, bf16);
                    horiz_h.fill(0.0);
                    for src in 0..cur_pos {
                        let prob = scores[src];
                        let v_h = &v_all[src * d_model + h * hd..src * d_model + (h + 1) * hd];
                        for j in 0..hd {
                            horiz_h[j] += prob * v_h[j];
                        }
                    }
                    maybe_round_bf16(&mut horiz_h, bf16);
                    let out_h = &mut o_row[h * hd..(h + 1) * hd];
                    for j in 0..hd {
                        let sum = out_h[j] + horiz_h[j];
                        out_h[j] = if bf16 { round_bf16(sum) } else { sum };
                    }
                }
            };

            if num_patches >= 16 {
                o_batch
                    .par_chunks_exact_mut(d_model)
                    .enumerate()
                    .for_each(|(t, o_row)| add_horiz(t, o_row));
            } else {
                for (t, o_row) in o_batch.chunks_exact_mut(d_model).enumerate() {
                    add_horiz(t, o_row);
                }
            }

            let mut dx = vec![0.0f32; num_patches * d_model];
            gemm(&o_batch, num_patches, &mha.w_o, &mut dx);
            for (xi, &dxi) in x.iter_mut().zip(&dx) {
                let sum = *xi + if bf16 { round_bf16(dxi) } else { dxi };
                *xi = if bf16 { round_bf16(sum) } else { sum };
            }

            // ffn_x
            for t in 0..num_patches {
                rms_norm(
                    &x[t * d_model..(t + 1) * d_model],
                    &layer.ln_2,
                    self.cfg.norm_eps,
                    &mut h2[t * d_model..(t + 1) * d_model],
                );
            }
            maybe_round_bf16(&mut h2, bf16);
            let fx_dim = layer.ffn_x.gate.out_dim;
            let mut fx_gate = vec![0.0f32; num_patches * fx_dim];
            let mut fx_up = vec![0.0f32; num_patches * fx_dim];
            gemm(&h2, num_patches, &layer.ffn_x.gate, &mut fx_gate);
            gemm(&h2, num_patches, &layer.ffn_x.up, &mut fx_up);
            maybe_round_bf16(&mut fx_gate, bf16);
            maybe_round_bf16(&mut fx_up, bf16);
            swiglu_inplace(
                &mut fx_gate,
                &fx_up,
                self.cfg.loom.situ_beta1,
                self.cfg.loom.situ_beta2,
            );
            maybe_round_bf16(&mut fx_gate, bf16);
            gemm(&fx_gate, num_patches, &layer.ffn_x.down, &mut dx);
            for (xi, &dxi) in x.iter_mut().zip(&dx) {
                let sum = *xi + if bf16 { round_bf16(dxi) } else { dxi };
                *xi = if bf16 { round_bf16(sum) } else { sum };
            }

            // Update matrix memory M if write_m
            if layer.write_m
                && let (Some(w_w1), Some(mw), Some(ffn_m), Some(ffn_w_w1), Some(ffn_mw)) = (
                    &mha.w_w1,
                    &mha.m_write,
                    &layer.ffn_m,
                    &layer.ffn_w_w1,
                    &layer.ffn_m_write,
                )
            {
                let mut o_norm = o_batch;
                for chunk in o_norm.chunks_exact_mut(hd) {
                    rms_norm_unit_inplace(chunk, self.write_eps);
                }
                maybe_round_bf16(&mut o_norm, bf16);
                let mut xw = vec![0.0f32; num_patches * dr];
                gemm(&h1, num_patches, w_w1, &mut xw);
                maybe_round_bf16(&mut xw, bf16);
                for v in &mut xw {
                    *v = gelu_approx(*v);
                }
                maybe_round_bf16(&mut xw, bf16);
                let dm_attn = self.m_write_batch(mw, &o_norm, &h1, &xw, num_patches);

                let fm_dim = ffn_m.gate.out_dim;
                let mut fm_gate = vec![0.0f32; num_patches * fm_dim];
                let mut fm_up = vec![0.0f32; num_patches * fm_dim];
                gemm(&h2, num_patches, &ffn_m.gate, &mut fm_gate);
                gemm(&h2, num_patches, &ffn_m.up, &mut fm_up);
                maybe_round_bf16(&mut fm_gate, bf16);
                maybe_round_bf16(&mut fm_up, bf16);
                swiglu_inplace(&mut fm_gate, &fm_up, 0.0, 0.0);
                maybe_round_bf16(&mut fm_gate, bf16);
                let mut o_ffn = vec![0.0f32; num_patches * d_model];
                gemm(&fm_gate, num_patches, &ffn_m.down, &mut o_ffn);
                maybe_round_bf16(&mut o_ffn, bf16);

                let mut xw_f = vec![0.0f32; num_patches * dr];
                gemm(&h2, num_patches, ffn_w_w1, &mut xw_f);
                maybe_round_bf16(&mut xw_f, bf16);
                for v in &mut xw_f {
                    *v = gelu_approx(*v);
                }
                maybe_round_bf16(&mut xw_f, bf16);
                let dm_ffn = self.m_write_batch(ffn_mw, &o_ffn, &h2, &xw_f, num_patches);

                for ((mi, &da), &df) in m_mem.iter_mut().zip(&dm_attn).zip(&dm_ffn) {
                    let sum = *mi + da + df;
                    *mi = if bf16 { round_bf16(sum) } else { sum };
                }
            }
        }

        cache.pos += num_patches;

        // Final norm
        let mut out = vec![0.0f32; num_patches * d_model];
        for t in 0..num_patches {
            rms_norm(
                &x[t * d_model..(t + 1) * d_model],
                &self.final_norm,
                self.cfg.norm_eps,
                &mut out[t * d_model..(t + 1) * d_model],
            );
        }
        maybe_round_bf16(&mut out, bf16);
        out
    }

    /// Single-patch incremental step (`O(1)` in patch count except attention dot products; zero heap allocs).
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    pub fn step(&self, patch_latent: &[f32], cache: &mut LoomTrunkCache, out: &mut [f32]) {
        let d_model = self.cfg.d_model;
        let nh = self.cfg.num_heads;
        let hd = self.cfg.head_dim();
        let dk = self.cfg.loom.d_k;
        let rdim = self.cfg.loom.rope_dim;
        let qk_dim = hd + rdim;
        let qk_stride = nh * qk_dim;
        let pos = cache.pos;
        let bf16 = self.bf16_act;
        let sc = &mut cache.scratch;

        sc.x_cur.copy_from_slice(patch_latent);
        maybe_round_bf16(&mut sc.x_cur, bf16);

        // 1. LoomEmbedWrite
        gemv(&sc.x_cur, &self.embed_write.w_e, &mut sc.o_buf);
        maybe_round_bf16(&mut sc.o_buf, bf16);
        if let Some(div) = self.cfg.loom.embed_write_divisor {
            let inv = 1.0f32 / div;
            for v in &mut sc.o_buf {
                *v *= inv;
            }
        } else {
            for chunk in sc.o_buf.chunks_exact_mut(hd) {
                rms_norm_unit_inplace(chunk, self.write_eps);
            }
        }
        maybe_round_bf16(&mut sc.o_buf, bf16);
        gemv(&sc.x_cur, &self.embed_write.w_w1, &mut sc.xw);
        maybe_round_bf16(&mut sc.xw, bf16);
        for v in &mut sc.xw {
            *v = gelu_approx(*v);
        }
        maybe_round_bf16(&mut sc.xw, bf16);
        self.m_write_step(
            &self.embed_write.m_write,
            &sc.o_buf,
            &sc.x_cur,
            &sc.xw,
            &mut sc.m_cur,
            &mut sc.km_raw,
            &mut sc.wg_logits,
        );

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let kv = &mut cache.kv_layers[layer_idx];
            let mha = &layer.loom_mha;

            rms_norm(&sc.x_cur, &layer.ln_1, self.cfg.norm_eps, &mut sc.h1);
            maybe_round_bf16(&mut sc.h1, bf16);

            // MShift + m_norm
            if let Some(m_prev) = cache.prev_m[layer_idx].as_deref() {
                gemv(&sc.h1, &mha.m_shift.w_sg, &mut sc.sg_logits);
                maybe_round_bf16(&mut sc.sg_logits, bf16);
                for (dst, &b) in sc.sg_logits.iter_mut().zip(&mha.m_shift.b_sg) {
                    *dst += b;
                }
                for k in 0..dk {
                    let z = sigmoid(sc.sg_logits[k]);
                    let one_m_z = 1.0 - z;
                    for j in 0..hd {
                        let idx = k * hd + j;
                        let mixed = z * m_prev[idx] + one_m_z * sc.m_cur[idx];
                        sc.m_tilde[idx] = if bf16 { round_bf16(mixed) } else { mixed };
                    }
                }
            } else {
                sc.m_tilde.copy_from_slice(&sc.m_cur);
            }
            rms_norm_unit_inplace(&mut sc.m_tilde, self.cfg.norm_eps);
            maybe_round_bf16(&mut sc.m_tilde, bf16);

            // Update prev_m[layer_idx] with M_in before layer writes modify m_cur!
            match &mut cache.prev_m[layer_idx] {
                Some(buf) => buf.copy_from_slice(&sc.m_cur),
                None => cache.prev_m[layer_idx] = Some(sc.m_cur.clone()),
            }

            gemv(&sc.h1, &mha.w_r1, &mut sc.xr);
            maybe_round_bf16(&mut sc.xr, bf16);
            for v in &mut sc.xr {
                *v = gelu_approx(*v);
            }
            maybe_round_bf16(&mut sc.xr, bf16);

            self.m_read_step(
                &mha.read_q,
                &sc.m_tilde,
                &sc.h1,
                &sc.xr,
                mha.c_qk,
                &mut sc.q_tilde,
                &mut sc.qm_raw,
                &mut sc.dyn_logits,
                &mut sc.stat_logits,
                &mut sc.qm_buf,
            );
            self.m_read_step(
                &mha.read_k,
                &sc.m_tilde,
                &sc.h1,
                &sc.xr,
                mha.c_qk,
                &mut sc.k_tilde,
                &mut sc.qm_raw,
                &mut sc.dyn_logits,
                &mut sc.stat_logits,
                &mut sc.qm_buf,
            );
            self.m_read_step(
                &mha.read_o,
                &sc.m_tilde,
                &sc.h1,
                &sc.xr,
                mha.c_vo,
                &mut sc.o_m,
                &mut sc.qm_raw,
                &mut sc.dyn_logits,
                &mut sc.stat_logits,
                &mut sc.qm_buf,
            );
            self.m_read_step(
                &mha.read_v,
                &sc.m_tilde,
                &sc.h1,
                &sc.xr,
                mha.c_vo,
                &mut sc.v_cur,
                &mut sc.qm_raw,
                &mut sc.dyn_logits,
                &mut sc.stat_logits,
                &mut sc.qm_buf,
            );

            gemv(&sc.h1, &mha.w_q, &mut sc.qr);
            gemv(&sc.h1, &mha.w_k, &mut sc.kr);
            maybe_round_bf16(&mut sc.qr, bf16);
            maybe_round_bf16(&mut sc.kr, bf16);
            self.rope.apply_heads_inplace(&mut sc.qr, nh, pos);
            self.rope.apply_heads_inplace(&mut sc.kr, nh, pos);
            maybe_round_bf16(&mut sc.qr, bf16);
            maybe_round_bf16(&mut sc.kr, bf16);

            for h in 0..nh {
                let dst_off = h * qk_dim;
                let t_off = h * hd;
                let r_off = h * rdim;
                sc.q_full[dst_off..dst_off + hd].copy_from_slice(&sc.q_tilde[t_off..t_off + hd]);
                sc.q_full[dst_off + hd..dst_off + qk_dim]
                    .copy_from_slice(&sc.qr[r_off..r_off + rdim]);
                sc.k_full[dst_off..dst_off + hd].copy_from_slice(&sc.k_tilde[t_off..t_off + hd]);
                sc.k_full[dst_off + hd..dst_off + qk_dim]
                    .copy_from_slice(&sc.kr[r_off..r_off + rdim]);
            }

            for v in &mut sc.q_full {
                *v *= self.attn_scale;
            }
            maybe_round_bf16(&mut sc.q_full, bf16);

            // Strictly causal horizontal attention over prior patches 0..cur_pos (before pushing current K/V)
            let cur_pos = kv.len;
            sc.o_buf.copy_from_slice(&sc.o_m);
            if cur_pos > 0 {
                sc.scores.resize(cur_pos, 0.0);
                for h in 0..nh {
                    let q_h = &sc.q_full[h * qk_dim..(h + 1) * qk_dim];
                    for src in 0..cur_pos {
                        let k_h =
                            &kv.k[src * qk_stride + h * qk_dim..src * qk_stride + (h + 1) * qk_dim];
                        sc.scores[src] = dot_f32_slice(q_h, k_h);
                    }
                    softmax_inplace(&mut sc.scores[..cur_pos]);
                    maybe_round_bf16(&mut sc.scores[..cur_pos], bf16);
                    let horiz_h = &mut sc.dx[..hd];
                    horiz_h.fill(0.0);
                    for src in 0..cur_pos {
                        let prob = sc.scores[src];
                        let v_h = &kv.v[src * d_model + h * hd..src * d_model + (h + 1) * hd];
                        for j in 0..hd {
                            horiz_h[j] += prob * v_h[j];
                        }
                    }
                    maybe_round_bf16(horiz_h, bf16);
                    let out_h = &mut sc.o_buf[h * hd..(h + 1) * hd];
                    for j in 0..hd {
                        let sum = out_h[j] + horiz_h[j];
                        out_h[j] = if bf16 { round_bf16(sum) } else { sum };
                    }
                }
            }
            kv.push(&sc.k_full, &sc.v_cur);

            gemv(&sc.o_buf, &mha.w_o, &mut sc.dx);
            for (xi, &dxi) in sc.x_cur.iter_mut().zip(&sc.dx) {
                let sum = *xi + if bf16 { round_bf16(dxi) } else { dxi };
                *xi = if bf16 { round_bf16(sum) } else { sum };
            }

            // ffn_x
            rms_norm(&sc.x_cur, &layer.ln_2, self.cfg.norm_eps, &mut sc.h2);
            maybe_round_bf16(&mut sc.h2, bf16);
            let fx_dim = layer.ffn_x.gate.out_dim;
            gemv(&sc.h2, &layer.ffn_x.gate, &mut sc.ffn_gate[..fx_dim]);
            gemv(&sc.h2, &layer.ffn_x.up, &mut sc.ffn_up[..fx_dim]);
            maybe_round_bf16(&mut sc.ffn_gate[..fx_dim], bf16);
            maybe_round_bf16(&mut sc.ffn_up[..fx_dim], bf16);
            swiglu_inplace(
                &mut sc.ffn_gate[..fx_dim],
                &sc.ffn_up[..fx_dim],
                self.cfg.loom.situ_beta1,
                self.cfg.loom.situ_beta2,
            );
            maybe_round_bf16(&mut sc.ffn_gate[..fx_dim], bf16);
            gemv(&sc.ffn_gate[..fx_dim], &layer.ffn_x.down, &mut sc.dx);
            for (xi, &dxi) in sc.x_cur.iter_mut().zip(&sc.dx) {
                let sum = *xi + if bf16 { round_bf16(dxi) } else { dxi };
                *xi = if bf16 { round_bf16(sum) } else { sum };
            }

            if layer.write_m
                && let (Some(w_w1), Some(mw), Some(ffn_m), Some(ffn_w_w1), Some(ffn_mw)) = (
                    &mha.w_w1,
                    &mha.m_write,
                    &layer.ffn_m,
                    &layer.ffn_w_w1,
                    &layer.ffn_m_write,
                )
            {
                sc.o_norm.copy_from_slice(&sc.o_buf);
                for chunk in sc.o_norm.chunks_exact_mut(hd) {
                    rms_norm_unit_inplace(chunk, self.write_eps);
                }
                maybe_round_bf16(&mut sc.o_norm, bf16);
                gemv(&sc.h1, w_w1, &mut sc.xw);
                maybe_round_bf16(&mut sc.xw, bf16);
                for v in &mut sc.xw {
                    *v = gelu_approx(*v);
                }
                maybe_round_bf16(&mut sc.xw, bf16);
                self.m_write_step(
                    mw,
                    &sc.o_norm,
                    &sc.h1,
                    &sc.xw,
                    &mut sc.dm_attn,
                    &mut sc.km_raw,
                    &mut sc.wg_logits,
                );

                let fm_dim = ffn_m.gate.out_dim;
                gemv(&sc.h2, &ffn_m.gate, &mut sc.ffn_gate[..fm_dim]);
                gemv(&sc.h2, &ffn_m.up, &mut sc.ffn_up[..fm_dim]);
                maybe_round_bf16(&mut sc.ffn_gate[..fm_dim], bf16);
                maybe_round_bf16(&mut sc.ffn_up[..fm_dim], bf16);
                swiglu_inplace(&mut sc.ffn_gate[..fm_dim], &sc.ffn_up[..fm_dim], 0.0, 0.0);
                maybe_round_bf16(&mut sc.ffn_gate[..fm_dim], bf16);
                gemv(&sc.ffn_gate[..fm_dim], &ffn_m.down, &mut sc.o_ffn);
                maybe_round_bf16(&mut sc.o_ffn, bf16);

                gemv(&sc.h2, ffn_w_w1, &mut sc.xw);
                maybe_round_bf16(&mut sc.xw, bf16);
                for v in &mut sc.xw {
                    *v = gelu_approx(*v);
                }
                maybe_round_bf16(&mut sc.xw, bf16);
                self.m_write_step(
                    ffn_mw,
                    &sc.o_ffn,
                    &sc.h2,
                    &sc.xw,
                    &mut sc.dm_ffn,
                    &mut sc.km_raw,
                    &mut sc.wg_logits,
                );

                for ((mi, &da), &df) in sc.m_cur.iter_mut().zip(&sc.dm_attn).zip(&sc.dm_ffn) {
                    let sum = *mi + da + df;
                    *mi = if bf16 { round_bf16(sum) } else { sum };
                }
            }
        }

        cache.pos += 1;
        rms_norm(&sc.x_cur, &self.final_norm, self.cfg.norm_eps, out);
        maybe_round_bf16(out, bf16);
    }
}
