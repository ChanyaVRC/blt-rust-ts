#![allow(clippy::inline_always)]

//! Cache-friendly, zero-`unsafe` linear algebra and neural primitives (`bf16`/`f32` GEMV & GEMM, `RMSNorm`, `RoPE`/`RiRoPE`, `SwiGLU`, GELU).

use std::sync::LazyLock;

use pulp::{Arch, Simd, WithSimd};
use rayon::prelude::*;

static ARCH: LazyLock<Arch> = LazyLock::new(Arch::new);

/// Convert IEEE 754 `bfloat16` bits to `f32` (exact upper 16 bits of binary32).
#[inline]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Round `f32` to nearest-even `bfloat16` represented as `f32` (matches JAX `jnp.bfloat16` cast).
#[inline]
pub const fn round_bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return f32::from_bits(bits | 0x0040_0000);
    }
    let rounding_offset = 0x0000_7FFF_u32 + ((bits >> 16) & 1);
    f32::from_bits(bits.wrapping_add(rounding_offset) & 0xFFFF_0000)
}

/// Conditionally round every element of `slice` to `bfloat16` precision (no-op when `bf16 == false`).
#[inline]
pub fn maybe_round_bf16(slice: &mut [f32], bf16: bool) {
    if bf16 {
        for v in slice.iter_mut() {
            *v = round_bf16(*v);
        }
    }
}

/// Residual addition `dst[i] += delta[i]`, rounding both `delta[i]` and the sum to `bf16` when enabled.
#[inline]
pub fn add_residual(dst: &mut [f32], delta: &[f32], bf16: bool) {
    if bf16 {
        for (d, &p) in dst.iter_mut().zip(delta) {
            *d = round_bf16(*d + round_bf16(p));
        }
    } else {
        for (d, &p) in dst.iter_mut().zip(delta) {
            *d += p;
        }
    }
}

/// Group size for symmetric `Q8_0` (INT8) quantization (4 x 16-lane AVX-512 vectors).
pub const Q8_GROUP_SIZE: usize = 64;
/// Group size for symmetric `Q4_0` (INT4) quantization (2 x 16-lane AVX-512 vectors, 16 packed bytes).
pub const Q4_GROUP_SIZE: usize = 32;

/// Compact backing storage for weight matrices and embedding tables.
#[derive(Debug, Clone)]
pub enum WeightStorage {
    Bf16(Vec<u16>),
    F32(Vec<f32>),
    /// Symmetric group-64 INT8 quantization (`quants: [out_dim * in_dim]`, `scales: [out_dim * (in_dim / 64)]`).
    Q8_0 {
        quants: Vec<i8>,
        scales: Vec<f32>,
    },
    /// Symmetric group-32 INT4 quantization (`packed: [out_dim * (in_dim / 2)]`, `scales: [out_dim * (in_dim / 32)]` in `bf16` bits).
    /// Within each 32-element group, byte `j` (`0..16`) packs low nibble `u[j]` (`0..15`, value `u-8`) and high nibble `u[j+16]`.
    Q4_0 {
        packed: Vec<u8>,
        scales: Vec<u16>,
    },
}

impl WeightStorage {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Bf16(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::Q8_0 { quants, .. } => quants.len(),
            Self::Q4_0 { packed, .. } => packed.len() * 2,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn nbytes(&self) -> usize {
        match self {
            Self::Bf16(v) => v.len() * 2,
            Self::F32(v) => v.len() * 4,
            Self::Q8_0 { quants, scales } => quants.len() + scales.len() * 4,
            Self::Q4_0 { packed, scales } => packed.len() + scales.len() * 2,
        }
    }
}

/// Row-major lookup table `[rows, dim]` (byte embeddings, n-gram hash tables).
#[derive(Debug, Clone)]
pub struct EmbeddingTable {
    pub rows: usize,
    pub dim: usize,
    pub storage: WeightStorage,
}

impl EmbeddingTable {
    pub fn new(rows: usize, dim: usize, storage: WeightStorage) -> Self {
        assert_eq!(
            storage.len(),
            rows * dim,
            "embedding storage length mismatch"
        );
        Self { rows, dim, storage }
    }

    /// Copy row `idx` into `dst` (`dst.len() == self.dim`).
    #[inline]
    pub fn lookup_into(&self, idx: usize, dst: &mut [f32]) {
        debug_assert!(idx < self.rows);
        debug_assert_eq!(dst.len(), self.dim);
        let start = idx * self.dim;
        let end = start + self.dim;
        match &self.storage {
            WeightStorage::Bf16(v) => {
                for (d, &b) in dst.iter_mut().zip(&v[start..end]) {
                    *d = bf16_to_f32(b);
                }
            }
            WeightStorage::F32(v) => {
                dst.copy_from_slice(&v[start..end]);
            }
            WeightStorage::Q8_0 { .. } | WeightStorage::Q4_0 { .. } => {
                unreachable!("embedding tables are kept in bf16/f32 storage");
            }
        }
    }
}

/// Linear projection weight stored transposed as `[out_dim, in_dim]` for contiguous dot products.
#[derive(Debug, Clone)]
pub struct WeightMatrix {
    pub in_dim: usize,
    pub out_dim: usize,
    pub storage: WeightStorage,
}

impl WeightMatrix {
    pub fn new(in_dim: usize, out_dim: usize, storage: WeightStorage) -> Self {
        assert_eq!(
            storage.len(),
            in_dim * out_dim,
            "weight matrix storage length mismatch"
        );
        match &storage {
            WeightStorage::Q8_0 { scales, .. } => {
                assert_eq!(
                    in_dim % Q8_GROUP_SIZE,
                    0,
                    "Q8_0 in_dim ({in_dim}) must be a multiple of {Q8_GROUP_SIZE}"
                );
                assert_eq!(
                    scales.len(),
                    out_dim * (in_dim / Q8_GROUP_SIZE),
                    "Q8_0 scales length mismatch"
                );
            }
            WeightStorage::Q4_0 { scales, .. } => {
                assert_eq!(
                    in_dim % Q4_GROUP_SIZE,
                    0,
                    "Q4_0 in_dim ({in_dim}) must be a multiple of {Q4_GROUP_SIZE}"
                );
                assert_eq!(
                    scales.len(),
                    out_dim * (in_dim / Q4_GROUP_SIZE),
                    "Q4_0 scales length mismatch"
                );
            }
            WeightStorage::Bf16(_) | WeightStorage::F32(_) => {}
        }
        Self {
            in_dim,
            out_dim,
            storage,
        }
    }
}

/// Convert a 16-element `bf16` chunk into `f32` in-place (auto-vectorizes to `vpmovzxwd` + `vpslld`).
#[inline(always)]
fn bf16_chunk16_to_f32(src: &[u16; 16]) -> [f32; 16] {
    [
        bf16_to_f32(src[0]),
        bf16_to_f32(src[1]),
        bf16_to_f32(src[2]),
        bf16_to_f32(src[3]),
        bf16_to_f32(src[4]),
        bf16_to_f32(src[5]),
        bf16_to_f32(src[6]),
        bf16_to_f32(src[7]),
        bf16_to_f32(src[8]),
        bf16_to_f32(src[9]),
        bf16_to_f32(src[10]),
        bf16_to_f32(src[11]),
        bf16_to_f32(src[12]),
        bf16_to_f32(src[13]),
        bf16_to_f32(src[14]),
        bf16_to_f32(src[15]),
    ]
}

/// FMA accumulate one 16-element `bf16` row chunk against `x_chunk` using runtime SIMD `S`.
#[inline(always)]
fn fma16_bf16<S: Simd>(simd: S, x_v: &[S::f32s], w16: &[u16; 16], acc: &mut [S::f32s]) {
    let wf = bf16_chunk16_to_f32(w16);
    let (w_v, _) = S::as_simd_f32s(&wf);
    for ((a, &xv), &wv) in acc.iter_mut().zip(x_v).zip(w_v) {
        *a = simd.mul_add_f32s(xv, wv, *a);
    }
}

#[inline(always)]
fn reduce_acc<S: Simd>(simd: S, acc: &[S::f32s]) -> f32 {
    let mut total = simd.splat_f32s(0.0);
    for &v in acc {
        total = simd.add_f32s(total, v);
    }
    simd.reduce_sum_f32s(total)
}

#[inline(always)]
fn dot1_bf16_simd<S: Simd>(simd: S, x: &[f32], w: &[u16]) -> f32 {
    let (x_chunks, x_rem) = x.as_chunks::<16>();
    let (w_chunks, w_rem) = w.as_chunks::<16>();
    let mut acc_buf = [0.0f32; 16];
    let (acc_v, _) = S::as_mut_simd_f32s(&mut acc_buf);
    for (xc, wc) in x_chunks.iter().zip(w_chunks.iter()) {
        let (x_v, _) = S::as_simd_f32s(xc);
        fma16_bf16(simd, x_v, wc, acc_v);
    }
    let mut sum = reduce_acc(simd, acc_v);
    for (&xv, &wv) in x_rem.iter().zip(w_rem) {
        sum += xv * bf16_to_f32(wv);
    }
    sum
}

#[inline(always)]
fn dot4_bf16_simd<S: Simd>(
    simd: S,
    x: &[f32],
    w0: &[u16],
    w1: &[u16],
    w2: &[u16],
    w3: &[u16],
) -> [f32; 4] {
    let (x_chunks, x_rem) = x.as_chunks::<16>();
    let (c0, r0) = w0.as_chunks::<16>();
    let (c1, r1) = w1.as_chunks::<16>();
    let (c2, r2) = w2.as_chunks::<16>();
    let (c3, r3) = w3.as_chunks::<16>();

    let mut b0 = [0.0f32; 16];
    let mut b1 = [0.0f32; 16];
    let mut b2 = [0.0f32; 16];
    let mut b3 = [0.0f32; 16];
    let (a0, _) = S::as_mut_simd_f32s(&mut b0);
    let (a1, _) = S::as_mut_simd_f32s(&mut b1);
    let (a2, _) = S::as_mut_simd_f32s(&mut b2);
    let (a3, _) = S::as_mut_simd_f32s(&mut b3);

    for (xc, ((k0, k1), (k2, k3))) in x_chunks
        .iter()
        .zip(c0.iter().zip(c1.iter()).zip(c2.iter().zip(c3.iter())))
    {
        let (x_v, _) = S::as_simd_f32s(xc);
        fma16_bf16(simd, x_v, k0, a0);
        fma16_bf16(simd, x_v, k1, a1);
        fma16_bf16(simd, x_v, k2, a2);
        fma16_bf16(simd, x_v, k3, a3);
    }
    let mut s0 = reduce_acc(simd, a0);
    let mut s1 = reduce_acc(simd, a1);
    let mut s2 = reduce_acc(simd, a2);
    let mut s3 = reduce_acc(simd, a3);
    for i in 0..x_rem.len() {
        let xv = x_rem[i];
        s0 += xv * bf16_to_f32(r0[i]);
        s1 += xv * bf16_to_f32(r1[i]);
        s2 += xv * bf16_to_f32(r2[i]);
        s3 += xv * bf16_to_f32(r3[i]);
    }
    [s0, s1, s2, s3]
}

#[inline(always)]
fn dot8_bf16_simd<S: Simd>(simd: S, x: &[f32], w_tile: &[u16], in_dim: usize) -> [f32; 8] {
    let (x_chunks, x_rem) = x.as_chunks::<16>();
    let (c0, r0) = w_tile[0..in_dim].as_chunks::<16>();
    let (c1, r1) = w_tile[in_dim..2 * in_dim].as_chunks::<16>();
    let (c2, r2) = w_tile[2 * in_dim..3 * in_dim].as_chunks::<16>();
    let (c3, r3) = w_tile[3 * in_dim..4 * in_dim].as_chunks::<16>();
    let (c4, r4) = w_tile[4 * in_dim..5 * in_dim].as_chunks::<16>();
    let (c5, r5) = w_tile[5 * in_dim..6 * in_dim].as_chunks::<16>();
    let (c6, r6) = w_tile[6 * in_dim..7 * in_dim].as_chunks::<16>();
    let (c7, r7) = w_tile[7 * in_dim..8 * in_dim].as_chunks::<16>();

    let mut b0 = [0.0f32; 16];
    let mut b1 = [0.0f32; 16];
    let mut b2 = [0.0f32; 16];
    let mut b3 = [0.0f32; 16];
    let mut b4 = [0.0f32; 16];
    let mut b5 = [0.0f32; 16];
    let mut b6 = [0.0f32; 16];
    let mut b7 = [0.0f32; 16];
    let (a0, _) = S::as_mut_simd_f32s(&mut b0);
    let (a1, _) = S::as_mut_simd_f32s(&mut b1);
    let (a2, _) = S::as_mut_simd_f32s(&mut b2);
    let (a3, _) = S::as_mut_simd_f32s(&mut b3);
    let (a4, _) = S::as_mut_simd_f32s(&mut b4);
    let (a5, _) = S::as_mut_simd_f32s(&mut b5);
    let (a6, _) = S::as_mut_simd_f32s(&mut b6);
    let (a7, _) = S::as_mut_simd_f32s(&mut b7);

    for i in 0..x_chunks.len() {
        let (x_v, _) = S::as_simd_f32s(&x_chunks[i]);
        fma16_bf16(simd, x_v, &c0[i], a0);
        fma16_bf16(simd, x_v, &c1[i], a1);
        fma16_bf16(simd, x_v, &c2[i], a2);
        fma16_bf16(simd, x_v, &c3[i], a3);
        fma16_bf16(simd, x_v, &c4[i], a4);
        fma16_bf16(simd, x_v, &c5[i], a5);
        fma16_bf16(simd, x_v, &c6[i], a6);
        fma16_bf16(simd, x_v, &c7[i], a7);
    }

    let mut out = [
        reduce_acc(simd, a0),
        reduce_acc(simd, a1),
        reduce_acc(simd, a2),
        reduce_acc(simd, a3),
        reduce_acc(simd, a4),
        reduce_acc(simd, a5),
        reduce_acc(simd, a6),
        reduce_acc(simd, a7),
    ];
    for i in 0..x_rem.len() {
        let xv = x_rem[i];
        out[0] += xv * bf16_to_f32(r0[i]);
        out[1] += xv * bf16_to_f32(r1[i]);
        out[2] += xv * bf16_to_f32(r2[i]);
        out[3] += xv * bf16_to_f32(r3[i]);
        out[4] += xv * bf16_to_f32(r4[i]);
        out[5] += xv * bf16_to_f32(r5[i]);
        out[6] += xv * bf16_to_f32(r6[i]);
        out[7] += xv * bf16_to_f32(r7[i]);
    }
    out
}

#[inline(always)]
fn dot1_f32_simd<S: Simd>(simd: S, x: &[f32], w: &[f32]) -> f32 {
    let (x_v, x_rem) = S::as_simd_f32s(x);
    let (w_v, w_rem) = S::as_simd_f32s(w);
    let mut a0 = simd.splat_f32s(0.0);
    let mut a1 = simd.splat_f32s(0.0);
    let (xv2, x_tail) = x_v.as_chunks::<2>();
    let (wv2, w_tail) = w_v.as_chunks::<2>();
    for (xc, wc) in xv2.iter().zip(wv2.iter()) {
        a0 = simd.mul_add_f32s(xc[0], wc[0], a0);
        a1 = simd.mul_add_f32s(xc[1], wc[1], a1);
    }
    for (&xv, &wv) in x_tail.iter().zip(w_tail.iter()) {
        a0 = simd.mul_add_f32s(xv, wv, a0);
    }
    let mut sum = simd.reduce_sum_f32s(simd.add_f32s(a0, a1));
    for (&xv, &wv) in x_rem.iter().zip(w_rem) {
        sum += xv * wv;
    }
    sum
}

#[inline(always)]
fn dot4_f32_simd<S: Simd>(
    simd: S,
    x: &[f32],
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
) -> [f32; 4] {
    let (x_v, x_rem) = S::as_simd_f32s(x);
    let (c0, r0) = S::as_simd_f32s(w0);
    let (c1, r1) = S::as_simd_f32s(w1);
    let (c2, r2) = S::as_simd_f32s(w2);
    let (c3, r3) = S::as_simd_f32s(w3);
    let mut a0 = simd.splat_f32s(0.0);
    let mut a1 = simd.splat_f32s(0.0);
    let mut a2 = simd.splat_f32s(0.0);
    let mut a3 = simd.splat_f32s(0.0);
    for i in 0..x_v.len() {
        let xv = x_v[i];
        a0 = simd.mul_add_f32s(xv, c0[i], a0);
        a1 = simd.mul_add_f32s(xv, c1[i], a1);
        a2 = simd.mul_add_f32s(xv, c2[i], a2);
        a3 = simd.mul_add_f32s(xv, c3[i], a3);
    }
    let mut s0 = simd.reduce_sum_f32s(a0);
    let mut s1 = simd.reduce_sum_f32s(a1);
    let mut s2 = simd.reduce_sum_f32s(a2);
    let mut s3 = simd.reduce_sum_f32s(a3);
    for i in 0..x_rem.len() {
        let xv = x_rem[i];
        s0 += xv * r0[i];
        s1 += xv * r1[i];
        s2 += xv * r2[i];
        s3 += xv * r3[i];
    }
    [s0, s1, s2, s3]
}

#[inline(always)]
fn dot8_f32_simd<S: Simd>(simd: S, x: &[f32], w_tile: &[f32], in_dim: usize) -> [f32; 8] {
    let (x_v, x_rem) = S::as_simd_f32s(x);
    let (c0, r0) = S::as_simd_f32s(&w_tile[0..in_dim]);
    let (c1, r1) = S::as_simd_f32s(&w_tile[in_dim..2 * in_dim]);
    let (c2, r2) = S::as_simd_f32s(&w_tile[2 * in_dim..3 * in_dim]);
    let (c3, r3) = S::as_simd_f32s(&w_tile[3 * in_dim..4 * in_dim]);
    let (c4, r4) = S::as_simd_f32s(&w_tile[4 * in_dim..5 * in_dim]);
    let (c5, r5) = S::as_simd_f32s(&w_tile[5 * in_dim..6 * in_dim]);
    let (c6, r6) = S::as_simd_f32s(&w_tile[6 * in_dim..7 * in_dim]);
    let (c7, r7) = S::as_simd_f32s(&w_tile[7 * in_dim..8 * in_dim]);
    let mut a0 = simd.splat_f32s(0.0);
    let mut a1 = simd.splat_f32s(0.0);
    let mut a2 = simd.splat_f32s(0.0);
    let mut a3 = simd.splat_f32s(0.0);
    let mut a4 = simd.splat_f32s(0.0);
    let mut a5 = simd.splat_f32s(0.0);
    let mut a6 = simd.splat_f32s(0.0);
    let mut a7 = simd.splat_f32s(0.0);
    for i in 0..x_v.len() {
        let xv = x_v[i];
        a0 = simd.mul_add_f32s(xv, c0[i], a0);
        a1 = simd.mul_add_f32s(xv, c1[i], a1);
        a2 = simd.mul_add_f32s(xv, c2[i], a2);
        a3 = simd.mul_add_f32s(xv, c3[i], a3);
        a4 = simd.mul_add_f32s(xv, c4[i], a4);
        a5 = simd.mul_add_f32s(xv, c5[i], a5);
        a6 = simd.mul_add_f32s(xv, c6[i], a6);
        a7 = simd.mul_add_f32s(xv, c7[i], a7);
    }
    let mut out = [
        simd.reduce_sum_f32s(a0),
        simd.reduce_sum_f32s(a1),
        simd.reduce_sum_f32s(a2),
        simd.reduce_sum_f32s(a3),
        simd.reduce_sum_f32s(a4),
        simd.reduce_sum_f32s(a5),
        simd.reduce_sum_f32s(a6),
        simd.reduce_sum_f32s(a7),
    ];
    for i in 0..x_rem.len() {
        let xv = x_rem[i];
        out[0] += xv * r0[i];
        out[1] += xv * r1[i];
        out[2] += xv * r2[i];
        out[3] += xv * r3[i];
        out[4] += xv * r4[i];
        out[5] += xv * r5[i];
        out[6] += xv * r6[i];
        out[7] += xv * r7[i];
    }
    out
}

#[inline]
fn dot_f32(x: &[f32], w: &[f32]) -> f32 {
    debug_assert_eq!(x.len(), w.len());
    let mut acc = [0.0f32; 8];
    let (x_chunks, x_rem) = x.as_chunks::<8>();
    let (w_chunks, w_rem) = w.as_chunks::<8>();
    for (xc, wc) in x_chunks.iter().zip(w_chunks.iter()) {
        for j in 0..8 {
            acc[j] += xc[j] * wc[j];
        }
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    for (&xv, &wv) in x_rem.iter().zip(w_rem) {
        sum += xv * wv;
    }
    sum
}

struct GemvTileBf16<'a> {
    x: &'a [f32],
    w_tile: &'a [u16],
    in_dim: usize,
    out_tile: &'a mut [f32],
}

impl WithSimd for GemvTileBf16<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let Self {
            x,
            w_tile,
            in_dim,
            out_tile,
        } = self;
        let n = out_tile.len();
        let mut o = 0;
        if S::F32_LANES >= 16 {
            while o + 8 <= n {
                let b0 = o * in_dim;
                let r = dot8_bf16_simd(simd, x, &w_tile[b0..b0 + 8 * in_dim], in_dim);
                out_tile[o..o + 8].copy_from_slice(&r);
                o += 8;
            }
        }
        while o + 4 <= n {
            let b0 = o * in_dim;
            let r = dot4_bf16_simd(
                simd,
                x,
                &w_tile[b0..b0 + in_dim],
                &w_tile[b0 + in_dim..b0 + 2 * in_dim],
                &w_tile[b0 + 2 * in_dim..b0 + 3 * in_dim],
                &w_tile[b0 + 3 * in_dim..b0 + 4 * in_dim],
            );
            out_tile[o..o + 4].copy_from_slice(&r);
            o += 4;
        }
        while o < n {
            let b0 = o * in_dim;
            out_tile[o] = dot1_bf16_simd(simd, x, &w_tile[b0..b0 + in_dim]);
            o += 1;
        }
    }
}

struct GemvTileF32<'a> {
    x: &'a [f32],
    w_tile: &'a [f32],
    in_dim: usize,
    out_tile: &'a mut [f32],
}

impl WithSimd for GemvTileF32<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let Self {
            x,
            w_tile,
            in_dim,
            out_tile,
        } = self;
        let n = out_tile.len();
        let mut o = 0;
        if S::F32_LANES >= 16 {
            while o + 8 <= n {
                let b0 = o * in_dim;
                let r = dot8_f32_simd(simd, x, &w_tile[b0..b0 + 8 * in_dim], in_dim);
                out_tile[o..o + 8].copy_from_slice(&r);
                o += 8;
            }
        }
        while o + 4 <= n {
            let b0 = o * in_dim;
            let r = dot4_f32_simd(
                simd,
                x,
                &w_tile[b0..b0 + in_dim],
                &w_tile[b0 + in_dim..b0 + 2 * in_dim],
                &w_tile[b0 + 2 * in_dim..b0 + 3 * in_dim],
                &w_tile[b0 + 3 * in_dim..b0 + 4 * in_dim],
            );
            out_tile[o..o + 4].copy_from_slice(&r);
            o += 4;
        }
        while o < n {
            let b0 = o * in_dim;
            out_tile[o] = dot1_f32_simd(simd, x, &w_tile[b0..b0 + in_dim]);
            o += 1;
        }
    }
}

#[inline(always)]
fn i8_chunk16_to_f32(src: &[i8; 16]) -> [f32; 16] {
    [
        f32::from(src[0]),
        f32::from(src[1]),
        f32::from(src[2]),
        f32::from(src[3]),
        f32::from(src[4]),
        f32::from(src[5]),
        f32::from(src[6]),
        f32::from(src[7]),
        f32::from(src[8]),
        f32::from(src[9]),
        f32::from(src[10]),
        f32::from(src[11]),
        f32::from(src[12]),
        f32::from(src[13]),
        f32::from(src[14]),
        f32::from(src[15]),
    ]
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn q8_group64_dot<S: Simd>(
    simd: S,
    x0: &[S::f32s],
    x1: &[S::f32s],
    x2: &[S::f32s],
    x3: &[S::f32s],
    q64: &[i8; 64],
    scale: f32,
    acc: &mut [S::f32s],
) {
    let (q_chunks, _) = q64.as_chunks::<16>();
    let mut g_buf = [0.0f32; 16];
    let (g_v, _) = S::as_mut_simd_f32s(&mut g_buf);

    let wf0 = i8_chunk16_to_f32(&q_chunks[0]);
    let (w0, _) = S::as_simd_f32s(&wf0);
    for ((g, &xv), &wv) in g_v.iter_mut().zip(x0).zip(w0) {
        *g = simd.mul_f32s(xv, wv);
    }
    let wf1 = i8_chunk16_to_f32(&q_chunks[1]);
    let (w1, _) = S::as_simd_f32s(&wf1);
    for ((g, &xv), &wv) in g_v.iter_mut().zip(x1).zip(w1) {
        *g = simd.mul_add_f32s(xv, wv, *g);
    }
    let wf2 = i8_chunk16_to_f32(&q_chunks[2]);
    let (w2, _) = S::as_simd_f32s(&wf2);
    for ((g, &xv), &wv) in g_v.iter_mut().zip(x2).zip(w2) {
        *g = simd.mul_add_f32s(xv, wv, *g);
    }
    let wf3 = i8_chunk16_to_f32(&q_chunks[3]);
    let (w3, _) = S::as_simd_f32s(&wf3);
    for ((g, &xv), &wv) in g_v.iter_mut().zip(x3).zip(w3) {
        *g = simd.mul_add_f32s(xv, wv, *g);
    }

    let sv = simd.splat_f32s(scale);
    for (a, &gv) in acc.iter_mut().zip(g_v.iter()) {
        *a = simd.mul_add_f32s(gv, sv, *a);
    }
}

#[inline(always)]
fn dot1_q8_simd<S: Simd>(simd: S, x: &[f32], q: &[i8], scales: &[f32]) -> f32 {
    let (x_groups, _) = x.as_chunks::<Q8_GROUP_SIZE>();
    let (q_groups, _) = q.as_chunks::<Q8_GROUP_SIZE>();
    let mut b0 = [0.0f32; 16];
    let (a0, _) = S::as_mut_simd_f32s(&mut b0);
    for (g, (xg, qg)) in x_groups.iter().zip(q_groups.iter()).enumerate() {
        let (xc, _) = xg.as_chunks::<16>();
        let (x0, _) = S::as_simd_f32s(&xc[0]);
        let (x1, _) = S::as_simd_f32s(&xc[1]);
        let (x2, _) = S::as_simd_f32s(&xc[2]);
        let (x3, _) = S::as_simd_f32s(&xc[3]);
        q8_group64_dot(simd, x0, x1, x2, x3, qg, scales[g], a0);
    }
    reduce_acc(simd, a0)
}

#[inline(always)]
fn dot4_q8_simd<S: Simd>(
    simd: S,
    x: &[f32],
    q_tile: &[i8],
    s_tile: &[f32],
    in_dim: usize,
) -> [f32; 4] {
    let n_groups = in_dim / Q8_GROUP_SIZE;
    let (x_groups, _) = x.as_chunks::<Q8_GROUP_SIZE>();
    let (q0, _) = q_tile[0..in_dim].as_chunks::<Q8_GROUP_SIZE>();
    let (q1, _) = q_tile[in_dim..2 * in_dim].as_chunks::<Q8_GROUP_SIZE>();
    let (q2, _) = q_tile[2 * in_dim..3 * in_dim].as_chunks::<Q8_GROUP_SIZE>();
    let (q3, _) = q_tile[3 * in_dim..4 * in_dim].as_chunks::<Q8_GROUP_SIZE>();
    let s0 = &s_tile[0..n_groups];
    let s1 = &s_tile[n_groups..2 * n_groups];
    let s2 = &s_tile[2 * n_groups..3 * n_groups];
    let s3 = &s_tile[3 * n_groups..4 * n_groups];

    let mut b0 = [0.0f32; 16];
    let mut b1 = [0.0f32; 16];
    let mut b2 = [0.0f32; 16];
    let mut b3 = [0.0f32; 16];
    let (a0, _) = S::as_mut_simd_f32s(&mut b0);
    let (a1, _) = S::as_mut_simd_f32s(&mut b1);
    let (a2, _) = S::as_mut_simd_f32s(&mut b2);
    let (a3, _) = S::as_mut_simd_f32s(&mut b3);

    for (g, xg) in x_groups.iter().enumerate() {
        let (xc, _) = xg.as_chunks::<16>();
        let (x0, _) = S::as_simd_f32s(&xc[0]);
        let (x1, _) = S::as_simd_f32s(&xc[1]);
        let (x2, _) = S::as_simd_f32s(&xc[2]);
        let (x3, _) = S::as_simd_f32s(&xc[3]);
        q8_group64_dot(simd, x0, x1, x2, x3, &q0[g], s0[g], a0);
        q8_group64_dot(simd, x0, x1, x2, x3, &q1[g], s1[g], a1);
        q8_group64_dot(simd, x0, x1, x2, x3, &q2[g], s2[g], a2);
        q8_group64_dot(simd, x0, x1, x2, x3, &q3[g], s3[g], a3);
    }
    [
        reduce_acc(simd, a0),
        reduce_acc(simd, a1),
        reduce_acc(simd, a2),
        reduce_acc(simd, a3),
    ]
}

#[inline(always)]
fn dot8_q8_simd<S: Simd>(
    simd: S,
    x: &[f32],
    q_tile: &[i8],
    s_tile: &[f32],
    in_dim: usize,
) -> [f32; 8] {
    let n_groups = in_dim / Q8_GROUP_SIZE;
    let (x_groups, _) = x.as_chunks::<Q8_GROUP_SIZE>();
    let (q0, _) = q_tile[0..in_dim].as_chunks::<Q8_GROUP_SIZE>();
    let (q1, _) = q_tile[in_dim..2 * in_dim].as_chunks::<Q8_GROUP_SIZE>();
    let (q2, _) = q_tile[2 * in_dim..3 * in_dim].as_chunks::<Q8_GROUP_SIZE>();
    let (q3, _) = q_tile[3 * in_dim..4 * in_dim].as_chunks::<Q8_GROUP_SIZE>();
    let (q4, _) = q_tile[4 * in_dim..5 * in_dim].as_chunks::<Q8_GROUP_SIZE>();
    let (q5, _) = q_tile[5 * in_dim..6 * in_dim].as_chunks::<Q8_GROUP_SIZE>();
    let (q6, _) = q_tile[6 * in_dim..7 * in_dim].as_chunks::<Q8_GROUP_SIZE>();
    let (q7, _) = q_tile[7 * in_dim..8 * in_dim].as_chunks::<Q8_GROUP_SIZE>();

    let s0 = &s_tile[0..n_groups];
    let s1 = &s_tile[n_groups..2 * n_groups];
    let s2 = &s_tile[2 * n_groups..3 * n_groups];
    let s3 = &s_tile[3 * n_groups..4 * n_groups];
    let s4 = &s_tile[4 * n_groups..5 * n_groups];
    let s5 = &s_tile[5 * n_groups..6 * n_groups];
    let s6 = &s_tile[6 * n_groups..7 * n_groups];
    let s7 = &s_tile[7 * n_groups..8 * n_groups];

    let mut b0 = [0.0f32; 16];
    let mut b1 = [0.0f32; 16];
    let mut b2 = [0.0f32; 16];
    let mut b3 = [0.0f32; 16];
    let mut b4 = [0.0f32; 16];
    let mut b5 = [0.0f32; 16];
    let mut b6 = [0.0f32; 16];
    let mut b7 = [0.0f32; 16];
    let (a0, _) = S::as_mut_simd_f32s(&mut b0);
    let (a1, _) = S::as_mut_simd_f32s(&mut b1);
    let (a2, _) = S::as_mut_simd_f32s(&mut b2);
    let (a3, _) = S::as_mut_simd_f32s(&mut b3);
    let (a4, _) = S::as_mut_simd_f32s(&mut b4);
    let (a5, _) = S::as_mut_simd_f32s(&mut b5);
    let (a6, _) = S::as_mut_simd_f32s(&mut b6);
    let (a7, _) = S::as_mut_simd_f32s(&mut b7);

    for (g, xg) in x_groups.iter().enumerate() {
        let (xc, _) = xg.as_chunks::<16>();
        let (x0, _) = S::as_simd_f32s(&xc[0]);
        let (x1, _) = S::as_simd_f32s(&xc[1]);
        let (x2, _) = S::as_simd_f32s(&xc[2]);
        let (x3, _) = S::as_simd_f32s(&xc[3]);
        q8_group64_dot(simd, x0, x1, x2, x3, &q0[g], s0[g], a0);
        q8_group64_dot(simd, x0, x1, x2, x3, &q1[g], s1[g], a1);
        q8_group64_dot(simd, x0, x1, x2, x3, &q2[g], s2[g], a2);
        q8_group64_dot(simd, x0, x1, x2, x3, &q3[g], s3[g], a3);
        q8_group64_dot(simd, x0, x1, x2, x3, &q4[g], s4[g], a4);
        q8_group64_dot(simd, x0, x1, x2, x3, &q5[g], s5[g], a5);
        q8_group64_dot(simd, x0, x1, x2, x3, &q6[g], s6[g], a6);
        q8_group64_dot(simd, x0, x1, x2, x3, &q7[g], s7[g], a7);
    }
    [
        reduce_acc(simd, a0),
        reduce_acc(simd, a1),
        reduce_acc(simd, a2),
        reduce_acc(simd, a3),
        reduce_acc(simd, a4),
        reduce_acc(simd, a5),
        reduce_acc(simd, a6),
        reduce_acc(simd, a7),
    ]
}

struct GemvTileQ8<'a> {
    x: &'a [f32],
    q_tile: &'a [i8],
    s_tile: &'a [f32],
    in_dim: usize,
    out_tile: &'a mut [f32],
}

impl WithSimd for GemvTileQ8<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let Self {
            x,
            q_tile,
            s_tile,
            in_dim,
            out_tile,
        } = self;
        let n_groups = in_dim / Q8_GROUP_SIZE;
        let n = out_tile.len();
        let mut o = 0;
        if S::F32_LANES >= 16 {
            while o + 8 <= n {
                let qb = o * in_dim;
                let sb = o * n_groups;
                let r = dot8_q8_simd(
                    simd,
                    x,
                    &q_tile[qb..qb + 8 * in_dim],
                    &s_tile[sb..sb + 8 * n_groups],
                    in_dim,
                );
                out_tile[o..o + 8].copy_from_slice(&r);
                o += 8;
            }
        }
        while o + 4 <= n {
            let qb = o * in_dim;
            let sb = o * n_groups;
            let r = dot4_q8_simd(
                simd,
                x,
                &q_tile[qb..qb + 4 * in_dim],
                &s_tile[sb..sb + 4 * n_groups],
                in_dim,
            );
            out_tile[o..o + 4].copy_from_slice(&r);
            o += 4;
        }
        while o < n {
            let qb = o * in_dim;
            let sb = o * n_groups;
            out_tile[o] = dot1_q8_simd(
                simd,
                x,
                &q_tile[qb..qb + in_dim],
                &s_tile[sb..sb + n_groups],
            );
            o += 1;
        }
    }
}

#[inline(always)]
fn q4_block16_to_f32(src: &[u8; 16]) -> ([f32; 16], [f32; 16]) {
    let mut lo = [0.0f32; 16];
    let mut hi = [0.0f32; 16];
    for j in 0..16 {
        let b = src[j];
        lo[j] = f32::from((b & 0x0F).cast_signed() - 8);
        hi[j] = f32::from((b >> 4).cast_signed() - 8);
    }
    (lo, hi)
}

#[inline(always)]
fn q4_group32_dot<S: Simd>(
    simd: S,
    x_lo: &[S::f32s],
    x_hi: &[S::f32s],
    p16: &[u8; 16],
    scale_bf16: u16,
    acc: &mut [S::f32s],
) {
    let (lo_f, hi_f) = q4_block16_to_f32(p16);
    let (lo_v, _) = S::as_simd_f32s(&lo_f);
    let (hi_v, _) = S::as_simd_f32s(&hi_f);
    let sv = simd.splat_f32s(bf16_to_f32(scale_bf16));
    for ((((a, &xl), &xh), &wl), &wh) in acc.iter_mut().zip(x_lo).zip(x_hi).zip(lo_v).zip(hi_v) {
        let g = simd.mul_add_f32s(xh, wh, simd.mul_f32s(xl, wl));
        *a = simd.mul_add_f32s(g, sv, *a);
    }
}

#[inline(always)]
fn dot1_q4_simd<S: Simd>(simd: S, x: &[f32], packed: &[u8], scales: &[u16]) -> f32 {
    let (x_groups, _) = x.as_chunks::<Q4_GROUP_SIZE>();
    let (p_groups, _) = packed.as_chunks::<16>();
    let mut b0 = [0.0f32; 16];
    let (a0, _) = S::as_mut_simd_f32s(&mut b0);
    for (g, (xg, pg)) in x_groups.iter().zip(p_groups.iter()).enumerate() {
        let (x_lo, _) = S::as_simd_f32s(&xg[0..16]);
        let (x_hi, _) = S::as_simd_f32s(&xg[16..32]);
        q4_group32_dot(simd, x_lo, x_hi, pg, scales[g], a0);
    }
    reduce_acc(simd, a0)
}

#[inline(always)]
fn dot4_q4_simd<S: Simd>(
    simd: S,
    x: &[f32],
    p_tile: &[u8],
    s_tile: &[u16],
    in_dim: usize,
) -> [f32; 4] {
    let row_bytes = in_dim / 2;
    let n_groups = in_dim / Q4_GROUP_SIZE;
    let (x_groups, _) = x.as_chunks::<Q4_GROUP_SIZE>();
    let (p0, _) = p_tile[0..row_bytes].as_chunks::<16>();
    let (p1, _) = p_tile[row_bytes..2 * row_bytes].as_chunks::<16>();
    let (p2, _) = p_tile[2 * row_bytes..3 * row_bytes].as_chunks::<16>();
    let (p3, _) = p_tile[3 * row_bytes..4 * row_bytes].as_chunks::<16>();
    let s0 = &s_tile[0..n_groups];
    let s1 = &s_tile[n_groups..2 * n_groups];
    let s2 = &s_tile[2 * n_groups..3 * n_groups];
    let s3 = &s_tile[3 * n_groups..4 * n_groups];

    let mut b0 = [0.0f32; 16];
    let mut b1 = [0.0f32; 16];
    let mut b2 = [0.0f32; 16];
    let mut b3 = [0.0f32; 16];
    let (a0, _) = S::as_mut_simd_f32s(&mut b0);
    let (a1, _) = S::as_mut_simd_f32s(&mut b1);
    let (a2, _) = S::as_mut_simd_f32s(&mut b2);
    let (a3, _) = S::as_mut_simd_f32s(&mut b3);

    for (g, xg) in x_groups.iter().enumerate() {
        let (x_lo, _) = S::as_simd_f32s(&xg[0..16]);
        let (x_hi, _) = S::as_simd_f32s(&xg[16..32]);
        q4_group32_dot(simd, x_lo, x_hi, &p0[g], s0[g], a0);
        q4_group32_dot(simd, x_lo, x_hi, &p1[g], s1[g], a1);
        q4_group32_dot(simd, x_lo, x_hi, &p2[g], s2[g], a2);
        q4_group32_dot(simd, x_lo, x_hi, &p3[g], s3[g], a3);
    }
    [
        reduce_acc(simd, a0),
        reduce_acc(simd, a1),
        reduce_acc(simd, a2),
        reduce_acc(simd, a3),
    ]
}

#[inline(always)]
fn dot8_q4_simd<S: Simd>(
    simd: S,
    x: &[f32],
    p_tile: &[u8],
    s_tile: &[u16],
    in_dim: usize,
) -> [f32; 8] {
    let row_bytes = in_dim / 2;
    let n_groups = in_dim / Q4_GROUP_SIZE;
    let (x_groups, _) = x.as_chunks::<Q4_GROUP_SIZE>();
    let (p0, _) = p_tile[0..row_bytes].as_chunks::<16>();
    let (p1, _) = p_tile[row_bytes..2 * row_bytes].as_chunks::<16>();
    let (p2, _) = p_tile[2 * row_bytes..3 * row_bytes].as_chunks::<16>();
    let (p3, _) = p_tile[3 * row_bytes..4 * row_bytes].as_chunks::<16>();
    let (p4, _) = p_tile[4 * row_bytes..5 * row_bytes].as_chunks::<16>();
    let (p5, _) = p_tile[5 * row_bytes..6 * row_bytes].as_chunks::<16>();
    let (p6, _) = p_tile[6 * row_bytes..7 * row_bytes].as_chunks::<16>();
    let (p7, _) = p_tile[7 * row_bytes..8 * row_bytes].as_chunks::<16>();
    let s0 = &s_tile[0..n_groups];
    let s1 = &s_tile[n_groups..2 * n_groups];
    let s2 = &s_tile[2 * n_groups..3 * n_groups];
    let s3 = &s_tile[3 * n_groups..4 * n_groups];
    let s4 = &s_tile[4 * n_groups..5 * n_groups];
    let s5 = &s_tile[5 * n_groups..6 * n_groups];
    let s6 = &s_tile[6 * n_groups..7 * n_groups];
    let s7 = &s_tile[7 * n_groups..8 * n_groups];

    let mut b0 = [0.0f32; 16];
    let mut b1 = [0.0f32; 16];
    let mut b2 = [0.0f32; 16];
    let mut b3 = [0.0f32; 16];
    let mut b4 = [0.0f32; 16];
    let mut b5 = [0.0f32; 16];
    let mut b6 = [0.0f32; 16];
    let mut b7 = [0.0f32; 16];
    let (a0, _) = S::as_mut_simd_f32s(&mut b0);
    let (a1, _) = S::as_mut_simd_f32s(&mut b1);
    let (a2, _) = S::as_mut_simd_f32s(&mut b2);
    let (a3, _) = S::as_mut_simd_f32s(&mut b3);
    let (a4, _) = S::as_mut_simd_f32s(&mut b4);
    let (a5, _) = S::as_mut_simd_f32s(&mut b5);
    let (a6, _) = S::as_mut_simd_f32s(&mut b6);
    let (a7, _) = S::as_mut_simd_f32s(&mut b7);

    for (g, xg) in x_groups.iter().enumerate() {
        let (x_lo, _) = S::as_simd_f32s(&xg[0..16]);
        let (x_hi, _) = S::as_simd_f32s(&xg[16..32]);
        q4_group32_dot(simd, x_lo, x_hi, &p0[g], s0[g], a0);
        q4_group32_dot(simd, x_lo, x_hi, &p1[g], s1[g], a1);
        q4_group32_dot(simd, x_lo, x_hi, &p2[g], s2[g], a2);
        q4_group32_dot(simd, x_lo, x_hi, &p3[g], s3[g], a3);
        q4_group32_dot(simd, x_lo, x_hi, &p4[g], s4[g], a4);
        q4_group32_dot(simd, x_lo, x_hi, &p5[g], s5[g], a5);
        q4_group32_dot(simd, x_lo, x_hi, &p6[g], s6[g], a6);
        q4_group32_dot(simd, x_lo, x_hi, &p7[g], s7[g], a7);
    }
    [
        reduce_acc(simd, a0),
        reduce_acc(simd, a1),
        reduce_acc(simd, a2),
        reduce_acc(simd, a3),
        reduce_acc(simd, a4),
        reduce_acc(simd, a5),
        reduce_acc(simd, a6),
        reduce_acc(simd, a7),
    ]
}

struct GemvTileQ4<'a> {
    x: &'a [f32],
    p_tile: &'a [u8],
    s_tile: &'a [u16],
    in_dim: usize,
    out_tile: &'a mut [f32],
}

impl WithSimd for GemvTileQ4<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let Self {
            x,
            p_tile,
            s_tile,
            in_dim,
            out_tile,
        } = self;
        let row_bytes = in_dim / 2;
        let n_groups = in_dim / Q4_GROUP_SIZE;
        let n = out_tile.len();
        let mut o = 0;
        if S::F32_LANES >= 16 {
            while o + 8 <= n {
                let pb = o * row_bytes;
                let sb = o * n_groups;
                let r = dot8_q4_simd(
                    simd,
                    x,
                    &p_tile[pb..pb + 8 * row_bytes],
                    &s_tile[sb..sb + 8 * n_groups],
                    in_dim,
                );
                out_tile[o..o + 8].copy_from_slice(&r);
                o += 8;
            }
        }
        while o + 4 <= n {
            let pb = o * row_bytes;
            let sb = o * n_groups;
            let r = dot4_q4_simd(
                simd,
                x,
                &p_tile[pb..pb + 4 * row_bytes],
                &s_tile[sb..sb + 4 * n_groups],
                in_dim,
            );
            out_tile[o..o + 4].copy_from_slice(&r);
            o += 4;
        }
        while o < n {
            let pb = o * row_bytes;
            let sb = o * n_groups;
            out_tile[o] = dot1_q4_simd(
                simd,
                x,
                &p_tile[pb..pb + row_bytes],
                &s_tile[sb..sb + n_groups],
            );
            o += 1;
        }
    }
}

#[inline]
fn gemv_tile(x: &[f32], w: &WeightMatrix, row_start: usize, out_tile: &mut [f32]) {
    let in_dim = w.in_dim;
    let row_end = row_start + out_tile.len();
    match &w.storage {
        WeightStorage::Bf16(data) => ARCH.dispatch(GemvTileBf16 {
            x,
            w_tile: &data[row_start * in_dim..row_end * in_dim],
            in_dim,
            out_tile,
        }),
        WeightStorage::F32(data) => ARCH.dispatch(GemvTileF32 {
            x,
            w_tile: &data[row_start * in_dim..row_end * in_dim],
            in_dim,
            out_tile,
        }),
        WeightStorage::Q8_0 { quants, scales } => {
            let ng = in_dim / Q8_GROUP_SIZE;
            ARCH.dispatch(GemvTileQ8 {
                x,
                q_tile: &quants[row_start * in_dim..row_end * in_dim],
                s_tile: &scales[row_start * ng..row_end * ng],
                in_dim,
                out_tile,
            });
        }
        WeightStorage::Q4_0 { packed, scales } => {
            let rb = in_dim / 2;
            let ng = in_dim / Q4_GROUP_SIZE;
            ARCH.dispatch(GemvTileQ4 {
                x,
                p_tile: &packed[row_start * rb..row_end * rb],
                s_tile: &scales[row_start * ng..row_end * ng],
                in_dim,
                out_tile,
            });
        }
    }
}

/// Compute adaptive Rayon chunk size (aligned to 8 rows) for work-stealing across active workers.
#[inline]
fn gemv_chunk_rows(in_dim: usize, total_out: usize) -> usize {
    let n_threads = rayon::current_num_threads().clamp(1, 16);
    let min_rows_for_work = 131_072usize.div_ceil(in_dim.max(1));
    let balanced = total_out.div_ceil(n_threads * 2);
    let raw = balanced.max(min_rows_for_work).clamp(16, 256);
    (raw + 7) & !7
}

const GEMV_PAR_THRESHOLD: usize = 262_144;

/// Matrix-vector product `out[out_dim] = x[in_dim] @ W[in_dim, out_dim]` (with `W` stored `[out, in]`).
pub fn gemv(x: &[f32], w: &WeightMatrix, out: &mut [f32]) {
    debug_assert_eq!(x.len(), w.in_dim);
    debug_assert_eq!(out.len(), w.out_dim);
    let in_dim = w.in_dim;
    let work = in_dim * w.out_dim;
    // With runtime AVX-512/AVX2 SIMD, small matrices (<512K elems) are faster single-threaded than a Rayon barrier.
    if work < GEMV_PAR_THRESHOLD || w.out_dim < 64 {
        gemv_tile(x, w, 0, out);
        return;
    }
    let tile = gemv_chunk_rows(in_dim, w.out_dim);
    out.par_chunks_mut(tile)
        .enumerate()
        .for_each(|(ti, out_chunk)| {
            gemv_tile(x, w, ti * tile, out_chunk);
        });
}

/// Fused multi-matrix GEMV sharing the same input vector `x` in a single Rayon dispatch.
pub fn gemv_multi(x: &[f32], targets: &mut [(&WeightMatrix, &mut [f32])]) {
    let total_work: usize = targets.iter().map(|(w, _)| w.in_dim * w.out_dim).sum();
    if total_work < GEMV_PAR_THRESHOLD || targets.is_empty() {
        for (w, out) in targets.iter_mut() {
            gemv_tile(x, w, 0, out);
        }
        return;
    }
    let total_out: usize = targets.iter().map(|(w, _)| w.out_dim).sum();
    let in_dim = targets[0].0.in_dim;
    let tile = gemv_chunk_rows(in_dim, total_out);

    let mut work_items: Vec<(&WeightMatrix, usize, &mut [f32])> =
        Vec::with_capacity(total_out.div_ceil(tile) + targets.len());
    for (w, out) in targets.iter_mut() {
        for (ti, chunk) in out.chunks_mut(tile).enumerate() {
            work_items.push((*w, ti * tile, chunk));
        }
    }
    work_items
        .into_par_iter()
        .for_each(|(w, row_start, out_chunk)| {
            gemv_tile(x, w, row_start, out_chunk);
        });
}

const GEMM_KC: usize = 128;
const GEMM_NR: usize = 32;

/// Unpack a `[nr, k_len]` slice of `bf16` weight rows into L1-friendly `[k_len, GEMM_NR]` panel.
#[inline(always)]
fn unpack_panel_bf16(
    w_data: &[u16],
    in_dim: usize,
    o_start: usize,
    nr: usize,
    k0: usize,
    k_len: usize,
    panel: &mut [f32; GEMM_KC * GEMM_NR],
) {
    if nr == GEMM_NR {
        for n in 0..GEMM_NR {
            let row = &w_data[(o_start + n) * in_dim + k0..(o_start + n) * in_dim + k0 + k_len];
            for k in 0..k_len {
                panel[k * GEMM_NR + n] = bf16_to_f32(row[k]);
            }
        }
    } else {
        for k in 0..k_len {
            let dst = &mut panel[k * GEMM_NR..(k + 1) * GEMM_NR];
            dst.fill(0.0);
        }
        for n in 0..nr {
            let row = &w_data[(o_start + n) * in_dim + k0..(o_start + n) * in_dim + k0 + k_len];
            for k in 0..k_len {
                panel[k * GEMM_NR + n] = bf16_to_f32(row[k]);
            }
        }
    }
}

#[inline(always)]
fn unpack_panel_f32(
    w_data: &[f32],
    in_dim: usize,
    o_start: usize,
    nr: usize,
    k0: usize,
    k_len: usize,
    panel: &mut [f32; GEMM_KC * GEMM_NR],
) {
    if nr == GEMM_NR {
        for n in 0..GEMM_NR {
            let row = &w_data[(o_start + n) * in_dim + k0..(o_start + n) * in_dim + k0 + k_len];
            for k in 0..k_len {
                panel[k * GEMM_NR + n] = row[k];
            }
        }
    } else {
        for k in 0..k_len {
            let dst = &mut panel[k * GEMM_NR..(k + 1) * GEMM_NR];
            dst.fill(0.0);
        }
        for n in 0..nr {
            let row = &w_data[(o_start + n) * in_dim + k0..(o_start + n) * in_dim + k0 + k_len];
            for k in 0..k_len {
                panel[k * GEMM_NR + n] = row[k];
            }
        }
    }
}

/// Accumulate `tb` tokens (`x_block[tb, in_dim]`) against L1-resident panel `[k_len, GEMM_NR]` into `out_block`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[inline(always)]
fn gemm_panel_accum<S: Simd>(
    simd: S,
    x_block: &[f32],
    tb: usize,
    in_dim: usize,
    out_dim: usize,
    o_start: usize,
    nr: usize,
    k0: usize,
    k_len: usize,
    panel: &[f32; GEMM_KC * GEMM_NR],
    out_block: &mut [f32],
    first_k: bool,
) {
    let mut t = 0;
    // 6 tokens x 32 outputs register-blocked outer-product microkernel (12 ZMM on AVX-512).
    if nr == GEMM_NR && S::F32_LANES >= 8 {
        while t + 6 <= tb {
            let mut acc_buf = [[0.0f32; GEMM_NR]; 6];
            if !first_k {
                for m in 0..6 {
                    let src = &out_block
                        [(t + m) * out_dim + o_start..(t + m) * out_dim + o_start + GEMM_NR];
                    acc_buf[m].copy_from_slice(src);
                }
            }
            let x0 = &x_block[t * in_dim + k0..t * in_dim + k0 + k_len];
            let x1 = &x_block[(t + 1) * in_dim + k0..(t + 1) * in_dim + k0 + k_len];
            let x2 = &x_block[(t + 2) * in_dim + k0..(t + 2) * in_dim + k0 + k_len];
            let x3 = &x_block[(t + 3) * in_dim + k0..(t + 3) * in_dim + k0 + k_len];
            let x4 = &x_block[(t + 4) * in_dim + k0..(t + 4) * in_dim + k0 + k_len];
            let x5 = &x_block[(t + 5) * in_dim + k0..(t + 5) * in_dim + k0 + k_len];

            let [a0, a1, a2, a3, a4, a5] = &mut acc_buf;
            let (c0, _) = S::as_mut_simd_f32s(a0);
            let (c1, _) = S::as_mut_simd_f32s(a1);
            let (c2, _) = S::as_mut_simd_f32s(a2);
            let (c3, _) = S::as_mut_simd_f32s(a3);
            let (c4, _) = S::as_mut_simd_f32s(a4);
            let (c5, _) = S::as_mut_simd_f32s(a5);

            for k in 0..k_len {
                let (w_v, _) = S::as_simd_f32s(&panel[k * GEMM_NR..(k + 1) * GEMM_NR]);
                let s0 = simd.splat_f32s(x0[k]);
                let s1 = simd.splat_f32s(x1[k]);
                let s2 = simd.splat_f32s(x2[k]);
                let s3 = simd.splat_f32s(x3[k]);
                let s4 = simd.splat_f32s(x4[k]);
                let s5 = simd.splat_f32s(x5[k]);
                for v in 0..w_v.len() {
                    let wv = w_v[v];
                    c0[v] = simd.mul_add_f32s(s0, wv, c0[v]);
                    c1[v] = simd.mul_add_f32s(s1, wv, c1[v]);
                    c2[v] = simd.mul_add_f32s(s2, wv, c2[v]);
                    c3[v] = simd.mul_add_f32s(s3, wv, c3[v]);
                    c4[v] = simd.mul_add_f32s(s4, wv, c4[v]);
                    c5[v] = simd.mul_add_f32s(s5, wv, c5[v]);
                }
            }
            for m in 0..6 {
                let dst = &mut out_block
                    [(t + m) * out_dim + o_start..(t + m) * out_dim + o_start + GEMM_NR];
                dst.copy_from_slice(&acc_buf[m]);
            }
            t += 6;
        }
    } else if nr == 16 && S::F32_LANES >= 8 {
        while t + 6 <= tb {
            let mut acc_buf = [[0.0f32; 16]; 6];
            if !first_k {
                for m in 0..6 {
                    let src =
                        &out_block[(t + m) * out_dim + o_start..(t + m) * out_dim + o_start + 16];
                    acc_buf[m].copy_from_slice(src);
                }
            }
            let x0 = &x_block[t * in_dim + k0..t * in_dim + k0 + k_len];
            let x1 = &x_block[(t + 1) * in_dim + k0..(t + 1) * in_dim + k0 + k_len];
            let x2 = &x_block[(t + 2) * in_dim + k0..(t + 2) * in_dim + k0 + k_len];
            let x3 = &x_block[(t + 3) * in_dim + k0..(t + 3) * in_dim + k0 + k_len];
            let x4 = &x_block[(t + 4) * in_dim + k0..(t + 4) * in_dim + k0 + k_len];
            let x5 = &x_block[(t + 5) * in_dim + k0..(t + 5) * in_dim + k0 + k_len];

            let [a0, a1, a2, a3, a4, a5] = &mut acc_buf;
            let (c0, _) = S::as_mut_simd_f32s(a0);
            let (c1, _) = S::as_mut_simd_f32s(a1);
            let (c2, _) = S::as_mut_simd_f32s(a2);
            let (c3, _) = S::as_mut_simd_f32s(a3);
            let (c4, _) = S::as_mut_simd_f32s(a4);
            let (c5, _) = S::as_mut_simd_f32s(a5);

            for k in 0..k_len {
                let (w_v, _) = S::as_simd_f32s(&panel[k * GEMM_NR..k * GEMM_NR + 16]);
                let s0 = simd.splat_f32s(x0[k]);
                let s1 = simd.splat_f32s(x1[k]);
                let s2 = simd.splat_f32s(x2[k]);
                let s3 = simd.splat_f32s(x3[k]);
                let s4 = simd.splat_f32s(x4[k]);
                let s5 = simd.splat_f32s(x5[k]);
                for v in 0..w_v.len() {
                    let wv = w_v[v];
                    c0[v] = simd.mul_add_f32s(s0, wv, c0[v]);
                    c1[v] = simd.mul_add_f32s(s1, wv, c1[v]);
                    c2[v] = simd.mul_add_f32s(s2, wv, c2[v]);
                    c3[v] = simd.mul_add_f32s(s3, wv, c3[v]);
                    c4[v] = simd.mul_add_f32s(s4, wv, c4[v]);
                    c5[v] = simd.mul_add_f32s(s5, wv, c5[v]);
                }
            }
            for m in 0..6 {
                let dst =
                    &mut out_block[(t + m) * out_dim + o_start..(t + m) * out_dim + o_start + 16];
                dst.copy_from_slice(&acc_buf[m]);
            }
            t += 6;
        }
    }

    while t < tb {
        let mut acc_buf = [0.0f32; GEMM_NR];
        if !first_k {
            acc_buf[..nr].copy_from_slice(&out_block[t * out_dim + o_start..t * out_dim + o_start + nr]);
        }
        let xt = &x_block[t * in_dim + k0..t * in_dim + k0 + k_len];
        let (c0, _) = S::as_mut_simd_f32s(&mut acc_buf);
        for k in 0..k_len {
            let (w_v, _) = S::as_simd_f32s(&panel[k * GEMM_NR..(k + 1) * GEMM_NR]);
            let s0 = simd.splat_f32s(xt[k]);
            for v in 0..w_v.len() {
                c0[v] = simd.mul_add_f32s(s0, w_v[v], c0[v]);
            }
        }
        out_block[t * out_dim + o_start..t * out_dim + o_start + nr].copy_from_slice(&acc_buf[..nr]);
        t += 1;
    }
}

struct GemmBlockBf16<'a> {
    x_block: &'a [f32],
    tb: usize,
    in_dim: usize,
    out_dim: usize,
    w_data: &'a [u16],
    out_block: &'a mut [f32],
}

impl WithSimd for GemmBlockBf16<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let Self {
            x_block,
            tb,
            in_dim,
            out_dim,
            w_data,
            out_block,
        } = self;
        let mut panel = [0.0f32; GEMM_KC * GEMM_NR];
        let mut o = 0;
        while o < out_dim {
            let nr = (out_dim - o).min(GEMM_NR);
            let mut k0 = 0;
            while k0 < in_dim {
                let k_len = (in_dim - k0).min(GEMM_KC);
                unpack_panel_bf16(w_data, in_dim, o, nr, k0, k_len, &mut panel);
                gemm_panel_accum(
                    simd,
                    x_block,
                    tb,
                    in_dim,
                    out_dim,
                    o,
                    nr,
                    k0,
                    k_len,
                    &panel,
                    out_block,
                    k0 == 0,
                );
                k0 += k_len;
            }
            o += nr;
        }
    }
}

struct GemmBlockF32<'a> {
    x_block: &'a [f32],
    tb: usize,
    in_dim: usize,
    out_dim: usize,
    w_data: &'a [f32],
    out_block: &'a mut [f32],
}

impl WithSimd for GemmBlockF32<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let Self {
            x_block,
            tb,
            in_dim,
            out_dim,
            w_data,
            out_block,
        } = self;
        let mut panel = [0.0f32; GEMM_KC * GEMM_NR];
        let mut o = 0;
        while o < out_dim {
            let nr = (out_dim - o).min(GEMM_NR);
            let mut k0 = 0;
            while k0 < in_dim {
                let k_len = (in_dim - k0).min(GEMM_KC);
                unpack_panel_f32(w_data, in_dim, o, nr, k0, k_len, &mut panel);
                gemm_panel_accum(
                    simd,
                    x_block,
                    tb,
                    in_dim,
                    out_dim,
                    o,
                    nr,
                    k0,
                    k_len,
                    &panel,
                    out_block,
                    k0 == 0,
                );
                k0 += k_len;
            }
            o += nr;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn unpack_panel_q8_0(
    quants: &[i8],
    scales: &[f32],
    in_dim: usize,
    o_start: usize,
    nr: usize,
    k0: usize,
    k_len: usize,
    panel: &mut [f32; GEMM_KC * GEMM_NR],
) {
    let ng = in_dim / Q8_GROUP_SIZE;
    let g0 = k0 / Q8_GROUP_SIZE;
    let g_count = k_len / Q8_GROUP_SIZE;
    if nr < GEMM_NR {
        for k in 0..k_len {
            panel[k * GEMM_NR..(k + 1) * GEMM_NR].fill(0.0);
        }
    }
    for n in 0..nr {
        let row_q = &quants[(o_start + n) * in_dim + k0..(o_start + n) * in_dim + k0 + k_len];
        let row_s = &scales[(o_start + n) * ng + g0..(o_start + n) * ng + g0 + g_count];
        for (lg, &sc) in row_s.iter().enumerate() {
            let base = lg * Q8_GROUP_SIZE;
            for j in 0..Q8_GROUP_SIZE {
                panel[(base + j) * GEMM_NR + n] = f32::from(row_q[base + j]) * sc;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn unpack_panel_q4_0(
    packed: &[u8],
    scales: &[u16],
    in_dim: usize,
    o_start: usize,
    nr: usize,
    k0: usize,
    k_len: usize,
    panel: &mut [f32; GEMM_KC * GEMM_NR],
) {
    let rb = in_dim / 2;
    let ng = in_dim / Q4_GROUP_SIZE;
    let g0 = k0 / Q4_GROUP_SIZE;
    let g_count = k_len / Q4_GROUP_SIZE;
    let b0 = k0 / 2;
    if nr < GEMM_NR {
        for k in 0..k_len {
            panel[k * GEMM_NR..(k + 1) * GEMM_NR].fill(0.0);
        }
    }
    for n in 0..nr {
        let row_p = &packed[(o_start + n) * rb + b0..(o_start + n) * rb + b0 + k_len / 2];
        let row_s = &scales[(o_start + n) * ng + g0..(o_start + n) * ng + g0 + g_count];
        for (lg, &sc_bits) in row_s.iter().enumerate() {
            let sc = bf16_to_f32(sc_bits);
            let k_base = lg * Q4_GROUP_SIZE;
            let p_base = lg * 16;
            for j in 0..16 {
                let byte = row_p[p_base + j];
                panel[(k_base + j) * GEMM_NR + n] =
                    f32::from((byte & 0x0F).cast_signed() - 8) * sc;
                panel[(k_base + 16 + j) * GEMM_NR + n] =
                    f32::from((byte >> 4).cast_signed() - 8) * sc;
            }
        }
    }
}

struct GemmBlockQ8<'a> {
    x_block: &'a [f32],
    tb: usize,
    in_dim: usize,
    out_dim: usize,
    quants: &'a [i8],
    scales: &'a [f32],
    out_block: &'a mut [f32],
}

impl WithSimd for GemmBlockQ8<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let Self {
            x_block,
            tb,
            in_dim,
            out_dim,
            quants,
            scales,
            out_block,
        } = self;
        let mut panel = [0.0f32; GEMM_KC * GEMM_NR];
        let mut o = 0;
        while o < out_dim {
            let nr = (out_dim - o).min(GEMM_NR);
            let mut k0 = 0;
            while k0 < in_dim {
                let k_len = (in_dim - k0).min(GEMM_KC);
                unpack_panel_q8_0(quants, scales, in_dim, o, nr, k0, k_len, &mut panel);
                gemm_panel_accum(
                    simd,
                    x_block,
                    tb,
                    in_dim,
                    out_dim,
                    o,
                    nr,
                    k0,
                    k_len,
                    &panel,
                    out_block,
                    k0 == 0,
                );
                k0 += k_len;
            }
            o += nr;
        }
    }
}

struct GemmBlockQ4<'a> {
    x_block: &'a [f32],
    tb: usize,
    in_dim: usize,
    out_dim: usize,
    packed: &'a [u8],
    scales: &'a [u16],
    out_block: &'a mut [f32],
}

impl WithSimd for GemmBlockQ4<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let Self {
            x_block,
            tb,
            in_dim,
            out_dim,
            packed,
            scales,
            out_block,
        } = self;
        let mut panel = [0.0f32; GEMM_KC * GEMM_NR];
        let mut o = 0;
        while o < out_dim {
            let nr = (out_dim - o).min(GEMM_NR);
            let mut k0 = 0;
            while k0 < in_dim {
                let k_len = (in_dim - k0).min(GEMM_KC);
                unpack_panel_q4_0(packed, scales, in_dim, o, nr, k0, k_len, &mut panel);
                gemm_panel_accum(
                    simd,
                    x_block,
                    tb,
                    in_dim,
                    out_dim,
                    o,
                    nr,
                    k0,
                    k_len,
                    &panel,
                    out_block,
                    k0 == 0,
                );
                k0 += k_len;
            }
            o += nr;
        }
    }
}

#[inline]
fn gemm_block(
    x_block: &[f32],
    tb: usize,
    w: &WeightMatrix,
    out_block: &mut [f32],
) {
    match &w.storage {
        WeightStorage::Bf16(data) => ARCH.dispatch(GemmBlockBf16 {
            x_block,
            tb,
            in_dim: w.in_dim,
            out_dim: w.out_dim,
            w_data: data,
            out_block,
        }),
        WeightStorage::F32(data) => ARCH.dispatch(GemmBlockF32 {
            x_block,
            tb,
            in_dim: w.in_dim,
            out_dim: w.out_dim,
            w_data: data,
            out_block,
        }),
        WeightStorage::Q8_0 { quants, scales } => ARCH.dispatch(GemmBlockQ8 {
            x_block,
            tb,
            in_dim: w.in_dim,
            out_dim: w.out_dim,
            quants,
            scales,
            out_block,
        }),
        WeightStorage::Q4_0 { packed, scales } => ARCH.dispatch(GemmBlockQ4 {
            x_block,
            tb,
            in_dim: w.in_dim,
            out_dim: w.out_dim,
            packed,
            scales,
            out_block,
        }),
    }
}

/// Batched matrix product `out[seq_len, out_dim] = x[seq_len, in_dim] @ W[in_dim, out_dim]`.
pub fn gemm(x: &[f32], seq_len: usize, w: &WeightMatrix, out: &mut [f32]) {
    if seq_len == 0 {
        return;
    }
    if seq_len == 1 {
        gemv(x, w, out);
        return;
    }
    let in_dim = w.in_dim;
    let out_dim = w.out_dim;
    debug_assert_eq!(x.len(), seq_len * in_dim);
    debug_assert_eq!(out.len(), seq_len * out_dim);

    let total_work = seq_len * in_dim * out_dim;
    if total_work < 524_288 || seq_len < 6 {
        gemm_block(x, seq_len, w, out);
        return;
    }

    let n_threads = rayon::current_num_threads().clamp(1, 16);
    let t_block = seq_len.div_ceil(n_threads).clamp(6, 36);
    // Align t_block to a multiple of 6 to maximize 6x32 microkernel utilization.
    let t_block = t_block.div_ceil(6) * 6;
    out.par_chunks_mut(t_block * out_dim)
        .enumerate()
        .for_each(|(bi, out_chunk)| {
            let t_start = bi * t_block;
            let tb = out_chunk.len() / out_dim;
            let x_chunk = &x[t_start * in_dim..(t_start + tb) * in_dim];
            gemm_block(x_chunk, tb, w, out_chunk);
        });
}

/// `RMSNorm` with learned `scale` into `out` (`out[i] = x[i] * inv_rms * scale[i]`).
#[inline]
pub fn rms_norm(x: &[f32], scale: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), scale.len());
    debug_assert_eq!(x.len(), out.len());
    let mut sum_sq = 0.0f32;
    for &v in x {
        sum_sq += v * v;
    }
    let inv_rms = 1.0f32 / (sum_sq / (x.len() as f32) + eps).sqrt();
    for ((dst, &xv), &sv) in out.iter_mut().zip(x).zip(scale) {
        *dst = xv * inv_rms * sv;
    }
}

/// Parameter-free `RMSNorm` (`rms_norm_unit` / `m_norm`) over a slice into `out`.
#[inline]
pub fn rms_norm_unit(x: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), out.len());
    let mut sum_sq = 0.0f32;
    for &v in x {
        sum_sq += v * v;
    }
    let inv_rms = 1.0f32 / (sum_sq / (x.len() as f32) + eps).sqrt();
    for (dst, &xv) in out.iter_mut().zip(x) {
        *dst = xv * inv_rms;
    }
}

/// Parameter-free `RMSNorm` in-place.
#[inline]
pub fn rms_norm_unit_inplace(x: &mut [f32], eps: f32) {
    let mut sum_sq = 0.0f32;
    for &v in x.iter() {
        sum_sq += v * v;
    }
    let inv_rms = 1.0f32 / (sum_sq / (x.len() as f32) + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv_rms;
    }
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Tanh-approximate GELU matching JAX default `jax.nn.gelu(x, approximate=True)`.
#[inline]
pub fn gelu_approx(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).tanh())
}

/// Apply `SwiGLU` (or optional bounded `SiTU`) elementwise: `gate[i] = act(gate[i], up[i])`.
pub fn swiglu_inplace(gate: &mut [f32], up: &[f32], situ_beta1: f32, situ_beta2: f32) {
    debug_assert_eq!(gate.len(), up.len());
    if situ_beta1 > 0.0 && situ_beta2 > 0.0 {
        for (g, &u) in gate.iter_mut().zip(up) {
            let gv = *g;
            *g = situ_beta1
                * (gv / situ_beta1).tanh()
                * sigmoid(gv)
                * situ_beta2
                * (u / situ_beta2).tanh();
        }
    } else {
        for (g, &u) in gate.iter_mut().zip(up) {
            *g = silu(*g) * u;
        }
    }
}

/// Precomputed inverse frequencies for `RoPE` / `RiRoPE`.
#[derive(Debug, Clone)]
pub struct RopeFreqs {
    pub inv_freq: Vec<f32>,
    pub pos_divisor: f32,
}

impl RopeFreqs {
    pub fn new(dim: usize, base: f32, is_rirope: bool, rope_scale: f32) -> Self {
        assert_eq!(dim % 2, 0, "rotary dim must be even");
        let half = dim / 2;
        let (eff_base, pos_divisor) = if is_rirope {
            let exp = (dim as f32) / ((dim.saturating_sub(2).max(2)) as f32);
            (base * rope_scale.max(1.0).powf(exp), 1.0f32)
        } else {
            (base, rope_scale.max(1e-6))
        };
        let inv_freq = (0..half)
            .map(|i| 1.0f32 / eff_base.powf((i as f32) / (half as f32)))
            .collect();
        Self {
            inv_freq,
            pos_divisor,
        }
    }

    /// Apply split-half `RoPE` in-place to `heads` of shape `[num_heads, head_dim]` at position `pos`.
    pub fn apply_heads_inplace(&self, heads: &mut [f32], num_heads: usize, pos: usize) {
        let half = self.inv_freq.len();
        let dim = half * 2;
        debug_assert_eq!(heads.len(), num_heads * dim);
        let p = (pos as f32) / self.pos_divisor;
        // Stack buffer covers all standard rotary dims up to 256 (half <= 128).
        let mut cos_buf = [0.0f32; 128];
        let mut sin_buf = [0.0f32; 128];
        assert!(half <= 128, "rotary half-dim {half} exceeds 128");
        for i in 0..half {
            let angle = p * self.inv_freq[i];
            let (s, c) = angle.sin_cos();
            cos_buf[i] = c;
            sin_buf[i] = s;
        }
        for h in 0..num_heads {
            let base = h * dim;
            for i in 0..half {
                let x1 = heads[base + i];
                let x2 = heads[base + half + i];
                let c = cos_buf[i];
                let s = sin_buf[i];
                heads[base + i] = x1 * c - x2 * s;
                heads[base + half + i] = x1 * s + x2 * c;
            }
        }
    }
}

/// Numerically stable in-place softmax over a non-empty slice.
pub fn softmax_inplace(vals: &mut [f32]) {
    if vals.is_empty() {
        return;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in vals.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0f32;
    for v in vals.iter_mut() {
        let e = (*v - max_v).exp();
        *v = e;
        sum += e;
    }
    let inv = 1.0f32 / sum;
    for v in vals.iter_mut() {
        *v *= inv;
    }
}

/// Compute `-log_softmax(logits)[target]` in nats (`f32`).
pub fn nll_at_target(logits: &[f32], target: usize) -> f32 {
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum_exp = 0.0f32;
    for &v in logits {
        sum_exp += (v - max_v).exp();
    }
    let log_z = max_v + sum_exp.ln();
    log_z - logits[target]
}

/// Dot product of two equal-length `f32` slices.
#[inline]
pub fn dot_f32_slice(a: &[f32], b: &[f32]) -> f32 {
    dot_f32(a, b)
}

struct MultiHeadAttnStep<'a> {
    q: &'a [f32],
    k_cache: &'a [f32],
    v_cache: &'a [f32],
    num_heads: usize,
    qk_dim: usize,
    v_dim: usize,
    win_start: usize,
    win_end: usize,
    bf16: bool,
    scores: &'a mut [f32],
    out: &'a mut [f32],
}

impl WithSimd for MultiHeadAttnStep<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let Self {
            q,
            k_cache,
            v_cache,
            num_heads,
            qk_dim,
            v_dim,
            win_start,
            win_end,
            bf16,
            scores,
            out,
        } = self;
        let qk_stride = num_heads * qk_dim;
        let v_stride = num_heads * v_dim;
        let win_len = win_end - win_start;
        for h in 0..num_heads {
            let q_h = &q[h * qk_dim..(h + 1) * qk_dim];
            for (idx, src) in (win_start..win_end).enumerate() {
                let k_h =
                    &k_cache[src * qk_stride + h * qk_dim..src * qk_stride + (h + 1) * qk_dim];
                scores[idx] = dot1_f32_simd(simd, q_h, k_h);
            }
            softmax_inplace(&mut scores[..win_len]);
            maybe_round_bf16(&mut scores[..win_len], bf16);

            let out_h = &mut out[h * v_dim..(h + 1) * v_dim];
            out_h.fill(0.0);
            let (out_v, out_rem) = S::as_mut_simd_f32s(out_h);
            for (idx, src) in (win_start..win_end).enumerate() {
                let prob = scores[idx];
                let pv = simd.splat_f32s(prob);
                let v_h =
                    &v_cache[src * v_stride + h * v_dim..src * v_stride + (h + 1) * v_dim];
                let (v_v, v_rem) = S::as_simd_f32s(v_h);
                for (o, &vv) in out_v.iter_mut().zip(v_v) {
                    *o = simd.mul_add_f32s(pv, vv, *o);
                }
                for (o, &vv) in out_rem.iter_mut().zip(v_rem) {
                    *o += prob * vv;
                }
            }
        }
    }
}

/// Runtime-SIMD multi-head causal attention for a single query over `win_start..win_end`.
#[allow(clippy::too_many_arguments)]
pub fn attn_multi_head_step(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    num_heads: usize,
    qk_dim: usize,
    v_dim: usize,
    win_start: usize,
    win_end: usize,
    bf16: bool,
    scores: &mut [f32],
    out: &mut [f32],
) {
    ARCH.dispatch(MultiHeadAttnStep {
        q,
        k_cache,
        v_cache,
        num_heads,
        qk_dim,
        v_dim,
        win_start,
        win_end,
        bf16,
        scores,
        out,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemm_matches_gemv_for_bf16_and_f32() {
        let in_dim = 19;
        let out_dim = 11;
        let seq_len = 7;

        let mut w_f32 = Vec::with_capacity(out_dim * in_dim);
        let mut w_bf16 = Vec::with_capacity(out_dim * in_dim);
        for o in 0..out_dim {
            for i in 0..in_dim {
                let v = ((o * 7 + i * 3) as f32 - 40.0) * 0.0625;
                let bf = (v.to_bits() >> 16) as u16;
                w_bf16.push(bf);
                w_f32.push(bf16_to_f32(bf));
            }
        }
        let mat_bf16 = WeightMatrix::new(in_dim, out_dim, WeightStorage::Bf16(w_bf16));
        let mat_f32 = WeightMatrix::new(in_dim, out_dim, WeightStorage::F32(w_f32));

        let x: Vec<f32> = (0..seq_len * in_dim)
            .map(|k| ((k % 13) as f32 - 6.0) * 0.25)
            .collect();

        let mut out_gemm_bf16 = vec![0.0f32; seq_len * out_dim];
        let mut out_gemm_f32 = vec![0.0f32; seq_len * out_dim];
        gemm(&x, seq_len, &mat_bf16, &mut out_gemm_bf16);
        gemm(&x, seq_len, &mat_f32, &mut out_gemm_f32);

        for t in 0..seq_len {
            let mut out_v = vec![0.0f32; out_dim];
            gemv(&x[t * in_dim..(t + 1) * in_dim], &mat_bf16, &mut out_v);
            for o in 0..out_dim {
                assert!((out_gemm_bf16[t * out_dim + o] - out_v[o]).abs() < 1e-5);
                assert!((out_gemm_f32[t * out_dim + o] - out_v[o]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn rms_norm_and_rope_and_gelu_behave_correctly() {
        let x = [3.0f32, 4.0];
        let scale = [2.0f32, 0.5];
        let mut out = [0.0f32; 2];
        rms_norm(&x, &scale, 1e-6, &mut out);
        // mean_sq = (9 + 16)/2 = 12.5, rms = sqrt(12.5)
        let inv = 1.0 / (12.5f32 + 1e-6).sqrt();
        assert!((out[0] - 3.0 * inv * 2.0).abs() < 1e-6);
        assert!((out[1] - 4.0 * inv * 0.5).abs() < 1e-6);

        let freqs = RopeFreqs::new(4, 10000.0, false, 1.0);
        let mut h = [1.0f32, 0.0, 0.0, 1.0];
        freqs.apply_heads_inplace(&mut h, 1, 0);
        assert!((h[0] - 1.0).abs() < 1e-6);
        assert!((h[3] - 1.0).abs() < 1e-6);

        assert!((gelu_approx(0.0)).abs() < 1e-6);
        assert!((gelu_approx(1.0) - 0.841_192).abs() < 1e-5);
    }

    #[test]
    fn round_bf16_matches_ieee_round_to_nearest_even() {
        // Exact bf16 values unchanged
        assert_eq!(round_bf16(0.0).to_bits(), 0.0f32.to_bits());
        assert_eq!(round_bf16(1.0).to_bits(), 1.0f32.to_bits());
        assert_eq!(round_bf16(-12.0625).to_bits(), (-12.0625f32).to_bits());
        // Tie-to-even: 1.0 + 0.5 ULP (even LSB=0 -> rounds down to 1.0)
        let tie_even = f32::from_bits(0x3F80_8000);
        assert_eq!(round_bf16(tie_even).to_bits(), 0x3F80_0000);
        // Tie-to-odd: 1.0 + 1.5 ULP (odd LSB=1 -> rounds up to 1.0 + 2 ULP)
        let tie_odd = f32::from_bits(0x3F81_8000);
        assert_eq!(round_bf16(tie_odd).to_bits(), 0x3F82_0000);
        // NaN remains NaN
        assert!(round_bf16(f32::NAN).is_nan());
    }
}
