//! Cache-friendly, zero-`unsafe` linear algebra and neural primitives (`bf16`/`f32` GEMV & GEMM, `RMSNorm`, `RoPE`/`RiRoPE`, `SwiGLU`, GELU).

use rayon::prelude::*;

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

/// Compact backing storage for weight matrices and embedding tables.
#[derive(Debug, Clone)]
pub enum WeightStorage {
    Bf16(Vec<u16>),
    F32(Vec<f32>),
}

impl WeightStorage {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Bf16(v) => v.len(),
            Self::F32(v) => v.len(),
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
        Self {
            in_dim,
            out_dim,
            storage,
        }
    }
}

/// Dot product of `x` and a single `bf16` row, 8-way unrolled for LLVM SIMD vectorization.
#[inline]
fn dot_bf16(x: &[f32], w: &[u16]) -> f32 {
    debug_assert_eq!(x.len(), w.len());
    let mut acc = [0.0f32; 8];
    let (x_chunks, x_rem) = x.as_chunks::<8>();
    let (w_chunks, w_rem) = w.as_chunks::<8>();
    for (xc, wc) in x_chunks.iter().zip(w_chunks.iter()) {
        for j in 0..8 {
            acc[j] += xc[j] * bf16_to_f32(wc[j]);
        }
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    for (&xv, &wv) in x_rem.iter().zip(w_rem) {
        sum += xv * bf16_to_f32(wv);
    }
    sum
}

/// Dot product of `x` with 4 consecutive `bf16` rows simultaneously (4x `x` register reuse).
#[inline]
fn dot4_bf16(x: &[f32], w0: &[u16], w1: &[u16], w2: &[u16], w3: &[u16]) -> [f32; 4] {
    let mut a0 = [0.0f32; 8];
    let mut a1 = [0.0f32; 8];
    let mut a2 = [0.0f32; 8];
    let mut a3 = [0.0f32; 8];
    let (x_chunks, x_rem) = x.as_chunks::<8>();
    let (c0, r0) = w0.as_chunks::<8>();
    let (c1, r1) = w1.as_chunks::<8>();
    let (c2, r2) = w2.as_chunks::<8>();
    let (c3, r3) = w3.as_chunks::<8>();

    for (xc, ((k0, k1), (k2, k3))) in x_chunks
        .iter()
        .zip(c0.iter().zip(c1.iter()).zip(c2.iter().zip(c3.iter())))
    {
        for j in 0..8 {
            let xv = xc[j];
            a0[j] += xv * bf16_to_f32(k0[j]);
            a1[j] += xv * bf16_to_f32(k1[j]);
            a2[j] += xv * bf16_to_f32(k2[j]);
            a3[j] += xv * bf16_to_f32(k3[j]);
        }
    }
    let mut s0 = (a0[0] + a0[1]) + (a0[2] + a0[3]) + (a0[4] + a0[5]) + (a0[6] + a0[7]);
    let mut s1 = (a1[0] + a1[1]) + (a1[2] + a1[3]) + (a1[4] + a1[5]) + (a1[6] + a1[7]);
    let mut s2 = (a2[0] + a2[1]) + (a2[2] + a2[3]) + (a2[4] + a2[5]) + (a2[6] + a2[7]);
    let mut s3 = (a3[0] + a3[1]) + (a3[2] + a3[3]) + (a3[4] + a3[5]) + (a3[6] + a3[7]);

    for i in 0..x_rem.len() {
        let xv = x_rem[i];
        s0 += xv * bf16_to_f32(r0[i]);
        s1 += xv * bf16_to_f32(r1[i]);
        s2 += xv * bf16_to_f32(r2[i]);
        s3 += xv * bf16_to_f32(r3[i]);
    }
    [s0, s1, s2, s3]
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

#[inline]
fn dot4_f32(x: &[f32], w0: &[f32], w1: &[f32], w2: &[f32], w3: &[f32]) -> [f32; 4] {
    let mut a0 = [0.0f32; 8];
    let mut a1 = [0.0f32; 8];
    let mut a2 = [0.0f32; 8];
    let mut a3 = [0.0f32; 8];
    let (x_chunks, x_rem) = x.as_chunks::<8>();
    let (c0, r0) = w0.as_chunks::<8>();
    let (c1, r1) = w1.as_chunks::<8>();
    let (c2, r2) = w2.as_chunks::<8>();
    let (c3, r3) = w3.as_chunks::<8>();

    for (xc, ((k0, k1), (k2, k3))) in x_chunks
        .iter()
        .zip(c0.iter().zip(c1.iter()).zip(c2.iter().zip(c3.iter())))
    {
        for j in 0..8 {
            let xv = xc[j];
            a0[j] += xv * k0[j];
            a1[j] += xv * k1[j];
            a2[j] += xv * k2[j];
            a3[j] += xv * k3[j];
        }
    }
    let mut s0 = (a0[0] + a0[1]) + (a0[2] + a0[3]) + (a0[4] + a0[5]) + (a0[6] + a0[7]);
    let mut s1 = (a1[0] + a1[1]) + (a1[2] + a1[3]) + (a1[4] + a1[5]) + (a1[6] + a1[7]);
    let mut s2 = (a2[0] + a2[1]) + (a2[2] + a2[3]) + (a2[4] + a2[5]) + (a2[6] + a2[7]);
    let mut s3 = (a3[0] + a3[1]) + (a3[2] + a3[3]) + (a3[4] + a3[5]) + (a3[6] + a3[7]);

    for i in 0..x_rem.len() {
        let xv = x_rem[i];
        s0 += xv * r0[i];
        s1 += xv * r1[i];
        s2 += xv * r2[i];
        s3 += xv * r3[i];
    }
    [s0, s1, s2, s3]
}

fn gemv_tile_bf16(x: &[f32], w_tile: &[u16], in_dim: usize, out_tile: &mut [f32]) {
    let mut o = 0;
    let n = out_tile.len();
    while o + 4 <= n {
        let b0 = o * in_dim;
        let r = dot4_bf16(
            x,
            &w_tile[b0..b0 + in_dim],
            &w_tile[b0 + in_dim..b0 + 2 * in_dim],
            &w_tile[b0 + 2 * in_dim..b0 + 3 * in_dim],
            &w_tile[b0 + 3 * in_dim..b0 + 4 * in_dim],
        );
        out_tile[o] = r[0];
        out_tile[o + 1] = r[1];
        out_tile[o + 2] = r[2];
        out_tile[o + 3] = r[3];
        o += 4;
    }
    while o < n {
        let b0 = o * in_dim;
        out_tile[o] = dot_bf16(x, &w_tile[b0..b0 + in_dim]);
        o += 1;
    }
}

fn gemv_tile_f32(x: &[f32], w_tile: &[f32], in_dim: usize, out_tile: &mut [f32]) {
    let mut o = 0;
    let n = out_tile.len();
    while o + 4 <= n {
        let b0 = o * in_dim;
        let r = dot4_f32(
            x,
            &w_tile[b0..b0 + in_dim],
            &w_tile[b0 + in_dim..b0 + 2 * in_dim],
            &w_tile[b0 + 2 * in_dim..b0 + 3 * in_dim],
            &w_tile[b0 + 3 * in_dim..b0 + 4 * in_dim],
        );
        out_tile[o] = r[0];
        out_tile[o + 1] = r[1];
        out_tile[o + 2] = r[2];
        out_tile[o + 3] = r[3];
        o += 4;
    }
    while o < n {
        let b0 = o * in_dim;
        out_tile[o] = dot_f32(x, &w_tile[b0..b0 + in_dim]);
        o += 1;
    }
}

/// Matrix-vector product `out[out_dim] = x[in_dim] @ W[in_dim, out_dim]` (with `W` stored `[out, in]`).
pub fn gemv(x: &[f32], w: &WeightMatrix, out: &mut [f32]) {
    debug_assert_eq!(x.len(), w.in_dim);
    debug_assert_eq!(out.len(), w.out_dim);
    let in_dim = w.in_dim;
    let work = in_dim * w.out_dim;
    // Dispatch rayon only when matrix work exceeds thread-pool overhead (~130k ops).
    let use_par = work >= 131_072 && w.out_dim >= 64;

    match &w.storage {
        WeightStorage::Bf16(data) => {
            if use_par {
                let tile = (w.out_dim / 32).clamp(16, 128);
                let tile = (tile + 3) & !3;
                out.par_chunks_mut(tile)
                    .enumerate()
                    .for_each(|(ti, out_chunk)| {
                        let o_start = ti * tile;
                        let w_slice = &data[o_start * in_dim..(o_start + out_chunk.len()) * in_dim];
                        gemv_tile_bf16(x, w_slice, in_dim, out_chunk);
                    });
            } else {
                gemv_tile_bf16(x, data, in_dim, out);
            }
        }
        WeightStorage::F32(data) => {
            if use_par {
                let tile = (w.out_dim / 32).clamp(16, 128);
                let tile = (tile + 3) & !3;
                out.par_chunks_mut(tile)
                    .enumerate()
                    .for_each(|(ti, out_chunk)| {
                        let o_start = ti * tile;
                        let w_slice = &data[o_start * in_dim..(o_start + out_chunk.len()) * in_dim];
                        gemv_tile_f32(x, w_slice, in_dim, out_chunk);
                    });
            } else {
                gemv_tile_f32(x, data, in_dim, out);
            }
        }
    }
}

/// Matrix-vector product plus bias `out = x @ W + bias`.
#[inline]
pub fn gemv_bias(x: &[f32], w: &WeightMatrix, bias: &[f32], out: &mut [f32]) {
    gemv(x, w, out);
    for (o, &b) in out.iter_mut().zip(bias) {
        *o += b;
    }
}

/// 4-token x 4-output micro-kernel for `bf16` weights (keeps 4 weight rows hot in L1 across tokens).
#[inline]
fn gemm_4x4_bf16(xs: [&[f32]; 4], ws: [&[u16]; 4]) -> [[f32; 4]; 4] {
    let mut acc = [[0.0f32; 4]; 4];
    let [x0, x1, x2, x3] = xs;
    let [w0, w1, w2, w3] = ws;
    for i in 0..x0.len() {
        let wv0 = bf16_to_f32(w0[i]);
        let wv1 = bf16_to_f32(w1[i]);
        let wv2 = bf16_to_f32(w2[i]);
        let wv3 = bf16_to_f32(w3[i]);
        let xv0 = x0[i];
        acc[0][0] += xv0 * wv0;
        acc[0][1] += xv0 * wv1;
        acc[0][2] += xv0 * wv2;
        acc[0][3] += xv0 * wv3;
        let xv1 = x1[i];
        acc[1][0] += xv1 * wv0;
        acc[1][1] += xv1 * wv1;
        acc[1][2] += xv1 * wv2;
        acc[1][3] += xv1 * wv3;
        let xv2 = x2[i];
        acc[2][0] += xv2 * wv0;
        acc[2][1] += xv2 * wv1;
        acc[2][2] += xv2 * wv2;
        acc[2][3] += xv2 * wv3;
        let xv3 = x3[i];
        acc[3][0] += xv3 * wv0;
        acc[3][1] += xv3 * wv1;
        acc[3][2] += xv3 * wv2;
        acc[3][3] += xv3 * wv3;
    }
    acc
}

#[inline]
fn gemm_4x4_f32(xs: [&[f32]; 4], ws: [&[f32]; 4]) -> [[f32; 4]; 4] {
    let mut acc = [[0.0f32; 4]; 4];
    let [x0, x1, x2, x3] = xs;
    let [w0, w1, w2, w3] = ws;
    for i in 0..x0.len() {
        let wv0 = w0[i];
        let wv1 = w1[i];
        let wv2 = w2[i];
        let wv3 = w3[i];
        let xv0 = x0[i];
        acc[0][0] += xv0 * wv0;
        acc[0][1] += xv0 * wv1;
        acc[0][2] += xv0 * wv2;
        acc[0][3] += xv0 * wv3;
        let xv1 = x1[i];
        acc[1][0] += xv1 * wv0;
        acc[1][1] += xv1 * wv1;
        acc[1][2] += xv1 * wv2;
        acc[1][3] += xv1 * wv3;
        let xv2 = x2[i];
        acc[2][0] += xv2 * wv0;
        acc[2][1] += xv2 * wv1;
        acc[2][2] += xv2 * wv2;
        acc[2][3] += xv2 * wv3;
        let xv3 = x3[i];
        acc[3][0] += xv3 * wv0;
        acc[3][1] += xv3 * wv1;
        acc[3][2] += xv3 * wv2;
        acc[3][3] += xv3 * wv3;
    }
    acc
}

fn gemm_block_bf16(
    x_block: &[f32],
    tb: usize,
    in_dim: usize,
    out_dim: usize,
    w_data: &[u16],
    out_block: &mut [f32],
) {
    let mut o = 0;
    while o + 4 <= out_dim {
        let b0 = o * in_dim;
        let w0 = &w_data[b0..b0 + in_dim];
        let w1 = &w_data[b0 + in_dim..b0 + 2 * in_dim];
        let w2 = &w_data[b0 + 2 * in_dim..b0 + 3 * in_dim];
        let w3 = &w_data[b0 + 3 * in_dim..b0 + 4 * in_dim];

        let mut t = 0;
        while t + 4 <= tb {
            let r = gemm_4x4_bf16(
                [
                    &x_block[t * in_dim..(t + 1) * in_dim],
                    &x_block[(t + 1) * in_dim..(t + 2) * in_dim],
                    &x_block[(t + 2) * in_dim..(t + 3) * in_dim],
                    &x_block[(t + 3) * in_dim..(t + 4) * in_dim],
                ],
                [w0, w1, w2, w3],
            );
            for dt in 0..4 {
                let dst = &mut out_block[(t + dt) * out_dim + o..(t + dt) * out_dim + o + 4];
                dst.copy_from_slice(&r[dt]);
            }
            t += 4;
        }
        while t < tb {
            let r = dot4_bf16(&x_block[t * in_dim..(t + 1) * in_dim], w0, w1, w2, w3);
            out_block[t * out_dim + o..t * out_dim + o + 4].copy_from_slice(&r);
            t += 1;
        }
        o += 4;
    }
    while o < out_dim {
        let w0 = &w_data[o * in_dim..(o + 1) * in_dim];
        for t in 0..tb {
            out_block[t * out_dim + o] = dot_bf16(&x_block[t * in_dim..(t + 1) * in_dim], w0);
        }
        o += 1;
    }
}

fn gemm_block_f32(
    x_block: &[f32],
    tb: usize,
    in_dim: usize,
    out_dim: usize,
    w_data: &[f32],
    out_block: &mut [f32],
) {
    let mut o = 0;
    while o + 4 <= out_dim {
        let b0 = o * in_dim;
        let w0 = &w_data[b0..b0 + in_dim];
        let w1 = &w_data[b0 + in_dim..b0 + 2 * in_dim];
        let w2 = &w_data[b0 + 2 * in_dim..b0 + 3 * in_dim];
        let w3 = &w_data[b0 + 3 * in_dim..b0 + 4 * in_dim];

        let mut t = 0;
        while t + 4 <= tb {
            let r = gemm_4x4_f32(
                [
                    &x_block[t * in_dim..(t + 1) * in_dim],
                    &x_block[(t + 1) * in_dim..(t + 2) * in_dim],
                    &x_block[(t + 2) * in_dim..(t + 3) * in_dim],
                    &x_block[(t + 3) * in_dim..(t + 4) * in_dim],
                ],
                [w0, w1, w2, w3],
            );
            for dt in 0..4 {
                let dst = &mut out_block[(t + dt) * out_dim + o..(t + dt) * out_dim + o + 4];
                dst.copy_from_slice(&r[dt]);
            }
            t += 4;
        }
        while t < tb {
            let r = dot4_f32(&x_block[t * in_dim..(t + 1) * in_dim], w0, w1, w2, w3);
            out_block[t * out_dim + o..t * out_dim + o + 4].copy_from_slice(&r);
            t += 1;
        }
        o += 4;
    }
    while o < out_dim {
        let w0 = &w_data[o * in_dim..(o + 1) * in_dim];
        for t in 0..tb {
            out_block[t * out_dim + o] = dot_f32(&x_block[t * in_dim..(t + 1) * in_dim], w0);
        }
        o += 1;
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
    if total_work < 262_144 {
        match &w.storage {
            WeightStorage::Bf16(data) => gemm_block_bf16(x, seq_len, in_dim, out_dim, data, out),
            WeightStorage::F32(data) => gemm_block_f32(x, seq_len, in_dim, out_dim, data, out),
        }
        return;
    }

    // Tile across sequence axis so each worker reuses each 4-row weight strip up to 32 times in L1.
    let t_block = (seq_len.div_ceil(16)).clamp(4, 32);
    let t_block = (t_block + 3) & !3;
    match &w.storage {
        WeightStorage::Bf16(data) => {
            out.par_chunks_mut(t_block * out_dim)
                .enumerate()
                .for_each(|(bi, out_chunk)| {
                    let t_start = bi * t_block;
                    let tb = out_chunk.len() / out_dim;
                    let x_chunk = &x[t_start * in_dim..(t_start + tb) * in_dim];
                    gemm_block_bf16(x_chunk, tb, in_dim, out_dim, data, out_chunk);
                });
        }
        WeightStorage::F32(data) => {
            out.par_chunks_mut(t_block * out_dim)
                .enumerate()
                .for_each(|(bi, out_chunk)| {
                    let t_start = bi * t_block;
                    let tb = out_chunk.len() / out_dim;
                    let x_chunk = &x[t_start * in_dim..(t_start + tb) * in_dim];
                    gemm_block_f32(x_chunk, tb, in_dim, out_dim, data, out_chunk);
                });
        }
    }
}

/// Batched matrix product plus row-broadcast bias.
pub fn gemm_bias(x: &[f32], seq_len: usize, w: &WeightMatrix, bias: &[f32], out: &mut [f32]) {
    gemm(x, seq_len, w, out);
    let out_dim = w.out_dim;
    for row in out.chunks_exact_mut(out_dim) {
        for (v, &b) in row.iter_mut().zip(bias) {
            *v += b;
        }
    }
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
