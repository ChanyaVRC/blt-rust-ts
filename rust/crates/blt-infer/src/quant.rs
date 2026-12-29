//! Symmetric group quantization (`Q8_0` / `Q4_0`), `.bltq` v1 cache format, and unified [`WeightReader`].

use std::collections::HashMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::bltw::{BltwError, BltwFile, TensorDtype};
use crate::ops::{
    EmbeddingTable, Q4_GROUP_SIZE, Q8_GROUP_SIZE, WeightMatrix, WeightStorage, bf16_to_f32,
    round_bf16,
};

/// Magic prefix for `.bltq` v1 quantized weight cache archives (`b"BLTQ0001"`).
pub const BLTQ_MAGIC: &[u8; 8] = b"BLTQ0001";
/// Supported `.bltq` format version.
pub const BLTQ_FORMAT_VERSION: u32 = 1;
const BLTQ_ALIGN: u64 = 64;

/// Weight quantization mode for pure-Rust CPU inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantMode {
    /// Original `bf16`/`f32` `.bltw` weights (no quantization).
    Bf16,
    /// Symmetric group-64 INT8 (`Q8_0`) quantization for linear projections (~49% smaller).
    Q8,
    /// Hybrid symmetric group-32 INT4 (`Q4_0`) quantization (~70% smaller; sensitive gates/heads kept at `Q8_0`/`bf16`).
    Q4,
}

impl QuantMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Q8 => "q8",
            Self::Q4 => "q4",
        }
    }
}

impl fmt::Display for QuantMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Unified weight archive reader implemented by both `.bltw` (`BltwFile`) and `.bltq` (`BltqFile`).
pub trait WeightReader {
    fn storage_mode(&self) -> &str;
    fn read_f32(&mut self, key: &str, expected_shape: &[usize]) -> Result<Vec<f32>, BltwError>;
    fn read_stacked_f32(
        &mut self,
        key: &str,
        num_layers: usize,
        per_layer_shape: &[usize],
    ) -> Result<Vec<Vec<f32>>, BltwError>;
    fn read_embedding(
        &mut self,
        key: &str,
        rows: usize,
        dim: usize,
    ) -> Result<EmbeddingTable, BltwError>;
    fn read_linear(
        &mut self,
        key: &str,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<WeightMatrix, BltwError>;
    fn read_stacked_linear(
        &mut self,
        key: &str,
        num_layers: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<Vec<WeightMatrix>, BltwError>;
    fn shrink_staging(&mut self);
}

#[inline]
const fn align_up(value: u64, align: u64) -> u64 {
    value.div_ceil(align) * align
}

#[inline]
const fn f32_to_bf16_bits(x: f32) -> u16 {
    (round_bf16(x).to_bits() >> 16) as u16
}

/// Quantize a row-major `[out_dim, in_dim]` matrix into symmetric group-64 `Q8_0`.
pub fn quantize_rows_q8_0(weights: &[f32], in_dim: usize, out_dim: usize) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(weights.len(), in_dim * out_dim);
    assert_eq!(in_dim % Q8_GROUP_SIZE, 0);
    let ng = in_dim / Q8_GROUP_SIZE;
    let mut quants = vec![0i8; out_dim * in_dim];
    let mut scales = vec![0.0f32; out_dim * ng];

    quants
        .par_chunks_exact_mut(in_dim)
        .zip(scales.par_chunks_exact_mut(ng))
        .enumerate()
        .for_each(|(o, (q_row, s_row))| {
            let w_row = &weights[o * in_dim..(o + 1) * in_dim];
            for (g, s_slot) in s_row.iter_mut().enumerate().take(ng) {
                let off = g * Q8_GROUP_SIZE;
                let w_grp = &w_row[off..off + Q8_GROUP_SIZE];
                let mut amax = 0.0f32;
                for &v in w_grp {
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
                let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                *s_slot = scale;
                let q_grp = &mut q_row[off..off + Q8_GROUP_SIZE];
                for (dst, &v) in q_grp.iter_mut().zip(w_grp) {
                    *dst = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
                }
            }
        });
    (quants, scales)
}

/// Dequantize a `Q8_0` matrix `[out_dim, in_dim]` back into `f32` (for tests and inspection).
pub fn dequantize_rows_q8_0(
    quants: &[i8],
    scales: &[f32],
    in_dim: usize,
    out_dim: usize,
) -> Vec<f32> {
    let ng = in_dim / Q8_GROUP_SIZE;
    let mut out = vec![0.0f32; out_dim * in_dim];
    for o in 0..out_dim {
        for g in 0..ng {
            let sc = scales[o * ng + g];
            let base = o * in_dim + g * Q8_GROUP_SIZE;
            for j in 0..Q8_GROUP_SIZE {
                out[base + j] = f32::from(quants[base + j]) * sc;
            }
        }
    }
    out
}

/// Quantize a row-major `[out_dim, in_dim]` matrix into symmetric group-32 `Q4_0` (split low/high 16-nibble layout).
pub fn quantize_rows_q4_0(weights: &[f32], in_dim: usize, out_dim: usize) -> (Vec<u8>, Vec<u16>) {
    assert_eq!(weights.len(), in_dim * out_dim);
    assert_eq!(in_dim % Q4_GROUP_SIZE, 0);
    let ng = in_dim / Q4_GROUP_SIZE;
    let rb = in_dim / 2;
    let mut packed = vec![0u8; out_dim * rb];
    let mut scales = vec![0u16; out_dim * ng];

    packed
        .par_chunks_exact_mut(rb)
        .zip(scales.par_chunks_exact_mut(ng))
        .enumerate()
        .for_each(|(o, (p_row, s_row))| {
            let w_row = &weights[o * in_dim..(o + 1) * in_dim];
            for g in 0..ng {
                let off = g * Q4_GROUP_SIZE;
                let w_grp = &w_row[off..off + Q4_GROUP_SIZE];
                let mut amax = 0.0f32;
                for &v in w_grp {
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
                // Round scale to bf16 before quantizing nibbles so runtime scale matches quantization grid exactly.
                let scale_bf16_bits = if amax > 0.0 {
                    f32_to_bf16_bits(amax / 7.0)
                } else {
                    0u16
                };
                let scale = bf16_to_f32(scale_bf16_bits);
                let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                s_row[g] = scale_bf16_bits;
                let p_grp = &mut p_row[g * 16..(g + 1) * 16];
                for j in 0..16 {
                    let q_lo = (w_grp[j] * inv_scale).round().clamp(-8.0, 7.0) as i8;
                    let q_hi = (w_grp[j + 16] * inv_scale).round().clamp(-8.0, 7.0) as i8;
                    let u_lo = (q_lo + 8) as u8;
                    let u_hi = (q_hi + 8) as u8;
                    p_grp[j] = (u_lo & 0x0F) | ((u_hi & 0x0F) << 4);
                }
            }
        });
    (packed, scales)
}

/// Dequantize a `Q4_0` matrix `[out_dim, in_dim]` back into `f32` (for tests and inspection).
pub fn dequantize_rows_q4_0(
    packed: &[u8],
    scales: &[u16],
    in_dim: usize,
    out_dim: usize,
) -> Vec<f32> {
    let ng = in_dim / Q4_GROUP_SIZE;
    let rb = in_dim / 2;
    let mut out = vec![0.0f32; out_dim * in_dim];
    for o in 0..out_dim {
        for g in 0..ng {
            let sc = bf16_to_f32(scales[o * ng + g]);
            let p_base = o * rb + g * 16;
            let o_base = o * in_dim + g * Q4_GROUP_SIZE;
            for j in 0..16 {
                let b = packed[p_base + j];
                out[o_base + j] = f32::from((b & 0x0F).cast_signed() - 8) * sc;
                out[o_base + 16 + j] = f32::from((b >> 4).cast_signed() - 8) * sc;
            }
        }
    }
    out
}

/// Tensor storage encoding inside a `.bltq` v1 file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BltqEncoding {
    /// Raw contiguous `f32` (1D norms, biases, gates, `bos_patches`, or non-quantized embeddings).
    F32,
    /// Raw contiguous `bf16` (embedding tables).
    Bf16,
    /// Pre-transposed `[out, in]` (or `[L, out, in]`) `f32` linear kernel.
    F32T,
    /// Pre-transposed `[out, in]` (or `[L, out, in]`) `bf16` linear kernel (e.g. `lm_head`, `hash_proj`).
    Bf16T,
    /// Pre-transposed symmetric group-64 `Q8_0` (`i8` quants + `f32` scales).
    Q8_0G64,
    /// Pre-transposed symmetric group-32 `Q4_0` (`u8` nibble-packed + `u16` bf16 scales).
    Q4_0G32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BltqHeader {
    format_version: u32,
    quant_mode: String,
    storage_mode: String,
    source_filename: String,
    source_size: u64,
    source_fingerprint: String,
    tensors: Vec<BltqTensorMeta>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BltqTensorMeta {
    key: String,
    encoding: BltqEncoding,
    /// Original `.bltw` logical shape (e.g. `[in_dim, out_dim]` or `[num_layers, in_dim, out_dim]`).
    shape: Vec<usize>,
    rel_offset: u64,
    nbytes: usize,
    #[serde(default)]
    scales_rel_offset: u64,
    #[serde(default)]
    scales_nbytes: usize,
}

/// Decide hybrid precision encoding for a tensor from `.bltw` when building a `.bltq` cache.
pub fn decide_tensor_encoding(
    key: &str,
    shape: &[usize],
    dtype: TensorDtype,
    mode: QuantMode,
) -> BltqEncoding {
    let is_kernel = key.ends_with(".kernel") && (shape.len() == 2 || shape.len() == 3);
    if !is_kernel {
        if key.ends_with(".embedding") && dtype == TensorDtype::BFloat16 {
            return BltqEncoding::Bf16;
        }
        return BltqEncoding::F32;
    }

    let in_dim = shape[shape.len() - 2];
    let out_dim = shape[shape.len() - 1];
    let high_prec = match dtype {
        TensorDtype::BFloat16 => BltqEncoding::Bf16T,
        TensorDtype::Float32 | TensorDtype::Float16 => BltqEncoding::F32T,
    };

    // Always protect ultra-sensitive output head and tiny hash projection.
    if key.ends_with("lm_head.kernel") || key.ends_with("hash_proj.kernel") {
        return high_prec;
    }

    match mode {
        QuantMode::Bf16 => high_prec,
        QuantMode::Q8 => {
            if in_dim.is_multiple_of(Q8_GROUP_SIZE) {
                BltqEncoding::Q8_0G64
            } else {
                high_prec
            }
        }
        QuantMode::Q4 => {
            // Protect small LoomFormer matrix-memory gate projections (out_dim <= 32, ~11 MB total) at Q8_0.
            if out_dim <= 32 {
                if in_dim.is_multiple_of(Q8_GROUP_SIZE) {
                    return BltqEncoding::Q8_0G64;
                }
                return high_prec;
            }
            if in_dim.is_multiple_of(Q4_GROUP_SIZE) {
                BltqEncoding::Q4_0G32
            } else if in_dim.is_multiple_of(Q8_GROUP_SIZE) {
                BltqEncoding::Q8_0G64
            } else {
                high_prec
            }
        }
    }
}

/// Fast integrity fingerprint of a source `.bltw` file: `(file_len, fnv1a_64(header + head_4k + tail_4k))`.
pub fn bltw_source_fingerprint(path: &Path) -> Result<(u64, String), BltwError> {
    let mut f = File::open(path)?;
    let len = f.metadata()?.len();
    if len < 16 {
        return Err(BltwError::InvalidMagic);
    }
    let mut prefix = [0u8; 16];
    f.read_exact(&mut prefix)?;
    let header_len = u64::from_le_bytes(prefix[8..16].try_into().expect("8 bytes"));
    let head_read = (16u64.saturating_add(header_len).saturating_add(4096)).min(len) as usize;
    let mut head_buf = vec![0u8; head_read];
    f.seek(SeekFrom::Start(0))?;
    f.read_exact(&mut head_buf)?;

    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    };
    mix(&len.to_le_bytes());
    mix(&head_buf);

    if len > head_read as u64 {
        let tail_len = 4096u64.min(len - head_read as u64) as usize;
        let mut tail_buf = vec![0u8; tail_len];
        f.seek(SeekFrom::Start(len - tail_len as u64))?;
        f.read_exact(&mut tail_buf)?;
        mix(&tail_buf);
    }

    Ok((len, format!("{hash:016x}")))
}

/// Derive the `.bltq` cache path alongside the source `.bltw` file (`<dir>/<stem>_<mode>.bltq`).
pub fn default_bltq_path(bltw_path: &Path, mode: QuantMode) -> PathBuf {
    let stem = bltw_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("weights");
    let fname = format!("{stem}_{}.bltq", mode.as_str());
    match bltw_path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir.join(fname),
        _ => PathBuf::from(fname),
    }
}

/// Opened `.bltq` v1 quantized weight cache reader (zero transposition at load time).
pub struct BltqFile {
    file: File,
    file_len: u64,
    data_start: u64,
    header: BltqHeader,
    tensors: HashMap<String, BltqTensorMeta>,
    staging: Vec<u8>,
}

impl fmt::Debug for BltqFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BltqFile")
            .field("file_len", &self.file_len)
            .field("quant_mode", &self.header.quant_mode)
            .field("storage_mode", &self.header.storage_mode)
            .field("num_tensors", &self.tensors.len())
            .finish_non_exhaustive()
    }
}

impl BltqFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, BltwError> {
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < 16 {
            return Err(BltwError::InvalidMagic);
        }
        let mut magic = [0u8; 8];
        file.read_exact(&mut magic)?;
        if &magic != BLTQ_MAGIC {
            return Err(BltwError::InvalidMagic);
        }
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len == 0 || 16u64.saturating_add(header_len) > file_len {
            return Err(BltwError::InvalidHeader(format!(
                "invalid .bltq header length {header_len}"
            )));
        }
        let mut header_bytes = vec![0u8; header_len as usize];
        file.read_exact(&mut header_bytes)?;
        let header: BltqHeader = serde_json::from_slice(&header_bytes)
            .map_err(|e| BltwError::InvalidHeader(e.to_string()))?;
        if header.format_version != BLTQ_FORMAT_VERSION {
            return Err(BltwError::UnsupportedVersion(header.format_version));
        }

        let data_start = align_up(16 + header_len, BLTQ_ALIGN);
        let mut tensors = HashMap::with_capacity(header.tensors.len());
        for t in &header.tensors {
            let end_primary = data_start
                .saturating_add(t.rel_offset)
                .saturating_add(t.nbytes as u64);
            let end_scales = data_start
                .saturating_add(t.scales_rel_offset)
                .saturating_add(t.scales_nbytes as u64);
            if end_primary > file_len || (t.scales_nbytes > 0 && end_scales > file_len) {
                return Err(BltwError::TruncatedData { key: t.key.clone() });
            }
            tensors.insert(t.key.clone(), t.clone());
        }

        Ok(Self {
            file,
            file_len,
            data_start,
            header,
            tensors,
            staging: Vec::new(),
        })
    }

    pub fn quant_mode(&self) -> &str {
        &self.header.quant_mode
    }

    pub fn matches_source(&self, bltw_path: &Path, mode: QuantMode) -> Result<bool, BltwError> {
        if self.header.quant_mode != mode.as_str() {
            return Ok(false);
        }
        let (size, fp) = bltw_source_fingerprint(bltw_path)?;
        Ok(self.header.source_size == size && self.header.source_fingerprint == fp)
    }

    fn meta(&self, key: &str) -> Result<&BltqTensorMeta, BltwError> {
        self.tensors
            .get(key)
            .ok_or_else(|| BltwError::MissingTensor(key.to_string()))
    }

    fn read_region(&mut self, rel_offset: u64, nbytes: usize) -> Result<&[u8], BltwError> {
        self.staging.resize(nbytes, 0);
        self.file
            .seek(SeekFrom::Start(self.data_start + rel_offset))?;
        self.file.read_exact(&mut self.staging)?;
        Ok(&self.staging)
    }

    fn read_two_regions(
        &mut self,
        rel_a: u64,
        len_a: usize,
        rel_b: u64,
        len_b: usize,
    ) -> Result<(Vec<u8>, Vec<u8>), BltwError> {
        let mut a = vec![0u8; len_a];
        self.file.seek(SeekFrom::Start(self.data_start + rel_a))?;
        self.file.read_exact(&mut a)?;
        let mut b = vec![0u8; len_b];
        self.file.seek(SeekFrom::Start(self.data_start + rel_b))?;
        self.file.read_exact(&mut b)?;
        Ok((a, b))
    }
}

fn bytes_to_u16_vec(raw: &[u8]) -> Vec<u16> {
    let (chunks, _) = raw.as_chunks::<2>();
    let mut out = vec![0u16; chunks.len()];
    if chunks.len() >= 65_536 {
        out.par_iter_mut()
            .zip(chunks.par_iter())
            .for_each(|(dst, &c)| *dst = u16::from_le_bytes(c));
    } else {
        for (dst, &c) in out.iter_mut().zip(chunks.iter()) {
            *dst = u16::from_le_bytes(c);
        }
    }
    out
}

fn bytes_to_f32_vec(raw: &[u8]) -> Vec<f32> {
    let (chunks, _) = raw.as_chunks::<4>();
    let mut out = vec![0.0f32; chunks.len()];
    if chunks.len() >= 65_536 {
        out.par_iter_mut()
            .zip(chunks.par_iter())
            .for_each(|(dst, &c)| *dst = f32::from_le_bytes(c));
    } else {
        for (dst, &c) in out.iter_mut().zip(chunks.iter()) {
            *dst = f32::from_le_bytes(c);
        }
    }
    out
}

fn bytes_to_i8_vec(raw: &[u8]) -> Vec<i8> {
    let mut out = vec![0i8; raw.len()];
    if raw.len() >= 131_072 {
        out.par_iter_mut()
            .zip(raw.par_iter())
            .for_each(|(dst, &b)| *dst = b.cast_signed());
    } else {
        for (dst, &b) in out.iter_mut().zip(raw.iter()) {
            *dst = b.cast_signed();
        }
    }
    out
}

fn decode_linear_from_bltq(
    encoding: BltqEncoding,
    primary: &[u8],
    scales_raw: &[u8],
    in_dim: usize,
    out_dim: usize,
) -> Result<WeightMatrix, BltwError> {
    let storage = match encoding {
        BltqEncoding::Q8_0G64 => WeightStorage::Q8_0 {
            quants: bytes_to_i8_vec(primary),
            scales: bytes_to_f32_vec(scales_raw),
        },
        BltqEncoding::Q4_0G32 => WeightStorage::Q4_0 {
            packed: primary.to_vec(),
            scales: bytes_to_u16_vec(scales_raw),
        },
        BltqEncoding::Bf16T => WeightStorage::Bf16(bytes_to_u16_vec(primary)),
        BltqEncoding::F32T => WeightStorage::F32(bytes_to_f32_vec(primary)),
        other => {
            return Err(BltwError::UnsupportedDtype(format!(
                "unexpected linear encoding {other:?}"
            )));
        }
    };
    Ok(WeightMatrix::new(in_dim, out_dim, storage))
}

impl WeightReader for BltqFile {
    fn storage_mode(&self) -> &str {
        &self.header.storage_mode
    }

    fn read_f32(&mut self, key: &str, expected_shape: &[usize]) -> Result<Vec<f32>, BltwError> {
        let meta = self.meta(key)?.clone();
        if meta.shape != expected_shape {
            return Err(BltwError::ShapeMismatch {
                key: key.to_string(),
                expected: expected_shape.to_vec(),
                actual: meta.shape,
            });
        }
        let raw = self.read_region(meta.rel_offset, meta.nbytes)?;
        match meta.encoding {
            BltqEncoding::F32 => Ok(bytes_to_f32_vec(raw)),
            BltqEncoding::Bf16 => Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
                .collect()),
            other => Err(BltwError::UnsupportedDtype(format!(
                "expected f32/bf16 for '{key}', got {other:?}"
            ))),
        }
    }

    fn read_stacked_f32(
        &mut self,
        key: &str,
        num_layers: usize,
        per_layer_shape: &[usize],
    ) -> Result<Vec<Vec<f32>>, BltwError> {
        let mut expected = Vec::with_capacity(1 + per_layer_shape.len());
        expected.push(num_layers);
        expected.extend_from_slice(per_layer_shape);
        let flat = self.read_f32(key, &expected)?;
        let stride: usize = per_layer_shape.iter().copied().product();
        Ok(flat.chunks_exact(stride).map(<[f32]>::to_vec).collect())
    }

    fn read_embedding(
        &mut self,
        key: &str,
        rows: usize,
        dim: usize,
    ) -> Result<EmbeddingTable, BltwError> {
        let meta = self.meta(key)?.clone();
        let expected = [rows, dim];
        if meta.shape != expected {
            return Err(BltwError::ShapeMismatch {
                key: key.to_string(),
                expected: expected.to_vec(),
                actual: meta.shape,
            });
        }
        let raw = self.read_region(meta.rel_offset, meta.nbytes)?;
        let storage = match meta.encoding {
            BltqEncoding::Bf16 => WeightStorage::Bf16(bytes_to_u16_vec(raw)),
            BltqEncoding::F32 => WeightStorage::F32(bytes_to_f32_vec(raw)),
            other => {
                return Err(BltwError::UnsupportedDtype(format!(
                    "unexpected embedding encoding {other:?}"
                )));
            }
        };
        Ok(EmbeddingTable::new(rows, dim, storage))
    }

    fn read_linear(
        &mut self,
        key: &str,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<WeightMatrix, BltwError> {
        let meta = self.meta(key)?.clone();
        let expected = [in_dim, out_dim];
        if meta.shape != expected {
            return Err(BltwError::ShapeMismatch {
                key: key.to_string(),
                expected: expected.to_vec(),
                actual: meta.shape,
            });
        }
        if meta.scales_nbytes > 0 {
            let (p, s) = self.read_two_regions(
                meta.rel_offset,
                meta.nbytes,
                meta.scales_rel_offset,
                meta.scales_nbytes,
            )?;
            decode_linear_from_bltq(meta.encoding, &p, &s, in_dim, out_dim)
        } else {
            let p = self.read_region(meta.rel_offset, meta.nbytes)?.to_vec();
            decode_linear_from_bltq(meta.encoding, &p, &[], in_dim, out_dim)
        }
    }

    fn read_stacked_linear(
        &mut self,
        key: &str,
        num_layers: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<Vec<WeightMatrix>, BltwError> {
        let meta = self.meta(key)?.clone();
        let expected = [num_layers, in_dim, out_dim];
        if meta.shape != expected {
            return Err(BltwError::ShapeMismatch {
                key: key.to_string(),
                expected: expected.to_vec(),
                actual: meta.shape,
            });
        }
        let (primary, scales_raw) = if meta.scales_nbytes > 0 {
            self.read_two_regions(
                meta.rel_offset,
                meta.nbytes,
                meta.scales_rel_offset,
                meta.scales_nbytes,
            )?
        } else {
            (
                self.read_region(meta.rel_offset, meta.nbytes)?.to_vec(),
                Vec::new(),
            )
        };
        let p_per_layer = primary.len() / num_layers;
        let s_per_layer = scales_raw.len() / num_layers;
        let enc = meta.encoding;

        let mats: Result<Vec<WeightMatrix>, BltwError> = (0..num_layers)
            .into_par_iter()
            .map(|l| {
                let p_slice = &primary[l * p_per_layer..(l + 1) * p_per_layer];
                let s_slice = if s_per_layer > 0 {
                    &scales_raw[l * s_per_layer..(l + 1) * s_per_layer]
                } else {
                    &[]
                };
                decode_linear_from_bltq(enc, p_slice, s_slice, in_dim, out_dim)
            })
            .collect();
        mats
    }

    fn shrink_staging(&mut self) {
        self.staging = Vec::new();
    }
}

fn weight_matrix_to_f32_rows(mat: &WeightMatrix) -> Vec<f32> {
    match &mat.storage {
        WeightStorage::Bf16(v) => v.iter().map(|&b| bf16_to_f32(b)).collect(),
        WeightStorage::F32(v) => v.clone(),
        WeightStorage::Q8_0 { quants, scales } => {
            dequantize_rows_q8_0(quants, scales, mat.in_dim, mat.out_dim)
        }
        WeightStorage::Q4_0 { packed, scales } => {
            dequantize_rows_q4_0(packed, scales, mat.in_dim, mat.out_dim)
        }
    }
}

fn encode_linear_matrix(mat: &WeightMatrix, enc: BltqEncoding) -> (Vec<u8>, Vec<u8>) {
    match enc {
        BltqEncoding::Q8_0G64 => {
            let f32_rows = weight_matrix_to_f32_rows(mat);
            let (quants, scales) = quantize_rows_q8_0(&f32_rows, mat.in_dim, mat.out_dim);
            let q_bytes: Vec<u8> = quants.into_iter().map(|v| v as u8).collect();
            let mut s_bytes = Vec::with_capacity(scales.len() * 4);
            for s in scales {
                s_bytes.extend_from_slice(&s.to_le_bytes());
            }
            (q_bytes, s_bytes)
        }
        BltqEncoding::Q4_0G32 => {
            let f32_rows = weight_matrix_to_f32_rows(mat);
            let (packed, scales) = quantize_rows_q4_0(&f32_rows, mat.in_dim, mat.out_dim);
            let mut s_bytes = Vec::with_capacity(scales.len() * 2);
            for s in scales {
                s_bytes.extend_from_slice(&s.to_le_bytes());
            }
            (packed, s_bytes)
        }
        BltqEncoding::Bf16T => {
            let mut out = Vec::with_capacity(mat.in_dim * mat.out_dim * 2);
            match &mat.storage {
                WeightStorage::Bf16(v) => {
                    for &b in v {
                        out.extend_from_slice(&b.to_le_bytes());
                    }
                }
                WeightStorage::F32(v) => {
                    for &f in v {
                        out.extend_from_slice(&f32_to_bf16_bits(f).to_le_bytes());
                    }
                }
                _ => unreachable!("source .bltw only has bf16/f32"),
            }
            (out, Vec::new())
        }
        BltqEncoding::F32T => {
            let f32_rows = weight_matrix_to_f32_rows(mat);
            let mut out = Vec::with_capacity(f32_rows.len() * 4);
            for f in f32_rows {
                out.extend_from_slice(&f.to_le_bytes());
            }
            (out, Vec::new())
        }
        _ => unreachable!("linear matrix cannot use non-linear encoding"),
    }
}

/// Build a `.bltq` v1 cache file from an existing `.bltw` archive without modifying the source `.bltw`.
#[allow(clippy::too_many_lines)]
pub fn build_bltq_from_bltw(
    bltw_path: &Path,
    bltq_path: &Path,
    mode: QuantMode,
) -> Result<(), BltwError> {
    struct EncodedTensor {
        meta: BltqTensorMeta,
        primary: Vec<u8>,
        scales: Vec<u8>,
    }

    assert_ne!(mode, QuantMode::Bf16, "cannot build .bltq for Bf16 mode");
    let (source_size, source_fingerprint) = bltw_source_fingerprint(bltw_path)?;
    let mut src = BltwFile::open(bltw_path)?;
    let keys: Vec<String> = src.keys().to_vec();

    let mut encoded: Vec<EncodedTensor> = Vec::with_capacity(keys.len());
    let mut cur_rel_offset = 0u64;

    for key in &keys {
        let meta = src.meta(key)?.clone();
        let enc = decide_tensor_encoding(key, &meta.shape, meta.dtype, mode);
        let (primary, scales) = match enc {
            BltqEncoding::F32 => {
                let vals = src.read_f32(key, &meta.shape)?;
                let mut bytes = Vec::with_capacity(vals.len() * 4);
                for v in vals {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                (bytes, Vec::new())
            }
            BltqEncoding::Bf16 => {
                let emb = src.read_embedding(key, meta.shape[0], meta.shape[1])?;
                let mut bytes = Vec::with_capacity(emb.rows * emb.dim * 2);
                if let WeightStorage::Bf16(v) = emb.storage {
                    for b in v {
                        bytes.extend_from_slice(&b.to_le_bytes());
                    }
                }
                (bytes, Vec::new())
            }
            BltqEncoding::Bf16T
            | BltqEncoding::F32T
            | BltqEncoding::Q8_0G64
            | BltqEncoding::Q4_0G32 => {
                if meta.shape.len() == 2 {
                    let mat = src.read_linear(key, meta.shape[0], meta.shape[1])?;
                    encode_linear_matrix(&mat, enc)
                } else {
                    let nl = meta.shape[0];
                    let in_d = meta.shape[1];
                    let out_d = meta.shape[2];
                    let mats = src.read_stacked_linear(key, nl, in_d, out_d)?;
                    let layer_pairs: Vec<(Vec<u8>, Vec<u8>)> = mats
                        .par_iter()
                        .map(|m| encode_linear_matrix(m, enc))
                        .collect();
                    let total_p: usize = layer_pairs.iter().map(|(p, _)| p.len()).sum();
                    let total_s: usize = layer_pairs.iter().map(|(_, s)| s.len()).sum();
                    let mut p_all = Vec::with_capacity(total_p);
                    let mut s_all = Vec::with_capacity(total_s);
                    for (p, s) in layer_pairs {
                        p_all.extend_from_slice(&p);
                        s_all.extend_from_slice(&s);
                    }
                    (p_all, s_all)
                }
            }
        };

        let rel_offset = align_up(cur_rel_offset, BLTQ_ALIGN);
        let nbytes = primary.len();
        cur_rel_offset = rel_offset + (nbytes as u64);

        let (scales_rel_offset, scales_nbytes) = if scales.is_empty() {
            (0u64, 0usize)
        } else {
            let s_off = align_up(cur_rel_offset, BLTQ_ALIGN);
            let s_len = scales.len();
            cur_rel_offset = s_off + (s_len as u64);
            (s_off, s_len)
        };

        encoded.push(EncodedTensor {
            meta: BltqTensorMeta {
                key: key.clone(),
                encoding: enc,
                shape: meta.shape,
                rel_offset,
                nbytes,
                scales_rel_offset,
                scales_nbytes,
            },
            primary,
            scales,
        });
    }

    let header = BltqHeader {
        format_version: BLTQ_FORMAT_VERSION,
        quant_mode: mode.as_str().to_string(),
        storage_mode: src.storage_mode().to_string(),
        source_filename: bltw_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown.bltw")
            .to_string(),
        source_size,
        source_fingerprint,
        tensors: encoded.iter().map(|e| e.meta.clone()).collect(),
    };
    let header_bytes =
        serde_json::to_vec(&header).map_err(|e| BltwError::InvalidHeader(e.to_string()))?;
    let data_start = align_up(16 + header_bytes.len() as u64, BLTQ_ALIGN);

    if let Some(parent) = bltq_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = bltq_path.with_extension(format!("bltq.tmp.{}", std::process::id()));
    {
        let f = File::create(&tmp_path)?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, f);
        w.write_all(BLTQ_MAGIC)?;
        w.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
        w.write_all(&header_bytes)?;
        let header_pad = (data_start - 16 - header_bytes.len() as u64) as usize;
        if header_pad > 0 {
            w.write_all(&vec![0u8; header_pad])?;
        }

        let mut written = 0u64;
        let zeros = [0u8; 64];
        for item in &encoded {
            let pad = (item.meta.rel_offset - written) as usize;
            if pad > 0 {
                w.write_all(&zeros[..pad])?;
                written += pad as u64;
            }
            w.write_all(&item.primary)?;
            written += item.primary.len() as u64;
            if !item.scales.is_empty() {
                let spad = (item.meta.scales_rel_offset - written) as usize;
                if spad > 0 {
                    w.write_all(&zeros[..spad])?;
                    written += spad as u64;
                }
                w.write_all(&item.scales)?;
                written += item.scales.len() as u64;
            }
        }
        w.flush()?;
    }

    if bltq_path.exists() {
        let _ = fs::remove_file(bltq_path);
    }
    fs::rename(&tmp_path, bltq_path)?;
    Ok(())
}

/// Ensure a valid, source-verified `.bltq` cache exists for `bltw_path` and `mode`, building it if absent or stale.
pub fn ensure_bltq_cache(bltw_path: &Path, mode: QuantMode) -> Result<(PathBuf, bool), BltwError> {
    let bltq_path = default_bltq_path(bltw_path, mode);
    if bltq_path.is_file()
        && let Ok(existing) = BltqFile::open(&bltq_path)
        && existing.matches_source(bltw_path, mode).unwrap_or(false)
    {
        return Ok((bltq_path, true));
    }
    build_bltq_from_bltw(bltw_path, &bltq_path, mode)?;
    Ok((bltq_path, false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blt::SimpleRng;
    use crate::bltw::BLTW_MAGIC;
    use crate::ops::{gemm, gemv};

    #[test]
    fn q8_0_roundtrip_and_gemv_gemm_accuracy() {
        let in_dim = 192;
        let out_dim = 45; // exercises 8-row, 4-row, and 1-row tails + partial GEMM nr=13
        let seq_len = 11;

        let mut rng = SimpleRng::new(12345);
        let mut w_f32: Vec<f32> = (0..out_dim * in_dim)
            .map(|_| (rng.next_f64() as f32 - 0.5) * 0.8)
            .collect();
        // Explicitly test exact zero preservation in a group
        w_f32[..Q8_GROUP_SIZE].fill(0.0);

        let (quants, scales) = quantize_rows_q8_0(&w_f32, in_dim, out_dim);
        let deq = dequantize_rows_q8_0(&quants, &scales, in_dim, out_dim);
        for &v in &deq[..Q8_GROUP_SIZE] {
            assert_eq!(v, 0.0, "all-zero group must stay exact zero");
        }
        let max_w_err = w_f32
            .iter()
            .zip(&deq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_w_err < 0.005,
            "Q8_0 max weight error too high: {max_w_err}"
        );

        let mat_f32 = WeightMatrix::new(in_dim, out_dim, WeightStorage::F32(w_f32));
        let mat_q8 = WeightMatrix::new(in_dim, out_dim, WeightStorage::Q8_0 { quants, scales });

        let x: Vec<f32> = (0..seq_len * in_dim)
            .map(|_| (rng.next_f64() as f32 - 0.5) * 2.0)
            .collect();
        let mut ref_out = vec![0.0f32; seq_len * out_dim];
        let mut q8_gemm_out = vec![0.0f32; seq_len * out_dim];
        gemm(&x, seq_len, &mat_f32, &mut ref_out);
        gemm(&x, seq_len, &mat_q8, &mut q8_gemm_out);

        let mut max_gemm_vs_gemv = 0.0f32;
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for t in 0..seq_len {
            let mut v_out = vec![0.0f32; out_dim];
            gemv(&x[t * in_dim..(t + 1) * in_dim], &mat_q8, &mut v_out);
            for o in 0..out_dim {
                let g = q8_gemm_out[t * out_dim + o];
                let r = ref_out[t * out_dim + o];
                max_gemm_vs_gemv = max_gemm_vs_gemv.max((g - v_out[o]).abs());
                let diff = f64::from(g - r);
                num += diff * diff;
                den += f64::from(r) * f64::from(r);
            }
        }
        let rel_rmse = (num / den.max(1e-12)).sqrt();
        assert!(
            max_gemm_vs_gemv < 1e-5,
            "Q8_0 gemm vs gemv mismatch: {max_gemm_vs_gemv}"
        );
        assert!(rel_rmse < 0.006, "Q8_0 rel_rmse={rel_rmse} >= 0.6%");
    }

    #[test]
    fn q4_0_roundtrip_and_gemv_gemm_accuracy() {
        let in_dim = 160;
        let out_dim = 45;
        let seq_len = 11;

        let mut rng = SimpleRng::new(67890);
        let mut w_f32: Vec<f32> = (0..out_dim * in_dim)
            .map(|_| (rng.next_f64() as f32 - 0.5) * 0.8)
            .collect();
        w_f32[..Q4_GROUP_SIZE].fill(0.0);

        let (packed, scales) = quantize_rows_q4_0(&w_f32, in_dim, out_dim);
        let deq = dequantize_rows_q4_0(&packed, &scales, in_dim, out_dim);
        for &v in &deq[..Q4_GROUP_SIZE] {
            assert_eq!(v, 0.0, "Q4_0 all-zero group must stay exact zero");
        }
        let max_w_err = w_f32
            .iter()
            .zip(&deq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_w_err < 0.05,
            "Q4_0 max weight error too high: {max_w_err}"
        );

        let mat_f32 = WeightMatrix::new(in_dim, out_dim, WeightStorage::F32(w_f32));
        let mat_q4 = WeightMatrix::new(in_dim, out_dim, WeightStorage::Q4_0 { packed, scales });

        let x: Vec<f32> = (0..seq_len * in_dim)
            .map(|_| (rng.next_f64() as f32 - 0.5) * 2.0)
            .collect();
        let mut ref_out = vec![0.0f32; seq_len * out_dim];
        let mut q4_gemm_out = vec![0.0f32; seq_len * out_dim];
        gemm(&x, seq_len, &mat_f32, &mut ref_out);
        gemm(&x, seq_len, &mat_q4, &mut q4_gemm_out);

        let mut max_gemm_vs_gemv = 0.0f32;
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for t in 0..seq_len {
            let mut v_out = vec![0.0f32; out_dim];
            gemv(&x[t * in_dim..(t + 1) * in_dim], &mat_q4, &mut v_out);
            for o in 0..out_dim {
                let g = q4_gemm_out[t * out_dim + o];
                let r = ref_out[t * out_dim + o];
                max_gemm_vs_gemv = max_gemm_vs_gemv.max((g - v_out[o]).abs());
                let diff = f64::from(g - r);
                num += diff * diff;
                den += f64::from(r) * f64::from(r);
            }
        }
        let rel_rmse = (num / den.max(1e-12)).sqrt();
        assert!(
            max_gemm_vs_gemv < 1e-5,
            "Q4_0 gemm vs gemv mismatch: {max_gemm_vs_gemv}"
        );
        assert!(rel_rmse < 0.09, "Q4_0 rel_rmse={rel_rmse} >= 9%");
    }

    #[test]
    fn hybrid_policy_protects_lm_head_and_small_gates() {
        assert_eq!(
            decide_tensor_encoding(
                "local_decoder.mtp_head.lm_head.kernel",
                &[512, 256],
                TensorDtype::BFloat16,
                QuantMode::Q4
            ),
            BltqEncoding::Bf16T
        );
        assert_eq!(
            decide_tensor_encoding(
                "global_trunk.scan_layers.loom_mha.read_q.W_rg.kernel",
                &[23, 1280, 16],
                TensorDtype::BFloat16,
                QuantMode::Q4
            ),
            BltqEncoding::Q8_0G64
        );
        assert_eq!(
            decide_tensor_encoding(
                "global_trunk.scan_layers.ffn_x.gate_proj.kernel",
                &[23, 1280, 2496],
                TensorDtype::BFloat16,
                QuantMode::Q4
            ),
            BltqEncoding::Q4_0G32
        );
        assert_eq!(
            decide_tensor_encoding(
                "global_trunk.scan_layers.ffn_x.gate_proj.kernel",
                &[23, 1280, 2496],
                TensorDtype::BFloat16,
                QuantMode::Q8
            ),
            BltqEncoding::Q8_0G64
        );
    }

    fn write_synthetic_bltw(path: &Path, scale_val: f32) {
        let in_dim = 64usize;
        let out_dim = 64usize;
        let mut k_bytes = Vec::with_capacity(in_dim * out_dim * 2);
        for i in 0..in_dim {
            for o in 0..out_dim {
                let v = (((i * 11 + o * 7) % 53) as f32 - 26.0) * 0.02 * scale_val;
                k_bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
        }
        let mut lm_bytes = Vec::with_capacity(in_dim * 16 * 2);
        for i in 0..in_dim * 16 {
            let v = ((i % 19) as f32 - 9.0) * 0.05;
            lm_bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        let mut norm_bytes = Vec::with_capacity(in_dim * 4);
        for _ in 0..in_dim {
            norm_bytes.extend_from_slice(&1.0f32.to_le_bytes());
        }

        let off_lm = align_up(k_bytes.len() as u64, 64);
        let off_norm = align_up(off_lm + lm_bytes.len() as u64, 64);
        let header = serde_json::json!({
            "format_version": 1,
            "storage_mode": "bf16",
            "tensors": [
                {"key": "scan_layers.q_proj.kernel", "dtype": "bfloat16", "shape": [1, in_dim, out_dim], "rel_offset": 0, "nbytes": k_bytes.len()},
                {"key": "lm_head.kernel", "dtype": "bfloat16", "shape": [in_dim, 16], "rel_offset": off_lm, "nbytes": lm_bytes.len()},
                {"key": "norm.scale", "dtype": "float32", "shape": [in_dim], "rel_offset": off_norm, "nbytes": norm_bytes.len()}
            ]
        });
        let hb = serde_json::to_vec(&header).unwrap();
        let data_start = align_up(16 + hb.len() as u64, 64);
        let mut f = File::create(path).unwrap();
        f.write_all(BLTW_MAGIC).unwrap();
        f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hb).unwrap();
        f.write_all(&vec![0u8; (data_start - 16 - hb.len() as u64) as usize])
            .unwrap();
        f.write_all(&k_bytes).unwrap();
        f.write_all(&vec![0u8; (off_lm as usize) - k_bytes.len()])
            .unwrap();
        f.write_all(&lm_bytes).unwrap();
        f.write_all(&vec![
            0u8;
            (off_norm as usize)
                - (off_lm as usize)
                - lm_bytes.len()
        ])
        .unwrap();
        f.write_all(&norm_bytes).unwrap();
    }

    #[test]
    fn bltq_cache_build_hit_and_stale_rebuild_preserves_source() {
        let dir = std::env::temp_dir().join(format!("blt_infer_test_bltq_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let bltw_path = dir.join("sample_bf16.bltw");
        write_synthetic_bltw(&bltw_path, 1.0);
        let orig_bltw_bytes = fs::read(&bltw_path).unwrap();

        for mode in [QuantMode::Q8, QuantMode::Q4] {
            let (bltq_path, hit1) = ensure_bltq_cache(&bltw_path, mode).unwrap();
            assert!(!hit1, "first build must be a cache miss");
            assert!(bltq_path.is_file());
            assert_eq!(
                fs::read(&bltw_path).unwrap(),
                orig_bltw_bytes,
                "source .bltw must remain completely untouched"
            );

            let (bltq_path2, hit2) = ensure_bltq_cache(&bltw_path, mode).unwrap();
            assert!(hit2, "second open must be a cache hit");
            assert_eq!(bltq_path, bltq_path2);

            let mut reader = BltqFile::open(&bltq_path).unwrap();
            assert_eq!(reader.storage_mode(), "bf16");
            assert_eq!(reader.quant_mode(), mode.as_str());
            let q_mats = reader
                .read_stacked_linear("scan_layers.q_proj.kernel", 1, 64, 64)
                .unwrap();
            assert_eq!(q_mats.len(), 1);
            match mode {
                QuantMode::Q8 => assert!(matches!(q_mats[0].storage, WeightStorage::Q8_0 { .. })),
                QuantMode::Q4 => assert!(matches!(q_mats[0].storage, WeightStorage::Q4_0 { .. })),
                QuantMode::Bf16 => unreachable!(),
            }
            let lm = reader.read_linear("lm_head.kernel", 64, 16).unwrap();
            assert!(
                matches!(lm.storage, WeightStorage::Bf16(_)),
                "lm_head must remain bf16"
            );
            let norm = reader.read_f32("norm.scale", &[64]).unwrap();
            assert_eq!(norm, vec![1.0f32; 64]);
        }

        // Modify source .bltw -> cache must detect fingerprint change and rebuild!
        write_synthetic_bltw(&bltw_path, 2.0);
        let (_, hit_after_mod) = ensure_bltq_cache(&bltw_path, QuantMode::Q8).unwrap();
        assert!(!hit_after_mod, "modified .bltw must invalidate stale .bltq");

        let _ = fs::remove_dir_all(&dir);
    }
}
