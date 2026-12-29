//! 64-byte-aligned uncompressed `.bltw` v1 weight archive reader (safe Rust, zero `unsafe`).

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use rayon::prelude::*;
use serde::Deserialize;

use crate::ops::{EmbeddingTable, WeightMatrix, WeightStorage};

/// Magic prefix for `.bltw` v1 weight archives (`b"BLTW0001"`).
pub const BLTW_MAGIC: &[u8; 8] = b"BLTW0001";
/// Supported `.bltw` format version.
pub const BLTW_FORMAT_VERSION: u32 = 1;
const BLTW_ALIGN: u64 = 64;

/// Supported tensor element storage types in `.bltw` files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorDtype {
    BFloat16,
    Float16,
    Float32,
}

impl TensorDtype {
    fn parse(name: &str) -> Result<Self, BltwError> {
        match name {
            "bfloat16" => Ok(Self::BFloat16),
            "float16" => Ok(Self::Float16),
            "float32" => Ok(Self::Float32),
            other => Err(BltwError::UnsupportedDtype(other.to_string())),
        }
    }

    #[inline]
    pub const fn itemsize(self) -> usize {
        match self {
            Self::BFloat16 | Self::Float16 => 2,
            Self::Float32 => 4,
        }
    }
}

/// Metadata for a single tensor entry inside a `.bltw` archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    pub key: String,
    pub dtype: TensorDtype,
    pub shape: Vec<usize>,
    pub abs_offset: u64,
    pub nbytes: usize,
}

impl TensorMeta {
    pub fn numel(&self) -> usize {
        self.shape.iter().copied().product()
    }
}

/// Errors encountered while reading or validating `.bltw` weight archives.
#[derive(Debug)]
pub enum BltwError {
    Io(std::io::Error),
    InvalidMagic,
    InvalidHeader(String),
    UnsupportedVersion(u32),
    UnsupportedDtype(String),
    MissingTensor(String),
    ShapeMismatch {
        key: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    TruncatedData {
        key: String,
    },
}

impl fmt::Display for BltwError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error reading .bltw: {err}"),
            Self::InvalidMagic => write!(f, "invalid .bltw magic header (expected BLTW0001)"),
            Self::InvalidHeader(msg) => write!(f, "invalid .bltw JSON header: {msg}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported .bltw version: {v}"),
            Self::UnsupportedDtype(d) => write!(f, "unsupported .bltw tensor dtype: {d}"),
            Self::MissingTensor(k) => write!(f, "missing required tensor in .bltw: {k}"),
            Self::ShapeMismatch {
                key,
                expected,
                actual,
            } => write!(
                f,
                "tensor shape mismatch for '{key}': expected {expected:?}, got {actual:?}"
            ),
            Self::TruncatedData { key } => {
                write!(f, "tensor data out of bounds in .bltw for '{key}'")
            }
        }
    }
}

impl std::error::Error for BltwError {}

impl From<std::io::Error> for BltwError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

#[derive(Deserialize)]
struct RawHeader {
    format_version: u32,
    storage_mode: Option<String>,
    tensors: Vec<RawTensorMeta>,
}

#[derive(Deserialize)]
struct RawTensorMeta {
    key: String,
    dtype: String,
    shape: Vec<usize>,
    rel_offset: u64,
    nbytes: usize,
}

#[inline]
const fn align_up(value: u64, align: u64) -> u64 {
    value.div_ceil(align) * align
}

/// Convert IEEE 754 binary16 bits to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16
        let mut e = -14i32;
        let mut m = frac;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        let f32_exp = ((e + 127) as u32) << 23;
        let f32_frac = (m & 0x03FF) << 13;
        f32::from_bits(sign | f32_exp | f32_frac)
    } else if exp == 31 {
        let f32_frac = frac << 13;
        f32::from_bits(sign | 0x7F80_0000 | f32_frac)
    } else {
        let f32_exp = (exp + 112) << 23;
        let f32_frac = frac << 13;
        f32::from_bits(sign | f32_exp | f32_frac)
    }
}

/// Opened `.bltw` v1 archive with parsed tensor table and streaming file handle.
pub struct BltwFile {
    file: File,
    file_len: u64,
    storage_mode: String,
    tensors: HashMap<String, TensorMeta>,
    ordered_keys: Vec<String>,
    staging: Vec<u8>,
}

impl fmt::Debug for BltwFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BltwFile")
            .field("file_len", &self.file_len)
            .field("storage_mode", &self.storage_mode)
            .field("num_tensors", &self.tensors.len())
            .finish_non_exhaustive()
    }
}

impl BltwFile {
    /// Open a `.bltw` archive and validate its header and tensor table.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, BltwError> {
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < 16 {
            return Err(BltwError::InvalidMagic);
        }

        let mut magic = [0u8; 8];
        file.read_exact(&mut magic)?;
        if &magic != BLTW_MAGIC {
            return Err(BltwError::InvalidMagic);
        }

        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len == 0 || 16u64.saturating_add(header_len) > file_len {
            return Err(BltwError::InvalidHeader(format!(
                "invalid header length {header_len} for file size {file_len}"
            )));
        }

        let mut header_bytes = vec![0u8; header_len as usize];
        file.read_exact(&mut header_bytes)?;
        let raw: RawHeader = serde_json::from_slice(&header_bytes)
            .map_err(|e| BltwError::InvalidHeader(e.to_string()))?;

        if raw.format_version != BLTW_FORMAT_VERSION {
            return Err(BltwError::UnsupportedVersion(raw.format_version));
        }

        let data_start = align_up(16 + header_len, BLTW_ALIGN);
        let mut tensors = HashMap::with_capacity(raw.tensors.len());
        let mut ordered_keys = Vec::with_capacity(raw.tensors.len());

        for item in raw.tensors {
            let dtype = TensorDtype::parse(&item.dtype)?;
            let numel = item
                .shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| {
                    BltwError::InvalidHeader(format!("shape overflow for '{}'", item.key))
                })?;
            let expected_bytes = numel.checked_mul(dtype.itemsize()).ok_or_else(|| {
                BltwError::InvalidHeader(format!("byte-size overflow for '{}'", item.key))
            })?;
            if item.nbytes != expected_bytes {
                return Err(BltwError::InvalidHeader(format!(
                    "nbytes mismatch for '{}': header={}, expected={}",
                    item.key, item.nbytes, expected_bytes
                )));
            }
            let abs_offset = data_start.checked_add(item.rel_offset).ok_or_else(|| {
                BltwError::TruncatedData {
                    key: item.key.clone(),
                }
            })?;
            if abs_offset.saturating_add(item.nbytes as u64) > file_len {
                return Err(BltwError::TruncatedData { key: item.key });
            }
            let meta = TensorMeta {
                key: item.key.clone(),
                dtype,
                shape: item.shape,
                abs_offset,
                nbytes: item.nbytes,
            };
            ordered_keys.push(item.key.clone());
            if tensors.insert(item.key.clone(), meta).is_some() {
                return Err(BltwError::InvalidHeader(format!(
                    "duplicate tensor key '{}'",
                    item.key
                )));
            }
        }

        Ok(Self {
            file,
            file_len,
            storage_mode: raw.storage_mode.unwrap_or_else(|| "unknown".to_string()),
            tensors,
            ordered_keys,
            staging: Vec::new(),
        })
    }

    pub fn storage_mode(&self) -> &str {
        &self.storage_mode
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn keys(&self) -> &[String] {
        &self.ordered_keys
    }

    pub fn meta(&self, key: &str) -> Result<&TensorMeta, BltwError> {
        self.tensors
            .get(key)
            .ok_or_else(|| BltwError::MissingTensor(key.to_string()))
    }

    pub fn contains(&self, key: &str) -> bool {
        self.tensors.contains_key(key)
    }

    fn read_raw_into_staging(&mut self, key: &str) -> Result<TensorMeta, BltwError> {
        let meta = self.meta(key)?.clone();
        self.staging.resize(meta.nbytes, 0);
        self.file.seek(SeekFrom::Start(meta.abs_offset))?;
        self.file.read_exact(&mut self.staging)?;
        Ok(meta)
    }

    /// Read a tensor of any rank as contiguous `Vec<f32>` (converting bf16/f16 if needed).
    pub fn read_f32(&mut self, key: &str, expected_shape: &[usize]) -> Result<Vec<f32>, BltwError> {
        let meta = self.read_raw_into_staging(key)?;
        if meta.shape != expected_shape {
            return Err(BltwError::ShapeMismatch {
                key: key.to_string(),
                expected: expected_shape.to_vec(),
                actual: meta.shape,
            });
        }
        Ok(decode_staging_to_f32(&self.staging, meta.dtype))
    }

    /// Read a stacked `[num_layers, ...]` tensor into `num_layers` separate `Vec<f32>` slices.
    pub fn read_stacked_f32(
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

    /// Read a 2D lookup table `[rows, dim]` keeping compact `bf16` or `f32` storage.
    pub fn read_embedding(
        &mut self,
        key: &str,
        rows: usize,
        dim: usize,
    ) -> Result<EmbeddingTable, BltwError> {
        let meta = self.read_raw_into_staging(key)?;
        let expected = [rows, dim];
        if meta.shape != expected {
            return Err(BltwError::ShapeMismatch {
                key: key.to_string(),
                expected: expected.to_vec(),
                actual: meta.shape,
            });
        }
        let storage = decode_staging_to_storage(&self.staging, meta.dtype);
        Ok(EmbeddingTable::new(rows, dim, storage))
    }

    /// Read a 2D linear kernel `[in_dim, out_dim]` and transpose to `[out_dim, in_dim]` for fast GEMV/GEMM.
    pub fn read_linear(
        &mut self,
        key: &str,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<WeightMatrix, BltwError> {
        let meta = self.read_raw_into_staging(key)?;
        let expected = [in_dim, out_dim];
        if meta.shape != expected {
            return Err(BltwError::ShapeMismatch {
                key: key.to_string(),
                expected: expected.to_vec(),
                actual: meta.shape,
            });
        }
        Ok(transpose_bytes_to_weight_matrix(
            &self.staging,
            meta.dtype,
            in_dim,
            out_dim,
        ))
    }

    /// Read a stacked 3D linear kernel `[num_layers, in_dim, out_dim]` into per-layer transposed `WeightMatrix`.
    pub fn read_stacked_linear(
        &mut self,
        key: &str,
        num_layers: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<Vec<WeightMatrix>, BltwError> {
        let meta = self.read_raw_into_staging(key)?;
        let expected = [num_layers, in_dim, out_dim];
        if meta.shape != expected {
            return Err(BltwError::ShapeMismatch {
                key: key.to_string(),
                expected: expected.to_vec(),
                actual: meta.shape,
            });
        }
        let layer_bytes = in_dim * out_dim * meta.dtype.itemsize();
        let dtype = meta.dtype;
        // Parallelize transposition across layers when multiple layers exist.
        let mats: Vec<WeightMatrix> = self
            .staging
            .par_chunks_exact(layer_bytes)
            .map(|slice| transpose_bytes_to_weight_matrix_seq(slice, dtype, in_dim, out_dim))
            .collect();
        Ok(mats)
    }

    /// Release the internal staging buffer once loading completes.
    pub fn shrink_staging(&mut self) {
        self.staging = Vec::new();
    }
}

impl crate::quant::WeightReader for BltwFile {
    fn storage_mode(&self) -> &str {
        Self::storage_mode(self)
    }

    fn read_f32(&mut self, key: &str, expected_shape: &[usize]) -> Result<Vec<f32>, BltwError> {
        Self::read_f32(self, key, expected_shape)
    }

    fn read_stacked_f32(
        &mut self,
        key: &str,
        num_layers: usize,
        per_layer_shape: &[usize],
    ) -> Result<Vec<Vec<f32>>, BltwError> {
        Self::read_stacked_f32(self, key, num_layers, per_layer_shape)
    }

    fn read_embedding(
        &mut self,
        key: &str,
        rows: usize,
        dim: usize,
    ) -> Result<EmbeddingTable, BltwError> {
        Self::read_embedding(self, key, rows, dim)
    }

    fn read_linear(
        &mut self,
        key: &str,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<WeightMatrix, BltwError> {
        Self::read_linear(self, key, in_dim, out_dim)
    }

    fn read_stacked_linear(
        &mut self,
        key: &str,
        num_layers: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<Vec<WeightMatrix>, BltwError> {
        Self::read_stacked_linear(self, key, num_layers, in_dim, out_dim)
    }

    fn shrink_staging(&mut self) {
        Self::shrink_staging(self);
    }
}

fn decode_staging_to_f32(raw: &[u8], dtype: TensorDtype) -> Vec<f32> {
    match dtype {
        TensorDtype::Float32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect(),
        TensorDtype::BFloat16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| crate::ops::bf16_to_f32(u16::from_le_bytes(c)))
            .collect(),
        TensorDtype::Float16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
            .collect(),
    }
}

fn decode_staging_to_storage(raw: &[u8], dtype: TensorDtype) -> WeightStorage {
    match dtype {
        TensorDtype::BFloat16 => {
            let n = raw.len() / 2;
            let mut out = vec![0u16; n];
            let (chunks, _) = raw.as_chunks::<2>();
            if n >= 65_536 {
                out.par_iter_mut()
                    .zip(chunks.par_iter())
                    .for_each(|(dst, &c)| *dst = u16::from_le_bytes(c));
            } else {
                for (dst, &c) in out.iter_mut().zip(chunks.iter()) {
                    *dst = u16::from_le_bytes(c);
                }
            }
            WeightStorage::Bf16(out)
        }
        TensorDtype::Float32 => {
            let n = raw.len() / 4;
            let mut out = vec![0.0f32; n];
            let (chunks, _) = raw.as_chunks::<4>();
            if n >= 65_536 {
                out.par_iter_mut()
                    .zip(chunks.par_iter())
                    .for_each(|(dst, &c)| *dst = f32::from_le_bytes(c));
            } else {
                for (dst, &c) in out.iter_mut().zip(chunks.iter()) {
                    *dst = f32::from_le_bytes(c);
                }
            }
            WeightStorage::F32(out)
        }
        TensorDtype::Float16 => WeightStorage::F32(decode_staging_to_f32(raw, dtype)),
    }
}

fn transpose_bytes_to_weight_matrix(
    raw: &[u8],
    dtype: TensorDtype,
    in_dim: usize,
    out_dim: usize,
) -> WeightMatrix {
    if in_dim * out_dim < 65_536 {
        return transpose_bytes_to_weight_matrix_seq(raw, dtype, in_dim, out_dim);
    }
    match dtype {
        TensorDtype::BFloat16 => {
            let mut dst = vec![0u16; out_dim * in_dim];
            dst.par_chunks_exact_mut(in_dim)
                .enumerate()
                .for_each(|(o, row)| {
                    for (i, slot) in row.iter_mut().enumerate() {
                        let off = (i * out_dim + o) * 2;
                        *slot = u16::from_le_bytes([raw[off], raw[off + 1]]);
                    }
                });
            WeightMatrix::new(in_dim, out_dim, WeightStorage::Bf16(dst))
        }
        TensorDtype::Float32 => {
            let mut dst = vec![0.0f32; out_dim * in_dim];
            dst.par_chunks_exact_mut(in_dim)
                .enumerate()
                .for_each(|(o, row)| {
                    for (i, slot) in row.iter_mut().enumerate() {
                        let off = (i * out_dim + o) * 4;
                        *slot = f32::from_le_bytes([
                            raw[off],
                            raw[off + 1],
                            raw[off + 2],
                            raw[off + 3],
                        ]);
                    }
                });
            WeightMatrix::new(in_dim, out_dim, WeightStorage::F32(dst))
        }
        TensorDtype::Float16 => {
            let mut dst = vec![0.0f32; out_dim * in_dim];
            dst.par_chunks_exact_mut(in_dim)
                .enumerate()
                .for_each(|(o, row)| {
                    for (i, slot) in row.iter_mut().enumerate() {
                        let off = (i * out_dim + o) * 2;
                        *slot = f16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
                    }
                });
            WeightMatrix::new(in_dim, out_dim, WeightStorage::F32(dst))
        }
    }
}

fn transpose_bytes_to_weight_matrix_seq(
    raw: &[u8],
    dtype: TensorDtype,
    in_dim: usize,
    out_dim: usize,
) -> WeightMatrix {
    // Cache-blocked 32x32 transpose from [in_dim, out_dim] -> [out_dim, in_dim].
    const BLK: usize = 32;
    match dtype {
        TensorDtype::BFloat16 => {
            let mut dst = vec![0u16; out_dim * in_dim];
            let mut i0 = 0;
            while i0 < in_dim {
                let i_end = (i0 + BLK).min(in_dim);
                let mut o0 = 0;
                while o0 < out_dim {
                    let o_end = (o0 + BLK).min(out_dim);
                    for i in i0..i_end {
                        let row_off = i * out_dim;
                        for o in o0..o_end {
                            let off = (row_off + o) * 2;
                            dst[o * in_dim + i] = u16::from_le_bytes([raw[off], raw[off + 1]]);
                        }
                    }
                    o0 += BLK;
                }
                i0 += BLK;
            }
            WeightMatrix::new(in_dim, out_dim, WeightStorage::Bf16(dst))
        }
        TensorDtype::Float32 => {
            let mut dst = vec![0.0f32; out_dim * in_dim];
            let mut i0 = 0;
            while i0 < in_dim {
                let i_end = (i0 + BLK).min(in_dim);
                let mut o0 = 0;
                while o0 < out_dim {
                    let o_end = (o0 + BLK).min(out_dim);
                    for i in i0..i_end {
                        let row_off = i * out_dim;
                        for o in o0..o_end {
                            let off = (row_off + o) * 4;
                            dst[o * in_dim + i] = f32::from_le_bytes([
                                raw[off],
                                raw[off + 1],
                                raw[off + 2],
                                raw[off + 3],
                            ]);
                        }
                    }
                    o0 += BLK;
                }
                i0 += BLK;
            }
            WeightMatrix::new(in_dim, out_dim, WeightStorage::F32(dst))
        }
        TensorDtype::Float16 => {
            let mut dst = vec![0.0f32; out_dim * in_dim];
            for i in 0..in_dim {
                for o in 0..out_dim {
                    let off = (i * out_dim + o) * 2;
                    dst[o * in_dim + i] = f16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
                }
            }
            WeightMatrix::new(in_dim, out_dim, WeightStorage::F32(dst))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn f16_conversion_handles_normal_zero_and_subnormal() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert!((f16_to_f32(0x3E00) - 1.5).abs() < 1e-6);
        assert!((f16_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-12);
    }

    #[test]
    fn bltw_roundtrip_reads_bf16_and_f32_and_transposes_linear() {
        let dir = std::env::temp_dir().join("blt_infer_test_bltw");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("sample.bltw");

        // Linear kernel [2, 3]: [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]] stored as bf16
        let k_vals = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut k_bytes = Vec::new();
        for v in k_vals {
            let bf16 = (v.to_bits() >> 16) as u16;
            k_bytes.extend_from_slice(&bf16.to_le_bytes());
        }
        // 1D f32 scale [3]: [0.5, 1.5, 2.5]
        let s_vals = [0.5f32, 1.5, 2.5];
        let mut s_bytes = Vec::new();
        for v in s_vals {
            s_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let rel_s = align_up(k_bytes.len() as u64, BLTW_ALIGN);
        let header = serde_json::json!({
            "format_version": 1,
            "storage_mode": "bf16",
            "tensors": [
                {"key": "proj.kernel", "dtype": "bfloat16", "shape": [2, 3], "rel_offset": 0, "nbytes": k_bytes.len()},
                {"key": "norm.scale", "dtype": "float32", "shape": [3], "rel_offset": rel_s, "nbytes": s_bytes.len()}
            ]
        });
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let data_start = align_up(16 + header_bytes.len() as u64, BLTW_ALIGN);

        {
            let mut f = File::create(&path).unwrap();
            f.write_all(BLTW_MAGIC).unwrap();
            f.write_all(&(header_bytes.len() as u64).to_le_bytes())
                .unwrap();
            f.write_all(&header_bytes).unwrap();
            let pad = (data_start - 16 - header_bytes.len() as u64) as usize;
            f.write_all(&vec![0u8; pad]).unwrap();
            f.write_all(&k_bytes).unwrap();
            let gap = (rel_s as usize) - k_bytes.len();
            f.write_all(&vec![0u8; gap]).unwrap();
            f.write_all(&s_bytes).unwrap();
        }

        let mut archive = BltwFile::open(&path).unwrap();
        assert_eq!(archive.len(), 2);
        assert_eq!(archive.storage_mode(), "bf16");
        let mat = archive.read_linear("proj.kernel", 2, 3).unwrap();
        let scale = archive.read_f32("norm.scale", &[3]).unwrap();
        assert_eq!(scale, s_vals);

        let x = [10.0f32, 100.0];
        let mut y = [0.0f32; 3];
        crate::ops::gemv(&x, &mat, &mut y);
        // [10*1 + 100*4, 10*2 + 100*5, 10*3 + 100*6] = [410, 520, 630]
        assert_eq!(y, [410.0, 520.0, 630.0]);

        let _ = std::fs::remove_file(&path);
    }
}
