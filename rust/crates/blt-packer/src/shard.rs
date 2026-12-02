use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use blt_bytes::{PAD_BYTE, is_control_byte};
use serde::{Deserialize, Serialize};

use crate::error::PackerError;
use crate::packer::{PackedSequence, PackerConfig, pack_sequence};

/// 8-byte magic signature identifying `.bltshard` version 1 files.
pub const SHARD_MAGIC: [u8; 8] = *b"BLTSH01\0";
/// Current `.bltshard` binary format version.
pub const SHARD_VERSION: u32 = 1;
/// Fixed little-endian header size in bytes.
pub const SHARD_HEADER_SIZE: usize = 32;

/// Fixed 32-byte little-endian header at the start of every `.bltshard` file.
///
/// Layout:
/// - `0..8`   : `magic` (`b"BLTSH01\0"`)
/// - `8..12`  : `version` (`u32`, `1`)
/// - `12..16` : `num_samples` (`u32`)
/// - `16..20` : `l_bytes` (`u32`)
/// - `20..24` : `l_patches` (`u32`)
/// - `24..28` : `max_patch_len` (`u32`)
/// - `28..32` : `flags` (`u32`, reserved = `0`)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardHeader {
    pub version: u32,
    pub num_samples: u32,
    pub l_bytes: u32,
    pub l_patches: u32,
    pub max_patch_len: u32,
    pub flags: u32,
}

impl ShardHeader {
    /// Encode header into its fixed 32-byte little-endian representation.
    pub fn to_bytes(&self) -> [u8; SHARD_HEADER_SIZE] {
        let mut buf = [0u8; SHARD_HEADER_SIZE];
        buf[0..8].copy_from_slice(&SHARD_MAGIC);
        buf[8..12].copy_from_slice(&self.version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.num_samples.to_le_bytes());
        buf[16..20].copy_from_slice(&self.l_bytes.to_le_bytes());
        buf[20..24].copy_from_slice(&self.l_patches.to_le_bytes());
        buf[24..28].copy_from_slice(&self.max_patch_len.to_le_bytes());
        buf[28..32].copy_from_slice(&self.flags.to_le_bytes());
        buf
    }

    /// Decode and validate a 32-byte little-endian header.
    pub fn from_bytes(buf: &[u8]) -> Result<Self, PackerError> {
        if buf.len() < SHARD_HEADER_SIZE {
            return Err(PackerError::InvalidShard(format!(
                "shard truncated: need at least {SHARD_HEADER_SIZE} bytes for header, got {}",
                buf.len()
            )));
        }
        if buf[0..8] != SHARD_MAGIC {
            return Err(PackerError::InvalidShard(format!(
                "invalid magic bytes: expected {:?}, got {:?}",
                SHARD_MAGIC,
                &buf[0..8]
            )));
        }
        let version = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        if version != SHARD_VERSION {
            return Err(PackerError::InvalidShard(format!(
                "unsupported shard version {version} (expected {SHARD_VERSION})"
            )));
        }
        let num_samples = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
        let l_bytes = u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]);
        let l_patches = u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]);
        let max_patch_len = u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]);
        let flags = u32::from_le_bytes([buf[28], buf[29], buf[30], buf[31]]);

        if l_bytes == 0 || l_patches == 0 || l_patches > u32::from(u16::MAX) {
            return Err(PackerError::InvalidShard(format!(
                "invalid tensor dimensions: l_bytes={l_bytes}, l_patches={l_patches}"
            )));
        }
        if max_patch_len == 0 || max_patch_len > 16 {
            return Err(PackerError::InvalidShard(format!(
                "invalid max_patch_len={max_patch_len} (must be in 1..=16)"
            )));
        }

        Ok(Self {
            version,
            num_samples,
            l_bytes,
            l_patches,
            max_patch_len,
            flags,
        })
    }

    /// Compute the exact expected total file size in bytes.
    pub fn expected_total_bytes(&self) -> Result<usize, PackerError> {
        let n = self.num_samples as usize;
        let lb = self.l_bytes as usize;
        let lp = self.l_patches as usize;
        let byte_ids_len = n
            .checked_mul(lb)
            .ok_or_else(|| PackerError::InvalidShard("byte_ids size overflow".to_string()))?;
        let patch_ids_len = byte_ids_len
            .checked_mul(2)
            .ok_or_else(|| PackerError::InvalidShard("patch_ids size overflow".to_string()))?;
        let patch_mask_len = n
            .checked_mul(lp)
            .ok_or_else(|| PackerError::InvalidShard("patch_mask size overflow".to_string()))?;
        SHARD_HEADER_SIZE
            .checked_add(byte_ids_len)
            .and_then(|v| v.checked_add(patch_ids_len))
            .and_then(|v| v.checked_add(patch_mask_len))
            .ok_or_else(|| PackerError::InvalidShard("total shard size overflow".to_string()))
    }
}

/// Contiguous flat `.bltshard` payload readable directly from Rust or Python (`np.memmap`/`np.frombuffer`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BltShard {
    pub header: ShardHeader,
    /// Flat row-major `[num_samples, l_bytes]` of `u8`.
    pub byte_ids: Vec<u8>,
    /// Flat row-major `[num_samples, l_bytes]` of `u16` (stored little-endian on disk).
    pub patch_ids: Vec<u16>,
    /// Flat row-major `[num_samples, l_patches]` of `u8` (`0` or `1`).
    pub patch_mask: Vec<u8>,
}

impl BltShard {
    /// Construct a [`BltShard`] from pre-packed sequences.
    pub fn from_packed(
        sequences: &[PackedSequence],
        cfg: &PackerConfig,
    ) -> Result<Self, PackerError> {
        cfg.validate()?;
        let num_samples = u32::try_from(sequences.len())
            .map_err(|_| PackerError::InvalidConfig("too many samples for u32".to_string()))?;
        let l_bytes = cfg.l_bytes;
        let l_patches = cfg.l_patches;

        let mut byte_ids = Vec::with_capacity(sequences.len() * l_bytes);
        let mut patch_ids = Vec::with_capacity(sequences.len() * l_bytes);
        let mut patch_mask = Vec::with_capacity(sequences.len() * l_patches);

        for seq in sequences {
            if seq.byte_ids.len() != l_bytes
                || seq.patch_ids.len() != l_bytes
                || seq.patch_mask.len() != l_patches
            {
                return Err(PackerError::InvalidConfig(
                    "packed sequence shape does not match PackerConfig".to_string(),
                ));
            }
            byte_ids.extend_from_slice(&seq.byte_ids);
            patch_ids.extend_from_slice(&seq.patch_ids);
            patch_mask.extend_from_slice(&seq.patch_mask);
        }

        let header = ShardHeader {
            version: SHARD_VERSION,
            num_samples,
            l_bytes: l_bytes as u32,
            l_patches: l_patches as u32,
            max_patch_len: cfg.max_patch_len as u32,
            flags: 0,
        };

        Ok(Self {
            header,
            byte_ids,
            patch_ids,
            patch_mask,
        })
    }

    /// Pack raw byte sequences directly into a [`BltShard`].
    pub fn pack_raw_sequences(
        raw_sequences: &[Vec<u8>],
        entropies: Option<&[Vec<f32>]>,
        cfg: &PackerConfig,
    ) -> Result<Self, PackerError> {
        cfg.validate()?;
        if let Some(ents) = entropies
            && ents.len() != raw_sequences.len()
        {
            return Err(PackerError::InvalidConfig(format!(
                "entropies batch length ({}) != sequences length ({})",
                ents.len(),
                raw_sequences.len()
            )));
        }

        let mut packed = Vec::with_capacity(raw_sequences.len());
        for (i, seq) in raw_sequences.iter().enumerate() {
            let ent = entropies.map(|all| all[i].as_slice());
            packed.push(pack_sequence(seq, ent, cfg)?);
        }
        Self::from_packed(&packed, cfg)
    }

    /// Serialize this shard into a contiguous little-endian byte buffer.
    pub fn to_bytes(&self) -> Result<Vec<u8>, PackerError> {
        let total = self.header.expected_total_bytes()?;
        let mut out = Vec::with_capacity(total);
        self.write_to(&mut out)?;
        Ok(out)
    }

    /// Write this shard directly to any [`Write`] sink.
    pub fn write_to<W: Write>(&self, writer: &mut W) -> Result<(), PackerError> {
        let n = self.header.num_samples as usize;
        let lb = self.header.l_bytes as usize;
        let lp = self.header.l_patches as usize;
        if self.byte_ids.len() != n * lb
            || self.patch_ids.len() != n * lb
            || self.patch_mask.len() != n * lp
        {
            return Err(PackerError::InvalidShard(
                "in-memory shard buffer lengths do not match header".to_string(),
            ));
        }

        writer.write_all(&self.header.to_bytes())?;
        writer.write_all(&self.byte_ids)?;
        // Write u16 patch_ids in little-endian chunks without unsafe code.
        let mut le_buf = [0u8; 4096];
        for chunk in self.patch_ids.chunks(2048) {
            for (i, &val) in chunk.iter().enumerate() {
                let bytes = val.to_le_bytes();
                le_buf[i * 2] = bytes[0];
                le_buf[i * 2 + 1] = bytes[1];
            }
            writer.write_all(&le_buf[..chunk.len() * 2])?;
        }
        writer.write_all(&self.patch_mask)?;
        Ok(())
    }

    /// Write this shard to a `.bltshard` file on disk, creating parent directories if needed.
    pub fn write_to_file(&self, path: &Path) -> Result<(), PackerError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        self.write_to(&mut writer)?;
        writer.flush()?;
        Ok(())
    }

    /// Deserialize a `.bltshard` from a byte slice.
    pub fn from_bytes(buf: &[u8]) -> Result<Self, PackerError> {
        let header = ShardHeader::from_bytes(buf)?;
        let expected = header.expected_total_bytes()?;
        if buf.len() != expected {
            return Err(PackerError::InvalidShard(format!(
                "shard size mismatch: expected {expected} bytes, got {}",
                buf.len()
            )));
        }

        let n = header.num_samples as usize;
        let lb = header.l_bytes as usize;
        let byte_ids_len = n * lb;
        let patch_ids_byte_len = byte_ids_len * 2;

        let byte_ids_start = SHARD_HEADER_SIZE;
        let patch_ids_start = byte_ids_start + byte_ids_len;
        let patch_mask_start = patch_ids_start + patch_ids_byte_len;

        let byte_ids = buf[byte_ids_start..patch_ids_start].to_vec();
        let mut patch_ids = Vec::with_capacity(byte_ids_len);
        let (pairs, _) = buf[patch_ids_start..patch_mask_start].as_chunks::<2>();
        for &pair in pairs {
            patch_ids.push(u16::from_le_bytes(pair));
        }
        let patch_mask = buf[patch_mask_start..expected].to_vec();

        Ok(Self {
            header,
            byte_ids,
            patch_ids,
            patch_mask,
        })
    }

    /// Read a `.bltshard` file from disk.
    pub fn read_from_file(path: &Path) -> Result<Self, PackerError> {
        let raw = fs::read(path)?;
        Self::from_bytes(&raw)
    }

    /// Inspect all packing invariants and aggregate statistics for this shard.
    pub fn inspect(&self) -> ShardInspection {
        let n = self.header.num_samples as usize;
        let lb = self.header.l_bytes as usize;
        let lp = self.header.l_patches as usize;
        let max_allowed = self.header.max_patch_len as usize;

        let mut total_valid_bytes = 0usize;
        let mut total_valid_patches = 0usize;
        let mut observed_max_patch_len = 0usize;
        let mut observed_min_patch_len = usize::MAX;
        let mut control_boundary_violations = 0usize;
        let mut max_patch_len_violations = 0usize;
        let mut mask_consistency_violations = 0usize;

        for s in 0..n {
            let b_slice = &self.byte_ids[s * lb..(s + 1) * lb];
            let p_slice = &self.patch_ids[s * lb..(s + 1) * lb];
            let m_slice = &self.patch_mask[s * lp..(s + 1) * lp];

            let mut patch_counts = vec![0usize; lp];
            let mut prev_patch: Option<u16> = None;
            let mut saw_pad = false;

            for t in 0..lb {
                let b = b_slice[t];
                if b == PAD_BYTE {
                    saw_pad = true;
                    continue;
                }
                if saw_pad {
                    // Non-pad byte after pad violates contiguous packing.
                    mask_consistency_violations += 1;
                }
                total_valid_bytes += 1;
                let pid = p_slice[t];
                if usize::from(pid) >= lp {
                    mask_consistency_violations += 1;
                    continue;
                }
                if let Some(prev) = prev_patch {
                    if pid < prev {
                        mask_consistency_violations += 1;
                    }
                    if is_control_byte(b) && pid == prev {
                        control_boundary_violations += 1;
                    }
                }
                patch_counts[usize::from(pid)] += 1;
                prev_patch = Some(pid);
            }

            for (pid, &count) in patch_counts.iter().enumerate() {
                let mask_val = m_slice[pid];
                if mask_val > 1 {
                    mask_consistency_violations += 1;
                }
                let expected_mask = u8::from(count > 0);
                if mask_val != expected_mask {
                    mask_consistency_violations += 1;
                }
                if count > 0 {
                    total_valid_patches += 1;
                    if count > observed_max_patch_len {
                        observed_max_patch_len = count;
                    }
                    if count < observed_min_patch_len {
                        observed_min_patch_len = count;
                    }
                    if count > max_allowed {
                        max_patch_len_violations += 1;
                    }
                }
            }
        }

        if total_valid_patches == 0 {
            observed_min_patch_len = 0;
        }
        let avg_patch_len = if total_valid_patches > 0 {
            (total_valid_bytes as f64) / (total_valid_patches as f64)
        } else {
            0.0
        };
        let valid = control_boundary_violations == 0
            && max_patch_len_violations == 0
            && mask_consistency_violations == 0;

        ShardInspection {
            header: self.header,
            total_valid_bytes,
            total_valid_patches,
            avg_patch_len,
            observed_min_patch_len,
            observed_max_patch_len,
            control_boundary_violations,
            max_patch_len_violations,
            mask_consistency_violations,
            valid,
        }
    }
}

/// Summary and invariant-check report produced by [`BltShard::inspect`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShardInspection {
    pub header: ShardHeader,
    pub total_valid_bytes: usize,
    pub total_valid_patches: usize,
    pub avg_patch_len: f64,
    pub observed_min_patch_len: usize,
    pub observed_max_patch_len: usize,
    pub control_boundary_violations: usize,
    pub max_patch_len_violations: usize,
    pub mask_consistency_violations: usize,
    pub valid: bool,
}
