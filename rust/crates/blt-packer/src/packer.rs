use blt_bytes::{PAD_BYTE, is_control_byte};

use crate::error::PackerError;

/// Configuration for XLA static-shape byte-to-patch pre-packing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PackerConfig {
    /// Fixed byte sequence length per sample (`L_bytes`).
    pub l_bytes: usize,
    /// Fixed maximum patch count per sample (`L_patches <= 65535`).
    pub l_patches: usize,
    /// Strict maximum bytes per patch (`1 <= max_patch_len <= 16`, default `16`).
    pub max_patch_len: usize,
    /// Absolute entropy split threshold (`tau`).
    pub entropy_threshold: f32,
    /// Monotonic entropy delta split threshold (`delta_tau`).
    pub delta_threshold: f32,
}

impl Default for PackerConfig {
    fn default() -> Self {
        Self {
            l_bytes: 16_384,
            l_patches: 3_072,
            max_patch_len: 16,
            entropy_threshold: 1.6,
            delta_threshold: 0.8,
        }
    }
}

impl PackerConfig {
    /// Validate invariants required by XLA static-shape packing and `u16` patch IDs.
    pub fn validate(&self) -> Result<(), PackerError> {
        if self.l_bytes == 0 {
            return Err(PackerError::InvalidConfig(
                "l_bytes must be positive".to_string(),
            ));
        }
        if self.l_patches == 0 || self.l_patches > usize::from(u16::MAX) {
            return Err(PackerError::InvalidConfig(format!(
                "l_patches must be in 1..={}, got {}",
                u16::MAX,
                self.l_patches
            )));
        }
        if self.max_patch_len == 0 || self.max_patch_len > 16 {
            return Err(PackerError::InvalidConfig(format!(
                "max_patch_len must be in 1..=16, got {}",
                self.max_patch_len
            )));
        }
        Ok(())
    }
}

/// Fixed-shape packed single sequence conforming to the BLT-RustTS XLA tensor contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedSequence {
    /// `[L_bytes]` byte values, padded with `PAD_BYTE` (`0xF7`).
    pub byte_ids: Vec<u8>,
    /// `[L_bytes]` patch index (`0..L_patches`) each byte belongs to.
    pub patch_ids: Vec<u16>,
    /// `[L_patches]` active patch indicator (`0` or `1`).
    pub patch_mask: Vec<u8>,
    /// Number of active (non-pad) bytes packed.
    pub num_valid_bytes: usize,
    /// Number of active patches packed.
    pub num_valid_patches: usize,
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

/// Deterministic Phase 0 bootstrap entropy surrogate based on whitespace/newline/punctuation transitions.
///
/// Exact numerical match with Python `blt_rust_ts.patcher.heuristic_byte_entropies`.
pub fn heuristic_byte_entropies(raw_bytes: &[u8]) -> Vec<f32> {
    let n = raw_bytes.len();
    let mut ent = vec![0.5f32; n];
    if n == 0 {
        return ent;
    }
    ent[0] = 0.0;
    for i in 1..n {
        let prev_b = raw_bytes[i - 1];
        let cur_b = raw_bytes[i];
        if cur_b == PAD_BYTE {
            ent[i] = 0.0;
        } else if is_delimiter(cur_b) && !is_delimiter(prev_b) {
            ent[i] = 2.0;
        } else if is_delimiter(prev_b) && !is_delimiter(cur_b) {
            ent[i] = 2.2;
        } else if cur_b == b'\n' {
            ent[i] = 2.5;
        }
    }
    ent
}

/// Pre-pack a byte sequence into fixed XLA-static shapes (`byte_ids`, `patch_ids`, `patch_mask`).
///
/// Enforces all 4 packing invariants:
/// 1. Every reserved control byte (`0xC0, 0xC1, 0xF5..=0xFF`) ALWAYS starts a new patch.
/// 2. No patch ever exceeds `cfg.max_patch_len` bytes (`<= 16`).
/// 3. Splits when `ent[t] > cfg.entropy_threshold` or `ent[t] - ent[t-1] > cfg.delta_threshold`.
///    When `entropies` is `None`, uses [`heuristic_byte_entropies`] as the Phase 0 fallback.
/// 4. Safely truncates when either `cfg.l_bytes` or `cfg.l_patches` is exhausted, padding
///    remaining byte slots with `PAD_BYTE` (`0xF7`).
pub fn pack_sequence(
    raw_bytes: &[u8],
    entropies: Option<&[f32]>,
    cfg: &PackerConfig,
) -> Result<PackedSequence, PackerError> {
    cfg.validate()?;

    let n_in = raw_bytes.len().min(cfg.l_bytes);
    let fallback_ent: Vec<f32>;
    let ent: &[f32] = if let Some(slice) = entropies {
        if slice.len() < n_in {
            return Err(PackerError::EntropyLengthMismatch {
                expected: n_in,
                actual: slice.len(),
            });
        }
        slice
    } else {
        fallback_ent = heuristic_byte_entropies(&raw_bytes[..n_in]);
        &fallback_ent
    };

    let mut byte_ids = vec![PAD_BYTE; cfg.l_bytes];
    let mut patch_ids = vec![0u16; cfg.l_bytes];
    let mut patch_mask = vec![0u8; cfg.l_patches];

    let mut cur_patch: Option<usize> = None;
    let mut cur_len = 0usize;
    let mut active_bytes = 0usize;

    for t in 0..n_in {
        let b = raw_bytes[t];
        if b == PAD_BYTE {
            break;
        }

        let start_new = match cur_patch {
            None => true,
            Some(_) => {
                if is_control_byte(b) || cur_len >= cfg.max_patch_len {
                    true
                } else {
                    let h_t = ent[t];
                    let h_prev = ent[t - 1];
                    h_t > cfg.entropy_threshold || (h_t - h_prev) > cfg.delta_threshold
                }
            }
        };

        if start_new {
            let next_patch = match cur_patch {
                None => 0,
                Some(p) => p + 1,
            };
            if next_patch >= cfg.l_patches {
                break;
            }
            cur_patch = Some(next_patch);
            cur_len = 0;
            patch_mask[next_patch] = 1;
        }

        let active_patch = cur_patch.unwrap_or(0);
        byte_ids[t] = b;
        patch_ids[t] = active_patch as u16;
        cur_len += 1;
        active_bytes = t + 1;
    }

    let num_valid_patches = cur_patch.map_or(0, |p| p + 1);
    Ok(PackedSequence {
        byte_ids,
        patch_ids,
        patch_mask,
        num_valid_bytes: active_bytes,
        num_valid_patches,
    })
}
