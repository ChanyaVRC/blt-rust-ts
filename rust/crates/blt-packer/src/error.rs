use std::fmt;
use std::io;

/// Error type for source collection, static packing, and `.bltshard` binary I/O.
#[derive(Debug)]
pub enum PackerError {
    /// Invalid configuration parameter (e.g., `max_patch_len == 0` or `l_patches > u16::MAX`).
    InvalidConfig(String),
    /// Provided external entropy slice is shorter than the input byte sequence.
    EntropyLengthMismatch { expected: usize, actual: usize },
    /// Malformed or incompatible `.bltshard` header or payload.
    InvalidShard(String),
    /// Underlying filesystem or stream I/O error.
    Io(io::Error),
}

impl fmt::Display for PackerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid packer config: {msg}"),
            Self::EntropyLengthMismatch { expected, actual } => {
                write!(
                    f,
                    "entropy length mismatch: expected at least {expected} values, got {actual}"
                )
            }
            Self::InvalidShard(msg) => write!(f, "invalid .bltshard data: {msg}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
        }
    }
}

impl std::error::Error for PackerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for PackerError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}
