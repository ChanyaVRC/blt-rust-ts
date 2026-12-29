//! Pure safe-Rust CPU inference engine for BLT-RustTS (`ByteEntropyModel` + `BLTModel`).
//!
//! Loads 64-byte-aligned uncompressed `.bltw` archives directly without Python, JAX, or `unsafe`.

#![forbid(unsafe_code)]

pub mod bltw;
pub mod ops;

pub use bltw::{BltwError, BltwFile, TensorDtype, TensorMeta};
pub use ops::{EmbeddingTable, WeightMatrix, WeightStorage};
