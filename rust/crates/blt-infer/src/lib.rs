//! Pure safe-Rust CPU inference engine for BLT-RustTS (`ByteEntropyModel` + `BLTModel`).
//!
//! Loads 64-byte-aligned uncompressed `.bltw` archives directly without Python, JAX, or `unsafe`.

#![forbid(unsafe_code)]

pub mod bltw;
pub mod entropy;
pub mod ops;
pub mod transformer;

pub use bltw::{BltwError, BltwFile, TensorDtype, TensorMeta};
pub use entropy::{
    ByteEntropyModel, DynamicPatcher, EntropyKvCache, EntropyModelConfig, PatcherConfig,
    heuristic_byte_entropies, heuristic_step_entropy,
};
pub use ops::{EmbeddingTable, WeightMatrix, WeightStorage};
