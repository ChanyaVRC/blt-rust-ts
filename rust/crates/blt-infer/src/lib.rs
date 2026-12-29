//! Pure safe-Rust CPU inference engine for BLT-RustTS (`ByteEntropyModel` + `BLTModel`).
//!
//! Loads 64-byte-aligned uncompressed `.bltw` archives directly without Python, JAX, or `unsafe`.

#![forbid(unsafe_code)]

pub mod blt;
pub mod bltw;
pub mod entropy;
pub mod hash_embed;
pub mod local_codec;
pub mod loomformer;
pub mod ops;
pub mod transformer;

pub use blt::{
    BltConfig, BltModel, BltSession, CandidateSpec, GenerationResult, PrefillStats, SimpleRng,
    sample_next_byte,
};
pub use bltw::{BltwError, BltwFile, TensorDtype, TensorMeta};
pub use entropy::{
    ByteEntropyModel, DynamicPatcher, EntropyKvCache, EntropyModelConfig, PatcherConfig,
    heuristic_byte_entropies, heuristic_step_entropy,
};
pub use hash_embed::{ByteHashEmbedding, HashEmbedConfig};
pub use local_codec::{LocalCodecConfig, LocalDecoder, LocalEncoder};
pub use loomformer::{GlobalTrunkConfig, LoomFormerTrunk, LoomHyperParams};
pub use ops::{EmbeddingTable, WeightMatrix, WeightStorage};
