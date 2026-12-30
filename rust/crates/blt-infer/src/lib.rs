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
pub mod noop_ban;
pub mod ops;
pub mod quant;
pub mod transformer;

pub use blt::{
    BltConfig, BltModel, BltSession, CandidateSpec, GenerationResult, PrefillStats, SimpleRng,
    byte_log_prob, sample_next_byte,
};
pub use bltw::{BltwError, BltwFile, TensorDtype, TensorMeta};
pub use entropy::{
    ByteEntropyModel, DynamicPatcher, EntropyKvCache, EntropyModelConfig, PatcherConfig,
    heuristic_byte_entropies, heuristic_step_entropy,
};
pub use hash_embed::{ByteHashEmbedding, HashEmbedConfig};
pub use local_codec::{LocalCodecConfig, LocalDecoder, LocalEncoder};
pub use loomformer::{GlobalTrunkConfig, LoomFormerTrunk, LoomHyperParams};
pub use noop_ban::{
    NoopBanFsm, NoopBanMode, NoopSpanMatch, RollbackCandidate, StepChoice, find_noop_span_range,
    pick_min_margin_rollbacks, record_step_choice, sample_next_byte_masked,
};
pub use ops::{EmbeddingTable, Q4_GROUP_SIZE, Q8_GROUP_SIZE, WeightMatrix, WeightStorage};
pub use quant::{
    BLTQ_FORMAT_VERSION, BLTQ_MAGIC, BltqEncoding, BltqFile, QuantMode, WeightReader,
    build_bltq_from_bltw, default_bltq_path, ensure_bltq_cache,
};
