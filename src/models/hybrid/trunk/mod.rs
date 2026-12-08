//! Shared hybrid Mamba SSM, dense attention, and session machinery for multiple model families.
//!
//! Per [`MODEL_ORGANIZATION.md`](../../../../docs/develop/MODEL_ORGANIZATION.md) §2:
//! - `config.rs` — `Qwen35Config`
//! - `weights.rs` — shared `HybridTrunk`, `Qwen35Model` alias, and load helpers
//! - `forward.rs` — `forward` / `_dense_attn_layer` / `_recurrent_layer` / `_ffn_parallel`
//! - `features.rs` — multi-layer feature extraction (the residual stream at a layer boundary)
//! - `mtp.rs` — the MTP draft head (the block after the main stack)
//! - `session.rs` — shared `HybridSession` and `Qwen35Session` alias
//! - `scratch.rs` — `Qwen35Scratchpad` + KV cache helpers
//! - `util.rs` — f16 decode + scalar Mamba helpers
//! - `positions.rs` — `build_qwen35_positions` for mRoPE-aware VL inputs
//! - `trace.rs` — `RMI_PARITY_TRACE` checkpoints for `qwen35moe`
//! - `tests.rs` — unit tests

pub mod config;
pub mod features;
pub mod forward;
pub mod moe;
pub(crate) mod mtp;
pub mod positions;
pub mod scratch;
pub mod session;
pub mod tests;
pub(crate) mod trace;
pub mod util;
pub mod weights;

pub use config::{Qwen35Config, Qwen35Config as HybridConfig};
pub use features::{FeatureExtractor, LayerFeature};
pub use forward::{run_classify_qwen35_with_batch, run_forward_logits_qwen35_with_batch};
pub use positions::build_qwen35_positions;
pub use scratch::{Qwen35Scratchpad, Qwen35Scratchpad as HybridScratchpad};
pub use session::{HybridSession, HybridTrunkModel, Qwen35DenseKvSnapshot, Qwen35Session};
pub use weights::{
    HybridTrunk, Qwen35LayerWeights, Qwen35LayerWeights as HybridLayerWeights, Qwen35Model,
};
