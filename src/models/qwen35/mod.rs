//! Qwen3.5 (hybrid Mamba SSM + dense attention) inference.
//!
//! Per [`MODEL_ORGANIZATION.md`](../../../docs/develop/MODEL_ORGANIZATION.md) §2:
//! - `trunk/` contains the hybrid attention/SSM decoder shared with Edge0.
//! - `vision/` is a sibling — vision encoder for VL inputs.
//!
//! ## Public surface
//!
//! Re-exports [`Qwen35Config`], [`Qwen35Session`], [`Qwen35Model`],
//! [`Qwen35LayerWeights`], [`Qwen35Scratchpad`], [`build_qwen35_positions`]
//! at `models::qwen35::*`.

pub(crate) mod bonsai;
pub mod reward;
pub mod trunk;
pub mod vision;

pub use crate::models::qwen35::vision::VisionGrid;
pub use reward::{validate_reward_contract, Qwen35RewardModel};
pub use trunk::{
    build_qwen35_positions, run_forward_logits_qwen35_with_batch, FeatureExtractor, LayerFeature,
    Qwen35Config, Qwen35DenseKvSnapshot, Qwen35LayerWeights, Qwen35Model, Qwen35Scratchpad,
    Qwen35Session,
};
