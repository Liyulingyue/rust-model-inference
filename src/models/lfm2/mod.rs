//! LFM2 (Liquid Foundation Model 2) hybrid architecture support.
//!
//! Per [`MODEL_ORGANIZATION.md`](../../../../docs/MODEL_ORGANIZATION.md) §2:
//! the trunk lives in `trunk/`; `lfm2` has no sibling modules.

pub mod trunk;
pub mod vision;

pub use trunk::{
    get_f32_tensor, load_layers, run_forward_logits_lfm2_with_batch, run_inference,
    run_inference_stream, run_inference_turns, Lfm2Config, Lfm2LayerWeights, Lfm2Session,
};

pub use trunk::forward::Lfm2StreamItem;
