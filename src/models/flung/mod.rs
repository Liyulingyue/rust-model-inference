//! FLUNG-8B (Large Language Flow Models) text generation.
//!
//! CPU-only first adaptation of the official BF16 checkpoint. The model is a
//! semi-autoregressive flow LM: a 34-block adaLN DiT denoises 128-token
//! blocks, and a flow-map head supplies the residual for the final Euler
//! jump. This module implements the official decode path; the CLI entry is
//! [`crate::app::flung`].
//!
//! Scope note: the released checkpoint has no GGUF conversion and no HTTP
//! route in this repository yet. The adapter reads `config.json`,
//! `model.safetensors` and `tokenizer.json` from a model directory.

mod config;
#[cfg(feature = "vulkan")]
mod device;
mod model;
mod sampler;
mod weights;

pub use config::{
    matches_dir, FlungConfig, GenerationDefaults, BLOCK_SIZE, END_OF_TURN_ID, MAX_CONTEXT,
};

pub use config::matches_source;
pub use model::FlungModel;
pub use sampler::{GenerationResult, SamplingOptions};

pub(crate) use config::safetensor_files;
