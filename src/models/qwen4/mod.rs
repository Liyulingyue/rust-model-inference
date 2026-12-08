//! Qwen4 / llama.cpp arch qwen4exp inference.
//!
//! Qwen4 uses the neutral hybrid trunk for GDN layers,
//! dense gated attention and MoE operators; this module owns
//! the hyper-connection residual streams and PLE n-gram embeddings, and the
//! forward entry that drives them. QSA shares the attention/KV kernels and
//! selects full blocks plus the unfinished tail on longer prefixes.

pub mod config;
#[cfg(feature = "vulkan")]
pub(crate) mod device;
pub mod forward;
pub(crate) mod mtp_session;
pub(crate) mod qsa;
pub(crate) mod scratch;
#[cfg(test)]
pub(crate) mod tests;
pub mod weights;

use crate::core::scratchpad::KvCache;
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::models::hybrid::trunk::{
    HybridConfig, HybridScratchpad, HybridSession, HybridTrunk, HybridTrunkModel,
};

/// Qwen4 owns model construction; the underlying hybrid attention machinery
/// is shared without making a Qwen4 checkpoint a Qwen3.5 model.
pub struct Qwen4Model<'a> {
    trunk: HybridTrunk<'a>,
}
pub type Qwen4Session<'a, 'm> = HybridSession<'a, 'm, Qwen4Model<'m>>;

impl<'a> Qwen4Model<'a> {
    pub fn from_source(source: &'a dyn TensorSource) -> Result<Self, String> {
        let arch = source
            .metadata("general.architecture")
            .and_then(|value| value.to_string_val());
        if arch != Some("qwen4exp") {
            return Err(format!(
                "Qwen4Model requires general.architecture=qwen4exp, got {arch:?}"
            ));
        }
        let config = HybridConfig::from_source(source)?;
        if config.qwen4.is_none() {
            return Err("qwen4exp checkpoint is missing its Qwen4 parameters".into());
        }
        Ok(Self {
            trunk: HybridTrunk::load_trunk(source, config, false)?,
        })
    }

    pub fn from_qwen4_source(source: &'a dyn TensorSource) -> Result<Self, String> {
        Self::from_source(source)
    }

    pub fn has_mtp_head(&self) -> bool {
        self.trunk.has_mtp_head()
    }
}

impl<'m> HybridTrunkModel<'m> for Qwen4Model<'m> {
    fn trunk(&self) -> &HybridTrunk<'m> {
        &self.trunk
    }

    fn forward_at(
        &mut self,
        n_tokens: usize,
        base_position: usize,
        kv_cache: &mut KvCache,
        scratch: &mut HybridScratchpad,
        pool: &ComputePool,
        positions: &[[usize; 4]],
    ) -> Result<Vec<f32>, String> {
        self.trunk
            .forward_at(n_tokens, base_position, kv_cache, scratch, pool, positions)
    }

    #[cfg(feature = "vulkan")]
    fn supports_vulkan(&self) -> bool {
        false
    }
}
