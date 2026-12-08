//! Qwen4 / llama.cpp arch qwen4exp inference.
//!
//! Qwen4 is a variant of the shared Qwen3.5 hybrid trunk: the GDN layers,
//! dense gated attention and MoE FFN are the same kernels; this module adds
//! the hyper-connection residual streams and PLE n-gram embeddings, and the
//! forward entry that drives them. QSA shares the attention/KV kernels and
//! selects full blocks plus the unfinished tail on longer prefixes.

#[cfg(feature = "vulkan")]
pub(crate) mod device;
pub mod forward;
pub(crate) mod qsa;

use crate::core::tensor::TensorSource;
use crate::models::qwen35::trunk::session::HybridSession;
use crate::models::qwen35::trunk::weights::HybridTrunk;
use crate::models::qwen35::trunk::Qwen35Config;

pub type Qwen4Model<'a> = HybridTrunk<'a>;
pub type Qwen4Session<'a, 'm> = HybridSession<'a, 'm, Qwen4Model<'m>>;

impl<'a> HybridTrunk<'a> {
    /// Whether the checkpoint carries an executable MTP block for its architecture.
    pub fn has_mtp_head(&self) -> bool {
        self.mtp.is_some() || self.qwen4_mtp.is_some()
    }

    /// Build the Qwen4 variant from a GGUF source, rejecting other arches so
    /// a qwen35 checkpoint cannot be registered through the qwen4 path.
    pub fn from_qwen4_source(source: &'a dyn TensorSource) -> Result<Self, String> {
        let arch = source
            .metadata("general.architecture")
            .and_then(|value| value.to_string_val());
        if arch != Some("qwen4exp") {
            return Err(format!(
                "Qwen4Model requires general.architecture=qwen4exp, got {arch:?}"
            ));
        }
        let config = Qwen35Config::from_source(source)?;
        if config.qwen4.is_none() {
            return Err("qwen4exp checkpoint is missing its Qwen4 parameters".into());
        }
        Self::load_trunk(source, config, false)
    }
}
