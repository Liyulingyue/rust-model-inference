//! Shared dispatch for the two supported PCM16 WAV enhancement models.

use crate::compute::ComputePolicy;
use crate::models::EnhanceError;
use std::path::Path;
use std::sync::Arc;

pub enum Model {
    Reuse(Arc<crate::models::nemotron_reuse::Model>),
    VoxLock(Arc<crate::models::voxlock::Model>),
}

pub fn requires_early_dispatch(path: &Path) -> bool {
    crate::models::voxlock::matches_model(path)
}

impl Model {
    pub fn load(path: &Path, compute: ComputePolicy) -> Result<Self, String> {
        if crate::models::voxlock::matches_model(path) {
            Ok(Self::VoxLock(Arc::new(crate::models::voxlock::load(
                path, compute,
            )?)))
        } else {
            Ok(Self::Reuse(Arc::new(
                crate::models::nemotron_reuse::Model::load(path, compute)?,
            )))
        }
    }

    /// Enhance a PCM16 WAV request.
    ///
    /// A failure caused by the request is [`EnhanceError::Input`]; a failure
    /// caused by the model or the runtime is [`EnhanceError::Internal`].
    pub fn enhance_wav(&self, bytes: &[u8]) -> Result<Vec<u8>, EnhanceError> {
        match self {
            Self::Reuse(model) => model.enhance_wav(bytes).map_err(EnhanceError::Input),
            Self::VoxLock(model) => model.isolate_wav(bytes, None),
        }
    }
}
