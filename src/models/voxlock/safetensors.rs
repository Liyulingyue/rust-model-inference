//! Load the published F32 `model.safetensors` checkpoint.

use super::is_voxlock_safetensors;
use super::weights::Weights;
use crate::core::tensor::TensorSource;

pub(super) fn load(source: &dyn TensorSource) -> Result<Weights, String> {
    if !is_voxlock_safetensors(source) {
        return Err("VoxLock expects the 795-tensor F32 checkpoint".into());
    }
    Weights::from_safetensors(source)
}
