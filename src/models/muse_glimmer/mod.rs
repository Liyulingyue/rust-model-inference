//! Muse Glimmer text decoder and Muse Spark Open chat format.

mod prompt;
mod runtime;
mod trunk;
pub(crate) mod video;
pub(crate) mod vision;

use crate::core::tensor::TensorSource;
pub(crate) use prompt::ADAPTER;

pub(crate) const ARCH: &str = "muse-glimmer";

#[cfg(feature = "parity-trace")]
fn trace(name: &str, layer: Option<usize>, rows: usize, values: &[f32]) {
    crate::parity_trace::report(crate::parity_trace::checkpoint(
        name,
        layer,
        &[rows, values.len() / rows],
        values,
    ));
}

fn tensor_shape(source: &dyn TensorSource, name: &str, shape: &[usize]) -> Result<(), String> {
    let info = source
        .tensor_info(name)
        .ok_or_else(|| format!("Missing tensor: {name}"))?;
    // llama-quantize serializes matrices and vectors with trailing unit axes.
    let expected: Vec<_> = shape.iter().map(|&dim| dim as u64).collect();
    if !info.dims.starts_with(&expected) || info.dims[shape.len()..].iter().any(|&dim| dim != 1) {
        return Err(format!(
            "Invalid tensor {name}: expected {shape:?}, got {:?}",
            info.dims
        ));
    }
    Ok(())
}
