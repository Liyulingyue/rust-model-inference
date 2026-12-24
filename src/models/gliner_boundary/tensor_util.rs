//! Tensor load / projection helpers shared by the boundary heads.
//!
//! Every boundary head (candidate encoder, content pooler, marginals, pair
//! scorer, proposer, record head, relation scorer) loads its parameters with
//! the same two routines and projects with the same two routines. They were
//! byte-identical copies in nine to ten files, so a fix to the dim check in
//! [`load_weight`] had to be made ten times. This module is the single copy.

use crate::core::tensor::TensorSource;
use crate::ops::kernel::Weight;

pub(crate) fn load_vec(
    source: &dyn TensorSource,
    name: &str,
    len: usize,
) -> Result<Vec<f32>, String> {
    crate::core::tensor::load_f32_tensor(source, name, &[len as u64])
        .map_err(|e| format!("{name}: {e}"))
}

/// Load one boundary-head matrix.
///
/// This used to be a copy of the shared loader, and the copy was the
/// narrower one: it checked the declared shape and then built the weight,
/// without the format whitelist, without the "no kernel can hold this
/// format" guard (`QuantizedTensor::from_bytes` panics on such a format,
/// on the path that reads a user's model file), without the row length
/// check against the format's block size, and without the byte length
/// check against the declared shape.
///
/// The shared loader does all of that, so the copy is gone: the boundary
/// heads are the only callers and they have no format of their own to
/// allow-list.
pub(crate) fn load_weight<'a>(
    source: &'a dyn TensorSource,
    name: &str,
    n_in: usize,
    n_out: usize,
) -> Result<Weight<'a>, String> {
    crate::core::tensor::load_weight_any(source, name, n_in, n_out, None)
}

pub(crate) fn apply_linear_full(
    input: &[f32],
    weight: &Weight<'_>,
    bias: &[f32],
    output: &mut [f32],
) {
    if let Some(rows) = weight.kernel.f32_slice() {
        let n_in = input.len();
        let n_out = output.len();
        debug_assert_eq!(bias.len(), n_out);
        for (out_index, row) in rows.chunks_exact(n_in).take(n_out).enumerate() {
            output[out_index] = crate::ops::dot_f32(row, input, n_in) + bias[out_index];
        }
    } else {
        weight
            .kernel
            .forward(input, output, weight.n_in, weight.n_out);
        for (out, b) in output.iter_mut().zip(bias.iter()) {
            *out += *b;
        }
    }
}

/// Apply a projection to a stack of rows.
///
/// `apply_linear_full` infers both widths from the slice lengths, so it is only
/// valid for a single row — handing it a whole `[rows, in]` block makes it treat
/// the block as one wide vector and read the weight rows at the wrong stride.
///
/// `n_out` is passed explicitly rather than read from `weight.n_out`: for F32
/// tensors `QuantizedTensor::n_rows()` is `usize::from(!data.is_empty())`, i.e.
/// 0 or 1, so `Weight::n_out` carries no shape information at all on the
/// unquantized boundary heads.
pub(crate) fn apply_linear_rows(
    input: &[f32],
    weight: &Weight<'_>,
    bias: &[f32],
    output: &mut [f32],
    n_out: usize,
) {
    let n_in = weight.n_in.max(1);
    debug_assert!(output.len() >= input.len() / n_in * n_out);
    for row in 0..input.len() / n_in {
        apply_linear_full(
            &input[row * n_in..][..n_in],
            weight,
            bias,
            &mut output[row * n_out..][..n_out],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tensor::{GGMLType, MetaValue, TensorInfo};

    struct OneTensor {
        info: TensorInfo,
        bytes: Vec<u8>,
    }

    impl TensorSource for OneTensor {
        fn metadata(&self, _key: &str) -> Option<&MetaValue> {
            None
        }

        fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
            (name == "w").then_some(&self.info)
        }

        fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
            (name == "w").then_some(self.bytes.as_slice())
        }
    }

    fn source(ty: GGMLType, bytes: Vec<u8>) -> OneTensor {
        OneTensor {
            info: TensorInfo {
                name: "w".into(),
                dims: vec![4, 2],
                ggml_type: ty,
                offset: 0,
            },
            bytes,
        }
    }

    /// A format no kernel can hold is an error, not a panic.
    ///
    /// The loader this replaced built the weight straight from the bytes,
    /// so a format the shared kernels cannot read reached
    /// `QuantizedTensor::from_bytes`, which panics on it -- on the path
    /// that reads a user's model file. The shared loader reports it.
    ///
    /// `Q8_1` is a valid GGML type (it is the activation format of some
    /// quantizers) and no weight kernel holds it, so it is the case the
    /// shared loader has to refuse.
    #[test]
    fn a_format_without_a_kernel_is_an_error_not_a_panic() {
        let error = match load_weight(&source(GGMLType::Q8_1, vec![0; 8]), "w", 4, 2) {
            Err(error) => error,
            Ok(_) => panic!("a format without a kernel was accepted"),
        };
        assert!(
            error.contains("no weight kernel"),
            "unexpected error: {error}",
        );
    }

    /// A byte length that does not match the declared shape is an error.
    ///
    /// The copy this replaced never checked it: it handed the bytes to the
    /// kernel as they were, so a truncated tensor was read past its end.
    #[test]
    fn a_short_tensor_is_an_error() {
        let error = match load_weight(&source(GGMLType::F32, vec![0; 8]), "w", 4, 2) {
            Err(error) => error,
            Ok(_) => panic!("a short tensor was accepted"),
        };
        assert!(
            error.contains("byte length") || error.contains("data length"),
            "unexpected error: {error}",
        );
    }
}
