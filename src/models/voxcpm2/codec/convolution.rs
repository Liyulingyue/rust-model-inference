//! Causal AudioVAE geometry over time-major `[frames, channels]` buffers.
use super::tensor;
use crate::core::{tensor::TensorSource, thread_pool::ComputePool};
use crate::ops::kernel::{f32::F32Kernel, Kernel};
use crate::ops::nn::checked_len;
use crate::ops::{vec_add_into, vec_mad_per_channel_f32};

#[derive(Clone, Copy)]
pub(super) struct Geometry {
    input: usize,
    output: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    groups: usize,
}

impl Geometry {
    pub(super) const fn new(
        input: usize,
        output: usize,
        kernel: usize,
        stride: usize,
        dilation: usize,
        groups: usize,
    ) -> Self {
        Self {
            input,
            output,
            kernel,
            stride,
            dilation,
            groups,
        }
    }

    fn depthwise(self) -> bool {
        self.groups > 1 && self.groups == self.input && self.groups == self.output
    }

    fn left_pad(self) -> usize {
        (self.kernel - 1) * self.dilation + 1 - self.stride
    }
}

#[derive(Default)]
pub(super) struct ConvContext {
    history: Vec<f32>,
}

pub(super) struct Conv {
    geometry: Geometry,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Conv {
    pub(super) fn load(
        source: &dyn TensorSource,
        name: &str,
        geometry: Geometry,
    ) -> Result<Self, String> {
        let weight = tensor(
            source,
            &format!("{name}.weight"),
            &[
                geometry.kernel as u64,
                (geometry.input / geometry.groups) as u64,
                geometry.output as u64,
            ],
        )?;
        let bias = tensor(source, &format!("{name}.bias"), &[geometry.output as u64])?;
        Ok(Self::new(geometry, weight, bias))
    }

    pub(super) fn new(geometry: Geometry, mut weight: Vec<f32>, bias: Vec<f32>) -> Self {
        if geometry.depthwise() {
            // Keep the current tap contiguous across channels for the SIMD FMA.
            let channels = geometry.input;
            let kernel = geometry.kernel;
            weight = (0..kernel)
                .flat_map(|tap| (0..channels).map(move |channel| (tap, channel)))
                .map(|(tap, channel)| weight[channel * kernel + tap])
                .collect();
        }
        Self {
            geometry,
            weight,
            bias,
        }
    }

    pub(super) fn apply(
        &self,
        pool: &ComputePool,
        input: &[f32],
        state: &mut ConvContext,
    ) -> Result<Vec<f32>, String> {
        let g = self.geometry;
        let stride_width = g.stride * g.input;
        if input.is_empty() || !input.len().is_multiple_of(stride_width) {
            return Err("VoxCPM2 AudioVAE convolution input is not stride-aligned".into());
        }
        let frames = input.len() / stride_width;
        let history = g.left_pad() * g.input;
        let mut output = vec![0.; checked_len("AudioVAE convolution output", &[frames, g.output])?];
        if history == 0 && g.kernel == 1 {
            matmul(pool, input, g.input, &self.weight, g.output, &mut output);
        } else {
            let mut padded = Vec::with_capacity(history + input.len());
            if state.history.is_empty() {
                padded.resize(history, 0.0);
            } else {
                if state.history.len() != history {
                    return Err("VoxCPM2 AudioVAE convolution state shape changed".into());
                }
                padded.extend_from_slice(&state.history);
            }
            padded.extend_from_slice(input);
            if g.depthwise() {
                parallel_rows(pool, g.output, &mut output, |start, rows| {
                    for (offset, row) in rows.chunks_exact_mut(g.output).enumerate() {
                        for tap in 0..g.kernel {
                            let index = ((start + offset) * g.stride + tap * g.dilation) * g.input;
                            let values = &padded[index..index + g.input];
                            let weights = &self.weight[tap * g.input..(tap + 1) * g.input];
                            vec_mad_per_channel_f32(row, values, weights);
                        }
                    }
                });
            } else {
                let reduction = g.input * g.kernel;
                let mut patches =
                    vec![0.; checked_len("AudioVAE convolution patches", &[frames, reduction])?];
                parallel_rows(pool, reduction, &mut patches, |start, rows| {
                    for (offset, patch) in rows.chunks_exact_mut(reduction).enumerate() {
                        let base = (start + offset) * g.stride;
                        for (channel, taps) in patch.chunks_exact_mut(g.kernel).enumerate() {
                            for (tap, value) in taps.iter_mut().enumerate() {
                                *value = padded[(base + tap * g.dilation) * g.input + channel];
                            }
                        }
                    }
                });
                matmul(
                    pool,
                    &patches,
                    reduction,
                    &self.weight,
                    g.output,
                    &mut output,
                );
            }
            state.history.clear();
            state.history.extend_from_slice(&padded[input.len()..]);
        }
        parallel_rows(pool, g.output, &mut output, |_, rows| {
            for row in rows.chunks_exact_mut(g.output) {
                vec_add_into(&self.bias, row);
            }
        });
        Ok(output)
    }
}

pub(super) struct Transpose {
    input: usize,
    width: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Transpose {
    pub(super) fn load(
        source: &dyn TensorSource,
        name: &str,
        input: usize,
        output: usize,
        stride: usize,
    ) -> Result<Self, String> {
        let weight = tensor(
            source,
            &format!("{name}.weight"),
            &[(2 * stride) as u64, output as u64, input as u64],
        )?;
        let bias = tensor(source, &format!("{name}.bias"), &[output as u64])?;
        Ok(Self::new(input, output, stride, weight, bias))
    }

    pub(super) fn new(
        input: usize,
        output: usize,
        stride: usize,
        weight: Vec<f32>,
        bias: Vec<f32>,
    ) -> Self {
        let kernel = 2 * stride;
        // Repack once to `[tap * output_channels + output_channel, input_channels]`.
        // Each latent row then yields two contiguous stride-length blocks.
        let mut matrix = vec![0.; weight.len()];
        for tap in 0..kernel {
            for channel in 0..output {
                let row = tap * output + channel;
                for input_channel in 0..input {
                    matrix[row * input + input_channel] =
                        weight[(input_channel * output + channel) * kernel + tap];
                }
            }
        }
        Self {
            input,
            width: stride * output,
            weight: matrix,
            bias,
        }
    }

    pub(super) fn apply(
        &self,
        pool: &ComputePool,
        input: &[f32],
        tail: &mut Vec<f32>,
    ) -> Result<Vec<f32>, String> {
        if input.is_empty() || !input.len().is_multiple_of(self.input) {
            return Err("Invalid VoxCPM2 AudioVAE transposed convolution input".into());
        }
        if !tail.is_empty() && tail.len() != self.width {
            return Err("VoxCPM2 AudioVAE transpose state shape changed".into());
        }
        let frames = input.len() / self.input;
        let mut blocks =
            vec![0.; checked_len("AudioVAE transpose blocks", &[frames, 2, self.width])?];
        matmul(
            pool,
            input,
            self.input,
            &self.weight,
            2 * self.width,
            &mut blocks,
        );
        let mut output = vec![0.; frames * self.width];
        // CausalTransposeConv1d crops exactly one stride block from the right.
        // Keep that un-biased block as the overlap for the next chunk.
        let mut previous: &[f32] = tail;
        for (row, block) in output
            .chunks_exact_mut(self.width)
            .zip(blocks.chunks_exact(2 * self.width))
        {
            row.copy_from_slice(&block[..self.width]);
            if !previous.is_empty() {
                vec_add_into(previous, row);
            }
            for frame in row.chunks_exact_mut(self.bias.len()) {
                vec_add_into(&self.bias, frame);
            }
            previous = &block[self.width..];
        }
        tail.clear();
        tail.extend_from_slice(&blocks[blocks.len() - self.width..]);
        Ok(output)
    }
}

fn matmul(
    pool: &ComputePool,
    input: &[f32],
    input_width: usize,
    weight: &[f32],
    output_width: usize,
    output: &mut [f32],
) {
    let kernel = F32Kernel::from_f32_slice(weight, input_width, output_width);
    parallel_rows(pool, output_width, output, |start, rows| {
        let end = start + rows.len() / output_width;
        kernel.forward_batched(
            &input[start * input_width..end * input_width],
            rows,
            input_width,
            output_width,
        );
    });
}

pub(super) fn parallel_rows(
    pool: &ComputePool,
    row_width: usize,
    output: &mut [f32],
    apply: impl Fn(usize, &mut [f32]) + Sync,
) {
    let len = output.len();
    let address = output.as_mut_ptr();
    let rows = len / row_width;
    pool.compute(|worker, threads| {
        let per_worker = rows.div_ceil(threads);
        let start = worker * per_worker;
        if start < rows {
            let end = (start + per_worker).min(rows);
            // SAFETY: Each worker gets a disjoint set of complete rows. `compute`
            // waits for every worker before `output` can be read or moved again.
            let slice = unsafe {
                std::slice::from_raw_parts_mut(
                    address.add(start * row_width),
                    (end - start) * row_width,
                )
            };
            apply(start, slice);
        }
    });
}
