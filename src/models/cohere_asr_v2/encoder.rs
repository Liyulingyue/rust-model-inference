//! Cohere Transcribe 2 FastConformer encoder.

use super::linear::{LinearSet, LinearSpec};
use super::EncoderConfig;
use crate::compute::ComputePolicy;
use crate::core::tensor::{load_f32_tensor, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::ops::activation::silu_inplace;
use crate::ops::dot::dot_f32;
use crate::ops::norm::rms_norm;
use crate::ops::rope::neox::rope_neox_inplace;
use crate::ops::softmax::softmax_inplace;
use std::sync::Arc;

/// Rows per device batch.
///
/// The encoder runs one batch per projection, so a small budget splits the
/// frame axis into several device dispatches. 256 covers a long utterance
/// in one batch.
const MAX_ROWS: usize = 256;

struct Conv2d {
    /// The weight in the order the kernel reads it.
    ///
    /// A depthwise convolution reads `[tap][channel]`, and every other
    /// convolution reads `[group][tap][input][channel]`, so the kernel can
    /// update whole output channels at a time.
    weight: Vec<f32>,
    bias: Vec<f32>,
    channels_in: usize,
    channels_out: usize,
    kernel: usize,
    stride: usize,
    groups: usize,
    /// The input channels of one group.
    per_group: usize,
    /// The output channels of one group.
    out_per_group: usize,
    /// The kernel window taps, `ky * kernel + kx`.
    taps: usize,
    /// Whether every output channel reads its own input channel.
    depthwise: bool,
}

impl Conv2d {
    fn load(
        source: &dyn TensorSource,
        prefix: &str,
        channels_in: usize,
        channels_out: usize,
        kernel: usize,
        stride: usize,
        groups: usize,
    ) -> Result<Self, String> {
        let per_group = channels_in / groups;
        let out_per_group = channels_out / groups;
        let dims = [
            kernel as u64,
            kernel as u64,
            per_group as u64,
            channels_out as u64,
        ];
        let weight = load_f32_tensor(source, &format!("{prefix}.weight"), &dims)?;
        let bias = load_f32_tensor(source, &format!("{prefix}.bias"), &[channels_out as u64])?;
        let taps = kernel * kernel;
        let depthwise = out_per_group == 1;
        // Repack the weight so that the channels of one group are adjacent:
        // the source layout keeps PyTorch's raw row-major
        // `[out, in, kH, kW]` order, which walks the output channels in
        // strides of the whole kernel window.
        let mut packed = vec![0.0f32; weight.len()];
        for group in 0..groups {
            for tap in 0..taps {
                let ky = tap / kernel;
                let kx = tap % kernel;
                for ic_local in 0..per_group {
                    for oc_local in 0..out_per_group {
                        let oc = group * out_per_group + oc_local;
                        let source = ((oc * per_group + ic_local) * kernel + ky) * kernel + kx;
                        let target = if depthwise {
                            tap * channels_out + oc
                        } else {
                            ((group * taps + tap) * per_group + ic_local) * out_per_group + oc_local
                        };
                        packed[target] = weight[source];
                    }
                }
            }
        }
        Ok(Self {
            weight: packed,
            bias,
            channels_in,
            channels_out,
            kernel,
            stride,
            groups,
            per_group,
            out_per_group,
            taps,
            depthwise,
        })
    }

    /// The convolution of one output position.
    ///
    /// The accumulation order of the source loop is kept: every output
    /// channel sums its bias, then the input channels of its group, then the
    /// kernel window taps.
    fn forward_position(
        &self,
        out: &mut [f32],
        input: &[f32],
        t_in: usize,
        f_in: usize,
        out_t: usize,
        out_f: usize,
    ) {
        if self.depthwise {
            out.copy_from_slice(&self.bias);
            for tap in 0..self.taps {
                let Some((in_t, in_f)) = self.source(out_t, out_f, tap, t_in, f_in) else {
                    continue;
                };
                let source = (in_t * f_in + in_f) * self.channels_in;
                let weight = &self.weight[tap * self.channels_out..][..self.channels_out];
                let value = &input[source..source + self.channels_in];
                for (out, (weight, value)) in out.iter_mut().zip(weight.iter().zip(value.iter())) {
                    *out = weight.mul_add(*value, *out);
                }
            }
            return;
        }
        for group in 0..self.groups {
            let start = group * self.out_per_group;
            let out = &mut out[start..start + self.out_per_group];
            out.copy_from_slice(&self.bias[start..start + self.out_per_group]);
            for ic_local in 0..self.per_group {
                for tap in 0..self.taps {
                    let Some((in_t, in_f)) = self.source(out_t, out_f, tap, t_in, f_in) else {
                        continue;
                    };
                    let source =
                        (in_t * f_in + in_f) * self.channels_in + group * self.per_group + ic_local;
                    let value = input[source];
                    let weight = &self.weight[((group * self.taps + tap) * self.per_group
                        + ic_local)
                        * self.out_per_group..][..self.out_per_group];
                    for (out, weight) in out.iter_mut().zip(weight.iter()) {
                        *out = weight.mul_add(value, *out);
                    }
                }
            }
        }
    }

    /// The input position one kernel tap reads, if the padding covers it.
    fn source(
        &self,
        out_t: usize,
        out_f: usize,
        tap: usize,
        t_in: usize,
        f_in: usize,
    ) -> Option<(usize, usize)> {
        let ky = tap / self.kernel;
        let kx = tap % self.kernel;
        let in_t = out_t * self.stride + ky;
        let in_f = out_f * self.stride + kx;
        let pad = self.kernel / 2;
        if in_t < pad || in_f < pad {
            return None;
        }
        let in_t = in_t - pad;
        let in_f = in_f - pad;
        if in_t >= t_in || in_f >= f_in {
            return None;
        }
        Some((in_t, in_f))
    }

    fn forward(
        &self,
        pool: &ComputePool,
        input: &[f32],
        t_in: usize,
        f_in: usize,
    ) -> (Vec<f32>, usize, usize) {
        let pad = self.kernel / 2;
        let t_out = (t_in + 2 * pad - self.kernel) / self.stride + 1;
        let f_out = (f_in + 2 * pad - self.kernel) / self.stride + 1;
        let mut output = vec![0.0f32; t_out * f_out * self.channels_out];
        let positions = t_out * f_out;
        let output_buffer = RowBuffer::new(&mut output);
        // Every output position reads its own inputs and writes its own
        // channels, so the positions split across the pool's workers.
        parallel_range(pool, positions, |_ith, start, end| {
            for position in start..end {
                let out_t = position / f_out;
                let out_f = position % f_out;
                // SAFETY: each worker owns a disjoint set of output
                // positions.
                let out = unsafe {
                    output_buffer.window(position * self.channels_out, self.channels_out)
                };
                self.forward_position(out, input, t_in, f_in, out_t, out_f);
            }
        });
        (output, t_out, f_out)
    }
}

struct Subsampling {
    conv0: Conv2d,
    conv2: Conv2d,
    conv3: usize,
    conv3_bias: Vec<f32>,
    conv5: Conv2d,
    conv6: usize,
    conv6_bias: Vec<f32>,
    out: usize,
    out_bias: Vec<f32>,
}

struct EncoderLayer {
    ff1_norm: Vec<f32>,
    ff1_gate: usize,
    ff1_gate_bias: Vec<f32>,
    ff1_up: usize,
    ff1_up_bias: Vec<f32>,
    ff1_down: usize,
    ff1_down_bias: Vec<f32>,
    attn_norm: Vec<f32>,
    q: usize,
    k: usize,
    v: usize,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    out: usize,
    out_bias: Vec<f32>,
    conv_norm: Vec<f32>,
    pw1: usize,
    pw1_bias: Vec<f32>,
    dw_weight: Vec<f32>,
    dw_bias: Vec<f32>,
    bn_weight: Vec<f32>,
    bn_bias: Vec<f32>,
    bn_mean: Vec<f32>,
    bn_var: Vec<f32>,
    pw2: usize,
    pw2_bias: Vec<f32>,
    ff2_norm: Vec<f32>,
    ff2_gate: usize,
    ff2_gate_bias: Vec<f32>,
    ff2_up: usize,
    ff2_up_bias: Vec<f32>,
    ff2_down: usize,
    ff2_down_bias: Vec<f32>,
}

/// The states of the encoder blocks the alignment heads read.
pub(crate) type CapturedStates = Vec<(usize, Vec<f32>)>;

pub(crate) struct Encoder {
    config: EncoderConfig,
    subsampling: Subsampling,
    layers: Vec<EncoderLayer>,
    final_norm: Vec<f32>,
    linear: LinearSet,
    pool: Arc<ComputePool>,
}

fn push(specs: &mut Vec<LinearSpec>, spec: LinearSpec) -> usize {
    let index = specs.len();
    specs.push(spec);
    index
}

fn vector(source: &dyn TensorSource, name: &str, len: usize) -> Result<Vec<f32>, String> {
    load_f32_tensor(source, name, &[len as u64])
}

fn add_row_bias(values: &mut [f32], width: usize, bias: &[f32]) {
    debug_assert_eq!(width, bias.len());
    for row in values.chunks_exact_mut(width) {
        for (value, bias) in row.iter_mut().zip(bias) {
            *value += bias;
        }
    }
}

/// A mutable row-major `f32` buffer that the pool's workers split into
/// disjoint row ranges.
///
/// The encoder's per-row work is independent, so the pool only changes the
/// order in which the rows are computed. Each worker derives its own rows
/// from `(start, end)`, which keeps the writes disjoint.
struct RowBuffer {
    ptr: *mut f32,
}

// SAFETY: the buffer is only read and written through disjoint row ranges,
// one per worker, and the encoder never hands the same rows to two workers.
unsafe impl Send for RowBuffer {}
unsafe impl Sync for RowBuffer {}

impl RowBuffer {
    fn new(values: &mut [f32]) -> Self {
        Self {
            ptr: values.as_mut_ptr(),
        }
    }

    /// The rows `start..end` of a buffer with `width` values per row.
    ///
    /// # Safety
    ///
    /// `start..end` must be a range this worker owns exclusively.
    unsafe fn rows(&self, start: usize, end: usize, width: usize) -> &mut [f32] {
        std::slice::from_raw_parts_mut(self.ptr.add(start * width), (end - start) * width)
    }

    /// `len` values starting at element `offset`.
    ///
    /// # Safety
    ///
    /// The range must belong to the worker that asks for it.
    unsafe fn window(&self, offset: usize, len: usize) -> &mut [f32] {
        std::slice::from_raw_parts_mut(self.ptr.add(offset), len)
    }
}

/// The read-only counterpart of [`RowBuffer`].
struct ConstRows {
    ptr: *const f32,
}

// SAFETY: the rows are only read, and every worker reads its own rows.
unsafe impl Send for ConstRows {}
unsafe impl Sync for ConstRows {}

impl ConstRows {
    fn new(values: &[f32]) -> Self {
        Self {
            ptr: values.as_ptr(),
        }
    }

    /// The rows `start..end` of a buffer with `width` values per row.
    ///
    /// # Safety
    ///
    /// `start..end` must be a range this worker owns exclusively.
    unsafe fn rows(&self, start: usize, end: usize, width: usize) -> &[f32] {
        std::slice::from_raw_parts(self.ptr.add(start * width), (end - start) * width)
    }

    /// `len` values starting at element `offset`.
    ///
    /// # Safety
    ///
    /// The range must belong to the worker that asks for it.
    unsafe fn window(&self, offset: usize, len: usize) -> &[f32] {
        std::slice::from_raw_parts(self.ptr.add(offset), len)
    }
}

/// Split `total` items across the pool's workers and run `body` on each
/// worker's share.
///
/// `body` receives the worker's index and its half-open item range. A pool
/// that is already running a job, or a single-threaded pool, runs the whole
/// range on the calling thread.
fn parallel_range<F>(pool: &ComputePool, total: usize, body: F)
where
    F: Fn(usize, usize, usize) + Sync,
{
    if total == 0 {
        return;
    }
    if pool.n_threads() <= 1 || pool.is_dispatching_here() {
        body(0, 0, total);
        return;
    }
    pool.compute(|ith, nth| {
        let (start, end) = crate::ops::kernel::f32::scalar::row_range(total, ith, nth);
        body(ith, start, end);
    });
}

/// Add a scaled projection and its bias to the residual stream.
fn add_residual(
    pool: &ComputePool,
    x: &mut [f32],
    down: &[f32],
    bias: &[f32],
    d: usize,
    rows: usize,
    scale: f32,
) {
    let x_buffer = RowBuffer::new(x);
    let down_rows = ConstRows::new(down);
    parallel_range(pool, rows, |_ith, start, end| {
        // SAFETY: each worker owns a disjoint row range.
        let x = unsafe { x_buffer.rows(start, end, d) };
        let down = unsafe { down_rows.rows(start, end, d) };
        for (row, down) in x.chunks_exact_mut(d).zip(down.chunks_exact(d)) {
            for i in 0..d {
                let value = down[i] + bias[i];
                row[i] += scale * value;
            }
        }
    });
}

/// Add a projection and its bias to the residual stream.
fn add_residual_bias(
    pool: &ComputePool,
    x: &mut [f32],
    projected: &[f32],
    bias: &[f32],
    d: usize,
    rows: usize,
) {
    let x_buffer = RowBuffer::new(x);
    let projected_rows = ConstRows::new(projected);
    parallel_range(pool, rows, |_ith, start, end| {
        // SAFETY: each worker owns a disjoint row range.
        let x = unsafe { x_buffer.rows(start, end, d) };
        let projected = unsafe { projected_rows.rows(start, end, d) };
        for (row, projected) in x.chunks_exact_mut(d).zip(projected.chunks_exact(d)) {
            for i in 0..d {
                row[i] += projected[i] + bias[i];
            }
        }
    });
}

/// The gate/up projection pair of a feed-forward block.
fn ffn_activation(
    pool: &ComputePool,
    gate: &mut [f32],
    up: &mut [f32],
    gate_bias: &[f32],
    up_bias: &[f32],
    ffn_dim: usize,
    rows: usize,
) {
    let gate_buffer = RowBuffer::new(gate);
    let up_buffer = RowBuffer::new(up);
    parallel_range(pool, rows, |_ith, start, end| {
        // SAFETY: each worker owns a disjoint row range.
        let gate = unsafe { gate_buffer.rows(start, end, ffn_dim) };
        let up = unsafe { up_buffer.rows(start, end, ffn_dim) };
        for (gate, up) in gate
            .chunks_exact_mut(ffn_dim)
            .zip(up.chunks_exact_mut(ffn_dim))
        {
            for i in 0..ffn_dim {
                gate[i] += gate_bias[i];
                up[i] += up_bias[i];
            }
        }
        silu_inplace(gate);
        for (gate, up) in gate.iter_mut().zip(up.iter()) {
            *gate *= *up;
        }
    });
}

impl Encoder {
    pub(crate) fn load(
        source: &dyn TensorSource,
        config: &EncoderConfig,
        policy: ComputePolicy,
        pool: Arc<ComputePool>,
    ) -> Result<Self, String> {
        let d = config.d_model;
        let ffn = config.ffn_dim;
        let mut specs = Vec::new();
        let subsampling = Subsampling {
            conv0: Conv2d::load(source, "enc.pre.conv.0", 1, 256, 3, 2, 1)?,
            conv2: Conv2d::load(source, "enc.pre.conv.2", 256, 256, 3, 2, 256)?,
            conv3: push(
                &mut specs,
                LinearSpec::pointwise_4d("enc.pre.conv.3.weight", 256, 256),
            ),
            conv3_bias: vector(source, "enc.pre.conv.3.bias", 256)?,
            conv5: Conv2d::load(source, "enc.pre.conv.5", 256, 256, 3, 2, 256)?,
            conv6: push(
                &mut specs,
                LinearSpec::pointwise_4d("enc.pre.conv.6.weight", 256, 256),
            ),
            conv6_bias: vector(source, "enc.pre.conv.6.bias", 256)?,
            out: push(&mut specs, LinearSpec::new("enc.pre.out.weight", 4096, d)),
            out_bias: vector(source, "enc.pre.out.bias", d)?,
        };

        let mut layers = Vec::with_capacity(config.n_layers);
        for layer in 0..config.n_layers {
            let src = format!("enc.blk.{layer}");
            let ff1 = format!("{src}.ff1");
            let ff2 = format!("{src}.ff2");
            layers.push(EncoderLayer {
                ff1_norm: vector(source, &format!("{ff1}.norm.weight"), d)?,
                ff1_gate: push(
                    &mut specs,
                    LinearSpec::new(format!("{ff1}.gate.weight"), d, ffn),
                ),
                ff1_gate_bias: vector(source, &format!("{ff1}.gate.bias"), ffn)?,
                ff1_up: push(
                    &mut specs,
                    LinearSpec::new(format!("{ff1}.up.weight"), d, ffn),
                ),
                ff1_up_bias: vector(source, &format!("{ff1}.up.bias"), ffn)?,
                ff1_down: push(
                    &mut specs,
                    LinearSpec::new(format!("{ff1}.down.weight"), ffn, d),
                ),
                ff1_down_bias: vector(source, &format!("{ff1}.down.bias"), d)?,
                attn_norm: vector(source, &format!("{src}.attn.norm.weight"), d)?,
                q: push(
                    &mut specs,
                    LinearSpec::new(format!("{src}.attn.q.weight"), d, d),
                ),
                k: push(
                    &mut specs,
                    LinearSpec::new(format!("{src}.attn.k.weight"), d, d),
                ),
                v: push(
                    &mut specs,
                    LinearSpec::new(format!("{src}.attn.v.weight"), d, d),
                ),
                q_norm: vector(
                    source,
                    &format!("{src}.attn.q_norm.weight"),
                    config.head_dim,
                )?,
                k_norm: vector(
                    source,
                    &format!("{src}.attn.k_norm.weight"),
                    config.head_dim,
                )?,
                out: push(
                    &mut specs,
                    LinearSpec::new(format!("{src}.attn.out.weight"), d, d),
                ),
                out_bias: vector(source, &format!("{src}.attn.out.bias"), d)?,
                conv_norm: vector(source, &format!("{src}.conv.norm.weight"), d)?,
                pw1: push(
                    &mut specs,
                    LinearSpec::pointwise(format!("{src}.conv.pw1.weight"), d, 2 * d),
                ),
                pw1_bias: vector(source, &format!("{src}.conv.pw1.bias"), 2 * d)?,
                dw_weight: load_f32_tensor(
                    source,
                    &format!("{src}.conv.dw.weight"),
                    &[config.conv_kernel as u64, 1, d as u64],
                )?,
                dw_bias: vector(source, &format!("{src}.conv.dw.bias"), d)?,
                bn_weight: vector(source, &format!("{src}.conv.bn.weight"), d)?,
                bn_bias: vector(source, &format!("{src}.conv.bn.bias"), d)?,
                bn_mean: vector(source, &format!("{src}.conv.bn.mean"), d)?,
                bn_var: vector(source, &format!("{src}.conv.bn.var"), d)?,
                pw2: push(
                    &mut specs,
                    LinearSpec::pointwise(format!("{src}.conv.pw2.weight"), d, d),
                ),
                pw2_bias: vector(source, &format!("{src}.conv.pw2.bias"), d)?,
                ff2_norm: vector(source, &format!("{ff2}.norm.weight"), d)?,
                ff2_gate: push(
                    &mut specs,
                    LinearSpec::new(format!("{ff2}.gate.weight"), d, ffn),
                ),
                ff2_gate_bias: vector(source, &format!("{ff2}.gate.bias"), ffn)?,
                ff2_up: push(
                    &mut specs,
                    LinearSpec::new(format!("{ff2}.up.weight"), d, ffn),
                ),
                ff2_up_bias: vector(source, &format!("{ff2}.up.bias"), ffn)?,
                ff2_down: push(
                    &mut specs,
                    LinearSpec::new(format!("{ff2}.down.weight"), ffn, d),
                ),
                ff2_down_bias: vector(source, &format!("{ff2}.down.bias"), d)?,
            });
        }
        let final_norm = vector(source, "enc.out_norm.weight", d)?;
        let linear = LinearSet::load(source, &specs, policy, pool.clone(), MAX_ROWS)?;
        Ok(Self {
            config: config.clone(),
            subsampling,
            layers,
            final_norm,
            linear,
            pool,
        })
    }

    /// The encoder's forward pass, keeping the states of the given layers.
    ///
    /// The alignment heads read the states of two blocks before the
    /// encoder's final norm, so the captures are the states as the layer
    /// leaves them.
    pub(crate) fn forward_captured(
        &self,
        features: &[f32],
        frames: usize,
        capture_layers: &[usize],
    ) -> Result<(Vec<f32>, usize, CapturedStates), String> {
        let d = self.config.d_model;
        let (mut x, t, f) = self
            .subsampling
            .conv0
            .forward(&self.pool, features, frames, 128);
        silu_inplace(&mut x);
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "pre.conv0",
            None,
            &[t, f, 256],
            &x,
        ));
        let (x2, t2, f2) = self.subsampling.conv2.forward(&self.pool, &x, t, f);
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "pre.conv2",
            None,
            &[t2, f2, 256],
            &x2,
        ));
        let rows = t2 * f2;
        let mut x = self.linear.run(self.subsampling.conv3, &x2, rows)?;
        add_row_bias(&mut x, 256, &self.subsampling.conv3_bias);
        silu_inplace(&mut x);
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "pre.conv3",
            None,
            &[rows, 256],
            &x,
        ));
        let (x5, t5, f5) = self.subsampling.conv5.forward(&self.pool, &x, t2, f2);
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "pre.conv5",
            None,
            &[t5, f5, 256],
            &x5,
        ));
        let rows = t5 * f5;
        let mut x = self.linear.run(self.subsampling.conv6, &x5, rows)?;
        add_row_bias(&mut x, 256, &self.subsampling.conv6_bias);
        silu_inplace(&mut x);
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "pre.conv6",
            None,
            &[rows, 256],
            &x,
        ));
        if f5 != 16 || t5 == 0 {
            return Err(format!(
                "Cohere ASR v2 subsampling produced an unexpected {t5}x{f5} map"
            ));
        }
        // The checkpoint flattens the 8x subsampled map as [time, channel,
        // frequency] (torch's `transpose(1, 2).reshape(T, C * F)`), while the
        // convolution kernels above keep [time, frequency, channel].
        let channels = 256;
        let mut flattened = vec![0.0f32; t5 * channels * f5];
        for time in 0..t5 {
            for channel in 0..channels {
                for frequency in 0..f5 {
                    flattened[(time * channels + channel) * f5 + frequency] =
                        x[(time * f5 + frequency) * channels + channel];
                }
            }
        }
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "pre.flat",
            None,
            &[t5, channels * f5],
            &flattened,
        ));
        let mut x = self.linear.run(self.subsampling.out, &flattened, t5)?;
        for row in 0..t5 {
            for (value, bias) in x[row * d..(row + 1) * d]
                .iter_mut()
                .zip(&self.subsampling.out_bias)
            {
                *value += bias;
            }
        }
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint("pre", None, &[t5, d], &x));
        let mut captured: CapturedStates = Vec::new();
        for (layer_index, layer) in self.layers.iter().enumerate() {
            self.forward_layer(layer, &mut x, t5)?;
            #[cfg(feature = "parity-trace")]
            crate::parity_trace::report(crate::parity_trace::checkpoint(
                &format!("blk_{layer_index}"),
                Some(layer_index),
                &[t5, d],
                &x,
            ));
            if capture_layers.contains(&layer_index) {
                captured.push((layer_index, x.clone()));
            }
        }
        let mut normed = vec![0.0f32; t5 * d];
        for row in 0..t5 {
            rms_norm(
                &x[row * d..(row + 1) * d],
                &self.final_norm,
                &mut normed[row * d..(row + 1) * d],
                self.config.rms_norm_eps,
            );
        }
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "enc",
            None,
            &[t5, d],
            &normed,
        ));
        Ok((normed, t5, captured))
    }

    fn forward_layer(&self, layer: &EncoderLayer, x: &mut [f32], t: usize) -> Result<(), String> {
        let d = self.config.d_model;
        let hd = self.config.head_dim;
        let heads = self.config.n_heads;
        let eps = self.config.rms_norm_eps;

        let mut normed = vec![0.0f32; t * d];
        for row in 0..t {
            rms_norm(
                &x[row * d..(row + 1) * d],
                &layer.ff1_norm,
                &mut normed[row * d..(row + 1) * d],
                eps,
            );
        }
        let mut gate = vec![0.0f32; t * self.config.ffn_dim];
        let mut up = vec![0.0f32; t * self.config.ffn_dim];
        self.linear.run_group(
            [layer.ff1_gate, layer.ff1_up],
            &normed,
            t,
            [&mut gate, &mut up],
        )?;
        ffn_activation(
            &self.pool,
            &mut gate,
            &mut up,
            &layer.ff1_gate_bias,
            &layer.ff1_up_bias,
            self.config.ffn_dim,
            t,
        );
        let down = self.linear.run(layer.ff1_down, &gate, t)?;
        add_residual(
            &self.pool,
            x,
            &down,
            &layer.ff1_down_bias,
            d,
            t,
            self.config.ff_residual_scale,
        );

        for row in 0..t {
            rms_norm(
                &x[row * d..(row + 1) * d],
                &layer.attn_norm,
                &mut normed[row * d..(row + 1) * d],
                eps,
            );
        }
        let mut q = vec![0.0f32; t * d];
        let mut k = vec![0.0f32; t * d];
        let mut v = vec![0.0f32; t * d];
        self.linear.run_group(
            [layer.q, layer.k, layer.v],
            &normed,
            t,
            [&mut q, &mut k, &mut v],
        )?;
        {
            let q_buffer = RowBuffer::new(&mut q);
            let k_buffer = RowBuffer::new(&mut k);
            let rope_theta = self.config.rope_theta;
            parallel_range(&self.pool, t, |_ith, start, end| {
                // SAFETY: each worker owns a disjoint row range.
                let q = unsafe { q_buffer.rows(start, end, d) };
                let k = unsafe { k_buffer.rows(start, end, d) };
                for offset in 0..end - start {
                    let row = start + offset;
                    let (q_row, k_row) = (
                        &mut q[offset * d..(offset + 1) * d],
                        &mut k[offset * d..(offset + 1) * d],
                    );
                    for head in 0..heads {
                        let head_start = head * hd;
                        crate::ops::norm::rms_norm_inplace(
                            &mut q_row[head_start..head_start + hd],
                            &layer.q_norm,
                            eps,
                        );
                        crate::ops::norm::rms_norm_inplace(
                            &mut k_row[head_start..head_start + hd],
                            &layer.k_norm,
                            eps,
                        );
                    }
                    // RoPE is per head; running it once per row over the whole
                    // row would rotate across head boundaries, so it is
                    // applied head by head.
                    for head in 0..heads {
                        let head_start = head * hd;
                        rope_neox_inplace(
                            &mut q_row[head_start..head_start + hd],
                            row,
                            hd,
                            rope_theta,
                        );
                        rope_neox_inplace(
                            &mut k_row[head_start..head_start + hd],
                            row,
                            hd,
                            rope_theta,
                        );
                    }
                }
            });
        }

        let scale = 1.0 / (hd as f32).sqrt();
        let mut attn = vec![0.0f32; t * d];
        {
            let attn_buffer = RowBuffer::new(&mut attn);
            let q_rows = ConstRows::new(&q);
            let k_rows = ConstRows::new(&k);
            let v_rows = ConstRows::new(&v);
            // Every (head, row) pair writes its own slice of the attention
            // output, so the pairs split across the pool's workers.
            parallel_range(&self.pool, heads * t, |_ith, start, end| {
                let mut scores = vec![0.0f32; t];
                for item in start..end {
                    let head = item / t;
                    let row = item % t;
                    // SAFETY: the windows stay inside the buffers.
                    let q_row = unsafe { q_rows.window(row * d + head * hd, hd) };
                    for (key_row, score) in scores.iter_mut().enumerate() {
                        let k_row = unsafe { k_rows.window(key_row * d + head * hd, hd) };
                        *score = dot_f32(q_row, k_row, hd) * scale;
                    }
                    softmax_inplace(&mut scores);
                    // SAFETY: each worker owns the (head, row) slices it
                    // writes.
                    let out = unsafe { attn_buffer.window(row * d + head * hd, hd) };
                    for (key_row, &probability) in scores.iter().enumerate() {
                        let v_row = unsafe { v_rows.window(key_row * d + head * hd, hd) };
                        for (out, &value) in out.iter_mut().zip(v_row) {
                            *out = value.mul_add(probability, *out);
                        }
                    }
                }
            });
        }
        let projected = self.linear.run(layer.out, &attn, t)?;
        add_residual_bias(&self.pool, x, &projected, &layer.out_bias, d, t);

        for row in 0..t {
            rms_norm(
                &x[row * d..(row + 1) * d],
                &layer.conv_norm,
                &mut normed[row * d..(row + 1) * d],
                eps,
            );
        }
        let mut pw1 = self.linear.run(layer.pw1, &normed, t)?;
        // The pointwise convolution projects every row to `2 * d` values.
        // The gated activation keeps the first `d` values and scales them by
        // the sigmoid of the second `d` values, and the depthwise
        // convolution then reads the result as a compact `[time, channel]`
        // map. The gated values are therefore written to their own buffer
        // instead of over the projection they are read from.
        let mut gated = vec![0.0f32; t * d];
        {
            let pw1_buffer = RowBuffer::new(&mut pw1);
            let bias = &layer.pw1_bias;
            parallel_range(&self.pool, t, |_ith, start, end| {
                // SAFETY: each worker owns a disjoint row range.
                let rows = unsafe { pw1_buffer.rows(start, end, 2 * d) };
                for row in rows.chunks_exact_mut(2 * d) {
                    for i in 0..2 * d {
                        row[i] += bias[i];
                    }
                }
            });
            let gated_buffer = RowBuffer::new(&mut gated);
            let pw1_rows = ConstRows::new(&pw1);
            parallel_range(&self.pool, t, |_ith, start, end| {
                // SAFETY: each worker owns a disjoint row range.
                let gated = unsafe { gated_buffer.rows(start, end, d) };
                let pw1 = unsafe { pw1_rows.rows(start, end, 2 * d) };
                for (offset, row) in pw1.chunks_exact(2 * d).enumerate() {
                    for i in 0..d {
                        let gate = 1.0 / (1.0 + (-row[d + i]).exp());
                        gated[offset * d + i] = row[i] * gate;
                    }
                }
            });
        }
        let mut conv = vec![0.0f32; t * d];
        let kernel = self.config.conv_kernel;
        let pad = kernel / 2;
        {
            let conv_buffer = RowBuffer::new(&mut conv);
            let pw1_rows = ConstRows::new(&gated);
            parallel_range(&self.pool, t, |_ith, start, end| {
                // SAFETY: each worker owns a disjoint row range.
                let conv = unsafe { conv_buffer.rows(start, end, d) };
                for offset in 0..end - start {
                    let row = start + offset;
                    for channel in 0..d {
                        let mut sum = layer.dw_bias[channel];
                        for k in 0..kernel {
                            let source = row as isize + k as isize - pad as isize;
                            if source < 0 || source >= t as isize {
                                continue;
                            }
                            // SAFETY: the window stays inside the buffer.
                            let value =
                                unsafe { pw1_rows.window(source as usize * d + channel, 1)[0] };
                            // GGUF reverses `[channels, 1, kernel]` to
                            // `[kernel, 1, channels]` but keeps PyTorch's raw
                            // order.
                            sum = layer.dw_weight[channel * kernel + k].mul_add(value, sum);
                        }
                        let mean = layer.bn_mean[channel];
                        let variance = layer.bn_var[channel] + 1e-5;
                        let normalized = (sum - mean) / variance.sqrt() * layer.bn_weight[channel]
                            + layer.bn_bias[channel];
                        conv[offset * d + channel] = normalized;
                    }
                }
            });
        }
        silu_inplace(&mut conv);
        let projected = self.linear.run(layer.pw2, &conv, t)?;
        add_residual_bias(&self.pool, x, &projected, &layer.pw2_bias, d, t);

        for row in 0..t {
            rms_norm(
                &x[row * d..(row + 1) * d],
                &layer.ff2_norm,
                &mut normed[row * d..(row + 1) * d],
                eps,
            );
        }
        let mut gate = vec![0.0f32; t * self.config.ffn_dim];
        let mut up = vec![0.0f32; t * self.config.ffn_dim];
        self.linear.run_group(
            [layer.ff2_gate, layer.ff2_up],
            &normed,
            t,
            [&mut gate, &mut up],
        )?;
        ffn_activation(
            &self.pool,
            &mut gate,
            &mut up,
            &layer.ff2_gate_bias,
            &layer.ff2_up_bias,
            self.config.ffn_dim,
            t,
        );
        let down = self.linear.run(layer.ff2_down, &gate, t)?;
        add_residual(
            &self.pool,
            x,
            &down,
            &layer.ff2_down_bias,
            d,
            t,
            self.config.ff_residual_scale,
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::add_row_bias;

    #[test]
    fn subsampling_pointwise_bias_applies_to_every_row() {
        let mut values = vec![0.0f32; 3 * 2];
        add_row_bias(&mut values, 2, &[1.0, -2.0]);
        assert_eq!(values, [1.0, -2.0, 1.0, -2.0, 1.0, -2.0]);
    }
}
