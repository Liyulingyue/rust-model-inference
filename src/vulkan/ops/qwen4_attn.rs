//! The attention projections of Qwen4, on the device.
//!
//! The dense attention of a block is three projections of the block input:
//! the queries, the keys and the values. Their weights are the bulk of
//! the layer's traffic -- 730 MB per token for the whole model -- and the
//! host spends 24 ms per token on them, because it dequantises the Q8_0
//! blocks into floats before every multiply. The device does the same dot
//! product with an int8 pipeline, and it does it while the host does the
//! attention itself.
//!
//! Only the projections move. The normalisation, the rotary embedding, the
//! key-value cache and the reduction over the cache stay on the host, so
//! the device hands back the same three buffers the host would have
//! filled, in the same layout.

use super::{
    f32_region, region, ArenaRegion, BatchedLinearLayout, BatchedLinearRuntime, GpuMatmulSpec,
    GpuWeightFormat, OperatorBindings, TokenCommands, VulkanError,
};
use crate::ops::kernel::Weight;
use crate::vulkan::dense::UploadedBuffers;
use crate::vulkan::GpuBuffer;
use crate::vulkan::VulkanContext;

/// The projections of one layer, borrowed from the model.
pub(crate) struct AttentionLayerInput<'a> {
    pub q: &'a Weight<'a>,
    pub k: &'a Weight<'a>,
    pub v: &'a Weight<'a>,
}

/// One layer's bound weights. A layer without dense attention has none.
struct AttentionLayer {
    q: Option<AttentionProjection>,
    k: Option<AttentionProjection>,
    v: Option<AttentionProjection>,
}

/// The attention projections of a model, resident on the device.
pub(crate) struct AttentionRuntime {
    runtime: BatchedLinearRuntime,
    #[allow(dead_code)]
    buffers: UploadedBuffers,
    rows: usize,
    width: usize,
    q_dim: usize,
    k_dim: usize,
    v_dim: usize,
    layers: Vec<AttentionLayer>,
    q: ArenaRegion,
    k: ArenaRegion,
    v: ArenaRegion,
    q8k: ArenaRegion,
    q8k_scales: ArenaRegion,
    q4_1_input_sums: ArenaRegion,
}

/// The plan of an attention runtime: its layout and its regions.
///
/// The plan is pure: it needs the shapes but no device, so the chain can
/// lay four runtimes out in one shared arena before any of them is built.
pub(crate) struct AttentionPlan {
    layout: BatchedLinearLayout,
    q_dim: usize,
    k_dim: usize,
    v_dim: usize,
    q8k: ArenaRegion,
    q8k_scales: ArenaRegion,
    q4_1_input_sums: ArenaRegion,
    capacity: usize,
}

impl AttentionPlan {
    /// The bytes this runtime takes in the arena.
    pub(crate) fn size(&self) -> usize {
        self.layout.size
    }
}

impl AttentionRuntime {
    /// Build the runtime for `layers` layers of dense attention.
    /// The layers are indexed like the trunk's layers: a layer without
    /// dense attention (a GDN layer) has no projections, and the trunk's
    /// index is the index here.
    pub(crate) fn new(
        context: &'static VulkanContext,
        rows: usize,
        width: usize,
        layers: &[Option<AttentionLayerInput<'_>>],
    ) -> Result<Self, VulkanError> {
        let plan = Self::plan(context, 0, rows, width, layers)?;
        Self::build(context, plan, rows, width, layers, None)
    }

    /// The layout and the regions of an attention runtime, starting at
    /// `base` bytes into the arena.
    pub(crate) fn plan(
        context: &'static VulkanContext,
        base: usize,
        rows: usize,
        width: usize,
        layers: &[Option<AttentionLayerInput<'_>>],
    ) -> Result<AttentionPlan, VulkanError> {
        let first = layers.iter().flatten().next().ok_or_else(|| {
            VulkanError::UnsupportedShape("the model has no dense attention".into())
        })?;
        if rows == 0 || width == 0 {
            return Err(VulkanError::UnsupportedShape(
                "invalid attention projection dimensions".into(),
            ));
        }
        let q_dim = first.q.n_out;
        let k_dim = first.k.n_out;
        let v_dim = first.v.n_out;
        // The three outputs share one slot each: the widest of them sets
        // the stride.
        let widest = q_dim.max(k_dim).max(v_dim);
        let mut layout = BatchedLinearLayout::with_output_slots_at(base, rows, width, widest, 3)?;
        // The Q8_K scratch and the Q4_1 sums are the two the projections
        // fall back to; the layout holds the Q8_0 one.
        let quant_rows = rows * width.div_ceil(4) * 4;
        let q8k = region(&mut layout.size, quant_rows)?;
        let q8k_scales = f32_region(&mut layout.size, rows * width.div_ceil(256))?;
        let q4_1_input_sums = f32_region(&mut layout.size, rows * width.div_ceil(32))?;
        let capacity = layers.len() * 3 + 8;
        Ok(AttentionPlan {
            layout,
            q_dim,
            k_dim,
            v_dim,
            q8k,
            q8k_scales,
            q4_1_input_sums,
            capacity,
        })
    }

    /// Build the runtime of the attention projections.
    ///
    /// `arena` is the shared buffer when the chain gives one: the four
    /// runtimes of the chain then hand regions to each other instead of
    /// copying them.
    pub(crate) fn build(
        context: &'static VulkanContext,
        plan: AttentionPlan,
        rows: usize,
        width: usize,
        layers: &[Option<AttentionLayerInput<'_>>],
        arena: Option<GpuBuffer>,
    ) -> Result<Self, VulkanError> {
        let AttentionPlan {
            layout,
            q_dim,
            k_dim,
            v_dim,
            q8k,
            q8k_scales,
            q4_1_input_sums,
            capacity,
        } = plan;
        let mut runtime = match arena {
            Some(arena) => BatchedLinearRuntime::with_layout_in(context, layout, capacity, arena)?,
            None => BatchedLinearRuntime::with_layout(context, layout, capacity)?,
        };
        let mut buffers = UploadedBuffers::new(context);
        let mut built = Vec::with_capacity(layers.len());
        for layer in layers {
            let Some(layer) = layer else {
                built.push(AttentionLayer {
                    q: None,
                    k: None,
                    v: None,
                });
                continue;
            };
            if layer.q.n_in != width || layer.k.n_in != width || layer.v.n_in != width {
                return Err(VulkanError::UnsupportedShape(
                    "attention projection input width disagrees with the block".into(),
                ));
            }
            built.push(AttentionLayer {
                q: Some(bind(context, &mut runtime.ops, &mut buffers, layer.q)?),
                k: Some(bind(context, &mut runtime.ops, &mut buffers, layer.k)?),
                v: Some(bind(context, &mut runtime.ops, &mut buffers, layer.v)?),
            });
        }
        let layout = &runtime.layout;
        Ok(Self {
            q: layout.output_slot(0)?,
            k: layout.output_slot(1)?,
            v: layout.output_slot(2)?,
            runtime,
            buffers,
            rows,
            width,
            q_dim,
            k_dim,
            v_dim,
            layers: built,
            q8k,
            q8k_scales,
            q4_1_input_sums,
        })
    }

    /// Point the block input at another region of the shared arena.
    ///
    /// The chain gives the mixer and the attention one arena, so the mixed
    /// row the mixer writes is the row the projections read.
    pub(crate) fn set_input(&mut self, region: ArenaRegion) {
        self.runtime.layout.input = region;
    }

    /// The block input, as the device sees it.
    pub(crate) fn input(&self) -> ArenaRegion {
        self.runtime.layout.input
    }

    /// The arena this runtime records into.
    pub(crate) fn arena(&self) -> &super::Qwen3Ops<'_> {
        self.runtime.ops()
    }

    /// Write the block input into the arena.
    pub(crate) fn write_input(&self, values: &[f32]) -> Result<(), VulkanError> {
        self.runtime.ops.write_f32(self.input(), values)
    }

    /// Record the projections of one layer.
    ///
    /// The input is already in the arena: the caller writes it there.
    pub(crate) fn record(
        &self,
        commands: &TokenCommands<'_>,
        layer: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let bound = self
            .layers
            .get(layer)
            .ok_or_else(|| VulkanError::UnsupportedShape("no such attention layer".into()))?;
        if rows == 0 || rows > self.rows {
            return Err(VulkanError::UnsupportedShape(
                "invalid attention row count".into(),
            ));
        }
        let input = self.runtime.layout.input;
        for (projection, region, width) in [
            (bound.q.as_ref(), self.q, self.q_dim),
            (bound.k.as_ref(), self.k, self.k_dim),
            (bound.v.as_ref(), self.v, self.v_dim),
        ] {
            let Some(projection) = projection else {
                return Err(VulkanError::UnsupportedShape(
                    "the layer has no dense attention".into(),
                ));
            };
            self.record_projection(commands, projection, input, region, width, rows)?;
        }
        Ok(())
    }

    /// Read the projections back.
    pub(crate) fn read(
        &self,
        rows: usize,
        q: &mut [f32],
        k: &mut [f32],
        v: &mut [f32],
    ) -> Result<(), VulkanError> {
        self.runtime
            .ops
            .read_f32_into(self.q, &mut q[..rows * self.q_dim])?;
        self.runtime
            .ops
            .read_f32_into(self.k, &mut k[..rows * self.k_dim])?;
        self.runtime
            .ops
            .read_f32_into(self.v, &mut v[..rows * self.v_dim])?;
        Ok(())
    }

    fn record_projection(
        &self,
        commands: &TokenCommands<'_>,
        projection: &AttentionProjection,
        input: ArenaRegion,
        output: ArenaRegion,
        width: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let layout = &self.runtime.layout;
        let outputs = [(output, width, width * 4)];
        match projection {
            AttentionProjection::Block(bindings) => self.runtime.ops.record_weight_matmul_rows(
                commands,
                *bindings,
                input,
                layout.q8,
                layout.scales,
                layout.sums,
                self.q8k,
                self.q8k_scales,
                &outputs,
                self.width,
                rows,
                self.width,
            ),
            AttentionProjection::Flat(flat) => flat.record(
                self.runtime.ops(),
                commands,
                layout.size,
                input,
                layout.q8,
                layout.scales,
                layout.sums,
                output,
                rows,
                self.width,
            ),
        }
    }
}

/// One projection of the attention, in the layout it is read in.
///
/// The queries read their weights in the flat layout, where a warp walks
/// a row as one stream; the keys and the values -- two heads of 256, so
/// 512 outputs -- stay in ggml's own layout, because the flat one has
/// nothing to gain on that few output rows.
enum AttentionProjection {
    /// ggml's own layout, read by the shared matmul.
    Block(OperatorBindings),
    /// The flat layout, read by the flat projection.
    Flat(super::qwen4_flat::FlatProjection),
}

/// Upload one weight and bind it.
///
/// The projection reads the weight in the flat layout when the shape
/// wants it: the queries read 2.7 times faster that way. The flat copy
/// is made on the host when the weight is uploaded, and only that copy is
/// kept, so the device holds one copy of the weight and not two.
fn bind(
    context: &'static VulkanContext,
    ops: &mut super::Qwen3Ops<'_>,
    buffers: &mut UploadedBuffers,
    weight: &Weight<'_>,
) -> Result<AttentionProjection, VulkanError> {
    let format = GpuMatmulSpec::prepared(weight)?;
    let bytes = weight.kernel.device_weight_bytes().ok_or_else(|| {
        VulkanError::UnsupportedShape("attention weight has no device bytes".into())
    })?;
    let (n_in, n_out) = (weight.n_in, weight.n_out);
    if format.format == GpuWeightFormat::Q8_0 && super::qwen4_flat::flat_layout(n_out, n_in) {
        return Ok(AttentionProjection::Flat(
            super::qwen4_flat::FlatProjection::new(context, ops, &bytes, n_in, n_out)?,
        ));
    }
    let buffer = buffers.upload(&bytes)?;
    Ok(AttentionProjection::Block(ops.bind_weight_buffers_mode(
        &[buffer],
        &[format.format],
        format.mode,
    )?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::thread_pool::ComputePool;
    use crate::ops::kernel::{PreparedRows, QuantizedTensor};

    fn context() -> &'static VulkanContext {
        crate::compute::ComputePolicy::Auto
            .context()
            .unwrap()
            .expect("requires Vulkan device")
    }

    /// One Q8_0 matrix of `n_in` by `n_out` elements.
    fn q8_matrix(n_in: usize, n_out: usize, seed: usize) -> Vec<u8> {
        let mut packed = Vec::with_capacity(n_out * n_in / 32 * 34);
        for row in 0..n_out {
            for block in 0..n_in / 32 {
                let scale = [0x1800u16, 0x1c00, 0x2000, 0x2400][(row + block + seed) % 4];
                packed.extend_from_slice(&scale.to_le_bytes());
                for i in 0..32 {
                    let code = (13 * row + 7 * block + 17 * i + 3 * row * block + 5 * seed) % 41;
                    packed.push((code as i8 - 20) as u8);
                }
            }
        }
        packed
    }

    /// The device's projections against the host's.
    ///
    /// The shapes are Qwen4's: the block input is 2048 wide, the queries
    /// are the fused query-and-gate projection (4096 wide), and the keys
    /// and the values are 2048 wide.
    #[test]
    #[ignore = "requires a physical Vulkan device"]
    fn the_projections_match_the_host() {
        let context = context();
        let (width, q_dim, k_dim, v_dim) = (2048usize, 4096usize, 2048usize, 2048usize);
        for rows in [1usize, 2] {
            let q_bytes = q8_matrix(width, q_dim, 1);
            let k_bytes = q8_matrix(width, k_dim, 5);
            let v_bytes = q8_matrix(width, v_dim, 11);
            let q = Weight::from_quantized(QuantizedTensor::from_bytes(
                &q_bytes,
                crate::GGMLType::Q8_0,
                width,
                q_dim,
            ));
            let k = Weight::from_quantized(QuantizedTensor::from_bytes(
                &k_bytes,
                crate::GGMLType::Q8_0,
                width,
                k_dim,
            ));
            let v = Weight::from_quantized(QuantizedTensor::from_bytes(
                &v_bytes,
                crate::GGMLType::Q8_0,
                width,
                v_dim,
            ));
            let layers = vec![Some(AttentionLayerInput {
                q: &q,
                k: &k,
                v: &v,
            })];
            let runtime = AttentionRuntime::new(context, rows, width, &layers).unwrap();
            let input: Vec<f32> = (0..rows * width).map(|i| (0.31 * i as f32).sin()).collect();
            runtime.write_input(&input).unwrap();
            let commands = TokenCommands::begin(context).unwrap();
            runtime.record(&commands, 0, rows).unwrap();
            commands.submit_and_wait().unwrap();
            let mut got_q = vec![0.0f32; rows * q_dim];
            let mut got_k = vec![0.0f32; rows * k_dim];
            let mut got_v = vec![0.0f32; rows * v_dim];
            runtime
                .read(rows, &mut got_q, &mut got_k, &mut got_v)
                .unwrap();

            // The host, on the same weights.
            let pool = ComputePool::new(4);
            let mut prepared = PreparedRows::new(rows, width);
            prepared.prepare(&input, rows, width, true, false).unwrap();
            let mut want_q = vec![0.0f32; rows * q_dim];
            let mut want_k = vec![0.0f32; rows * k_dim];
            let mut want_v = vec![0.0f32; rows * v_dim];
            prepared
                .matmul_group(
                    &input,
                    [
                        (&q, &mut want_q[..]),
                        (&k, &mut want_k[..]),
                        (&v, &mut want_v[..]),
                    ],
                    &pool,
                )
                .unwrap();

            for (name, got, want) in [
                ("query", &got_q, &want_q),
                ("key", &got_k, &want_k),
                ("value", &got_v, &want_v),
            ] {
                let worst = got
                    .iter()
                    .zip(want.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "{name} projection (rows={rows}): worst_max_abs={worst:.6e} \
                     (device {} vs host {})",
                    got[0], want[0]
                );
                assert!(worst < 1e-3, "the {name} projections disagree: {worst}");
            }
        }
    }
}
