//! Qwen4's dense projections, reading their weights in the flat layout.
//!
//! # Why a second layout
//!
//! The device reads a Q8_0 weight in ggml's own layout: one output row
//! after the other, every row a run of 34-byte blocks (an f16 scale and
//! 32 int8 values). A warp that gives one lane one output row then reads
//! 32 sectors that are one row apart, and every 4-byte payload load
//! straddles a block boundary. The memory system serves nine times the
//! traffic it has to, and the dense projections of Qwen4-35B-A3B are
//! 1.5 GB a token: the recurrent layers alone read 33.7 MB a layer.
//!
//! The **flat** layout puts the quantized values of a row in one run and
//! the scales of the row in a second run, so the lanes of a warp walk the
//! row as one stream and a read is 128 bytes in one cache line. The
//! routed experts already read their weights that way, and the dense
//! projections gain 2.7 to 3.4 times the rate where the row is long
//! enough (see `qwen4_dense_layouts_on_the_model_shapes`).
//!
//! # What it costs
//!
//! The flat kernel gives the reduction axis of a row to the lanes of a
//! workgroup, and the lanes add their partial sums in a fixed tree. The
//! host adds the blocks of a row one after the other, so the two sums
//! differ in the last bits of every row: 1.2e-6 against the host on the
//! recurrent layers' shapes. That is the same trade the hyper-connection's
//! split-K kernel makes, and it is why the layout is **opt-in**:
//! `RMI_QWEN4_VULKAN_FLAT=1` turns it on, `0` keeps the block layout.
//!
//! The layout that keeps the host's order is the **transposed** one
//! ([`crate::vulkan::q8_layout`]): it moves the bytes without moving the
//! reduction, so the result is bit-for-bit the host's. On this box it is
//! 0.66 to 1.12 times the block layout's rate, and it collapses on the
//! mixer's low-rank projection, so the flat layout is the one that pays.
//!
//! # What it does not change
//!
//! The layout moves bytes; it computes nothing. Every block keeps its
//! scale and its 32 payload bytes, so the layout is a permutation of the
//! input: [`crate::vulkan::q8_layout`] checks that the round trip returns
//! the same bytes. The GGUF on disk is never touched: the copy is made on
//! the host when the weight is uploaded, and only the flat copy is kept,
//! so the device holds one copy of the weight and not two.
//!
//! The activation is quantized exactly the way the block path quantizes
//! it -- the same kernel, the same bytes -- so the only thing the layout
//! changes is the order the products are added in.

use super::{
    as_u32, f32_bytes, ArenaRegion, GpuMatmulMode, GpuWeightFormat, OperatorBindings,
    TokenCommands, VulkanError,
};
// The standalone runtime below is the benchmark's own; the model's
// runtimes bring their own arena.
#[cfg(test)]
use super::{f32_region, region, BatchedLinearLayout, BatchedLinearRuntime};

/// The flat projection kernel: one warp per output row, reading the flat
/// layout. It is the same shader the routed experts use, in its dense
/// mode (`expert_count == 0`).
const FLAT_GEMV: &[u8] = include_bytes!("../../../shaders/bin/q8_expert_flat.spv");

/// Whether a dense projection of this width reads the flat layout.
///
/// The choice is per shape, not global: the recurrent layers' three
/// projections read 2.7 to 3.4 times faster in the flat layout, and the
/// mixer's low-rank projection -- 256 outputs for 8192 inputs -- reads
/// slower, because a warp then walks a row of 8192 values to produce one
/// of 256 results. The environment variable overrides the choice, so a
/// run can be pinned to either layout.
pub(crate) fn flat_layout(n_out: usize, n_in: usize) -> bool {
    match std::env::var("RMI_QWEN4_VULKAN_FLAT").as_deref() {
        Ok("1") => return true,
        Ok("0") => return false,
        _ => {}
    }
    // The flat layout wants a row long enough for a warp to walk it and
    // enough output rows to keep the device busy.
    n_in >= 2048 && n_out >= 1024
}

/// The flat projection kernel, ready to be recorded into an arena.
pub(crate) struct FlatProjection {
    /// The shader pipeline, owned by the arena that records it.
    pipeline: usize,
    /// The weight buffer, bound in the flat layout.
    bindings: OperatorBindings,
    /// The width of the projection's input.
    n_in: usize,
    /// The number of output rows.
    n_out: usize,
}

impl FlatProjection {
    /// Build the projection and upload its weight.
    ///
    /// `weight` holds the Q8_0 blocks of the matrix in ggml's own layout:
    /// `n_out` rows of `n_in / 32` blocks. The bytes are rewritten into
    /// the flat layout on the host, at upload time, and only that copy is
    /// kept.
    ///
    /// The shader belongs to the arena that records the projection, so
    /// the arena has to be the one that owns the pipeline list.
    pub(crate) fn new(
        context: &'static super::super::VulkanContext,
        ops: &mut super::Qwen3Ops<'_>,
        weight: &[u8],
        n_in: usize,
        n_out: usize,
    ) -> Result<Self, VulkanError> {
        if n_in == 0 || n_out == 0 || !n_in.is_multiple_of(32) {
            return Err(VulkanError::UnsupportedShape(
                "invalid flat projection dimensions".into(),
            ));
        }
        let bytes = n_out
            .checked_mul(n_in / 32)
            .and_then(|blocks| blocks.checked_mul(34))
            .ok_or(VulkanError::OutOfMemory)?;
        if weight.len() != bytes {
            return Err(VulkanError::UnsupportedShape(
                "flat projection weight has the wrong size".into(),
            ));
        }
        let buffer = unsafe { context.upload_flat_q8_0(weight, n_in, n_out)? };
        let bindings = ops.bind_weight_buffers(&[buffer], &[GpuWeightFormat::Q8_0])?;
        // The shader is compiled once per arena, not once per projection:
        // Qwen4-35B-A3B has ninety of them.
        let pipeline = ops.shared_shader(FLAT_GEMV)?;
        Ok(Self {
            pipeline,
            bindings,
            n_in,
            n_out,
        })
    }

    /// Record the projection.
    ///
    /// The activation is quantized the way the block path quantizes it --
    /// the same kernel and the same bytes -- so the only difference
    /// between the two paths is the order the products are added in.
    ///
    /// The scratch is the caller's: the projection writes its quantized
    /// activation into the scratch and its result into the output.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &self,
        ops: &super::Qwen3Ops<'_>,
        commands: &TokenCommands<'_>,
        arena_size: usize,
        input: ArenaRegion,
        q8: ArenaRegion,
        scales: ArenaRegion,
        sums: ArenaRegion,
        output: ArenaRegion,
        rows: usize,
        input_stride: usize,
    ) -> Result<(), VulkanError> {
        self.record_inner(
            ops,
            commands,
            arena_size,
            input,
            q8,
            scales,
            sums,
            output,
            rows,
            input_stride,
            false,
            true,
        )
    }

    /// The same projection without the barriers that would wait for it.
    ///
    /// The caller has to put a barrier before anything that reads what
    /// this projection writes, and the projection must not share its
    /// scratch with another one: the quantization it records writes the
    /// scratch, so two projections sharing it would race.
    pub(crate) fn record_deferred(
        &self,
        ops: &super::Qwen3Ops<'_>,
        commands: &TokenCommands<'_>,
        arena_size: usize,
        input: ArenaRegion,
        q8: ArenaRegion,
        scales: ArenaRegion,
        sums: ArenaRegion,
        output: ArenaRegion,
        rows: usize,
        input_stride: usize,
    ) -> Result<(), VulkanError> {
        self.record_inner(
            ops,
            commands,
            arena_size,
            input,
            q8,
            scales,
            sums,
            output,
            rows,
            input_stride,
            true,
            true,
        )
    }

    /// The projection without the quantization and without the barriers.
    ///
    /// The caller quantized the activation already: it reads the Q8_0
    /// region and skips the quantization dispatch. The caller has to put a
    /// barrier before anything that reads what this projection writes.
    pub(crate) fn record_prepared_deferred(
        &self,
        ops: &super::Qwen3Ops<'_>,
        commands: &TokenCommands<'_>,
        arena_size: usize,
        input: ArenaRegion,
        q8: ArenaRegion,
        scales: ArenaRegion,
        sums: ArenaRegion,
        output: ArenaRegion,
        rows: usize,
        input_stride: usize,
    ) -> Result<(), VulkanError> {
        self.record_inner(
            ops,
            commands,
            arena_size,
            input,
            q8,
            scales,
            sums,
            output,
            rows,
            input_stride,
            true,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_inner(
        &self,
        ops: &super::Qwen3Ops<'_>,
        commands: &TokenCommands<'_>,
        arena_size: usize,
        input: ArenaRegion,
        q8: ArenaRegion,
        scales: ArenaRegion,
        sums: ArenaRegion,
        output: ArenaRegion,
        rows: usize,
        input_stride: usize,
        deferred: bool,
        quantize: bool,
    ) -> Result<(), VulkanError> {
        let blocks = self.n_in / 32;
        // The activation is quantized once, into the Q8_0 scratch.
        if quantize {
            let (quantize, push, dispatch) = ops.block_q8_quantization(
                GpuMatmulMode::Prepared,
                input,
                q8,
                scales,
                sums,
                self.n_in,
                rows,
                input_stride,
            )?;
            if deferred {
                ops.record_linear_dispatch_deferred(
                    commands,
                    quantize,
                    ops.arena_bindings,
                    &push,
                    dispatch,
                );
            } else {
                ops.record_linear_dispatch(commands, quantize, ops.arena_bindings, &push, dispatch);
            }
        }

        // The lanes of a warp split the reduction axis of a row, so the
        // row's weights are read as one stream. A row of 64 blocks wants
        // 32 lanes; a shorter one wants as many as it has blocks.
        let lanes_per_row = blocks.clamp(1, 32);
        let rows_per_group = 64 / lanes_per_row;
        let mut push = [0u32; 23];
        push[0] = super::row_word(
            arena_size,
            q8,
            rows,
            self.n_in,
            self.n_in,
            "Qwen4 flat projection activation",
        )?;
        push[1] = super::row_word(
            arena_size,
            scales,
            rows,
            f32_bytes(self.n_in / 32)?,
            f32_bytes(self.n_in / 32)?,
            "Qwen4 flat projection scales",
        )?;
        push[2] = as_u32(self.n_in, "Qwen4 flat projection width")?;
        push[3] = as_u32(blocks, "Qwen4 flat projection blocks")?;
        push[4] = super::row_word(
            arena_size,
            output,
            rows,
            f32_bytes(self.n_out)?,
            f32_bytes(self.n_out)?,
            "Qwen4 flat projection output",
        )?;
        push[5] = as_u32(self.n_out, "Qwen4 flat projection rows")?;
        push[6] = as_u32(self.n_out, "Qwen4 flat projection stride")?;
        push[10] = as_u32(1, "Qwen4 flat projection groups")?;
        push[11] = as_u32(lanes_per_row, "Qwen4 flat projection lanes")?;
        push[12] = as_u32(rows, "Qwen4 flat projection token rows")?;
        push[13] = as_u32(self.n_in / 4, "Qwen4 flat projection stride")?;
        push[14] = as_u32(self.n_in / 32, "Qwen4 flat projection scale stride")?;
        // No experts: this is a dense projection, so the kernel reads the
        // row itself instead of indexing a table of them.
        push[15] = 0;
        push[17] = 0;
        push[20] = as_u32(self.n_out, "Qwen4 flat projection output slot")?;
        // The weights are the flat layout: the data run, then the scales.
        push[21] = 0;
        push[22] = as_u32(
            crate::vulkan::q8_layout::flat_scale_offset(self.n_in, self.n_out),
            "Qwen4 flat projection scale offset",
        )?;
        let groups = self.n_out.div_ceil(rows_per_group);
        let dispatch = [
            as_u32(groups, "Qwen4 flat projection dispatch")?,
            1,
            as_u32(rows, "Qwen4 flat projection tokens")?,
        ];
        if deferred {
            ops.record_custom_deferred(
                commands,
                self.pipeline,
                // The weight buffer has to be bound: the kernel reads the flat
                // layout from it, not from the arena.
                Some(self.bindings),
                &push,
                dispatch,
            )?;
        } else {
            ops.record_custom(
                commands,
                self.pipeline,
                // The weight buffer has to be bound: the kernel reads the flat
                // layout from it, not from the arena.
                Some(self.bindings),
                &push,
                dispatch,
            )?;
        }
        Ok(())
    }
}

/// A dense projection of one matrix, resident on the device.
///
/// The runtime owns the arena, the weight and the result, so a caller
/// that has one projection -- a benchmark, or a model whose only dense
/// projection is this one -- does not have to wire the pieces itself.
#[cfg(test)]
pub(crate) struct FlatDenseRuntime {
    runtime: BatchedLinearRuntime,
    /// The projection itself.
    projection: FlatProjection,
    /// The quantized activation of the projection.
    q8: ArenaRegion,
    /// The scales of the quantized activation.
    scales: ArenaRegion,
    /// The sums of the quantized activation.
    sums: ArenaRegion,
    /// The output of the projection.
    output: ArenaRegion,
    /// The input of the projection.
    input: ArenaRegion,
}

#[cfg(test)]
impl FlatDenseRuntime {
    /// Build the runtime for one dense projection.
    pub(crate) fn new(
        context: &'static super::super::VulkanContext,
        rows: usize,
        weight: &[u8],
        n_in: usize,
        n_out: usize,
    ) -> Result<Self, VulkanError> {
        if rows == 0 {
            return Err(VulkanError::UnsupportedShape(
                "invalid flat projection dimensions".into(),
            ));
        }
        // The layout holds the input row, the Q8_0 scratch the projection
        // quantizes it into, and the output.
        let mut layout = BatchedLinearLayout::new(rows, n_in, n_out)?;
        let input = layout.input;
        let q8 = region(&mut layout.size, rows * n_in)?;
        let scales = f32_region(&mut layout.size, rows * n_in / 32)?;
        let sums = f32_region(&mut layout.size, rows * n_in / 32)?;
        let output = f32_region(&mut layout.size, rows * n_out)?;
        // One descriptor set: the arena and the weight.
        let mut runtime = BatchedLinearRuntime::with_layout(context, layout, 4)?;
        let projection = FlatProjection::new(context, &mut runtime.ops, weight, n_in, n_out)?;
        Ok(Self {
            runtime,
            projection,
            q8,
            scales,
            sums,
            output,
            input,
        })
    }

    /// Write the block input into the arena.
    pub(crate) fn write_input(&self, values: &[f32]) -> Result<(), VulkanError> {
        self.runtime.ops.write_f32(self.input, values)
    }

    /// Read the projection's output back.
    pub(crate) fn read_output(&self, values: &mut [f32]) -> Result<(), VulkanError> {
        self.runtime.ops.read_f32_into(self.output, values)
    }

    /// Record the projection.
    pub(crate) fn record(
        &self,
        commands: &TokenCommands<'_>,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let arena_size = self.runtime.layout.size as usize;
        self.projection.record(
            self.runtime.ops(),
            commands,
            arena_size,
            self.input,
            self.q8,
            self.scales,
            self.sums,
            self.output,
            rows,
            self.runtime.layout.max_n_in,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::super::{f32_region, region, BatchedLinearLayout, BatchedLinearRuntime};
    use super::*;
    use crate::compute::ComputePolicy;
    use crate::core::thread_pool::ComputePool;
    use crate::ops::kernel::{PreparedRows, QuantizedTensor, Weight};
    use crate::vulkan::VulkanContext;

    fn context() -> &'static VulkanContext {
        ComputePolicy::Auto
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

    /// The same projection in the block layout: the path the dense
    /// projections take today.
    ///
    /// It is the shared matmul, untouched, so the comparison is between
    /// the two layouts and not between two implementations.
    struct BlockRuntime {
        runtime: BatchedLinearRuntime,
        bindings: OperatorBindings,
        q8: ArenaRegion,
        scales: ArenaRegion,
        sums: ArenaRegion,
        q8k: ArenaRegion,
        q8k_scales: ArenaRegion,
        output: ArenaRegion,
        input: ArenaRegion,
        n_in: usize,
        n_out: usize,
    }

    fn block_runtime(
        context: &'static VulkanContext,
        rows: usize,
        weight: &[u8],
        n_in: usize,
        n_out: usize,
    ) -> Result<BlockRuntime, VulkanError> {
        let mut layout = BatchedLinearLayout::new(rows, n_in, n_out)?;
        let input = layout.input;
        let q8 = layout.q8;
        let scales = layout.scales;
        let sums = layout.sums;
        let output = layout.output_slot(0)?;
        let q8k = region(&mut layout.size, rows * n_in.div_ceil(4) * 4)?;
        let q8k_scales = f32_region(&mut layout.size, rows * n_in.div_ceil(256))?;
        let mut runtime = BatchedLinearRuntime::with_layout(context, layout, 4)?;
        // Device memory, the way the model's weights are. A host-visible
        // buffer on a discrete GPU is system memory, so the kernel would
        // read the weight over PCIe -- and the flat arm below reads the
        // device's own memory, so the three arms would not be comparable.
        let buffer = unsafe { context.upload_device_static(weight)? };
        let bindings = runtime
            .ops
            .bind_weight_buffers(&[buffer], &[GpuWeightFormat::Q8_0])?;
        Ok(BlockRuntime {
            runtime,
            bindings,
            q8,
            scales,
            sums,
            q8k,
            q8k_scales,
            output,
            input,
            n_in,
            n_out,
        })
    }

    impl BlockRuntime {
        fn write_input(&self, values: &[f32]) -> Result<(), VulkanError> {
            self.runtime.ops.write_f32(self.input, values)
        }

        fn read_output(&self, values: &mut [f32]) -> Result<(), VulkanError> {
            self.runtime.ops.read_f32_into(self.output, values)
        }

        fn record(&self, commands: &TokenCommands<'_>, rows: usize) -> Result<(), VulkanError> {
            self.runtime.ops.record_weight_matmul_rows(
                commands,
                self.bindings,
                self.input,
                self.q8,
                self.scales,
                self.sums,
                self.q8k,
                self.q8k_scales,
                &[(self.output, self.n_out, self.n_out * 4)],
                self.n_in,
                rows,
                self.n_in,
            )
        }
    }

    /// The same projection in the transposed layout: the one that keeps
    /// the host's reduction order, so its result is bit for bit the
    /// block layout's.
    ///
    /// The transposed layout is a second reading of the same bytes -- it
    /// moves them, it does not compute anything -- and the kernel that
    /// reads it keeps the native reduction order.
    struct TransposedRuntime {
        runtime: BatchedLinearRuntime,
        bindings: OperatorBindings,
        q8: ArenaRegion,
        scales: ArenaRegion,
        sums: ArenaRegion,
        q8k: ArenaRegion,
        q8k_scales: ArenaRegion,
        output: ArenaRegion,
        input: ArenaRegion,
        n_in: usize,
        n_out: usize,
    }

    fn transposed_runtime(
        context: &'static VulkanContext,
        rows: usize,
        weight: &[u8],
        n_in: usize,
        n_out: usize,
    ) -> Result<TransposedRuntime, VulkanError> {
        let mut layout = BatchedLinearLayout::new(rows, n_in, n_out)?;
        let input = layout.input;
        let q8 = layout.q8;
        let scales = layout.scales;
        let sums = layout.sums;
        let output = layout.output_slot(0)?;
        let q8k = region(&mut layout.size, rows * n_in.div_ceil(4) * 4)?;
        let q8k_scales = f32_region(&mut layout.size, rows * n_in.div_ceil(256))?;
        let mut runtime = BatchedLinearRuntime::with_layout(context, layout, 4)?;
        let packed = crate::vulkan::q8_layout::transpose_q8_0_weight(weight, n_in, n_out);
        // Device memory, for the same reason as the block layout above.
        let buffer = unsafe { context.upload_device_static(&packed)? };
        let bindings = runtime.ops.bind_weight_buffers_mode_layout(
            &[buffer],
            &[GpuWeightFormat::Q8_0],
            GpuMatmulMode::Prepared,
            super::super::GpuWeightLayout::Transposed,
        )?;
        Ok(TransposedRuntime {
            runtime,
            bindings,
            q8,
            scales,
            sums,
            q8k,
            q8k_scales,
            output,
            input,
            n_in,
            n_out,
        })
    }

    impl TransposedRuntime {
        fn write_input(&self, values: &[f32]) -> Result<(), VulkanError> {
            self.runtime.ops.write_f32(self.input, values)
        }

        fn read_output(&self, values: &mut [f32]) -> Result<(), VulkanError> {
            self.runtime.ops.read_f32_into(self.output, values)
        }

        fn record(&self, commands: &TokenCommands<'_>, rows: usize) -> Result<(), VulkanError> {
            self.runtime.ops.record_weight_matmul_rows(
                commands,
                self.bindings,
                self.input,
                self.q8,
                self.scales,
                self.sums,
                self.q8k,
                self.q8k_scales,
                &[(self.output, self.n_out, self.n_out * 4)],
                self.n_in,
                rows,
                self.n_in,
            )
        }
    }

    /// The three layouts against each other, on the shapes Qwen4 uses.
    ///
    /// The block layout is what the dense projections read today. The
    /// transposed layout keeps the host's reduction order, so its result
    /// is bit for bit the block layout's. The flat layout reorders the
    /// reduction, so its result differs in the last bits.
    ///
    /// The shapes are the ones of Qwen4-35B-A3B: the recurrent layers'
    /// three projections, the attention projections and the
    /// hyper-connection's low-rank projections.
    #[test]
    #[ignore = "requires a physical Vulkan device"]
    fn qwen4_dense_layouts_on_the_model_shapes() {
        let context = context();
        let rows = 1usize;
        for (n_in, n_out) in [
            // The recurrent layer: the query, key and value projection.
            (2048usize, 8192usize),
            // The recurrent layer: the output gate.
            (2048, 4096),
            // The recurrent layer: the output projection.
            (4096, 2048),
            // The attention projections: the queries are 16 heads of 256,
            // the keys and the values two heads of 256.
            (2048, 4096),
            (2048, 512),
            // The hyper-connection mixer: the low-rank projection and the
            // one that lifts it back.
            (8192, 256),
            (256, 8192),
            // The vocabulary projection: the last big read of a token.
            (2048, 151936),
        ] {
            let weight = q8_matrix(n_in, n_out, 1);
            let input: Vec<f32> = (0..n_in).map(|i| (0.31 * i as f32).sin()).collect();
            let bytes = n_out * n_in / 32 * 34;

            // The host's answer, on the same weights.
            let pool = ComputePool::new(1);
            let host_weight = Weight::from_quantized(QuantizedTensor::from_bytes(
                &weight,
                crate::GGMLType::Q8_0,
                n_in,
                n_out,
            ));
            let mut prepared = PreparedRows::new(rows, n_in);
            prepared
                .prepare(
                    &input,
                    rows,
                    n_in,
                    host_weight.needs_q8_0_activation(),
                    false,
                )
                .unwrap();
            let mut host = vec![0.0f32; n_out];
            prepared
                .matmul(&host_weight, &input, &mut host, &pool)
                .unwrap();

            // The three layouts, each on the same weights and the same
            // activation.
            let mut results: Vec<(&str, f64, f64)> = Vec::new();
            for name in ["block", "transposed", "flat"] {
                let (values, best) = match name {
                    "block" => {
                        let runtime = block_runtime(context, rows, &weight, n_in, n_out).unwrap();
                        runtime.write_input(&input).unwrap();
                        let commands = TokenCommands::begin(context).unwrap();
                        runtime.record(&commands, rows).unwrap();
                        commands.submit_and_wait().unwrap();
                        let mut values = vec![0.0f32; n_out];
                        runtime.read_output(&mut values).unwrap();
                        let mut best = f64::INFINITY;
                        for _ in 0..20 {
                            let start = std::time::Instant::now();
                            let commands = TokenCommands::begin(context).unwrap();
                            for _ in 0..10 {
                                runtime.record(&commands, rows).unwrap();
                            }
                            commands.submit_and_wait().unwrap();
                            best = best.min(start.elapsed().as_secs_f64() / 10.0);
                        }
                        (values, best)
                    }
                    "transposed" => {
                        let runtime =
                            transposed_runtime(context, rows, &weight, n_in, n_out).unwrap();
                        runtime.write_input(&input).unwrap();
                        let commands = TokenCommands::begin(context).unwrap();
                        runtime.record(&commands, rows).unwrap();
                        commands.submit_and_wait().unwrap();
                        let mut values = vec![0.0f32; n_out];
                        runtime.read_output(&mut values).unwrap();
                        let mut best = f64::INFINITY;
                        for _ in 0..20 {
                            let start = std::time::Instant::now();
                            let commands = TokenCommands::begin(context).unwrap();
                            for _ in 0..10 {
                                runtime.record(&commands, rows).unwrap();
                            }
                            commands.submit_and_wait().unwrap();
                            best = best.min(start.elapsed().as_secs_f64() / 10.0);
                        }
                        (values, best)
                    }
                    _ => {
                        let runtime =
                            FlatDenseRuntime::new(context, rows, &weight, n_in, n_out).unwrap();
                        runtime.write_input(&input).unwrap();
                        let commands = TokenCommands::begin(context).unwrap();
                        runtime.record(&commands, rows).unwrap();
                        commands.submit_and_wait().unwrap();
                        let mut values = vec![0.0f32; n_out];
                        runtime.read_output(&mut values).unwrap();
                        let mut best = f64::INFINITY;
                        for _ in 0..20 {
                            let start = std::time::Instant::now();
                            let commands = TokenCommands::begin(context).unwrap();
                            for _ in 0..10 {
                                runtime.record(&commands, rows).unwrap();
                            }
                            commands.submit_and_wait().unwrap();
                            best = best.min(start.elapsed().as_secs_f64() / 10.0);
                        }
                        (values, best)
                    }
                };
                let mut worst = 0.0f32;
                for (a, b) in values.iter().zip(host.iter()) {
                    worst = worst.max((a - b).abs());
                }
                results.push((name, best, f64::from(worst)));
            }

            let block_rate =
                bytes as f64 / results.iter().find(|r| r.0 == "block").unwrap().1 / 1e9;
            for (name, best, worst) in &results {
                let rate = bytes as f64 / best / 1e9;
                eprintln!(
                    "dense {name:>10}: n_in={n_in:>5} n_out={n_out:>5} \
                     {:.4} ms = {rate:>6.1} GB/s, worst_max_abs={worst:.3e}, {:.2}x",
                    best * 1e3,
                    block_rate / rate,
                );
            }
        }
    }
}

#[cfg(test)]
mod upload_probe {
    //! What the device chain's weight upload actually costs.
    //!
    //! The chain uploads 35 GB before the first token, and the whole cost
    //! of a short prompt's end to end time is in it. The measurement here
    //! separates the two parts of that cost -- the driver's allocation and
    //! the copy -- and tries the ways out that the numbers rule out.
    use crate::compute::ComputePolicy;

    fn context() -> &'static crate::vulkan::VulkanContext {
        ComputePolicy::Auto
            .context()
            .unwrap()
            .expect("requires Vulkan device")
    }

    const MB: u64 = 1_000_000;

    #[test]
    #[ignore = "measures the driver's allocation cost; needs a Vulkan device"]
    fn probe_allocation_cost() {
        let context = context();
        // The cost per byte: it decides whether one big allocation is
        // cheaper than many small ones (it is not, if it is per byte).
        for mb in [64u64, 285, 570, 1140, 2280] {
            let size = mb * MB;
            let started = std::time::Instant::now();
            let buffer = unsafe { context.alloc_persistently_mapped(size).expect("allocation") };
            let elapsed = started.elapsed();
            println!(
                "mapped {mb:>5} MB: {:>8.2} ms = {:>6.1} GB/s",
                elapsed.as_secs_f64() * 1000.0,
                size as f64 / elapsed.as_secs_f64() / 1e9
            );
            drop(buffer);
        }
        // The memory type: a device local allocation might not be committed
        // (and therefore not zeroed) by the driver.
        for (label, required, preferred) in [
            (
                "host_visible+coherent|cached",
                ash::vk::MemoryPropertyFlags::HOST_VISIBLE
                    | ash::vk::MemoryPropertyFlags::HOST_COHERENT,
                ash::vk::MemoryPropertyFlags::HOST_CACHED,
            ),
            (
                "host_visible+coherent",
                ash::vk::MemoryPropertyFlags::HOST_VISIBLE
                    | ash::vk::MemoryPropertyFlags::HOST_COHERENT,
                ash::vk::MemoryPropertyFlags::empty(),
            ),
            (
                "device_local",
                ash::vk::MemoryPropertyFlags::empty(),
                ash::vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ),
        ] {
            let size = 285 * MB;
            let started = std::time::Instant::now();
            match unsafe { context.alloc_buffer(size, required, preferred, true) } {
                Ok(buffer) => {
                    let elapsed = started.elapsed();
                    println!(
                        "285 MB {label}: {:>8.2} ms = {:>6.1} GB/s",
                        elapsed.as_secs_f64() * 1000.0,
                        size as f64 / elapsed.as_secs_f64() / 1e9
                    );
                    drop(buffer);
                }
                Err(error) => println!("285 MB {label}: {error:?}"),
            }
        }
        // Several allocations at once: the driver may serialise them.
        for threads in [1usize, 4, 16] {
            let size = 285 * MB;
            let started = std::time::Instant::now();
            std::thread::scope(|scope| {
                for _ in 0..threads {
                    scope.spawn(|| unsafe {
                        let _ = context.alloc_persistently_mapped(size).expect("allocation");
                    });
                }
            });
            let elapsed = started.elapsed();
            println!(
                "{threads} x 285 MB in parallel: {:>8.2} ms = {:>6.1} GB/s",
                elapsed.as_secs_f64() * 1000.0,
                size as f64 * threads as f64 / elapsed.as_secs_f64() / 1e9
            );
        }
        // The allocation of the next weight against the copy into the
        // current one: the two touch different things, so they should
        // overlap.
        {
            let size = 285 * MB;
            let count = 12usize;
            let source = vec![7u8; size as usize];
            // The buffers stay alive: the chain keeps every weight it
            // uploads, and a driver that reuses freed memory makes the
            // second loop look cheaper than the first.
            let started = std::time::Instant::now();
            let mut serial_buffers = Vec::with_capacity(count);
            for _ in 0..count {
                let buffer =
                    unsafe { context.alloc_persistently_mapped(size).expect("allocation") };
                unsafe {
                    std::ptr::copy_nonoverlapping(source.as_ptr(), buffer.mapped, source.len());
                }
                serial_buffers.push(buffer);
            }
            let serial = started.elapsed();
            let started = std::time::Instant::now();
            let source = std::sync::Arc::new(source);
            let mut pipelined_buffers = Vec::with_capacity(count);
            std::thread::scope(|scope| {
                let (sender, receiver) = std::sync::mpsc::channel::<crate::vulkan::GpuBuffer>();
                let allocator = scope.spawn(move || {
                    for _ in 0..count {
                        let buffer =
                            unsafe { context.alloc_persistently_mapped(size).expect("allocation") };
                        sender.send(buffer).expect("queue");
                    }
                });
                for _ in 0..count {
                    let buffer = receiver.recv().expect("queue");
                    unsafe {
                        std::ptr::copy_nonoverlapping(source.as_ptr(), buffer.mapped, source.len());
                    }
                    pipelined_buffers.push(buffer);
                }
                allocator.join().expect("allocator");
            });
            let pipelined = started.elapsed();
            drop(serial_buffers);
            drop(pipelined_buffers);
            println!(
                "serial {count} x (alloc + copy) {:>8.2} ms vs pipelined {:>8.2} ms -> {:+.1}%",
                serial.as_secs_f64() * 1000.0,
                pipelined.as_secs_f64() * 1000.0,
                (pipelined.as_secs_f64() - serial.as_secs_f64()) / serial.as_secs_f64() * 100.0
            );
        }
    }
}
/// The vocabulary projection's two layouts, on the model's own shape.
///
/// The vocabulary projection is the biggest read of a token: on Qwen3.5-0.8B
/// the vocabulary matrix is 270 MB of the model's 801 MB, and the projection
/// takes 17 ms of a 40 ms token. Which layout it uses decides that.
///
/// **The weight is uploaded to device memory**, the way the model's weights
/// are (`UploadedBuffers::upload` goes through `upload_device_static`). The
/// difference matters: a host-visible buffer on a discrete GPU is system
/// memory, so the kernel reads the weight over PCIe, and the block layout's
/// uncoalesced reads turn into 16 GB/s instead of the card's 400.
///
/// The two layouts are compared in one process, so their results can be
/// compared bit for bit: the transposed layout keeps the host's reduction
/// order, so its result is the block layout's.
#[cfg(test)]
mod vocab_probe {
    use super::super::{
        f32_region, region, BatchedLinearLayout, BatchedLinearRuntime, GpuWeightLayout,
    };
    use super::*;
    use crate::vulkan::VulkanContext;

    /// The device, forced.
    ///
    /// `ComputePolicy::Auto` picks the CPU on a software device (Lavapipe),
    /// and this probe needs the device to compare the two layouts on it.
    fn context() -> &'static VulkanContext {
        crate::vulkan::leaked_test_context()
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

    /// The projection in one layout: the values it computes and how long the
    /// fastest of ten runs of five dispatches took.
    fn measure(
        context: &'static VulkanContext,
        rows: usize,
        weight: &[u8],
        n_in: usize,
        n_out: usize,
        input: &[f32],
        layout: GpuWeightLayout,
    ) -> (Vec<f32>, f64) {
        let mut arena = BatchedLinearLayout::new(rows, n_in, n_out).unwrap();
        let input_region = arena.input;
        let q8 = arena.q8;
        let scales = arena.scales;
        let sums = arena.sums;
        let output = arena.output_slot(0).unwrap();
        let q8k = region(&mut arena.size, rows * n_in.div_ceil(4) * 4).unwrap();
        let q8k_scales = f32_region(&mut arena.size, rows * n_in.div_ceil(256)).unwrap();
        let mut runtime = BatchedLinearRuntime::with_layout(context, arena, 4).unwrap();

        // The transposed layout needs the weight turned around; the block
        // one is ggml's own layout.
        let bytes = match layout {
            GpuWeightLayout::Transposed => {
                crate::vulkan::q8_layout::transpose_q8_0_weight(weight, n_in, n_out)
            }
            _ => weight.to_vec(),
        };
        // Device memory, the way the model's weights are: a host-visible
        // buffer on a discrete GPU is system memory, and the kernel would
        // read the weight over PCIe.
        let buffer = unsafe { context.upload_device_static(&bytes).unwrap() };
        let bindings = runtime
            .ops
            .bind_weight_buffers_mode_layout(
                &[buffer],
                &[GpuWeightFormat::Q8_0],
                GpuMatmulMode::Prepared,
                layout,
            )
            .unwrap();
        runtime.ops.write_f32(input_region, input).unwrap();
        // The ordinary path expects the caller to have quantized the
        // activation: the kernel reads the Q8_0 bytes and their scales from
        // the arena.
        runtime
            .ops
            .write_f32(scales, &vec![1.0f32; rows * n_in / 32])
            .unwrap();

        let record = |commands: &TokenCommands<'_>| {
            runtime.ops.record_weight_matmul_rows(
                commands,
                bindings,
                input_region,
                q8,
                scales,
                sums,
                q8k,
                q8k_scales,
                &[(output, n_out, n_out * 4)],
                n_in,
                rows,
                n_in,
            )
        };
        let commands = TokenCommands::begin(context).unwrap();
        record(&commands).unwrap();
        commands.submit_and_wait().unwrap();
        let mut values = vec![0.0f32; n_out];
        runtime.ops.read_f32_into(output, &mut values).unwrap();

        let mut best = f64::INFINITY;
        for _ in 0..10 {
            let start = std::time::Instant::now();
            let commands = TokenCommands::begin(context).unwrap();
            for _ in 0..5 {
                record(&commands).unwrap();
            }
            commands.submit_and_wait().unwrap();
            best = best.min(start.elapsed().as_secs_f64() / 5.0);
        }
        (values, best)
    }

    /// The vocabulary projection in the two layouts that keep the host's
    /// reduction order.
    ///
    /// The shapes are the ones the models have: Qwen3.5-0.8B's vocabulary
    /// matrix is 1024 in and 248320 out, Qwen4-35B-A3B's is 2048 in and
    /// 151936 out.
    #[test]
    #[ignore = "measures the vocabulary projection's layouts; needs a Vulkan device"]
    fn the_vocabulary_projection_in_its_two_layouts() {
        let context = context();
        let rows = 1usize;
        // The shapes are the two models' vocabulary matrices, unless the
        // caller asks for one of its own: the rule that picks the layout
        // is by shape, so the rule needs the numbers around the crossing.
        let shapes: Vec<(usize, usize, &str)> = match (
            std::env::var("RMI_VOCAB_N_IN").ok(),
            std::env::var("RMI_VOCAB_N_OUT").ok(),
        ) {
            (Some(n_in), Some(n_out)) => {
                vec![(n_in.parse().unwrap(), n_out.parse().unwrap(), "custom")]
            }
            _ => vec![
                (1024usize, 248320usize, "Qwen3.5-0.8B"),
                (2048, 151936, "Qwen4-35B-A3B"),
            ],
        };
        for (n_in, n_out, label) in shapes {
            let weight = q8_matrix(n_in, n_out, 1);
            let input: Vec<f32> = (0..n_in).map(|i| (0.31 * i as f32).sin()).collect();
            let bytes = n_out * n_in / 32 * 34;

            let (block_values, block_time) = measure(
                context,
                rows,
                &weight,
                n_in,
                n_out,
                &input,
                GpuWeightLayout::Native,
            );
            let (transposed_values, transposed_time) = measure(
                context,
                rows,
                &weight,
                n_in,
                n_out,
                &input,
                GpuWeightLayout::Transposed,
            );

            // The transposed layout keeps the host's reduction order, so its
            // result has to be the block layout's, bit for bit.
            let mut worst = 0.0f32;
            let mut first_bad = None;
            for (index, (a, b)) in block_values
                .iter()
                .zip(transposed_values.iter())
                .enumerate()
            {
                let difference = (a - b).abs();
                if difference > worst {
                    worst = difference;
                }
                if a.to_bits() != b.to_bits() && first_bad.is_none() {
                    first_bad = Some(index);
                }
            }
            let block_rate = bytes as f64 / block_time / 1e9;
            let transposed_rate = bytes as f64 / transposed_time / 1e9;
            eprintln!(
                "vocab {label} {n_in}x{n_out}: \
                 block {:.4} ms = {block_rate:.1} GB/s, \
                 transposed {:.4} ms = {transposed_rate:.1} GB/s, \
                 transposed is {:.2}x the block, worst_max_abs={worst:.3e}, first_bad={first_bad:?}",
                block_time * 1e3,
                transposed_time * 1e3,
                block_time / transposed_time,
            );
        }
    }
}
