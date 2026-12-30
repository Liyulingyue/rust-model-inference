//! Qwen4's recurrent layer -- the GDN -- on the device.
//!
//! The recurrent layer is three quarters of Qwen4's stack: 31 of the 41
//! layers are GDN layers, and the other ten are dense attention. A GDN
//! layer is a projection, a short convolution, a state scan and an output
//! projection, and the state is what makes it recurrent: it carries from
//! one token to the next.
//!
//! The host runs the layer in floating point, with the gate the layer's
//! weights are in. The device does the same work with the same kernels
//! Qwen3.5's path uses, with two differences that this module owns:
//!
//! - the output gate is a sigmoid, where Qwen3.5's is a silu;
//! - the query and the key are normalized with the legacy L2 formula
//!   (`x / sqrt(sum(x^2) + eps)`), which is the kernel's second phase.
//!
//! The state lives on the device. That is the point of the path: the
//! state is 85 MB a token, and copying it to the host and back would
//! cost more than the layer.
//!
//! The runtime is not wired into the forward yet: a draft block runs
//! the recurrent layers again and has to put the state back, and the
//! device has no shadow state for that yet.
#![allow(dead_code)]

use super::{
    f32_region, region, ArenaRegion, BatchedLinearLayout, BatchedLinearRuntime, GpuMatmulSpec,
    GpuWeightFormat, OperatorBindings, TokenCommands, VulkanError,
};
use crate::ops::kernel::Weight;
use crate::vulkan::dense::UploadedBuffers;
use crate::vulkan::GpuBuffer;

/// The shapes of the recurrent layer.
#[derive(Clone, Copy)]
pub(crate) struct GdnShape {
    /// The block's width.
    pub n_embd: usize,
    /// The convolution's width: the keys, the values and the query.
    pub conv_dim: usize,
    /// The keys' width.
    pub key_dim: usize,
    /// The values' width.
    pub value_dim: usize,
    /// The convolution's kernel width.
    pub d_conv: usize,
    /// The number of key groups.
    pub n_group: usize,
    /// The number of value heads.
    pub dt_rank: usize,
    /// A value head's width.
    pub head_v_dim: usize,
    /// The normalization's epsilon.
    pub eps: f32,
    /// The number of layers that have a state.
    pub layer_count: usize,
}

/// One layer's weights, borrowed from the model.
pub(crate) struct GdnLayerInput<'a> {
    /// The query, the key and the value.
    pub qkv: &'a Weight<'a>,
    /// The output gate.
    pub gate: &'a Weight<'a>,
    /// The state coefficient.
    pub beta: &'a Weight<'a>,
    /// The decay coefficient.
    pub alpha: &'a Weight<'a>,
    /// The output projection.
    pub output: &'a Weight<'a>,
    /// The convolution's kernel.
    pub conv: &'a [f32],
    /// The step size's bias.
    pub dt: &'a [f32],
    /// The decay's bias.
    pub a: &'a [f32],
    /// The output normalization's weight.
    pub norm: &'a [f32],
}

/// One layer's bound weights.
struct GdnLayer {
    qkv: GdnProjection,
    gate: GdnProjection,
    beta: GdnProjection,
    alpha: GdnProjection,
    output: GdnProjection,
    convolution: OperatorBindings,
    ssm: OperatorBindings,
}

/// One projection of the recurrent layer, in the layout it is read in.
///
/// The three big projections read their weights in the flat layout,
/// where a warp walks a row as one stream; the two small ones -- the
/// state coefficients, 32 outputs each -- stay in ggml's own layout,
/// because the flat one has nothing to gain on a row that short.
enum GdnProjection {
    /// ggml's own layout, read by the shared matmul.
    Block(OperatorBindings),
    /// The flat layout, read by the flat projection.
    Flat(super::qwen4_flat::FlatProjection),
}

/// The recurrent layers of a model, resident on the device.
pub(crate) struct GdnRuntime {
    runtime: BatchedLinearRuntime,
    #[allow(dead_code)]
    buffers: UploadedBuffers,
    shape: GdnShape,
    layers: Vec<GdnLayer>,
    input: ArenaRegion,
    qkv: ArenaRegion,
    z: ArenaRegion,
    beta: ArenaRegion,
    alpha: ArenaRegion,
    q: ArenaRegion,
    k: ArenaRegion,
    v: ArenaRegion,
    attn: ArenaRegion,
    output: ArenaRegion,
    conv_state: ArenaRegion,
    ssm_state: ArenaRegion,
    q8k: ArenaRegion,
    q8k_scales: ArenaRegion,
    q4_1_input_sums: ArenaRegion,
    /// The quantization scratch of the block input.
    ///
    /// The query/key/value and the gate projection read the same block
    /// input, so they share one quantization: it is the same bytes, and
    /// quantizing it twice was two dispatches and two barriers for one
    /// result. The two small projections keep a scratch of their own,
    /// because the block path quantizes for itself and two projections
    /// writing one scratch would race.
    scratch: ProjectionScratch,
    beta_scratch: ProjectionScratch,
    alpha_scratch: ProjectionScratch,
}

/// The quantization scratch of one projection.
#[derive(Clone, Copy)]
pub(crate) struct ProjectionScratch {
    q8: ArenaRegion,
    scales: ArenaRegion,
    sums: ArenaRegion,
}

/// The plan of a recurrent runtime: its layout and its regions.
///
/// The plan is pure: it needs the shapes but no device, so the chain can
/// lay four runtimes out in one shared arena before any of them is built.
pub(crate) struct GdnPlan {
    layout: BatchedLinearLayout,
    input: ArenaRegion,
    qkv: ArenaRegion,
    z: ArenaRegion,
    beta: ArenaRegion,
    alpha: ArenaRegion,
    q: ArenaRegion,
    k: ArenaRegion,
    v: ArenaRegion,
    attn: ArenaRegion,
    output: ArenaRegion,
    conv_state: ArenaRegion,
    ssm_state: ArenaRegion,
    q8k: ArenaRegion,
    q8k_scales: ArenaRegion,
    q4_1_input_sums: ArenaRegion,
    scratch: ProjectionScratch,
    beta_scratch: ProjectionScratch,
    alpha_scratch: ProjectionScratch,
    capacity: usize,
}

impl GdnPlan {
    /// The bytes this runtime takes in the arena.
    pub(crate) fn size(&self) -> usize {
        self.layout.size
    }
}

impl GdnRuntime {
    /// Build the runtime for the recurrent layers of a model.
    pub(crate) fn new(
        context: &'static super::super::VulkanContext,
        rows: usize,
        shape: GdnShape,
        layers: &[GdnLayerInput<'_>],
    ) -> Result<Self, VulkanError> {
        let plan = Self::plan(context, 0, rows, shape, layers)?;
        Self::build(context, plan, rows, shape, layers, None)
    }

    /// The layout and the regions of a recurrent runtime, starting at `base`
    /// bytes into the arena.
    pub(crate) fn plan(
        context: &'static super::super::VulkanContext,
        base: usize,
        rows: usize,
        shape: GdnShape,
        layers: &[GdnLayerInput<'_>],
    ) -> Result<GdnPlan, VulkanError> {
        if rows == 0 || shape.n_embd == 0 || layers.is_empty() {
            return Err(VulkanError::UnsupportedShape(
                "invalid recurrent layer dimensions".into(),
            ));
        }
        // The widest output of the layer's projections, so the layout's
        // slots are wide enough for every one of them.
        let widest = shape
            .conv_dim
            .max(shape.value_dim)
            .max(shape.dt_rank)
            .max(shape.n_embd);
        let mut layout =
            BatchedLinearLayout::with_output_slots_at(base, rows, shape.n_embd, widest, 1)?;
        // The scratch the projections fall back to.
        let quant_rows = rows * shape.n_embd.div_ceil(4) * 4;
        let q8k = region(&mut layout.size, quant_rows)?;
        let q8k_scales = f32_region(&mut layout.size, rows * shape.n_embd.div_ceil(256))?;
        let q4_1_input_sums = f32_region(&mut layout.size, rows * shape.n_embd.div_ceil(32))?;
        let input = layout.input;
        let qkv = f32_region(
            &mut layout.size,
            rows.checked_mul(shape.conv_dim)
                .ok_or(VulkanError::OutOfMemory)?,
        )?;
        let z = f32_region(
            &mut layout.size,
            rows.checked_mul(shape.value_dim)
                .ok_or(VulkanError::OutOfMemory)?,
        )?;
        let beta = f32_region(
            &mut layout.size,
            rows.checked_mul(shape.dt_rank)
                .ok_or(VulkanError::OutOfMemory)?,
        )?;
        let alpha = f32_region(
            &mut layout.size,
            rows.checked_mul(shape.dt_rank)
                .ok_or(VulkanError::OutOfMemory)?,
        )?;
        let q = f32_region(
            &mut layout.size,
            rows.checked_mul(shape.key_dim)
                .ok_or(VulkanError::OutOfMemory)?,
        )?;
        let k = f32_region(
            &mut layout.size,
            rows.checked_mul(shape.key_dim)
                .ok_or(VulkanError::OutOfMemory)?,
        )?;
        let v = f32_region(
            &mut layout.size,
            rows.checked_mul(shape.value_dim)
                .ok_or(VulkanError::OutOfMemory)?,
        )?;
        let attn = f32_region(
            &mut layout.size,
            rows.checked_mul(shape.value_dim)
                .ok_or(VulkanError::OutOfMemory)?,
        )?;
        let output = f32_region(
            &mut layout.size,
            rows.checked_mul(shape.n_embd)
                .ok_or(VulkanError::OutOfMemory)?,
        )?;
        // The quantization scratch of the block input: one for the two
        // projections that share the quantization, one for each of the two
        // small projections that quantize for themselves.
        let mut new_scratch =
            |layout: &mut BatchedLinearLayout| -> Result<ProjectionScratch, VulkanError> {
                let q8 = region(&mut layout.size, rows * shape.n_embd)?;
                let scales = f32_region(&mut layout.size, rows * shape.n_embd.div_ceil(32))?;
                let sums = f32_region(&mut layout.size, rows * shape.n_embd.div_ceil(32))?;
                Ok(ProjectionScratch { q8, scales, sums })
            };
        let scratch = new_scratch(&mut layout)?;
        let beta_scratch = new_scratch(&mut layout)?;
        let alpha_scratch = new_scratch(&mut layout)?;
        let conv_state = f32_region(
            &mut layout.size,
            shape
                .layer_count
                .checked_mul(shape.d_conv)
                .and_then(|count| count.checked_mul(shape.conv_dim))
                .ok_or(VulkanError::OutOfMemory)?,
        )?;
        let ssm_state = f32_region(
            &mut layout.size,
            shape
                .layer_count
                .checked_mul(shape.dt_rank)
                .and_then(|count| count.checked_mul(shape.head_v_dim))
                .and_then(|count| count.checked_mul(shape.head_v_dim))
                .ok_or(VulkanError::OutOfMemory)?,
        )?;
        // Each layer takes a descriptor set for every weight it binds: the
        // query, key and value, the gate, the two state coefficients, the
        // output projection, the convolution and the three scan buffers.
        let capacity = layers.len() * 10 + 16;
        Ok(GdnPlan {
            layout,
            input,
            qkv,
            z,
            beta,
            alpha,
            q,
            k,
            v,
            attn,
            output,
            conv_state,
            ssm_state,
            q8k,
            q8k_scales,
            q4_1_input_sums,
            scratch,
            beta_scratch,
            alpha_scratch,
            capacity,
        })
    }

    /// Build the runtime of the recurrent layers.
    ///
    /// `arena` is the shared buffer when the chain gives one: the four
    /// runtimes of the chain then hand regions to each other instead of
    /// copying them.
    pub(crate) fn build(
        context: &'static super::super::VulkanContext,
        plan: GdnPlan,
        rows: usize,
        shape: GdnShape,
        layers: &[GdnLayerInput<'_>],
        arena: Option<GpuBuffer>,
    ) -> Result<Self, VulkanError> {
        let GdnPlan {
            layout,
            input,
            qkv,
            z,
            beta,
            alpha,
            q,
            k,
            v,
            attn,
            output,
            conv_state,
            ssm_state,
            q8k,
            q8k_scales,
            q4_1_input_sums,
            scratch,
            beta_scratch,
            alpha_scratch,
            capacity,
        } = plan;
        let mut runtime = match arena {
            Some(arena) => BatchedLinearRuntime::with_layout_in(context, layout, capacity, arena)?,
            None => BatchedLinearRuntime::with_layout(context, layout, capacity)?,
        };
        let mut buffers = UploadedBuffers::new(context);
        let mut built = Vec::with_capacity(layers.len());
        for layer in layers {
            built.push(GdnLayer {
                qkv: bind(context, &mut runtime.ops, &mut buffers, layer.qkv)?,
                gate: bind(context, &mut runtime.ops, &mut buffers, layer.gate)?,
                beta: bind(context, &mut runtime.ops, &mut buffers, layer.beta)?,
                alpha: bind(context, &mut runtime.ops, &mut buffers, layer.alpha)?,
                output: bind(context, &mut runtime.ops, &mut buffers, layer.output)?,
                convolution: {
                    let buffer = buffers.upload_f32(layer.conv)?;
                    runtime.ops.bind_buffers(&[buffer])?
                },
                ssm: {
                    let buffers = [
                        buffers.upload_f32(layer.dt)?,
                        buffers.upload_f32(layer.a)?,
                        buffers.upload_f32(layer.norm)?,
                    ];
                    runtime.ops.bind_buffers(&buffers)?
                },
            });
        }
        Ok(Self {
            runtime,
            buffers,
            shape,
            layers: built,
            input,
            qkv,
            z,
            beta,
            alpha,
            q,
            k,
            v,
            attn,
            output,
            conv_state,
            ssm_state,
            q8k,
            q8k_scales,
            q4_1_input_sums,
            scratch,
            beta_scratch,
            alpha_scratch,
        })
    }

    /// The block input, as the device sees it.
    pub(crate) fn input(&self) -> ArenaRegion {
        self.input
    }

    /// The layer's output, as the device sees it.
    pub(crate) fn output(&self) -> ArenaRegion {
        self.output
    }

    /// Point the block input at another region of the shared arena.
    ///
    /// The chain gives the mixer and the recurrent layer one arena, so the
    /// mixed row the mixer writes is the row the recurrent layer reads.
    pub(crate) fn set_input(&mut self, region: ArenaRegion) {
        self.input = region;
    }

    /// Point the output at another region of the shared arena.
    ///
    /// The chain gives the mixer and the recurrent layer one arena, so the
    /// output the recurrent layer writes is the block region the mixer's
    /// fold reads.
    pub(crate) fn set_output(&mut self, region: ArenaRegion) {
        self.output = region;
    }

    /// The arena this runtime records into.
    pub(crate) fn arena(&self) -> &super::Qwen3Ops<'_> {
        self.runtime.ops()
    }

    /// The bytes the recurrent state takes.
    ///
    /// The state advances in place, so a rejected draft needs a copy of it
    /// to put back. That copy is the reason the device chain skips the
    /// host's per-chunk clone: it is 67 MB a token.
    pub(crate) fn state_bytes(&self) -> usize {
        self.conv_state.size + self.ssm_state.size
    }

    /// Copy the recurrent state into the shadow.
    ///
    /// The shadow is a buffer of `state_bytes` bytes: the convolution state
    /// first, then the SSM state. The copy is the device's own, so the
    /// state never travels through the host.
    pub(crate) fn shadow_state(
        &self,
        shadow: &GpuBuffer,
        commands: &TokenCommands<'_>,
    ) -> Result<(), VulkanError> {
        let conv = self.conv_state.size;
        // The allocator pads the buffer, so the shadow is at least as big as
        // the state, not exactly as big.
        if (shadow.size as usize) < self.state_bytes() {
            return Err(VulkanError::UnsupportedShape(
                "the recurrent state shadow has the wrong size".into(),
            ));
        }
        let arena = self.runtime.ops.arena();
        commands.copy_buffer_region(arena, self.conv_state.offset, shadow, 0, conv)?;
        commands.copy_buffer_region(
            arena,
            self.ssm_state.offset,
            shadow,
            conv,
            self.ssm_state.size,
        )
    }

    /// Put the recurrent state back from the shadow.
    pub(crate) fn restore_state(
        &self,
        shadow: &GpuBuffer,
        commands: &TokenCommands<'_>,
    ) -> Result<(), VulkanError> {
        let conv = self.conv_state.size;
        // The allocator pads the buffer, so the shadow is at least as big as
        // the state, not exactly as big.
        if (shadow.size as usize) < self.state_bytes() {
            return Err(VulkanError::UnsupportedShape(
                "the recurrent state shadow has the wrong size".into(),
            ));
        }
        let arena = self.runtime.ops.arena();
        commands.copy_buffer_region(shadow, 0, arena, self.conv_state.offset, conv)?;
        commands.copy_buffer_region(
            shadow,
            conv,
            arena,
            self.ssm_state.offset,
            self.ssm_state.size,
        )
    }

    /// The recurrent state, as the host sees it.
    ///
    /// The state lives in the arena, and the arena is mapped, so the host
    /// reads it straight out of the mapping. The fixtures use it to check
    /// that the shadow puts the state back.
    pub(crate) fn read_state(&self) -> Result<(Vec<f32>, Vec<f32>), VulkanError> {
        let conv = self
            .runtime
            .ops
            .read_f32(self.conv_state, self.conv_state.size / 4)?;
        let ssm = self
            .runtime
            .ops
            .read_f32(self.ssm_state, self.ssm_state.size / 4)?;
        Ok((conv.to_vec(), ssm.to_vec()))
    }

    /// Clear the recurrent state.
    ///
    /// The state lives in the arena, and the arena is not zeroed when it is
    /// allocated, so a fresh runtime has to start from zeros.
    pub(crate) fn zero_state(&self) -> Result<(), VulkanError> {
        self.runtime.ops.zero_region(self.conv_state)?;
        self.runtime.ops.zero_region(self.ssm_state)?;
        Ok(())
    }

    /// Write the block input into the arena.
    pub(crate) fn write_input(&self, values: &[f32]) -> Result<(), VulkanError> {
        self.runtime.ops.write_f32(self.input, values)
    }

    /// Record one layer: the projection, the convolution, the scan and the
    /// output projection.
    ///
    /// `state_transposed` picks the layout the scan reads the state in: the
    /// column-major one fetches it once, the row-major one fetches it eight
    /// times over. Both give the same numbers.
    pub(crate) fn record(
        &self,
        commands: &TokenCommands<'_>,
        layer: usize,
        rows: usize,
        state_transposed: bool,
    ) -> Result<(), VulkanError> {
        let bound = self
            .layers
            .get(layer)
            .ok_or_else(|| VulkanError::UnsupportedShape("no such recurrent layer".into()))?;
        if rows == 0 {
            return Err(VulkanError::UnsupportedShape(
                "invalid recurrent row count".into(),
            ));
        }
        let shape = self.shape;
        // The query, key and value projection and the gate projection read
        // the same block input, so they share one quantization: the same
        // bytes, and quantizing it twice was two dispatches and two
        // barriers for one result. The two projections then run without a
        // barrier between them.
        let (quantize, push, dispatch) = self.runtime.ops.block_q8_quantization(
            super::GpuMatmulMode::Prepared,
            self.input,
            self.scratch.q8,
            self.scratch.scales,
            self.scratch.sums,
            shape.n_embd,
            rows,
            shape.n_embd,
        )?;
        self.runtime.ops.record_linear_dispatch(
            commands,
            quantize,
            self.runtime.ops.arena_bindings,
            &push,
            dispatch,
        );
        commands.mark("gdn.quant");
        self.record_projection(
            commands,
            &bound.qkv,
            self.qkv,
            shape.conv_dim,
            shape.n_embd,
            rows,
            self.scratch,
            false,
            true,
        )?;
        commands.mark("gdn.qkv");
        self.record_projection(
            commands,
            &bound.gate,
            self.z,
            shape.value_dim,
            shape.n_embd,
            rows,
            self.scratch,
            false,
            true,
        )?;
        commands.mark("gdn.gate");
        // The two small projections read the same bytes too, but the block
        // path quantizes for itself, so they get a scratch of their own.
        self.record_projection(
            commands,
            &bound.beta,
            self.beta,
            shape.dt_rank,
            shape.n_embd,
            rows,
            self.beta_scratch,
            true,
            false,
        )?;
        commands.mark("gdn.beta");
        self.record_projection(
            commands,
            &bound.alpha,
            self.alpha,
            shape.dt_rank,
            shape.n_embd,
            rows,
            self.alpha_scratch,
            true,
            false,
        )?;
        commands.mark("gdn.alpha");
        // The convolution reads the query, key and value and the scan reads
        // the gate and the two state coefficients, so one barrier covers all
        // four projections.
        unsafe {
            commands.barrier();
        }
        // The convolution and the scan.
        self.runtime.ops.record_qwen35_recurrent_conv(
            commands,
            bound.convolution,
            self.qkv,
            self.q,
            self.k,
            self.v,
            self.conv_state,
            layer,
            shape.layer_count,
            shape.conv_dim,
            shape.key_dim,
            shape.value_dim,
            shape.d_conv,
            shape.n_group,
            shape.dt_rank,
            shape.head_v_dim,
            shape.eps,
            rows,
            // Qwen4's query and key use the legacy L2 normalization, which
            // is the kernel's second phase.
            true,
        )?;
        commands.mark("gdn.conv");
        if state_transposed {
            self.runtime
                .ops
                .record_qwen35_recurrent_ssm_layout_transposed(
                    commands,
                    bound.ssm,
                    self.q,
                    self.k,
                    self.v,
                    self.z,
                    self.beta,
                    self.alpha,
                    self.attn,
                    self.ssm_state,
                    layer,
                    shape.layer_count,
                    shape.n_group,
                    shape.dt_rank,
                    shape.head_v_dim,
                    shape.eps,
                    rows,
                    false,
                    // Qwen4's gate is a sigmoid, where Qwen3.5's is a silu.
                    true,
                )?;
        } else {
            self.runtime.ops.record_qwen35_recurrent_ssm_layout(
                commands,
                bound.ssm,
                self.q,
                self.k,
                self.v,
                self.z,
                self.beta,
                self.alpha,
                self.attn,
                self.ssm_state,
                layer,
                shape.layer_count,
                shape.n_group,
                shape.dt_rank,
                shape.head_v_dim,
                shape.eps,
                rows,
                false,
                true,
            )?;
        }
        commands.mark("gdn.scan");
        // The output projection. It reads the layer's output, not the
        // block's input, so its width is the values' width. Its
        // quantization writes the shared scratch, which is safe: the two
        // projections that read that scratch are behind the barrier that
        // precedes the convolution.
        self.record_projection(
            commands,
            &bound.output,
            self.output,
            shape.n_embd,
            shape.value_dim,
            rows,
            self.scratch,
            true,
            false,
        )?;
        commands.mark("gdn.out");
        Ok(())
    }

    /// Read the layer's output back.
    pub(crate) fn read(&self, rows: usize, output: &mut [f32]) -> Result<(), VulkanError> {
        self.runtime
            .ops
            .read_f32_into(self.output, &mut output[..rows * self.shape.n_embd])
    }

    fn record_projection(
        &self,
        commands: &TokenCommands<'_>,
        projection: &GdnProjection,
        output: ArenaRegion,
        width: usize,
        n_in: usize,
        rows: usize,
        scratch: ProjectionScratch,
        quantize: bool,
        deferred: bool,
    ) -> Result<(), VulkanError> {
        let layout = &self.runtime.layout;
        let outputs = [(output, width, width * 4)];
        let (input, stride) = if n_in == self.shape.n_embd {
            (self.input, self.shape.n_embd)
        } else {
            (self.attn, self.shape.value_dim)
        };
        match projection {
            GdnProjection::Block(bindings) => {
                if quantize || deferred {
                    // The block path quantizes for itself, so it needs the
                    // scratch of its own. A deferred projection leaves the
                    // barrier to the caller: the projections write disjoint
                    // regions and one barrier covers them all.
                    self.runtime.ops.record_weight_matmul_rows_deferred(
                        commands,
                        *bindings,
                        input,
                        scratch.q8,
                        scratch.scales,
                        layout.sums,
                        self.q8k,
                        self.q8k_scales,
                        &outputs,
                        n_in,
                        rows,
                        stride,
                    )
                } else {
                    self.runtime.ops.record_weight_matmul_rows(
                        commands,
                        *bindings,
                        input,
                        scratch.q8,
                        scratch.scales,
                        layout.sums,
                        self.q8k,
                        self.q8k_scales,
                        &outputs,
                        n_in,
                        rows,
                        stride,
                    )
                }
            }
            GdnProjection::Flat(flat) => {
                // The flat projection quantizes the activation into the
                // same scratch the block path uses, so the two share it.
                if quantize {
                    flat.record(
                        self.runtime.ops(),
                        commands,
                        layout.size,
                        input,
                        scratch.q8,
                        scratch.scales,
                        scratch.sums,
                        output,
                        rows,
                        stride,
                    )
                } else {
                    flat.record_prepared_deferred(
                        self.runtime.ops(),
                        commands,
                        layout.size,
                        input,
                        scratch.q8,
                        scratch.scales,
                        scratch.sums,
                        output,
                        rows,
                        stride,
                    )
                }
            }
        }
    }
}

/// Upload one weight and bind it.
///
/// The projection reads the weight in the flat layout when the shape
/// wants it: the recurrent layers' three big projections read 2.7 to 3.4
/// times faster that way. The flat copy is made on the host when the
/// weight is uploaded, and only that copy is kept, so the device holds
/// one copy of the weight and not two.
fn bind(
    context: &'static super::super::VulkanContext,
    ops: &mut super::Qwen3Ops<'_>,
    buffers: &mut UploadedBuffers,
    weight: &Weight<'_>,
) -> Result<GdnProjection, VulkanError> {
    let format = GpuMatmulSpec::prepared(weight)?;
    let bytes = weight.kernel.device_weight_bytes().ok_or_else(|| {
        VulkanError::UnsupportedShape("recurrent weight has no device bytes".into())
    })?;
    let (n_in, n_out) = (weight.n_in, weight.n_out);
    if format.format == GpuWeightFormat::Q8_0 && super::qwen4_flat::flat_layout(n_out, n_in) {
        return Ok(GdnProjection::Flat(super::qwen4_flat::FlatProjection::new(
            context, ops, &bytes, n_in, n_out,
        )?));
    }
    let buffer = buffers.upload(&bytes)?;
    Ok(GdnProjection::Block(ops.bind_weight_buffers_mode(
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
    use crate::vulkan::VulkanContext;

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

    /// The recurrent layer at the shapes Qwen4-35B-A3B uses.
    ///
    /// The small fixture above uses a value width below the block width,
    /// so the output projection reads a narrower activation than the
    /// others. The real model is the other way round: the values are
    /// 4096 wide and the block 2048, so the output projection's
    /// activation is wider than the block's.
    ///
    /// The runtime holds as many rows as the session's batch, so the
    /// scratch is wide enough for the wider activation; two rows are
    /// enough here.
    #[test]
    #[ignore = "requires a physical Vulkan device"]
    fn the_recurrent_layer_runs_at_the_model_shapes() {
        let context = context();
        // Qwen4-35B-A3B: a block of 2048, 16 key groups of 128, 32 value
        // heads of 128, and a convolution of width four.
        let (n_embd, key_dim, value_dim, d_conv, n_group, dt_rank, head_v_dim) =
            (2048usize, 2048, 4096, 4, 16, 32, 128);
        let conv_dim = 2 * key_dim + value_dim;
        let rows = 2usize;
        let eps = 1e-6f32;

        let qkv_bytes = q8_matrix(n_embd, conv_dim, 1);
        let gate_bytes = q8_matrix(n_embd, value_dim, 5);
        let beta_bytes = q8_matrix(n_embd, dt_rank, 9);
        let alpha_bytes = q8_matrix(n_embd, dt_rank, 13);
        let output_bytes = q8_matrix(value_dim, n_embd, 17);
        let qkv = Weight::from_quantized(QuantizedTensor::from_bytes(
            &qkv_bytes,
            crate::GGMLType::Q8_0,
            n_embd,
            conv_dim,
        ));
        let gate = Weight::from_quantized(QuantizedTensor::from_bytes(
            &gate_bytes,
            crate::GGMLType::Q8_0,
            n_embd,
            value_dim,
        ));
        let beta = Weight::from_quantized(QuantizedTensor::from_bytes(
            &beta_bytes,
            crate::GGMLType::Q8_0,
            n_embd,
            dt_rank,
        ));
        let alpha = Weight::from_quantized(QuantizedTensor::from_bytes(
            &alpha_bytes,
            crate::GGMLType::Q8_0,
            n_embd,
            dt_rank,
        ));
        let output = Weight::from_quantized(QuantizedTensor::from_bytes(
            &output_bytes,
            crate::GGMLType::Q8_0,
            value_dim,
            n_embd,
        ));
        let conv: Vec<f32> = (0..conv_dim * d_conv)
            .map(|i| 0.1 + (i % 7) as f32 * 0.03)
            .collect();
        let dt: Vec<f32> = (0..dt_rank).map(|i| -0.2 + i as f32 * 0.05).collect();
        let a: Vec<f32> = (0..dt_rank).map(|i| 0.5 + i as f32 * 0.1).collect();
        let norm: Vec<f32> = (0..head_v_dim).map(|i| 0.75 + i as f32 * 0.02).collect();

        let shape = GdnShape {
            n_embd,
            conv_dim,
            key_dim,
            value_dim,
            d_conv,
            n_group,
            dt_rank,
            head_v_dim,
            eps,
            layer_count: 1,
        };
        let layers = vec![GdnLayerInput {
            qkv: &qkv,
            gate: &gate,
            beta: &beta,
            alpha: &alpha,
            output: &output,
            conv: &conv,
            dt: &dt,
            a: &a,
            norm: &norm,
        }];
        // The runtime is built for the session's batch, the way the chain
        // builds it: the scratch is sized for the widest batch, and a
        // forward records the rows it has.
        let runtime = GdnRuntime::new(context, 256, shape, &layers).unwrap();
        let input: Vec<f32> = (0..rows * n_embd)
            .map(|i| (0.21 * i as f32).sin())
            .collect();
        runtime.write_input(&input).unwrap();
        let commands = TokenCommands::begin(context).unwrap();
        runtime.record(&commands, 0, rows, true).unwrap();
        commands.submit_and_wait().unwrap();
        let mut got = vec![0.0f32; rows * n_embd];
        runtime.read(rows, &mut got).unwrap();
        assert!(
            got.iter().all(|value| value.is_finite()),
            "the layer produced {got:?}"
        );
        // Where the recurrent layer's time goes, measured one piece at a
        // time. These numbers are **isolated**: the device is idle between
        // the pieces, so every one of them carries a submission the live
        // path does not pay. Only the end-to-end number is comparable
        // across changes; these say which piece is worth looking at.
        let rounds = 50;
        let time = |label: &str, record: &mut dyn FnMut(&TokenCommands<'_>)| {
            let start = std::time::Instant::now();
            for _ in 0..rounds {
                let commands = TokenCommands::begin(context).unwrap();
                record(&commands);
                commands.submit_and_wait().unwrap();
            }
            eprintln!(
                "qwen4 gdn {label}: {:.1} us (isolated)",
                start.elapsed().as_secs_f64() / rounds as f64 * 1e6
            );
        };
        let bound = &runtime.layers[0];
        time("whole", &mut |commands| {
            runtime.record(commands, 0, rows, false).unwrap();
        });
        time("qkv", &mut |commands| {
            runtime
                .record_projection(
                    commands,
                    &bound.qkv,
                    runtime.qkv,
                    shape.conv_dim,
                    shape.n_embd,
                    rows,
                    runtime.scratch,
                    true,
                    false,
                )
                .unwrap();
        });
        time("beta", &mut |commands| {
            runtime
                .record_projection(
                    commands,
                    &bound.beta,
                    runtime.beta,
                    shape.dt_rank,
                    shape.n_embd,
                    rows,
                    runtime.beta_scratch,
                    true,
                    false,
                )
                .unwrap();
        });
        // Where the recurrent layer's time goes: the four projections
        // against the convolution and the scan, and the two small
        // projections against the one big one. The beta and the alpha have
        // 32 outputs each, so their kernel runs a single workgroup and
        // costs what a dispatch costs rather than what its bytes cost.
        let rounds = 50;
        let time = |label: &str, record: &mut dyn FnMut(&TokenCommands<'_>)| {
            let start = std::time::Instant::now();
            for _ in 0..rounds {
                let commands = TokenCommands::begin(context).unwrap();
                record(&commands);
                commands.submit_and_wait().unwrap();
            }
            eprintln!(
                "qwen4 gdn {label}: {:.1} us",
                start.elapsed().as_secs_f64() / rounds as f64 * 1e6
            );
        };
        let bound = &runtime.layers[0];
        time("whole", &mut |commands| {
            runtime.record(commands, 0, rows, false).unwrap();
        });
        time("qkv", &mut |commands| {
            runtime
                .record_projection(
                    commands,
                    &bound.qkv,
                    runtime.qkv,
                    shape.conv_dim,
                    shape.n_embd,
                    rows,
                    runtime.scratch,
                    true,
                    false,
                )
                .unwrap();
        });
        time("beta", &mut |commands| {
            runtime
                .record_projection(
                    commands,
                    &bound.beta,
                    runtime.beta,
                    shape.dt_rank,
                    shape.n_embd,
                    rows,
                    runtime.beta_scratch,
                    true,
                    false,
                )
                .unwrap();
        });
    }

    /// The recurrent layer against the host's.
    ///
    /// The host's layer is the reference, step for step: the projections,
    /// the convolution with its silu, the legacy L2 normalization of the
    /// query and the key, the delta rule, the output normalization, Qwen4's
    /// sigmoid gate, and the output projection.
    #[test]
    #[ignore = "requires a physical Vulkan device"]
    /// The column-major state gives the same numbers as the row-major one.
    ///
    /// The scan reads the state with one lane per row. The row-major
    /// layout puts a lane's row `head_dim` elements apart, so the warp's
    /// read of one column lands on `head_dim` cache lines and uses four
    /// bytes of each thirty-two; the column-major layout puts the elements
    /// the warp reads together. Only the addresses change, so the two
    /// layouts have to agree bit for bit -- and so does the state itself.
    #[test]
    fn the_transposed_state_gives_the_same_numbers() {
        let context = context();
        let (n_embd, key_dim, value_dim, d_conv, n_group, dt_rank, head_v_dim) =
            (64usize, 32usize, 32usize, 4usize, 2usize, 2usize, 16usize);
        let conv_dim = 2 * key_dim + value_dim;
        let rows = 2usize;
        let eps = 1e-6f32;

        let qkv_bytes = q8_matrix(n_embd, conv_dim, 1);
        let gate_bytes = q8_matrix(n_embd, value_dim, 5);
        let beta_bytes = q8_matrix(n_embd, dt_rank, 9);
        let alpha_bytes = q8_matrix(n_embd, dt_rank, 13);
        let output_bytes = q8_matrix(value_dim, n_embd, 17);
        let qkv = Weight::from_quantized(QuantizedTensor::from_bytes(
            &qkv_bytes,
            crate::GGMLType::Q8_0,
            n_embd,
            conv_dim,
        ));
        let gate = Weight::from_quantized(QuantizedTensor::from_bytes(
            &gate_bytes,
            crate::GGMLType::Q8_0,
            n_embd,
            value_dim,
        ));
        let beta = Weight::from_quantized(QuantizedTensor::from_bytes(
            &beta_bytes,
            crate::GGMLType::Q8_0,
            n_embd,
            dt_rank,
        ));
        let alpha = Weight::from_quantized(QuantizedTensor::from_bytes(
            &alpha_bytes,
            crate::GGMLType::Q8_0,
            n_embd,
            dt_rank,
        ));
        let output = Weight::from_quantized(QuantizedTensor::from_bytes(
            &output_bytes,
            crate::GGMLType::Q8_0,
            value_dim,
            n_embd,
        ));
        let conv: Vec<f32> = (0..conv_dim * d_conv)
            .map(|i| 0.1 + (i % 7) as f32 * 0.03)
            .collect();
        let dt: Vec<f32> = (0..dt_rank).map(|i| -0.2 + i as f32 * 0.05).collect();
        let a: Vec<f32> = (0..dt_rank).map(|i| 0.5 + i as f32 * 0.1).collect();
        let norm: Vec<f32> = (0..head_v_dim).map(|i| 0.75 + i as f32 * 0.02).collect();

        let shape = GdnShape {
            n_embd,
            conv_dim,
            key_dim,
            value_dim,
            d_conv,
            n_group,
            dt_rank,
            head_v_dim,
            eps,
            layer_count: 1,
        };
        let layers = vec![GdnLayerInput {
            qkv: &qkv,
            gate: &gate,
            beta: &beta,
            alpha: &alpha,
            output: &output,
            conv: &conv,
            dt: &dt,
            a: &a,
            norm: &norm,
        }];
        let input: Vec<f32> = (0..rows * n_embd)
            .map(|i| (0.21 * i as f32).sin())
            .collect();

        // The two layouts, each on its own runtime so each keeps its own
        // state.
        let mut outputs = Vec::new();
        for transposed in [false, true] {
            let runtime = GdnRuntime::new(context, rows, shape, &layers).unwrap();
            runtime.write_input(&input).unwrap();
            let commands = TokenCommands::begin(context).unwrap();
            runtime.record(&commands, 0, rows, transposed).unwrap();
            commands.submit_and_wait().unwrap();
            let mut got = vec![0.0f32; rows * n_embd];
            runtime.read(rows, &mut got).unwrap();
            outputs.push(got);
        }

        // Bit for bit: the layouts differ in the addresses they use, not in
        // the arithmetic.
        assert_eq!(
            outputs[0].len(),
            outputs[1].len(),
            "the two layouts have to produce the same number of values"
        );
        for (index, (a, b)) in outputs[0].iter().zip(outputs[1].iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "value {index} differs: {a} against {b}"
            );
        }
    }

    /// A recurrent runtime with Qwen4's small shapes.
    fn gdn_runtime(context: &'static VulkanContext, rows: usize) -> (GdnRuntime, Vec<f32>) {
        let (n_embd, key_dim, value_dim, d_conv, n_group, dt_rank, head_v_dim) =
            (64usize, 32usize, 32usize, 4usize, 2usize, 2usize, 16usize);
        let conv_dim = 2 * key_dim + value_dim;
        let eps = 1e-6f32;
        let qkv_bytes = q8_matrix(n_embd, conv_dim, 1);
        let gate_bytes = q8_matrix(n_embd, value_dim, 5);
        let beta_bytes = q8_matrix(n_embd, dt_rank, 9);
        let alpha_bytes = q8_matrix(n_embd, dt_rank, 13);
        let output_bytes = q8_matrix(value_dim, n_embd, 17);
        let qkv = Weight::from_quantized(QuantizedTensor::from_bytes(
            &qkv_bytes,
            crate::GGMLType::Q8_0,
            n_embd,
            conv_dim,
        ));
        let gate = Weight::from_quantized(QuantizedTensor::from_bytes(
            &gate_bytes,
            crate::GGMLType::Q8_0,
            n_embd,
            value_dim,
        ));
        let beta = Weight::from_quantized(QuantizedTensor::from_bytes(
            &beta_bytes,
            crate::GGMLType::Q8_0,
            n_embd,
            dt_rank,
        ));
        let alpha = Weight::from_quantized(QuantizedTensor::from_bytes(
            &alpha_bytes,
            crate::GGMLType::Q8_0,
            n_embd,
            dt_rank,
        ));
        let output = Weight::from_quantized(QuantizedTensor::from_bytes(
            &output_bytes,
            crate::GGMLType::Q8_0,
            value_dim,
            n_embd,
        ));
        let conv: Vec<f32> = (0..conv_dim * d_conv)
            .map(|i| 0.1 + (i % 7) as f32 * 0.03)
            .collect();
        let dt: Vec<f32> = (0..dt_rank).map(|i| -0.2 + i as f32 * 0.05).collect();
        let a: Vec<f32> = (0..dt_rank).map(|i| 0.5 + i as f32 * 0.1).collect();
        let norm: Vec<f32> = (0..head_v_dim).map(|i| 0.75 + i as f32 * 0.02).collect();
        let shape = GdnShape {
            n_embd,
            conv_dim,
            key_dim,
            value_dim,
            d_conv,
            n_group,
            dt_rank,
            head_v_dim,
            eps,
            layer_count: 1,
        };
        let layers = vec![GdnLayerInput {
            qkv: &qkv,
            gate: &gate,
            beta: &beta,
            alpha: &alpha,
            output: &output,
            conv: &conv,
            dt: &dt,
            a: &a,
            norm: &norm,
        }];
        let input: Vec<f32> = (0..rows * n_embd)
            .map(|i| (0.21 * i as f32).sin())
            .collect();
        let runtime = GdnRuntime::new(context, rows, shape, &layers).unwrap();
        runtime.write_input(&input).unwrap();
        (runtime, input)
    }

    /// The shadow has to put the recurrent state back where it was.
    ///
    /// The state advances in place, so a draft that the target rejects
    /// leaves it advanced over rows that were never committed. The shadow
    /// is the copy the rollback restores, and it has to restore the state
    /// bit for bit.
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn the_state_shadow_puts_the_state_back() {
        let context = context();
        let rows = 2usize;
        let (runtime, input) = gdn_runtime(context, rows);

        let commands = TokenCommands::begin(context).unwrap();
        runtime.record(&commands, 0, rows, false).unwrap();
        commands.submit_and_wait().unwrap();
        let (conv, ssm) = runtime.read_state().unwrap();

        let shadow = unsafe { context.alloc_device_static(runtime.state_bytes()).unwrap() };
        let commands = TokenCommands::begin(context).unwrap();
        runtime.shadow_state(&shadow, &commands).unwrap();
        commands.submit_and_wait().unwrap();

        // A second run advances the state further.
        runtime.write_input(&input).unwrap();
        let commands = TokenCommands::begin(context).unwrap();
        runtime.record(&commands, 0, rows, false).unwrap();
        commands.submit_and_wait().unwrap();
        let (conv_after, ssm_after) = runtime.read_state().unwrap();
        assert_ne!(
            conv, conv_after,
            "the second run has to move the convolution state"
        );
        assert_ne!(ssm, ssm_after, "the second run has to move the SSM state");

        // The restore puts the first state back, bit for bit.
        let commands = TokenCommands::begin(context).unwrap();
        runtime.restore_state(&shadow, &commands).unwrap();
        commands.submit_and_wait().unwrap();
        let (conv_back, ssm_back) = runtime.read_state().unwrap();
        for (index, (a, b)) in conv.iter().zip(conv_back.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "convolution state {index} differs"
            );
        }
        for (index, (a, b)) in ssm.iter().zip(ssm_back.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "SSM state {index} differs");
        }
        unsafe { context.destroy_completed_buffers(&[shadow]).unwrap() };
    }

    fn the_recurrent_layer_matches_the_host() {
        let context = context();
        // Qwen4's shapes, small: two key groups of sixteen, two value heads
        // of sixteen, and a convolution of width four. The widths are
        // multiples of 32 because the Q8_0 blocks are 32 elements wide.
        let (n_embd, key_dim, value_dim, d_conv, n_group, dt_rank, head_v_dim) =
            (64usize, 32usize, 32usize, 4usize, 2usize, 2usize, 16usize);
        let conv_dim = 2 * key_dim + value_dim;
        let rows = 2usize;
        let eps = 1e-6f32;

        // The weights.
        let qkv_bytes = q8_matrix(n_embd, conv_dim, 1);
        let gate_bytes = q8_matrix(n_embd, value_dim, 5);
        let beta_bytes = q8_matrix(n_embd, dt_rank, 9);
        let alpha_bytes = q8_matrix(n_embd, dt_rank, 13);
        let output_bytes = q8_matrix(value_dim, n_embd, 17);
        let qkv = Weight::from_quantized(QuantizedTensor::from_bytes(
            &qkv_bytes,
            crate::GGMLType::Q8_0,
            n_embd,
            conv_dim,
        ));
        let gate = Weight::from_quantized(QuantizedTensor::from_bytes(
            &gate_bytes,
            crate::GGMLType::Q8_0,
            n_embd,
            value_dim,
        ));
        let beta = Weight::from_quantized(QuantizedTensor::from_bytes(
            &beta_bytes,
            crate::GGMLType::Q8_0,
            n_embd,
            dt_rank,
        ));
        let alpha = Weight::from_quantized(QuantizedTensor::from_bytes(
            &alpha_bytes,
            crate::GGMLType::Q8_0,
            n_embd,
            dt_rank,
        ));
        let output = Weight::from_quantized(QuantizedTensor::from_bytes(
            &output_bytes,
            crate::GGMLType::Q8_0,
            value_dim,
            n_embd,
        ));
        let conv: Vec<f32> = (0..conv_dim * d_conv)
            .map(|i| 0.1 + (i % 7) as f32 * 0.03)
            .collect();
        let dt: Vec<f32> = (0..dt_rank).map(|i| -0.2 + i as f32 * 0.05).collect();
        let a: Vec<f32> = (0..dt_rank).map(|i| 0.5 + i as f32 * 0.1).collect();
        let norm: Vec<f32> = (0..head_v_dim).map(|i| 0.75 + i as f32 * 0.02).collect();

        let shape = GdnShape {
            n_embd,
            conv_dim,
            key_dim,
            value_dim,
            d_conv,
            n_group,
            dt_rank,
            head_v_dim,
            eps,
            layer_count: 1,
        };
        let layers = vec![GdnLayerInput {
            qkv: &qkv,
            gate: &gate,
            beta: &beta,
            alpha: &alpha,
            output: &output,
            conv: &conv,
            dt: &dt,
            a: &a,
            norm: &norm,
        }];
        let runtime = GdnRuntime::new(context, rows, shape, &layers).unwrap();
        let input: Vec<f32> = (0..rows * n_embd)
            .map(|i| (0.21 * i as f32).sin())
            .collect();
        runtime.write_input(&input).unwrap();
        let commands = TokenCommands::begin(context).unwrap();
        runtime.record(&commands, 0, rows, true).unwrap();
        commands.submit_and_wait().unwrap();
        let mut got = vec![0.0f32; rows * n_embd];
        runtime.read(rows, &mut got).unwrap();

        // The host, on the same weights.
        let pool = ComputePool::new(2);
        let mut prepared = PreparedRows::new(rows, n_embd);
        prepared.prepare(&input, rows, n_embd, true, false).unwrap();
        let mut host_qkv = vec![0.0f32; rows * conv_dim];
        let mut host_z = vec![0.0f32; rows * value_dim];
        let mut host_beta = vec![0.0f32; rows * dt_rank];
        let mut host_alpha = vec![0.0f32; rows * dt_rank];
        prepared
            .matmul_group(
                &input,
                [
                    (&qkv, &mut host_qkv[..]),
                    (&gate, &mut host_z[..]),
                    (&beta, &mut host_beta[..]),
                    (&alpha, &mut host_alpha[..]),
                ],
                &pool,
            )
            .unwrap();

        // The convolution, with the host's silu.
        let mut conv_state = vec![0.0f32; d_conv * conv_dim];
        for token in 0..rows {
            let offset = token * conv_dim;
            for channel in 0..conv_dim {
                for k in 0..d_conv - 1 {
                    conv_state[k * conv_dim + channel] = conv_state[(k + 1) * conv_dim + channel];
                }
                conv_state[(d_conv - 1) * conv_dim + channel] = host_qkv[offset + channel];
            }
            for channel in 0..conv_dim {
                let mut value = 0.0f32;
                for k in 0..d_conv {
                    value += conv[channel * d_conv + k] * conv_state[k * conv_dim + channel];
                }
                host_qkv[offset + channel] = value;
            }
            crate::ops::silu_approx_inplace(&mut host_qkv[offset..offset + conv_dim]);
        }

        // The queries, the keys and the values, and the legacy L2 norm.
        let mut host_q = vec![0.0f32; rows * key_dim];
        let mut host_k = vec![0.0f32; rows * key_dim];
        let mut host_v = vec![0.0f32; rows * value_dim];
        for token in 0..rows {
            let offset = token * conv_dim;
            for head in 0..n_group {
                for d in 0..head_v_dim {
                    host_q[token * key_dim + head * head_v_dim + d] =
                        host_qkv[offset + head * head_v_dim + d];
                    host_k[token * key_dim + head * head_v_dim + d] =
                        host_qkv[offset + key_dim + head * head_v_dim + d];
                }
            }
            for head in 0..dt_rank {
                for d in 0..head_v_dim {
                    host_v[token * value_dim + head * head_v_dim + d] =
                        host_qkv[offset + 2 * key_dim + head * head_v_dim + d];
                }
            }
        }
        for token in 0..rows {
            for head in 0..n_group {
                crate::models::qwen35::trunk::util::l2_norm_legacy(
                    &mut host_q[token * key_dim + head * head_v_dim..][..head_v_dim],
                    eps,
                );
                crate::models::qwen35::trunk::util::l2_norm_legacy(
                    &mut host_k[token * key_dim + head * head_v_dim..][..head_v_dim],
                    eps,
                );
            }
        }

        // The beta and the alpha.
        for token in 0..rows {
            crate::ops::sigmoid_inplace(&mut host_beta[token * dt_rank..(token + 1) * dt_rank]);
            for head in 0..dt_rank {
                let biased = host_alpha[token * dt_rank + head] + dt[head % dt.len()];
                host_alpha[token * dt_rank + head] =
                    crate::models::qwen35::trunk::util::softplus_f32(biased) * a[head % a.len()];
            }
        }

        // The delta rule.
        let mut host_state = vec![0.0f32; dt_rank * head_v_dim * head_v_dim];
        let mut host_attn = vec![0.0f32; rows * value_dim];
        let q_scale = 1.0f32 / (head_v_dim as f32).sqrt();
        for token in 0..rows {
            for head in 0..dt_rank {
                let decay = host_alpha[token * dt_rank + head].exp();
                let state_at = head * head_v_dim * head_v_dim;
                crate::ops::ssm_state_decay(
                    &mut host_state[state_at..state_at + head_v_dim * head_v_dim],
                    decay,
                );
                let key_head = head % n_group;
                let k_slice = &host_k[token * key_dim + key_head * head_v_dim..][..head_v_dim];
                let mut sk = [0.0f32; 128];
                crate::ops::ssm_matvec(
                    &host_state[state_at..][..head_v_dim * head_v_dim],
                    k_slice,
                    head_v_dim,
                    head_v_dim,
                    &mut sk[..head_v_dim],
                );
                let v_slice = &host_v[token * value_dim + head * head_v_dim..][..head_v_dim];
                let mut delta = [0.0f32; 128];
                for d in 0..head_v_dim {
                    delta[d] = (v_slice[d] - sk[d]) * host_beta[token * dt_rank + head];
                }
                crate::ops::ssm_outer_product_update(
                    &mut host_state[state_at..][..head_v_dim * head_v_dim],
                    k_slice,
                    &delta[..head_v_dim],
                    head_v_dim,
                );
                let q_slice = &host_q[token * key_dim + key_head * head_v_dim..][..head_v_dim];
                let out_at = token * value_dim + head * head_v_dim;
                crate::ops::ssm_matvec_scaled(
                    &host_state[state_at..][..head_v_dim * head_v_dim],
                    q_slice,
                    head_v_dim,
                    head_v_dim,
                    &mut host_attn[out_at..out_at + head_v_dim],
                    q_scale,
                );
            }
        }

        // The output normalization and Qwen4's sigmoid gate.
        for token in 0..rows {
            for head in 0..dt_rank {
                let at = token * value_dim + head * head_v_dim;
                crate::ops::rms_norm_inplace(&mut host_attn[at..at + head_v_dim], &norm, eps);
            }
            let gate_at = token * value_dim;
            crate::ops::sigmoid_inplace(&mut host_z[gate_at..gate_at + value_dim]);
            for (out, gate) in host_attn[gate_at..gate_at + value_dim]
                .iter_mut()
                .zip(host_z[gate_at..gate_at + value_dim].iter())
            {
                *out *= gate;
            }
        }

        // The output projection.
        let mut host_out = vec![0.0f32; rows * n_embd];
        let mut prepared_out = PreparedRows::new(rows, value_dim);
        prepared_out
            .prepare(&host_attn, rows, value_dim, true, false)
            .unwrap();
        prepared_out
            .matmul(&output, &host_attn, &mut host_out, &pool)
            .unwrap();

        let worst = got
            .iter()
            .zip(host_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "recurrent layer (rows={rows}): worst_max_abs={worst:.6e} (device {} vs host {})",
            got[0], host_out[0]
        );
        assert!(
            worst < 1e-3,
            "the recurrent layer disagrees with the host: {worst}"
        );
    }
}
