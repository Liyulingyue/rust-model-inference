//! Vulkan execution for the VoxLock separator and band masker.
//!
//! The host keeps enrollment, the STFT/TFMap front-end, band input
//! projection, mask application and the ISTFT.  On device, cross-attention,
//! the six band LSTMs, the six band-communication LSTMs, both projections,
//! layer/communication normalization and the masker run in one command
//! buffer per chunk.  LSTM weights are stored as FP16 and accumulated in
//! FP32.

use super::weights::Weights;
use super::{
    LstmState, CONTEXT_FRAMES, FEATURE_DIM, HEADS, HEAD_DIM, HIDDEN, LAYERS, MASKER_TILE, NBAND,
    N_FREQ,
};
use crate::vulkan::dense::UploadedBuffers;
use crate::vulkan::ops::{ArenaRegion, OperatorBindings, Qwen3Ops, TokenCommands};
use crate::vulkan::VulkanContext;

const MAX_FRAMES: usize = 1200;
const GATES: usize = 4 * HIDDEN;
const INPUT: usize = FEATURE_DIM;
const PROJ_OUT: usize = FEATURE_DIM;
const TOKENS: usize = MAX_FRAMES * NBAND;
const X_WORDS: usize = TOKENS * INPUT;
const Y_WORDS: usize = TOKENS * 2 * HIDDEN;
const HC_WORDS: usize = MAX_FRAMES * 2 * HIDDEN;
const MASKER_OUTPUT: usize = 4 * N_FREQ;
const MASKER_MASK_WORDS: usize = MASKER_TILE * MASKER_OUTPUT;
const NORM_WORDS: usize = (2 * NBAND + 2) * FEATURE_DIM;
const CROSS_KV_WORDS: usize = NBAND * HEADS * HEAD_DIM * CONTEXT_FRAMES;
const CROSS_W_WORDS: usize = FEATURE_DIM * FEATURE_DIM;
/// Shared-memory footprint of the 32x32 projection and wide masker tiles.
const WIDE_TILE_SHARED_BYTES: u32 = 20 * 1024;

const SHADER_GATE4_F16: &[u8] = include_bytes!("../../../shaders/bin/voxlock_lstm_gate4_f16.spv");
const SHADER_GATE4_B8_F16: &[u8] =
    include_bytes!("../../../shaders/bin/voxlock_lstm_gate4_b8_f16.spv");
const SHADER_BATCHED_GEMM: &[u8] = include_bytes!("../../../shaders/bin/voxlock_batched_gemm.spv");
const SHADER_BATCHED_GEMM_WIDE: &[u8] =
    include_bytes!("../../../shaders/bin/voxlock_batched_gemm_wide.spv");
const SHADER_BATCHED_GEMM_ARENA: &[u8] =
    include_bytes!("../../../shaders/bin/voxlock_batched_gemm_arena.spv");
const SHADER_PROJECTION: &[u8] = include_bytes!("../../../shaders/bin/voxlock_projection.spv");
const SHADER_BAND_NORM: &[u8] = include_bytes!("../../../shaders/bin/voxlock_band_norm.spv");
const SHADER_COMM_NORM: &[u8] = include_bytes!("../../../shaders/bin/voxlock_comm_norm.spv");
const SHADER_RESIDUAL_ADD: &[u8] = include_bytes!("../../../shaders/bin/voxlock_residual_add.spv");
const SHADER_CROSS_FUSE: &[u8] = include_bytes!("../../../shaders/bin/voxlock_cross_fuse.spv");

#[derive(Clone, Copy)]
struct Projection {
    band_w: ArenaRegion,
    band_b: ArenaRegion,
    comm_w: ArenaRegion,
    comm_b: ArenaRegion,
}

#[derive(Clone, Copy)]
struct MaskerBindings {
    first: OperatorBindings,
    third: OperatorBindings,
    fifth: OperatorBindings,
}

struct MaskerGroup {
    first: usize,
    count: usize,
    width: usize,
    bin_offset: usize,
    weight_word: usize,
    bias_word: usize,
}

pub(crate) struct GpuRuntime {
    context: &'static VulkanContext,
    ops: Qwen3Ops<'static>,
    pipeline_gate4_f16: usize,
    pipeline_gate4_b8_f16: usize,
    pipeline_masker: usize,
    pipeline_masker_wide: Option<usize>,
    pipeline_projection: Option<usize>,
    pipeline_projection_arena: usize,
    pipeline_band_norm: usize,
    pipeline_comm_norm: usize,
    pipeline_residual_add: usize,
    pipeline_cross_fuse: usize,
    bindings_gate4_f16: Vec<OperatorBindings>,
    masker_bindings: MaskerBindings,
    cross_binding: OperatorBindings,
    masker_groups: Vec<MaskerGroup>,
    _buffers: UploadedBuffers,
    projections: Vec<Projection>,
    x: ArenaRegion,
    y: ArenaRegion,
    band_proj: ArenaRegion,
    comm_proj: ArenaRegion,
    band_x: ArenaRegion,
    h: ArenaRegion,
    c: ArenaRegion,
    band_h: ArenaRegion,
    band_c: ArenaRegion,
    norm_params: ArenaRegion,
    masker_norm: ArenaRegion,
    masker_hidden: ArenaRegion,
    masker_masks: ArenaRegion,
    cross_k: ArenaRegion,
    cross_v: ArenaRegion,
    cross_wq: ArenaRegion,
    cross_bq: ArenaRegion,
    cross_wo: ArenaRegion,
    cross_bo: ArenaRegion,
}

fn pack_gate4(values: &[f32], k: usize, directions: usize) -> Vec<f32> {
    debug_assert_eq!(values.len(), directions * k * GATES);
    let mut packed = Vec::with_capacity(values.len());
    for direction in 0..directions {
        let source = &values[direction * k * GATES..(direction + 1) * k * GATES];
        for row in 0..k {
            for unit in 0..HIDDEN {
                let base = row * GATES + unit;
                packed.push(source[base]);
                packed.push(source[base + HIDDEN]);
                packed.push(source[base + 2 * HIDDEN]);
                packed.push(source[base + 3 * HIDDEN]);
            }
        }
    }
    packed
}

fn pack_bias_gate4(values: &[f32], directions: usize) -> Vec<f32> {
    debug_assert_eq!(values.len(), directions * GATES);
    let mut packed = Vec::with_capacity(values.len());
    for direction in 0..directions {
        let source = &values[direction * GATES..(direction + 1) * GATES];
        for unit in 0..HIDDEN {
            for gate in 0..4 {
                packed.push(source[gate * HIDDEN + unit]);
            }
        }
    }
    packed
}

impl GpuRuntime {
    pub(crate) fn new(weights: &Weights) -> Result<Self, String> {
        if weights.blocks.len() != LAYERS
            || weights.wq.wt.len() != CROSS_W_WORDS
            || weights.wo.wt.len() != CROSS_W_WORDS
            || weights.mk_5.len() != 5
        {
            return Err("VoxLock GPU weight layout mismatch".into());
        }
        crate::ops::enable_gpu();
        let context = crate::ops::float::shared_vulkan_context()?;
        if context.max_compute_work_group_invocations() < 256 {
            return Err("VoxLock GPU LSTM requires 256 workgroup invocations".into());
        }
        let alignment = context.min_storage_buffer_offset_alignment().max(16) as usize;
        let region = |offset: &mut usize, words: usize| {
            *offset = (*offset + alignment - 1) & !(alignment - 1);
            let region = ArenaRegion {
                offset: *offset,
                size: words * 4,
            };
            *offset += region.size;
            region
        };
        let mut offset = 0usize;
        let x = region(&mut offset, X_WORDS);
        let y = region(&mut offset, Y_WORDS);
        let band_proj = ArenaRegion {
            offset: y.offset,
            size: MAX_FRAMES * NBAND * FEATURE_DIM * 4,
        };
        let comm_proj = ArenaRegion {
            offset: band_proj.offset + band_proj.size,
            size: MAX_FRAMES * NBAND * 2 * FEATURE_DIM * 4,
        };
        let band_x = ArenaRegion {
            offset: comm_proj.offset + comm_proj.size,
            size: MAX_FRAMES * NBAND * FEATURE_DIM * 4,
        };
        debug_assert_eq!(band_x.offset + band_x.size, y.offset + y.size);
        let h = region(&mut offset, HC_WORDS);
        let c = region(&mut offset, HC_WORDS);
        let band_h = region(&mut offset, LAYERS * NBAND * HIDDEN);
        let band_c = region(&mut offset, LAYERS * NBAND * HIDDEN);
        let norm_params = region(&mut offset, LAYERS * NORM_WORDS);
        let masker_norm = region(&mut offset, 2 * NBAND * FEATURE_DIM);
        let masker_hidden = region(&mut offset, Y_WORDS);
        let masker_masks = region(&mut offset, MASKER_MASK_WORDS);
        let cross_k = region(&mut offset, CROSS_KV_WORDS);
        let cross_v = region(&mut offset, CROSS_KV_WORDS);
        let cross_wq = region(&mut offset, CROSS_W_WORDS);
        let cross_bq = region(&mut offset, FEATURE_DIM);
        let cross_wo = region(&mut offset, CROSS_W_WORDS);
        let cross_bo = region(&mut offset, FEATURE_DIM);
        let projections = weights
            .blocks
            .iter()
            .map(|block| Projection {
                band_w: region(&mut offset, block.band_proj.wt.len()),
                band_b: region(&mut offset, PROJ_OUT),
                comm_w: region(&mut offset, block.band_comm_proj.wt.len()),
                comm_b: region(&mut offset, PROJ_OUT),
            })
            .collect::<Vec<_>>();
        let mut ops = Qwen3Ops::new_with_size(context, offset, LAYERS * 2 + 8)
            .map_err(|error| error.to_string())?;
        let pipeline_gate4_f16 = ops
            .add_shader(SHADER_GATE4_F16)
            .map_err(|error| error.to_string())?;
        let pipeline_gate4_b8_f16 = ops
            .add_shader(SHADER_GATE4_B8_F16)
            .map_err(|error| error.to_string())?;
        let pipeline_masker = ops
            .add_shader(SHADER_BATCHED_GEMM)
            .map_err(|error| error.to_string())?;
        let pipeline_masker_wide =
            if context.max_compute_shared_memory_size() >= WIDE_TILE_SHARED_BYTES {
                Some(
                    ops.add_shader(SHADER_BATCHED_GEMM_WIDE)
                        .map_err(|error| error.to_string())?,
                )
            } else {
                None
            };
        let pipeline_projection_arena = ops
            .add_shader(SHADER_BATCHED_GEMM_ARENA)
            .map_err(|error| error.to_string())?;
        let pipeline_projection =
            if context.max_compute_shared_memory_size() >= WIDE_TILE_SHARED_BYTES {
                Some(
                    ops.add_shader(SHADER_PROJECTION)
                        .map_err(|error| error.to_string())?,
                )
            } else {
                None
            };
        let pipeline_band_norm = ops
            .add_shader(SHADER_BAND_NORM)
            .map_err(|error| error.to_string())?;
        let pipeline_comm_norm = ops
            .add_shader(SHADER_COMM_NORM)
            .map_err(|error| error.to_string())?;
        let pipeline_residual_add = ops
            .add_shader(SHADER_RESIDUAL_ADD)
            .map_err(|error| error.to_string())?;
        let pipeline_cross_fuse = ops
            .add_shader(SHADER_CROSS_FUSE)
            .map_err(|error| error.to_string())?;
        let mut norm_values = Vec::with_capacity(LAYERS * NORM_WORDS);
        for block in &weights.blocks {
            for _ in 0..NBAND {
                norm_values.extend_from_slice(&block.band_norm.0);
            }
            for _ in 0..NBAND {
                norm_values.extend_from_slice(&block.band_norm.1);
            }
            norm_values.extend_from_slice(&block.band_comm_norm.0);
            norm_values.extend_from_slice(&block.band_comm_norm.1);
        }
        ops.write_f32(norm_params, &norm_values)
            .map_err(|error| error.to_string())?;
        let mut masker_norm_values = Vec::with_capacity(2 * NBAND * FEATURE_DIM);
        masker_norm_values.extend_from_slice(&weights.mk_norm.0);
        masker_norm_values.extend_from_slice(&weights.mk_norm.1);
        ops.write_f32(masker_norm, &masker_norm_values)
            .map_err(|error| error.to_string())?;
        ops.write_f32(cross_wq, &weights.wq.wt)
            .map_err(|error| error.to_string())?;
        ops.write_f32(cross_wo, &weights.wo.wt)
            .map_err(|error| error.to_string())?;
        let cross_zero_bias = vec![0.0; FEATURE_DIM];
        ops.write_f32(
            cross_bq,
            weights.wq.b.as_deref().unwrap_or(&cross_zero_bias),
        )
        .map_err(|error| error.to_string())?;
        ops.write_f32(
            cross_bo,
            weights.wo.b.as_deref().unwrap_or(&cross_zero_bias),
        )
        .map_err(|error| error.to_string())?;
        let cross_binding = ops
            .bind_arena_regions(&[ArenaRegion {
                offset: cross_k.offset,
                size: cross_bo.offset + cross_bo.size - cross_k.offset,
            }])
            .map_err(|error| error.to_string())?;
        for (block, projection) in weights.blocks.iter().zip(&projections) {
            ops.write_f32(projection.band_w, &block.band_proj.wt)
                .map_err(|error| error.to_string())?;
            ops.write_f32(projection.comm_w, &block.band_comm_proj.wt)
                .map_err(|error| error.to_string())?;
            let zeros = vec![0.0; PROJ_OUT];
            let band_bias = block.band_proj.b.as_deref().unwrap_or(&zeros);
            let comm_bias = block.band_comm_proj.b.as_deref().unwrap_or(&zeros);
            ops.write_f32(projection.band_b, band_bias)
                .map_err(|error| error.to_string())?;
            ops.write_f32(projection.comm_b, comm_bias)
                .map_err(|error| error.to_string())?;
        }
        let mut buffers = UploadedBuffers::new(context);
        let mut bindings_gate4_f16 = Vec::with_capacity(LAYERS * 2);
        for block in &weights.blocks {
            for lstm in [&block.band_lstm, &block.band_comm_lstm] {
                let mut bias = Vec::with_capacity(lstm.directions * GATES);
                for direction in 0..lstm.directions {
                    let base = direction * 2 * GATES;
                    bias.extend(
                        (0..GATES).map(|unit| lstm.b[base + unit] + lstm.b[base + GATES + unit]),
                    );
                }
                let gate4_w = pack_gate4(&lstm.wt, INPUT, lstm.directions);
                let gate4_r = pack_gate4(&lstm.rt, HIDDEN, lstm.directions);
                let gate4_b = pack_bias_gate4(&bias, lstm.directions);
                let b4 = buffers
                    .upload_f32(&gate4_b)
                    .map_err(|error| error.to_string())?;
                let mut half_w = Vec::with_capacity(gate4_w.len() * 2);
                for &value in &gate4_w {
                    half_w.extend_from_slice(&crate::ops::f32_to_f16(value).to_le_bytes());
                }
                let mut half_r = Vec::with_capacity(gate4_r.len() * 2);
                for &value in &gate4_r {
                    half_r.extend_from_slice(&crate::ops::f32_to_f16(value).to_le_bytes());
                }
                let w4h = buffers.upload(&half_w).map_err(|error| error.to_string())?;
                let r4h = buffers.upload(&half_r).map_err(|error| error.to_string())?;
                bindings_gate4_f16.push(
                    ops.bind_buffers(&[w4h, r4h, b4])
                        .map_err(|error| error.to_string())?,
                );
            }
        }
        let masker_zeros = vec![0.0; NBAND * 512];
        let mk1_weight = buffers
            .upload_f32(&weights.mk_1.wt)
            .map_err(|error| error.to_string())?;
        let mk1_bias = buffers
            .upload_f32(weights.mk_1.b.as_deref().unwrap_or(&masker_zeros))
            .map_err(|error| error.to_string())?;
        let first = ops
            .bind_buffers(&[mk1_weight, mk1_bias])
            .map_err(|error| error.to_string())?;
        let mk3_weight = buffers
            .upload_f32(&weights.mk_3.wt)
            .map_err(|error| error.to_string())?;
        let mk3_bias = buffers
            .upload_f32(weights.mk_3.b.as_deref().unwrap_or(&masker_zeros))
            .map_err(|error| error.to_string())?;
        let third = ops
            .bind_buffers(&[mk3_weight, mk3_bias])
            .map_err(|error| error.to_string())?;
        let mut mk5_weights = Vec::new();
        let mut mk5_bias = Vec::new();
        let mut masker_groups = Vec::with_capacity(weights.mk_5.len());
        for (index, &(first_band, count, width, bin_offset)) in
            super::signal::band_groups().iter().enumerate()
        {
            let linear = &weights.mk_5[index];
            let weight_word = mk5_weights.len();
            mk5_weights.extend_from_slice(&linear.wt);
            let bias_word = mk5_bias.len();
            if let Some(values) = &linear.b {
                mk5_bias.extend_from_slice(values);
            } else {
                mk5_bias.resize(bias_word + count * 4 * width, 0.0);
            }
            masker_groups.push(MaskerGroup {
                first: first_band,
                count,
                width,
                bin_offset,
                weight_word,
                bias_word,
            });
        }
        let mk5_weight = buffers
            .upload_f32(&mk5_weights)
            .map_err(|error| error.to_string())?;
        let mk5_bias = buffers
            .upload_f32(&mk5_bias)
            .map_err(|error| error.to_string())?;
        let fifth = ops
            .bind_buffers(&[mk5_weight, mk5_bias])
            .map_err(|error| error.to_string())?;
        let runtime = Self {
            context,
            ops,
            pipeline_gate4_f16,
            pipeline_gate4_b8_f16,
            pipeline_masker,
            pipeline_masker_wide,
            pipeline_projection,
            pipeline_projection_arena,
            pipeline_band_norm,
            pipeline_comm_norm,
            pipeline_residual_add,
            pipeline_cross_fuse,
            bindings_gate4_f16,
            masker_bindings: MaskerBindings {
                first,
                third,
                fifth,
            },
            cross_binding,
            masker_groups,
            _buffers: buffers,
            projections,
            x,
            y,
            band_proj,
            comm_proj,
            band_x,
            h,
            c,
            band_h,
            band_c,
            norm_params,
            masker_norm,
            masker_hidden,
            masker_masks,
            cross_k,
            cross_v,
            cross_wq,
            cross_bq,
            cross_wo,
            cross_bo,
        };
        Ok(runtime)
    }

    pub(crate) fn cross_fuse(
        &self,
        feat: &mut [f32],
        k: &[f32],
        v: &[f32],
        frames: usize,
    ) -> Result<(), String> {
        if frames == 0
            || frames > MAX_FRAMES
            || feat.len() != NBAND * FEATURE_DIM * frames
            || k.len() != CROSS_KV_WORDS
            || v.len() != CROSS_KV_WORDS
        {
            return Err("VoxLock GPU cross-attention shape mismatch".into());
        }
        self.ops
            .write_f32(self.x, feat)
            .map_err(|error| error.to_string())?;
        self.ops
            .write_f32(self.cross_k, k)
            .map_err(|error| error.to_string())?;
        self.ops
            .write_f32(self.cross_v, v)
            .map_err(|error| error.to_string())?;
        let base = self.cross_k.offset;
        let push = [
            (self.x.offset / 4) as u32,
            ((self.cross_k.offset - base) / 4) as u32,
            ((self.cross_v.offset - base) / 4) as u32,
            ((self.cross_wq.offset - base) / 4) as u32,
            ((self.cross_bq.offset - base) / 4) as u32,
            ((self.cross_wo.offset - base) / 4) as u32,
            ((self.cross_bo.offset - base) / 4) as u32,
            frames as u32,
        ];
        let commands = TokenCommands::begin(self.context).map_err(|error| error.to_string())?;
        self.ops
            .record_custom(
                &commands,
                self.pipeline_cross_fuse,
                Some(self.cross_binding),
                &push,
                [frames.div_ceil(4) as u32, NBAND as u32, 1],
            )
            .map_err(|error| error.to_string())?;
        commands
            .submit_and_wait()
            .map_err(|error| error.to_string())?;
        self.ops
            .read_f32_into(self.x, feat)
            .map_err(|error| error.to_string())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_lstm_into(
        &self,
        commands: &TokenCommands<'_>,
        layer: usize,
        communication: bool,
        input_region: ArenaRegion,
        output_region: ArenaRegion,
        h_region: ArenaRegion,
        c_region: ArenaRegion,
        batch: usize,
        steps: usize,
        input: usize,
        reset: bool,
    ) -> Result<(), String> {
        if layer >= LAYERS || input != INPUT {
            return Err("VoxLock GPU LSTM shape mismatch".into());
        }
        let directions = if communication { 2 } else { 1 };
        let b_tile = if communication { 8 } else { 4 };
        let output_width = directions * HIDDEN;
        let binding_index = layer * 2 + usize::from(communication);
        let pipeline = if communication {
            self.pipeline_gate4_b8_f16
        } else {
            self.pipeline_gate4_f16
        };
        let push = [
            (input_region.offset / 4) as u32,
            (h_region.offset / 4) as u32,
            (c_region.offset / 4) as u32,
            (output_region.offset / 4) as u32,
            batch as u32,
            steps as u32,
            directions as u32,
            (input * GATES) as u32,
            (HIDDEN * GATES) as u32,
            GATES as u32,
            (directions * HIDDEN) as u32,
            output_width as u32,
            u32::from(reset),
            u32::from(!communication),
        ];
        self.ops
            .record_custom(
                commands,
                pipeline,
                Some(self.bindings_gate4_f16[binding_index]),
                &push,
                [batch.div_ceil(b_tile) as u32, directions as u32, 1],
            )
            .map_err(|error| error.to_string())
    }

    #[cfg(test)]
    fn recorded_lstm(
        &self,
        layer: usize,
        communication: bool,
        x: &[f32],
        batch: usize,
        steps: usize,
        h: &mut [f32],
        c: &mut [f32],
    ) -> Result<Vec<f32>, String> {
        self.ops
            .write_f32(self.x, x)
            .map_err(|error| error.to_string())?;
        self.ops
            .write_f32(self.h, h)
            .map_err(|error| error.to_string())?;
        self.ops
            .write_f32(self.c, c)
            .map_err(|error| error.to_string())?;
        let commands = TokenCommands::begin(self.context).map_err(|error| error.to_string())?;
        self.record_lstm_into(
            &commands,
            layer,
            communication,
            self.x,
            self.y,
            self.h,
            self.c,
            batch,
            steps,
            INPUT,
            communication,
        )?;
        commands
            .submit_and_wait()
            .map_err(|error| error.to_string())?;
        self.ops
            .read_f32_into(self.h, h)
            .map_err(|error| error.to_string())?;
        self.ops
            .read_f32_into(self.c, c)
            .map_err(|error| error.to_string())?;
        let directions = if communication { 2 } else { 1 };
        let mut output = vec![0.0; batch * steps * directions * HIDDEN];
        self.ops
            .read_f32_into(self.y, &mut output)
            .map_err(|error| error.to_string())?;
        Ok(output)
    }

    fn record_projection_into(
        &self,
        commands: &TokenCommands<'_>,
        layer: usize,
        communication: bool,
        input_region: ArenaRegion,
        output_region: ArenaRegion,
        frames: usize,
    ) -> Result<(), String> {
        let projection = self
            .projections
            .get(layer)
            .ok_or_else(|| "VoxLock GPU projection layer out of range".to_string())?;
        let (weight, bias, n_in) = if communication {
            (projection.comm_w, projection.comm_b, 2 * HIDDEN)
        } else {
            (projection.band_w, projection.band_b, HIDDEN)
        };
        let input_word = (input_region.offset / 4) as u32;
        let output_word = (output_region.offset / 4) as u32;
        let weight_word = (weight.offset / 4) as u32;
        let bias_word = (bias.offset / 4) as u32;
        if let Some(pipeline) = self.pipeline_projection {
            self.ops.record_custom(
                commands,
                pipeline,
                None,
                &[
                    input_word,
                    output_word,
                    weight_word,
                    bias_word,
                    frames as u32,
                    n_in as u32,
                ],
                [frames.div_ceil(32) as u32, 1, 1],
            )
        } else {
            self.ops.record_custom(
                commands,
                self.pipeline_projection_arena,
                None,
                &[
                    input_word,
                    output_word,
                    weight_word,
                    bias_word,
                    1,
                    frames as u32,
                    n_in as u32,
                    PROJ_OUT as u32,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
                [PROJ_OUT.div_ceil(64) as u32, 1, frames.div_ceil(32) as u32],
            )
        }
        .map_err(|error| error.to_string())
    }

    pub(crate) fn separator(
        &self,
        feat: &mut [f32],
        state: &mut LstmState,
        frames: usize,
    ) -> Result<Vec<f32>, String> {
        if frames == 0
            || frames > MAX_FRAMES
            || feat.len() != NBAND * FEATURE_DIM * frames
            || state.h.len() != LAYERS * NBAND * HIDDEN
            || state.c.len() != LAYERS * NBAND * HIDDEN
        {
            return Err("VoxLock GPU separator shape mismatch".into());
        }
        self.ops
            .write_f32(self.x, feat)
            .map_err(|error| error.to_string())?;
        self.ops
            .write_f32(self.band_h, &state.h)
            .map_err(|error| error.to_string())?;
        self.ops
            .write_f32(self.band_c, &state.c)
            .map_err(|error| error.to_string())?;
        let commands = TokenCommands::begin(self.context).map_err(|error| error.to_string())?;
        let feature_word = (self.x.offset / 4) as u32;
        let band_projection_word = (self.band_proj.offset / 4) as u32;
        let comm_projection_word = (self.comm_proj.offset / 4) as u32;
        let band_x_word = (self.band_x.offset / 4) as u32;
        for layer in 0..LAYERS {
            let norm_word = (self.norm_params.offset / 4 + layer * NORM_WORDS) as u32;
            self.ops
                .record_custom(
                    &commands,
                    self.pipeline_band_norm,
                    None,
                    &[
                        feature_word,
                        band_x_word,
                        frames as u32,
                        norm_word,
                        norm_word + (NBAND * FEATURE_DIM) as u32,
                    ],
                    [(NBAND * frames) as u32, 1, 1],
                )
                .map_err(|error| error.to_string())?;
            let state_offset = layer * NBAND * HIDDEN * 4;
            let h_region = ArenaRegion {
                offset: self.band_h.offset + state_offset,
                size: NBAND * HIDDEN * 4,
            };
            let c_region = ArenaRegion {
                offset: self.band_c.offset + state_offset,
                size: NBAND * HIDDEN * 4,
            };
            self.record_lstm_into(
                &commands,
                layer,
                false,
                self.band_x,
                self.masker_hidden,
                h_region,
                c_region,
                NBAND,
                frames,
                FEATURE_DIM,
                false,
            )?;
            self.record_projection_into(
                &commands,
                layer,
                false,
                self.masker_hidden,
                self.band_proj,
                NBAND * frames,
            )?;
            self.ops
                .record_custom(
                    &commands,
                    self.pipeline_comm_norm,
                    None,
                    &[
                        feature_word,
                        band_projection_word,
                        band_x_word,
                        frames as u32,
                        norm_word + (2 * NBAND * FEATURE_DIM) as u32,
                        norm_word + ((2 * NBAND + 1) * FEATURE_DIM) as u32,
                    ],
                    [frames as u32, 1, 1],
                )
                .map_err(|error| error.to_string())?;
            self.record_lstm_into(
                &commands,
                layer,
                true,
                self.band_x,
                self.masker_hidden,
                self.h,
                self.c,
                frames,
                NBAND,
                FEATURE_DIM,
                true,
            )?;
            self.record_projection_into(
                &commands,
                layer,
                true,
                self.masker_hidden,
                self.comm_proj,
                frames * NBAND,
            )?;
            self.ops
                .record_custom(
                    &commands,
                    self.pipeline_residual_add,
                    None,
                    &[feature_word, comm_projection_word, frames as u32],
                    [NBAND as u32, 1, 1],
                )
                .map_err(|error| error.to_string())?;
        }
        self.record_masker_into(&commands, frames)?;
        commands
            .submit_and_wait()
            .map_err(|error| error.to_string())?;
        self.ops
            .read_f32_into(self.band_h, &mut state.h)
            .map_err(|error| error.to_string())?;
        self.ops
            .read_f32_into(self.band_c, &mut state.c)
            .map_err(|error| error.to_string())?;
        self.ops
            .read_f32_into(self.x, feat)
            .map_err(|error| error.to_string())?;
        let mut masks = vec![0.0; frames * MASKER_OUTPUT];
        self.ops
            .read_f32_into(self.masker_masks, &mut masks)
            .map_err(|error| error.to_string())?;
        Ok(masks)
    }

    fn record_masker_into(
        &self,
        commands: &TokenCommands<'_>,
        frames: usize,
    ) -> Result<(), String> {
        let norm_word = (self.masker_norm.offset / 4) as u32;
        self.ops
            .record_custom(
                &commands,
                self.pipeline_band_norm,
                None,
                &[
                    (self.x.offset / 4) as u32,
                    (self.band_x.offset / 4) as u32,
                    frames as u32,
                    norm_word,
                    norm_word + (NBAND * FEATURE_DIM) as u32,
                ],
                [(NBAND * frames) as u32, 1, 1],
            )
            .map_err(|error| error.to_string())?;
        self.record_masker_gemm(
            &commands,
            self.masker_bindings.first,
            self.band_x,
            self.masker_hidden,
            0,
            NBAND,
            frames,
            FEATURE_DIM,
            512,
            1,
            0,
            0,
            frames * FEATURE_DIM,
            frames * 512,
            FEATURE_DIM * 512,
            512,
        )?;
        self.record_masker_gemm(
            &commands,
            self.masker_bindings.third,
            self.masker_hidden,
            self.y,
            0,
            NBAND,
            frames,
            512,
            512,
            1,
            0,
            0,
            frames * 512,
            frames * 512,
            512 * 512,
            512,
        )?;
        for group in &self.masker_groups {
            let output_width = 4 * group.width;
            let output = ArenaRegion {
                offset: self.masker_masks.offset + 4 * group.bin_offset * frames * 4,
                size: group.count * output_width * frames * 4,
            };
            self.record_masker_gemm(
                &commands,
                self.masker_bindings.fifth,
                self.y,
                output,
                group.first,
                group.count,
                frames,
                512,
                output_width,
                0,
                group.weight_word,
                group.bias_word,
                frames * 512,
                frames * output_width,
                512 * output_width,
                output_width,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_masker_gemm(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        input: ArenaRegion,
        output: ArenaRegion,
        input_band_start: usize,
        bands: usize,
        frames: usize,
        n_in: usize,
        n_out: usize,
        activation: u32,
        weight_word: usize,
        bias_word: usize,
        input_band_stride: usize,
        output_band_stride: usize,
        weight_band_stride: usize,
        bias_band_stride: usize,
    ) -> Result<(), String> {
        let push = [
            (input.offset / 4) as u32,
            (output.offset / 4) as u32,
            weight_word as u32,
            bias_word as u32,
            bands as u32,
            frames as u32,
            n_in as u32,
            n_out as u32,
            activation,
            input_band_start as u32,
            input_band_stride as u32,
            0,
            output_band_stride as u32,
            weight_band_stride as u32,
            bias_band_stride as u32,
        ];
        let (pipeline, column_tile) = if let Some(pipeline) = self.pipeline_masker_wide {
            (pipeline, 128usize)
        } else {
            (self.pipeline_masker, 64usize)
        };
        self.ops
            .record_custom(
                commands,
                pipeline,
                Some(bindings),
                &push,
                [
                    n_out.div_ceil(column_tile) as u32,
                    bands as u32,
                    frames.div_ceil(32) as u32,
                ],
            )
            .map_err(|error| error.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::ComputePolicy;

    fn model_path() -> std::path::PathBuf {
        std::env::var_os("VOXLOCK_MODEL_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| "/Volumes/ROG银-2T/llm_models/VoxLock".into())
    }

    #[test]
    #[ignore = "requires a Vulkan device and the real VoxLock weights"]
    fn gpu_cross_fuse_matches_cpu() {
        let path = model_path();
        if !path.exists() {
            return;
        }
        let model = crate::models::voxlock::load(&path, ComputePolicy::Cpu).unwrap();
        let runtime = GpuRuntime::new(&model.weights).unwrap();
        let frames = 37;
        let source: Vec<f32> = (0..NBAND * FEATURE_DIM * frames)
            .map(|index| ((index * 31 % 97) as f32 - 48.0) * 0.01)
            .collect();
        let k: Vec<f32> = (0..CROSS_KV_WORDS)
            .map(|index| ((index * 17 % 61) as f32 - 30.0) * 0.01)
            .collect();
        let v: Vec<f32> = (0..CROSS_KV_WORDS)
            .map(|index| ((index * 13 % 59) as f32 - 29.0) * 0.01)
            .collect();
        let mut expected = source.clone();
        model.weights.cross_fuse(&mut expected, &k, &v, frames);
        let mut actual = source;
        runtime.cross_fuse(&mut actual, &k, &v, frames).unwrap();
        let max_abs = max_diff(&actual, &expected);
        assert!(max_abs < 5e-4, "cross fuse max_abs={max_abs}");
    }

    #[test]
    #[ignore = "requires a Vulkan device and the real VoxLock weights"]
    fn gpu_gate4_lstm_matches_cpu() {
        let path = model_path();
        if !path.exists() {
            return;
        }
        let model = crate::models::voxlock::load(&path, ComputePolicy::Cpu).unwrap();
        let runtime = GpuRuntime::new(&model.weights).unwrap();
        for (communication, batch, steps, seed_state) in [
            (false, 32usize, 3usize, false),
            (true, 7, 32, false),
            (false, 1, 16, true),
            (true, 32, 8, false),
        ] {
            let directions = if communication { 2 } else { 1 };
            let x: Vec<f32> = (0..batch * steps * FEATURE_DIM)
                .map(|index| ((index * 31 % 97) as f32 - 48.0) * 0.001)
                .collect();
            let state_len = batch * directions * HIDDEN;
            let (mut h, mut c) = if seed_state {
                (
                    (0..state_len)
                        .map(|index| ((index * 17 % 89) as f32 - 44.0) * 0.002)
                        .collect::<Vec<_>>(),
                    (0..state_len)
                        .map(|index| ((index * 13 % 83) as f32 - 41.0) * 0.002)
                        .collect::<Vec<_>>(),
                )
            } else {
                (vec![0.0; state_len], vec![0.0; state_len])
            };
            let mut gpu_h = h.clone();
            let mut gpu_c = c.clone();
            let block = &model.weights.blocks[0];
            let lstm = if communication {
                &block.band_comm_lstm
            } else {
                &block.band_lstm
            };
            let cpu = lstm.run_batched(&x, &mut h, &mut c, batch, steps, FEATURE_DIM);
            let gpu = runtime
                .recorded_lstm(0, communication, &x, batch, steps, &mut gpu_h, &mut gpu_c)
                .unwrap();
            let max_abs = max_diff(&cpu, &gpu);
            let h_abs = max_diff(&h, &gpu_h);
            let c_abs = max_diff(&c, &gpu_c);
            if communication {
                assert!(
                    max_abs < 2e-3,
                    "gate4 communication={communication} batch={batch} steps={steps} \
                     max_abs={max_abs}"
                );
            } else {
                assert!(
                    max_abs < 2e-3 && h_abs < 2e-3 && c_abs < 2e-3,
                    "gate4 communication={communication} batch={batch} steps={steps} \
                     max_abs={max_abs} h={h_abs} c={c_abs}"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires a Vulkan device and the real VoxLock weights"]
    fn gpu_separator_matches_cpu() {
        let path = model_path();
        if !path.exists() {
            return;
        }
        let model = crate::models::voxlock::load(&path, ComputePolicy::Cpu).unwrap();
        let runtime = GpuRuntime::new(&model.weights).unwrap();
        let frames = 37;
        let source: Vec<f32> = (0..NBAND * FEATURE_DIM * frames)
            .map(|index| ((index * 29 % 97) as f32 - 48.0) * 0.01)
            .collect();
        let re: Vec<f32> = (0..N_FREQ * frames)
            .map(|index| ((index * 7 % 53) as f32 - 26.0) * 0.02)
            .collect();
        let im: Vec<f32> = (0..N_FREQ * frames)
            .map(|index| ((index * 11 % 47) as f32 - 23.0) * 0.02)
            .collect();
        let mut feat_cpu = source.clone();
        let mut state_cpu = LstmState::new();
        let masks_cpu = model
            .weights
            .separator(&mut feat_cpu, &mut state_cpu, frames, None)
            .unwrap();
        let (er_cpu, ei_cpu) = model
            .weights
            .band_masker(&feat_cpu, &re, &im, frames, masks_cpu.as_deref())
            .unwrap();
        let mut feat_gpu = source;
        let mut state_gpu = LstmState::new();
        let masks_gpu = runtime
            .separator(&mut feat_gpu, &mut state_gpu, frames)
            .unwrap();
        let (er_gpu, ei_gpu) = model
            .weights
            .band_masker(&feat_gpu, &re, &im, frames, Some(&masks_gpu))
            .unwrap();
        let feat_abs = max_diff(&feat_cpu, &feat_gpu);
        let state_abs =
            max_diff(&state_cpu.h, &state_gpu.h).max(max_diff(&state_cpu.c, &state_gpu.c));
        let er_abs = max_diff(&er_cpu, &er_gpu);
        let ei_abs = max_diff(&ei_cpu, &ei_gpu);
        let feat_scale = feat_cpu
            .iter()
            .map(|value| value.abs())
            .fold(0.0f32, f32::max);
        assert!(
            feat_abs < 1e-2 && state_abs < 5e-3 && er_abs < 5e-3 && ei_abs < 5e-3,
            "separator feat={feat_abs} (scale={feat_scale}) state={state_abs} \
             er={er_abs} ei={ei_abs}"
        );
    }

    fn max_diff(left: &[f32], right: &[f32]) -> f32 {
        assert_eq!(left.len(), right.len());
        left.iter()
            .zip(right)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max)
    }
}
