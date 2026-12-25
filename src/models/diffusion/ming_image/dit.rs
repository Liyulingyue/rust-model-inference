use super::{source::linear as load_linear, trace, Condition};
use crate::compute::linear::{LinearBinding, LinearExecutor, LinearMode};
use crate::compute::{ComputePolicy, UsedBackend};
use crate::core::tensor::{GGMLType, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::models::diffusion::common::require_finite;
use crate::models::diffusion::z_image::dit::{
    attention_into, patchify_latent, rotate_interleaved_inplace, unpatchify_latent,
};
use crate::ops::nn::{checked_len, layer_norm_rows, load_float_values, rms_norm_rows, Linear};
use crate::ops::{
    rms_norm_inplace, silu_inplace, vec_add_into, vec_mad_per_channel_f32, vec_mul_inplace,
};
use std::sync::Arc;

const LATENT_CHANNELS: usize = 16;
const PATCH_SIZE: usize = 2;
const PATCH_WIDTH: usize = LATENT_CHANNELS * PATCH_SIZE * PATCH_SIZE;
const HIDDEN: usize = 3_840;
const HEADS: usize = 30;
const HEAD_WIDTH: usize = 128;
#[cfg(feature = "vulkan")]
const ATTENTION_QUERY_ROWS: usize = 128;
const FFN_WIDTH: usize = 10_240;
const TIME_WIDTH: usize = 256;
const CAP_WIDTH: usize = 2_560;
const REFINERS: usize = 2;
const LAYERS: usize = 30;
const RMS_EPSILON: f32 = 1e-5;
const SEQUENCE_ALIGNMENT: usize = 32;
const PROJECTION_ROWS: usize = 128;
const DEVICE_LAYER_WINDOW: usize = 8;
const DEVICE_CHECK_ROWS: usize = 8;
const DEVICE_RETRIES: usize = 3;

type RopeRow = [f32; HEAD_WIDTH];

pub(super) struct Dit<'a> {
    patch_embed: Linear<'a>,
    cap_norm: Vec<f32>,
    cap_embed: Linear<'a>,
    time_in: Linear<'a>,
    time_out: Linear<'a>,
    noise_refiner: Vec<Block<'a>>,
    context_refiner: Vec<Block<'a>>,
    layers: Vec<Block<'a>>,
    final_scale: Linear<'a>,
    final_out: Linear<'a>,
}

impl<'a> Dit<'a> {
    pub(super) fn load(source: &'a dyn TensorSource) -> Result<Self, String> {
        let linear = |name, input, output| load_linear(source, name, input, output, true);
        let blocks = |name, count, modulated| {
            (0..count)
                .map(|index| Block::load(source, &format!("{name}.{index}"), modulated))
                .collect::<Result<_, String>>()
        };
        Ok(Self {
            patch_embed: linear("all_x_embedder.2-1", PATCH_WIDTH, HIDDEN)?,
            cap_norm: load_float_values(source, "cap_embedder.0.weight", &[CAP_WIDTH as u64])?,
            cap_embed: linear("cap_embedder.1", CAP_WIDTH, HIDDEN)?,
            time_in: linear("t_embedder.mlp.0", TIME_WIDTH, 1_024)?,
            time_out: linear("t_embedder.mlp.2", 1_024, TIME_WIDTH)?,
            noise_refiner: blocks("noise_refiner", REFINERS, true)?,
            context_refiner: blocks("context_refiner", REFINERS, false)?,
            layers: blocks("layers", LAYERS, true)?,
            final_scale: linear("all_final_layer.2-1.adaLN_modulation.1", TIME_WIDTH, HIDDEN)?,
            final_out: linear("all_final_layer.2-1.linear", HIDDEN, PATCH_WIDTH)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn predict(
        &self,
        pool: &Arc<ComputePool>,
        policy: ComputePolicy,
        latent: &[f32],
        reference: Option<&[f32]>,
        shape: [usize; 2],
        condition: &Condition,
        timestep: f32,
    ) -> Result<Vec<f32>, String> {
        let [height, width] = shape;
        let len = checked_len("Ming-Image latent", &[LATENT_CHANNELS, height, width])?;
        if !height.is_multiple_of(PATCH_SIZE)
            || !width.is_multiple_of(PATCH_SIZE)
            || latent.len() != len
            || reference.is_some_and(|frame| frame.len() != len)
        {
            return Err("Invalid Ming-Image DiT latent shape".into());
        }
        if !condition.connector.len().is_multiple_of(CAP_WIDTH)
            || !condition.direct.len().is_multiple_of(HIDDEN)
        {
            return Err("Invalid Ming-Image DiT caption width".into());
        }
        if !(0.0..=1_000.0).contains(&timestep) {
            return Err("Invalid Ming-Image DiT timestep".into());
        }
        let connector_rows = condition.connector.len() / CAP_WIDTH;
        let caption_rows = connector_rows + condition.direct.len() / HIDDEN;
        require_finite(&condition.direct, "Ming-Image direct caption features")?;
        let grid = shape.map(|length| length / PATCH_SIZE);
        let target_rows = grid[0] * grid[1];
        let image_frames = 1 + usize::from(reference.is_some());
        let mut image_rope = image_rope(grid, image_frames, caption_rows)?;
        let mut caption_rope = (1..=caption_rows)
            .map(|position| rope_row([position, 0, 0]))
            .collect::<Vec<_>>();

        let bindings = [
            &self.patch_embed,
            &self.cap_embed,
            &self.time_in,
            &self.time_out,
            &self.final_scale,
            &self.final_out,
        ]
        .into_iter()
        .chain(
            self.noise_refiner
                .iter()
                .chain(&self.context_refiner)
                .chain(&self.layers)
                .flat_map(Block::linears),
        )
        .map(|linear| {
            let weight = linear.binding().weight;
            let mut binding = LinearBinding::weight_only(weight);
            // DiT's FFN can exceed the F16 activation range.
            if weight.ggml_type == GGMLType::F16 {
                binding.mode = LinearMode::WeightOnly;
            }
            binding
        })
        .collect::<Vec<_>>();
        let total_rows = image_rope.len() + caption_rows;
        let max_rows = if policy == ComputePolicy::Cpu {
            total_rows
        } else {
            PROJECTION_ROWS.min(total_rows)
        };
        let new_projections = || Projections::new(policy, pool, &bindings, max_rows);
        let mut projections = new_projections()?;
        let mut attention = Attention::new(policy, total_rows)?;

        let [mut time] = projections.forward([&self.time_in], &timestep_embedding(timestep))?;
        silu_inplace(&mut time);
        let [mut time] = projections.forward([&self.time_out], &time)?;
        trace("dit_time", &time, &[TIME_WIDTH])?;

        let mut patches = patchify_latent(latent, LATENT_CHANNELS, height, width)?;
        if let Some(reference) = reference {
            patches.extend(patchify_latent(reference, LATENT_CHANNELS, height, width)?);
        }
        let [mut image] = projections.forward([&self.patch_embed], &patches)?;
        trace("dit_image_embed", &image, &[image_rope.len(), HIDDEN])?;
        let mut caption = if connector_rows > 0 {
            let normed = rms_norm_rows(
                &condition.connector,
                connector_rows,
                &self.cap_norm,
                RMS_EPSILON,
            )?;
            let [embedded] = projections.forward([&self.cap_embed], &normed)?;
            embedded
        } else {
            Vec::new()
        };
        caption.extend_from_slice(&condition.direct);
        trace("dit_caption_embed", &caption, &[caption_rows, HIDDEN])?;

        for (name, blocks, stream, rope) in [
            (
                "noise_refiner",
                &self.noise_refiner,
                &mut image,
                &image_rope,
            ),
            (
                "context_refiner",
                &self.context_refiner,
                &mut caption,
                &caption_rope,
            ),
        ] {
            for (index, block) in blocks.iter().enumerate() {
                block
                    .forward(pool, &mut projections, &mut attention, stream, &time, rope)
                    .map_err(|error| format!("Ming-Image DiT {name}.{index}: {error}"))?;
                trace(
                    &format!("dit_{name}.{index}"),
                    stream,
                    &[rope.len(), HIDDEN],
                )?;
            }
        }

        image.append(&mut caption);
        image_rope.append(&mut caption_rope);
        for (index, block) in self.layers.iter().enumerate() {
            // LinearExecutor retains uploaded weights, so use bounded layer windows on Vulkan.
            if index > 0 && index % DEVICE_LAYER_WINDOW == 0 && projections.device.uses_vulkan() {
                projections = new_projections()?;
            }
            block
                .forward(
                    pool,
                    &mut projections,
                    &mut attention,
                    &mut image,
                    &time,
                    &image_rope,
                )
                .map_err(|error| format!("Ming-Image DiT layers.{index}: {error}"))?;
            trace(
                &format!("dit_layer.{index}"),
                &image,
                &[image_rope.len(), HIDDEN],
            )?;
        }

        silu_inplace(&mut time);
        let [mut scale] = projections.forward([&self.final_scale], &time)?;
        scale.iter_mut().for_each(|value| *value += 1.0);
        // The Design checkpoint returns only frame zero. The final head is row-local.
        let mut image = layer_norm_rows(
            &image[..target_rows * HIDDEN],
            target_rows,
            Some(&[1.0; HIDDEN]),
            None,
            1e-6,
        )?;
        for row in image.chunks_exact_mut(HIDDEN) {
            vec_mul_inplace(&scale, row);
        }
        let [patches] = projections.forward([&self.final_out], &image)?;
        trace("dit_final_patches", &patches, &[target_rows, PATCH_WIDTH])?;
        let velocity = unpatchify_latent(&patches, LATENT_CHANNELS, height, width)?;
        require_finite(&velocity, "Ming-Image DiT velocity")?;
        trace("dit_velocity", &velocity, &[LATENT_CHANNELS, height, width])?;
        Ok(velocity)
    }
}

struct Block<'a> {
    qkv: [Linear<'a>; 3],
    attention_out: Linear<'a>,
    ffn_in: [Linear<'a>; 2],
    ffn_out: Linear<'a>,
    qk_norm: [Vec<f32>; 2],
    attention_norm1: Vec<f32>,
    attention_norm2: Vec<f32>,
    ffn_norm1: Vec<f32>,
    ffn_norm2: Vec<f32>,
    modulation: Option<Linear<'a>>,
}

impl<'a> Block<'a> {
    fn load(source: &'a dyn TensorSource, prefix: &str, modulated: bool) -> Result<Self, String> {
        let linear = |name, input, output| {
            load_linear(source, &format!("{prefix}.{name}"), input, output, false)
        };
        let norm = |name, width| {
            load_float_values(source, &format!("{prefix}.{name}.weight"), &[width as u64])
        };
        Ok(Self {
            qkv: [
                linear("attention.to_q", HIDDEN, HIDDEN)?,
                linear("attention.to_k", HIDDEN, HIDDEN)?,
                linear("attention.to_v", HIDDEN, HIDDEN)?,
            ],
            attention_out: linear("attention.to_out.0", HIDDEN, HIDDEN)?,
            ffn_in: [
                linear("feed_forward.w1", HIDDEN, FFN_WIDTH)?,
                linear("feed_forward.w3", HIDDEN, FFN_WIDTH)?,
            ],
            ffn_out: linear("feed_forward.w2", FFN_WIDTH, HIDDEN)?,
            qk_norm: [
                norm("attention.norm_q", HEAD_WIDTH)?,
                norm("attention.norm_k", HEAD_WIDTH)?,
            ],
            attention_norm1: norm("attention_norm1", HIDDEN)?,
            attention_norm2: norm("attention_norm2", HIDDEN)?,
            ffn_norm1: norm("ffn_norm1", HIDDEN)?,
            ffn_norm2: norm("ffn_norm2", HIDDEN)?,
            modulation: modulated
                .then(|| {
                    load_linear(
                        source,
                        &format!("{prefix}.adaLN_modulation.0"),
                        TIME_WIDTH,
                        HIDDEN * 4,
                        true,
                    )
                })
                .transpose()?,
        })
    }

    fn linears(&self) -> impl Iterator<Item = &Linear<'a>> {
        self.qkv
            .iter()
            .chain([&self.attention_out])
            .chain(&self.ffn_in)
            .chain([&self.ffn_out])
            .chain(&self.modulation)
    }

    fn forward(
        &self,
        pool: &ComputePool,
        projections: &mut Projections<'_, 'a>,
        attention: &mut Attention,
        tokens: &mut [f32],
        time: &[f32],
        rope: &[RopeRow],
    ) -> Result<(), String> {
        let rows = rope.len();
        let modulation = if let Some(layer) = &self.modulation {
            let [mut values] = projections.forward([layer], time)?;
            for branch in values.chunks_exact_mut(2 * HIDDEN) {
                let (scale, gate) = branch.split_at_mut(HIDDEN);
                scale.iter_mut().for_each(|value| *value += 1.0);
                gate.iter_mut().for_each(|value| *value = value.tanh());
            }
            Some(values)
        } else {
            None
        };
        let [attention_scale, attention_gate, ffn_scale, ffn_gate] = std::array::from_fn(|index| {
            modulation
                .as_ref()
                .map(|m| &m[index * HIDDEN..(index + 1) * HIDDEN])
        });

        let attended = {
            let normed = normalize_branch(tokens, rows, &self.attention_norm1, attention_scale)?;
            let [mut q, mut k, v] = projections.forward(self.qkv.each_ref(), &normed)?;
            drop(normed);
            for (branch, norm) in [(&mut q, &self.qk_norm[0]), (&mut k, &self.qk_norm[1])] {
                for (row, rotation) in branch.chunks_exact_mut(HIDDEN).zip(rope) {
                    for head in row.chunks_exact_mut(HEAD_WIDTH) {
                        rms_norm_inplace(head, norm, RMS_EPSILON);
                        rotate_interleaved_inplace(head, rotation)?;
                    }
                }
            }
            attention.forward(pool, [q, k, v], rows)?
        };
        let [update] = projections.forward([&self.attention_out], &attended)?;
        drop(attended);
        add_residual(tokens, update, &self.attention_norm2, attention_gate);

        let normed = normalize_branch(tokens, rows, &self.ffn_norm1, ffn_scale)?;
        let [mut gate, mut up] = projections.forward(self.ffn_in.each_ref(), &normed)?;
        drop(normed);
        silu_inplace(&mut gate);
        vec_mul_inplace(&gate, &mut up);
        drop(gate);
        let [update] = projections.forward([&self.ffn_out], &up)?;
        add_residual(tokens, update, &self.ffn_norm2, ffn_gate);
        Ok(())
    }
}

struct Attention {
    #[cfg(feature = "vulkan")]
    device: Option<crate::vulkan::ops::AttentionRuntime>,
    policy: ComputePolicy,
}

impl Attention {
    fn new(policy: ComputePolicy, rows: usize) -> Result<Self, String> {
        #[cfg(feature = "vulkan")]
        let device = match policy.context().map_err(|e| e.to_string())? {
            Some(context) => {
                let queries = checked_len(
                    "Ming Image attention queries",
                    &[rows.min(ATTENTION_QUERY_ROWS), HIDDEN],
                )?;
                let keys = checked_len("Ming Image attention keys", &[rows, HIDDEN])?;
                match crate::vulkan::ops::AttentionRuntime::new(context, (queries, keys)) {
                    Ok(runtime) => Some(runtime),
                    Err(error) if policy == ComputePolicy::Vulkan => return Err(error.to_string()),
                    Err(error) => {
                        log::info!("Ming Image attention CPU fallback: {error}");
                        None
                    }
                }
            }
            None => None,
        };
        #[cfg(not(feature = "vulkan"))]
        let _ = rows;
        Ok(Self {
            #[cfg(feature = "vulkan")]
            device,
            policy,
        })
    }

    fn forward(
        &mut self,
        pool: &ComputePool,
        qkv: [Vec<f32>; 3],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        let mut output = vec![0.0; rows * HIDDEN];
        #[cfg(feature = "vulkan")]
        if let Some(device) = self.device.as_mut() {
            let [q, k, v] = &qkv;
            if q.len() != output.len() {
                return Err("Invalid Ming Image attention query length".into());
            }
            let spec = crate::ops::nn::AttentionSpec {
                query_tokens: rows,
                key_tokens: rows,
                query_heads: HEADS,
                key_value_heads: HEADS,
                head_dim: HEAD_WIDTH,
                causal: false,
                scale: (HEAD_WIDTH as f32).sqrt().recip(),
            };
            let probes = [0, rows / 2, rows - 1];
            let mut last_error = None;
            for _ in 0..=DEVICE_RETRIES {
                // RADV lost the device when all 4096 image queries ran in one dispatch.
                match device.forward_noncausal_tiled(q, k, v, &mut output, spec) {
                    Ok(())
                        if output.iter().all(|v| v.is_finite())
                            && crate::ops::nn::attention_matches_cpu_sampled(
                                q, k, v, &output, spec, &probes,
                            ) =>
                    {
                        self.policy
                            .trace("ming_dit_attention", UsedBackend::Vulkan, rows);
                        return Ok(output);
                    }
                    Ok(()) => {
                        last_error =
                            Some("Vulkan attention differs from the CPU sample".to_string())
                    }
                    Err(error) => {
                        last_error = Some(error.to_string());
                        break;
                    }
                }
            }
            let error = last_error.unwrap_or_else(|| "Vulkan attention failed".into());
            if self.policy == ComputePolicy::Vulkan {
                return Err(error);
            }
            log::info!("Ming Image attention CPU fallback: {error}");
            self.device = None;
        }
        let mut interleaved =
            Vec::with_capacity(checked_len("Ming Image QKV", &[rows, HIDDEN, 3])?);
        for row in 0..rows {
            for values in &qkv {
                interleaved.extend_from_slice(&values[row * HIDDEN..(row + 1) * HIDDEN]);
            }
        }
        drop(qkv);
        attention_into(
            &interleaved,
            rows,
            HEADS,
            HEAD_WIDTH,
            &mut vec![0.0; rows],
            &mut output,
            pool,
        )?;
        self.policy
            .trace("ming_dit_attention", UsedBackend::Cpu, rows);
        Ok(output)
    }
}

fn normalize_branch(
    tokens: &[f32],
    rows: usize,
    weight: &[f32],
    scale: Option<&[f32]>,
) -> Result<Vec<f32>, String> {
    let mut normed = rms_norm_rows(tokens, rows, weight, RMS_EPSILON)?;
    if let Some(scale) = scale {
        for row in normed.chunks_exact_mut(HIDDEN) {
            vec_mul_inplace(scale, row);
        }
    }
    Ok(normed)
}

fn add_residual(tokens: &mut [f32], mut update: Vec<f32>, weight: &[f32], gate: Option<&[f32]>) {
    for (token, delta) in tokens
        .chunks_exact_mut(HIDDEN)
        .zip(update.chunks_exact_mut(HIDDEN))
    {
        rms_norm_inplace(delta, weight, RMS_EPSILON);
        if let Some(gate) = gate {
            vec_mad_per_channel_f32(token, delta, gate);
        } else {
            vec_add_into(delta, token);
        }
    }
}

fn timestep_embedding(timestep: f32) -> [f32; TIME_WIDTH] {
    let mut embedding = [0.0; TIME_WIDTH];
    let half = TIME_WIDTH / 2;
    for index in 0..half {
        let frequency = (-10_000.0_f32.ln() * index as f32 / half as f32).exp();
        let (sine, cosine) = (timestep * frequency).sin_cos();
        embedding[index] = cosine;
        embedding[index + half] = sine;
    }
    embedding
}

fn image_rope(
    [height, width]: [usize; 2],
    frames: usize,
    caption_rows: usize,
) -> Result<Vec<RopeRow>, String> {
    let first = caption_rows.div_ceil(SEQUENCE_ALIGNMENT) * SEQUENCE_ALIGNMENT + 1;
    if height > 512 || width > 512 || caption_rows == 0 || first + frames > 20_480 {
        return Err("Ming-Image DiT positions exceed the rotary axes".into());
    }
    let mut coefficients = Vec::with_capacity(height * width * frames);
    // Masked alignment rows can be elided, but the image time coordinate skips them.
    for frame in first..first + frames {
        for y in 0..height {
            for x in 0..width {
                coefficients.push(rope_row([frame, y, x]));
            }
        }
    }
    Ok(coefficients)
}

fn rope_row(position: [usize; 3]) -> RopeRow {
    let mut rotation = [0.0; HEAD_WIDTH];
    let mut offset = 0;
    for (coordinate, pairs) in position.into_iter().zip([16, 24, 24]) {
        let end = offset + 2 * pairs;
        for (index, pair) in rotation[offset..end].chunks_exact_mut(2).enumerate() {
            let angle = (coordinate as f64 / 256.0_f64.powf(index as f64 / pairs as f64)) as f32;
            let (sine, cosine) = angle.sin_cos();
            pair.copy_from_slice(&[cosine, sine]);
        }
        offset = end;
    }
    rotation
}

struct Projections<'m, 'a> {
    device: LinearExecutor<'m, 'a>,
    verifier: Option<LinearExecutor<'m, 'a>>,
    policy: ComputePolicy,
}

impl<'m, 'a> Projections<'m, 'a> {
    fn new(
        policy: ComputePolicy,
        pool: &Arc<ComputePool>,
        bindings: &[LinearBinding<'m, 'a>],
        rows: usize,
    ) -> Result<Self, String> {
        let device = LinearExecutor::new(policy, bindings.to_vec(), rows, Arc::clone(pool))
            .map_err(|error| error.to_string())?;
        if policy == ComputePolicy::Vulkan && !device.uses_vulkan() {
            return Err("Ming-Image DiT requires an active Vulkan projection executor".into());
        }
        let verifier = device
            .uses_vulkan()
            .then(|| {
                LinearExecutor::new(
                    ComputePolicy::Cpu,
                    bindings.to_vec(),
                    rows,
                    Arc::clone(pool),
                )
            })
            .transpose()
            .map_err(|error| error.to_string())?;
        Ok(Self {
            device,
            verifier,
            policy,
        })
    }

    fn forward<const N: usize>(
        &mut self,
        linears: [&Linear<'a>; N],
        input: &[f32],
    ) -> Result<[Vec<f32>; N], String> {
        let input_width = linears[0].n_in();
        let rows = input.len() / input_width;
        let widths = linears.map(Linear::n_out);
        let lengths =
            widths.map(|width| checked_len("Ming-Image projection output", &[rows, width]));
        let mut outputs = std::array::from_fn(|_| Vec::new());
        for (output, len) in outputs.iter_mut().zip(lengths) {
            output.resize(len?, 0.0);
        }
        let tile_rows = self.device.max_rows();
        for (index, chunk) in input.chunks(tile_rows * input_width).enumerate() {
            let first = index * tile_rows;
            let chunk_rows = chunk.len() / input_width;
            let mut output_rows = outputs.each_mut().map(Vec::as_mut_slice);
            for (output, width) in output_rows.iter_mut().zip(widths) {
                *output = &mut std::mem::take(output)[first * width..(first + chunk_rows) * width];
            }
            self.forward_chunk(linears, chunk, chunk_rows, &mut output_rows)?;
        }
        for (linear, output) in linears.into_iter().zip(&mut outputs) {
            if let Some(bias) = linear.bias() {
                for row in output.chunks_exact_mut(linear.n_out()) {
                    vec_add_into(bias, row);
                }
            }
        }
        Ok(outputs)
    }

    fn forward_chunk<const N: usize>(
        &mut self,
        linears: [&Linear<'a>; N],
        input: &[f32],
        rows: usize,
        output: &mut [&mut [f32]; N],
    ) -> Result<(), String> {
        let ids = |executor: &LinearExecutor<'_, 'a>| {
            linears
                .iter()
                .map(|linear| executor.id_for(linear.binding().weight))
                .collect::<Result<Vec<_>, _>>()
                .map(|ids| <[_; N]>::try_from(ids).unwrap())
                .map_err(|error| error.to_string())
        };
        let device_ids = ids(&self.device)?;
        let mut run_device = |output: &mut [&mut [f32]; N]| {
            self.device
                .run_group(
                    device_ids,
                    input,
                    rows,
                    &mut output.each_mut().map(|row| &mut **row),
                )
                .map(|backends| backends.contains(&UsedBackend::Vulkan))
                .map_err(|error| error.to_string())
        };
        if !run_device(output)? {
            return Ok(());
        }

        // TODO-044: a completed dispatch can contain stale rows. Check spread-out CPU rows.
        let verifier = self
            .verifier
            .as_mut()
            .ok_or("Missing Ming-Image projection verifier")?;
        let cpu_ids = ids(verifier)?;
        let sample_count = rows.min(DEVICE_CHECK_ROWS);
        let sample_rows = (0..sample_count)
            .map(|sample| sample * (rows - 1) / (sample_count - 1).max(1))
            .collect::<Vec<_>>();
        let input_width = linears[0].n_in();
        let mut sample_input = Vec::with_capacity(sample_count * input_width);
        for &row in &sample_rows {
            sample_input.extend_from_slice(&input[row * input_width..(row + 1) * input_width]);
        }
        let mut expected = linears.map(|linear| vec![0.0; sample_count * linear.n_out()]);
        verifier
            .run_group(
                cpu_ids,
                &sample_input,
                sample_count,
                &mut expected.each_mut().map(Vec::as_mut_slice),
            )
            .map_err(|error| error.to_string())?;
        for attempt in 0..=DEVICE_RETRIES {
            if attempt > 0 && !run_device(output)? {
                return Ok(());
            }
            if output.iter().zip(expected.iter()).zip(linears).all(
                |((actual, expected), linear)| {
                    let width = linear.n_out();
                    sample_rows
                        .iter()
                        .zip(expected.chunks_exact(width))
                        .all(|(&row, expected)| {
                            projection_row_matches(
                                &actual[row * width..(row + 1) * width],
                                expected,
                            )
                        })
                },
            ) {
                return Ok(());
            }
        }
        if self.policy == ComputePolicy::Vulkan {
            return Err("Ming-Image Vulkan DiT projection differs from its CPU reference".into());
        }
        self.policy
            .trace("ming_dit_projection_repair", UsedBackend::Cpu, rows);
        verifier
            .run_group(
                cpu_ids,
                input,
                rows,
                &mut output.each_mut().map(|row| &mut **row),
            )
            .map(|_| ())
            .map_err(|error| error.to_string())
    }
}

fn projection_row_matches(actual: &[f32], expected: &[f32]) -> bool {
    let scale = expected
        .iter()
        .fold(1e-6_f32, |peak, value| peak.max(value.abs()));
    let tolerance = 1e-3 * scale;
    actual
        .iter()
        .zip(expected)
        .all(|(&actual, &expected)| (actual - expected).abs() <= tolerance)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires a Vulkan accelerator and isolated device counters"]
    fn vulkan_attention_tiles_long_image_queries() {
        let rows: usize = 4097;
        let policy = ComputePolicy::Vulkan;
        let _scope = policy.configure_cli().unwrap();
        let context = policy.context().unwrap().unwrap();
        let mut attention = Attention::new(policy, rows).unwrap();
        let qkv = std::array::from_fn(|stream| {
            (0..rows * HIDDEN)
                .map(|i| ((i * [37, 41, 43][stream] % 199) as f32 - 99.0) / 99.0)
                .collect()
        });
        let before = context.compute_stats();
        let output = attention.forward(&ComputePool::new(4), qkv, rows).unwrap();
        assert_eq!(output.len(), rows * HIDDEN);
        let stats = context.compute_stats().since(before);
        assert!(stats.submissions as usize >= rows.div_ceil(ATTENTION_QUERY_ROWS));
        assert_eq!(
            stats.host_write_bytes,
            3 * std::mem::size_of_val(output.as_slice()) as u64
        );
    }

    #[test]
    fn edit_rope_keeps_alignment_gap_and_reference_frame() {
        let rope = image_rope([2, 3], 2, 35).unwrap();
        assert_eq!(rope.len(), 12);
        assert_eq!(&rope[0][..2], &[65.0_f32.cos(), 65.0_f32.sin()]);
        assert_eq!(&rope[6][..2], &[66.0_f32.cos(), 66.0_f32.sin()]);
        assert_eq!(&rope[5][32..34], &[1.0_f32.cos(), 1.0_f32.sin()]);
        assert_eq!(&rope[5][80..82], &[2.0_f32.cos(), 2.0_f32.sin()]);
    }

    #[test]
    fn patch_pixels_precede_channels_and_round_trip() {
        let latent = (0..LATENT_CHANNELS * 2 * 4)
            .map(|index| index as f32)
            .collect::<Vec<_>>();
        let patches = patchify_latent(&latent, LATENT_CHANNELS, 2, 4).unwrap();
        assert_eq!(&patches[..3], &[0.0, 8.0, 16.0]);
        assert_eq!(&patches[LATENT_CHANNELS..][..3], &[1.0, 9.0, 17.0]);
        assert_eq!(&patches[PATCH_WIDTH..][..3], &[2.0, 10.0, 18.0]);
        assert_eq!(
            unpatchify_latent(&patches, LATENT_CHANNELS, 2, 4).unwrap(),
            latent
        );
    }
}
