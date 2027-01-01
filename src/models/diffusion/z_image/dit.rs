use std::sync::Arc;

use half::f16;

use crate::core::rng::TorchMt19937;
use crate::core::tensor::{GGMLType, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::ops::attention_value_reduce;
use crate::ops::dot_f32;
use crate::ops::{
    rms_norm, rms_norm_inplace, rope_sin_cos, silu, silu_inplace, silu_mul_inplace,
    softmax_inplace, vec_add_into, vec_mad_self_f32,
};

use super::{
    linear_into, linear_into_ggml, linear_into_scaled, validate_component, Component, Q8Scratch,
    ZImageOptions,
};

const PATCH_SIZE: usize = 2;
const ROPE_THETA: f32 = 256.0;
const ROPE_AXES: [usize; 3] = [32, 48, 48];
pub(crate) const ROPE_HEAD_WIDTH: usize = 128;
const SEQUENCE_MULTIPLE: usize = 32;
const LATENT_CHANNELS: usize = 16;
const PATCH_WIDTH: usize = LATENT_CHANNELS * PATCH_SIZE * PATCH_SIZE;
const CAP_WIDTH: usize = 2_560;
pub(crate) const HIDDEN: usize = 3_840;
pub(crate) const HEADS: usize = 30;
pub(crate) const QKV_WIDTH: usize = HIDDEN * 3;
pub(crate) const FFN_WIDTH: usize = 10_240;
pub(crate) const TIME_WIDTH: usize = 256;
const TIME_HIDDEN: usize = 1_024;
const MAIN_LAYERS: usize = 30;
const REFINER_LAYERS: usize = 2;
pub(crate) const RMS_EPSILON: f32 = 1e-5;
pub(crate) const QK_RMS_EPSILON: f32 = 1e-6;
const FINAL_NORM_EPSILON: f32 = 1e-6;

pub(crate) struct ModulationWeights {
    pub(crate) matrix: String,
    pub(crate) bias: Vec<f32>,
}

pub(crate) struct BlockWeights {
    pub(crate) qkv: String,
    pub(crate) out: String,
    pub(crate) w1: String,
    pub(crate) w2: String,
    pub(crate) w3: String,
    pub(crate) attention_norm1: Vec<f32>,
    pub(crate) attention_norm2: Vec<f32>,
    pub(crate) q_norm: Vec<f32>,
    pub(crate) k_norm: Vec<f32>,
    pub(crate) ffn_norm1: Vec<f32>,
    pub(crate) ffn_norm2: Vec<f32>,
    pub(crate) modulation: Option<ModulationWeights>,
}

pub(crate) struct ZImageDit {
    source: Arc<dyn TensorSource>,
    pool: Arc<ComputePool>,
    cap_norm: Vec<f32>,
    cap_bias: Vec<f32>,
    x_bias: Vec<f32>,
    cap_pad_token: Vec<f32>,
    x_pad_token: Vec<f32>,
    time_0_bias: Vec<f32>,
    time_2_bias: Vec<f32>,
    context_refiners: Vec<BlockWeights>,
    noise_refiners: Vec<BlockWeights>,
    layers: Vec<BlockWeights>,
    final_modulation_bias: Vec<f32>,
    final_bias: Vec<f32>,
}

pub(crate) struct DitScratch {
    text: Vec<f32>,
    image: Vec<f32>,
    tokens: Vec<f32>,
    qkv: Vec<f32>,
    attention: Vec<f32>,
    ffn: Vec<f32>,
    scores: Vec<f32>,
    modulation: Vec<f32>,
    rope: Vec<f32>,
    patches: Vec<f32>,
    velocity: Vec<f32>,
    time_frequency: [f32; TIME_WIDTH],
    time_hidden: [f32; TIME_HIDDEN],
    time: [f32; TIME_WIDTH],
    q8: Q8Scratch,
    /// Batched Vulkan sessions, one per distinct sequence length: the context
    /// refiner runs over the text tokens, the other two stacks over the image
    /// tokens. Created on first use and kept for the render, because the upload
    /// of the 5.64 GB of weights is the expensive part and is worth doing once.
    #[cfg(feature = "vulkan")]
    gpu:
        std::collections::HashMap<usize, crate::models::diffusion::z_image::dit_gpu::DitGpuSession>,
}

impl DitScratch {
    pub(crate) fn new() -> Self {
        Self {
            text: Vec::new(),
            image: Vec::new(),
            tokens: Vec::new(),
            qkv: Vec::new(),
            attention: Vec::new(),
            ffn: Vec::new(),
            scores: Vec::new(),
            modulation: Vec::new(),
            rope: Vec::new(),
            patches: Vec::new(),
            velocity: Vec::new(),
            time_frequency: [0.0; TIME_WIDTH],
            time_hidden: [0.0; TIME_HIDDEN],
            time: [0.0; TIME_WIDTH],
            q8: Q8Scratch::new(FFN_WIDTH),
            #[cfg(feature = "vulkan")]
            gpu: std::collections::HashMap::new(),
        }
    }

    fn prepare(
        &mut self,
        text_tokens: usize,
        image_tokens: usize,
        latent_values: usize,
    ) -> Result<(), String> {
        let total_tokens = text_tokens
            .checked_add(image_tokens)
            .ok_or("Z-Image token count overflow")?;
        resize_zeroed(
            &mut self.text,
            checked_product(text_tokens, HIDDEN, "text tokens")?,
            "Z-Image text tokens",
        )?;
        resize_zeroed(
            &mut self.image,
            checked_product(image_tokens, HIDDEN, "image tokens")?,
            "Z-Image image tokens",
        )?;
        resize_zeroed(
            &mut self.tokens,
            checked_product(total_tokens, HIDDEN, "joint tokens")?,
            "Z-Image joint tokens",
        )?;
        resize_zeroed(
            &mut self.qkv,
            checked_product(total_tokens, QKV_WIDTH, "QKV")?,
            "Z-Image QKV",
        )?;
        resize_zeroed(
            &mut self.attention,
            checked_product(total_tokens, HIDDEN, "attention")?,
            "Z-Image attention",
        )?;
        resize_zeroed(
            &mut self.ffn,
            checked_product(total_tokens, FFN_WIDTH, "FFN")?,
            "Z-Image FFN",
        )?;
        resize_zeroed(&mut self.scores, total_tokens, "Z-Image attention scores")?;
        resize_zeroed(&mut self.modulation, HIDDEN * 4, "Z-Image AdaLN modulation")?;
        resize_zeroed(
            &mut self.rope,
            checked_product(total_tokens, ROPE_HEAD_WIDTH, "RoPE")?,
            "Z-Image RoPE",
        )?;
        resize_zeroed(
            &mut self.patches,
            checked_product(image_tokens, PATCH_WIDTH, "patches")?,
            "Z-Image patches",
        )?;
        resize_zeroed(&mut self.velocity, latent_values, "Z-Image velocity")
    }
}

fn checked_product(left: usize, right: usize, name: &str) -> Result<usize, String> {
    left.checked_mul(right)
        .ok_or_else(|| format!("Z-Image {name} shape overflow"))
}

/// Reports nan/inf counts, the finite range and the first bad index, which is
/// strictly more than the shared check in [`super::common`]. That one only
/// supplies the predicate; the diagnostics stay here because they are the point
/// of this version.
fn require_finite(values: &[f32], name: &str) -> Result<(), String> {
    if super::super::common::all_finite(values) {
        Ok(())
    } else {
        let n_nan = values.iter().filter(|v| v.is_nan()).count();
        let n_inf = values.iter().filter(|v| v.is_infinite()).count();
        let n_neg = values
            .iter()
            .filter(|v| v.is_infinite() && v.is_sign_negative())
            .count();
        let n_pos = values
            .iter()
            .filter(|v| v.is_infinite() && v.is_sign_positive())
            .count();
        let (min, max) = values
            .iter()
            .filter(|v| v.is_finite())
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| {
                (lo.min(*v), hi.max(*v))
            });
        let first_bad = values.iter().position(|v| !v.is_finite()).unwrap_or(0);
        Err(format!(
            "Non-finite Z-Image {name}: len={}, nan={}, inf={} (+inf={}, -inf={}), finite_range=[{:.3},{:.3}], first_bad_idx={}",
            values.len(), n_nan, n_inf, n_pos, n_neg, min, max, first_bad
        ))
    }
}

fn resize_zeroed(values: &mut Vec<f32>, len: usize, name: &str) -> Result<(), String> {
    if values.capacity() < len {
        values
            .try_reserve_exact(len - values.len())
            .map_err(|error| format!("Failed to allocate {name}: {error}"))?;
    }
    values.resize(len, 0.0);
    Ok(())
}

fn load_f32_vector(source: &dyn TensorSource, name: &str, len: usize) -> Result<Vec<f32>, String> {
    let info = source
        .tensor_info(name)
        .ok_or_else(|| format!("Missing tensor: {name}"))?;
    if info.dims != [len as u64] || info.ggml_type != GGMLType::F32 {
        return Err(format!("Invalid vector tensor: {name}"));
    }
    let bytes = source
        .tensor_slice(name)
        .ok_or_else(|| format!("Missing tensor data: {name}"))?;
    if bytes.len() != checked_product(len, 4, name)? {
        return Err(format!("Invalid {name} byte length"));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect())
}

fn load_f16_vector(source: &dyn TensorSource, name: &str, len: usize) -> Result<Vec<f32>, String> {
    let info = source
        .tensor_info(name)
        .ok_or_else(|| format!("Missing tensor: {name}"))?;
    if info.dims != [len as u64, 1] || info.ggml_type != GGMLType::F16 {
        return Err(format!("Invalid vector tensor: {name}"));
    }
    let bytes = source
        .tensor_slice(name)
        .ok_or_else(|| format!("Missing tensor data: {name}"))?;
    if bytes.len() != checked_product(len, 2, name)? {
        return Err(format!("Invalid {name} byte length"));
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|chunk| f16::from_bits(u16::from_le_bytes(chunk.try_into().unwrap())).to_f32())
        .collect())
}

fn force_f32_linear_into(
    source: &dyn TensorSource,
    name: &str,
    input: &[f32],
    output: &mut [f32],
    n_in: usize,
    n_out: usize,
    scratch: &mut Q8Scratch,
) -> Result<(), String> {
    if input.len() != n_in || output.len() != n_out {
        return Err("Invalid force-F32 linear buffers".into());
    }
    let info = source
        .tensor_info(name)
        .ok_or_else(|| format!("Missing tensor: {name}"))?;
    if info.dims != [n_in as u64, n_out as u64] {
        return Err(format!("Invalid {name} dimensions"));
    }
    if !matches!(info.ggml_type, GGMLType::F16 | GGMLType::F32) {
        return Err(format!("Invalid {name} type for force-F32 linear"));
    }
    let bytes = source
        .tensor_slice(name)
        .ok_or_else(|| format!("Missing tensor data: {name}"))?;
    if bytes.len() != info.nbytes() {
        return Err(format!("Invalid {name} byte length"));
    }
    scratch.force_f32_row.resize(n_in, 0.0);
    match info.ggml_type {
        GGMLType::F16 => {
            let row_bytes = n_in
                .checked_mul(2)
                .ok_or_else(|| format!("Invalid {name} row byte size"))?;
            for (row, output) in bytes.chunks_exact(row_bytes).zip(output) {
                for (value, chunk) in scratch.force_f32_row.iter_mut().zip(row.chunks_exact(2)) {
                    *value = f16::from_bits(u16::from_le_bytes(chunk.try_into().unwrap())).to_f32();
                }
                *output = dot_f32(&scratch.force_f32_row, input, n_in);
            }
        }
        GGMLType::F32 => {
            // The F32 file stores the weights as f32 already, so the row is
            // read as it is rather than widened from F16.
            let row_bytes = n_in
                .checked_mul(4)
                .ok_or_else(|| format!("Invalid {name} row byte size"))?;
            for (row, output) in bytes.chunks_exact(row_bytes).zip(output) {
                for (value, chunk) in scratch.force_f32_row.iter_mut().zip(row.chunks_exact(4)) {
                    *value = f32::from_le_bytes(chunk.try_into().unwrap());
                }
                *output = dot_f32(&scratch.force_f32_row, input, n_in);
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn load_block(
    source: &dyn TensorSource,
    prefix: String,
    modulated: bool,
) -> Result<BlockWeights, String> {
    let vector = |suffix: &str, len| load_f32_vector(source, &format!("{prefix}.{suffix}"), len);
    Ok(BlockWeights {
        qkv: format!("{prefix}.attention.qkv.weight"),
        out: format!("{prefix}.attention.out.weight"),
        w1: format!("{prefix}.feed_forward.w1.weight"),
        w2: format!("{prefix}.feed_forward.w2.weight"),
        w3: format!("{prefix}.feed_forward.w3.weight"),
        attention_norm1: vector("attention_norm1.weight", HIDDEN)?,
        attention_norm2: vector("attention_norm2.weight", HIDDEN)?,
        q_norm: vector("attention.q_norm.weight", ROPE_HEAD_WIDTH)?,
        k_norm: vector("attention.k_norm.weight", ROPE_HEAD_WIDTH)?,
        ffn_norm1: vector("ffn_norm1.weight", HIDDEN)?,
        ffn_norm2: vector("ffn_norm2.weight", HIDDEN)?,
        modulation: if modulated {
            Some(ModulationWeights {
                matrix: format!("{prefix}.adaLN_modulation.0.weight"),
                bias: vector("adaLN_modulation.0.bias", HIDDEN * 4)?,
            })
        } else {
            None
        },
    })
}

pub(crate) fn pad_rows_to_32(
    values: &mut Vec<f32>,
    rows: usize,
    pad_token: &[f32],
) -> Result<(), String> {
    if pad_token.is_empty() || values.len() != checked_product(rows, pad_token.len(), "rows")? {
        return Err("Invalid Z-Image rows for padding".into());
    }
    let padded_rows = padded_to_sequence_multiple(rows)?;
    let target = checked_product(padded_rows, pad_token.len(), "padded rows")?;
    values
        .try_reserve_exact(target.saturating_sub(values.len()))
        .map_err(|error| format!("Failed to allocate Z-Image padding: {error}"))?;
    while values.len() < target {
        values.extend_from_slice(pad_token);
    }
    Ok(())
}

pub(crate) fn euler_flow_step(
    latent: &mut [f32],
    velocity: &[f32],
    sigma: f32,
    sigma_next: f32,
) -> Result<(), String> {
    if latent.len() != velocity.len() {
        return Err(format!(
            "Invalid Z-Image Euler buffer lengths: latent {}, velocity {}",
            latent.len(),
            velocity.len()
        ));
    }
    let c_out = -sigma;
    let step = sigma_next - sigma;
    for (x, v) in latent.iter_mut().zip(velocity) {
        let denoised = *v * c_out + *x;
        let derivative = (*x - denoised) / sigma;
        *x += derivative * step;
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) struct AdaLnModulation<'a> {
    pub(crate) scale_msa: &'a [f32],
    pub(crate) gate_msa: &'a [f32],
    pub(crate) scale_mlp: &'a [f32],
    pub(crate) gate_mlp: &'a [f32],
}

pub(crate) fn split_adaln_modulation(
    values: &[f32],
    hidden: usize,
) -> Result<AdaLnModulation<'_>, String> {
    let expected = hidden
        .checked_mul(4)
        .ok_or("Z-Image AdaLN width overflow")?;
    if hidden == 0 || values.len() != expected {
        return Err(format!(
            "Invalid Z-Image AdaLN length: expected {expected}, got {}",
            values.len()
        ));
    }
    let (scale_msa, rest) = values.split_at(hidden);
    let (gate_msa, rest) = rest.split_at(hidden);
    let (scale_mlp, gate_mlp) = rest.split_at(hidden);
    Ok(AdaLnModulation {
        scale_msa,
        gate_msa,
        scale_mlp,
        gate_mlp,
    })
}

pub(crate) fn scale_modulated_branch(
    values: &mut [f32],
    scales: Option<&[f32]>,
) -> Result<(), String> {
    let Some(scales) = scales else {
        return Ok(());
    };
    if values.len() != scales.len() {
        return Err("Invalid Z-Image AdaLN scale buffers".into());
    }
    // y += y * x  (AdaLN scale: `value = value + value * scale`)
    // 用 vec_mad_self_f32 做 SIMD 优化（FMA 一条指令完成乘加）
    vec_mad_self_f32(values, scales);
    Ok(())
}

/// `tanh` of an AdaLN gate, evaluated once per block.
///
/// The gate is per-channel: every token in a block sees the same `HIDDEN`
/// values. Evaluating `tanh` inside the residual add therefore cost
/// `rows * HIDDEN` transcendental calls for `HIDDEN` distinct ones -- 14.7M
/// calls per block at 512x512 against 3840 distinct values, and `tanh` is the
/// scalar libm call on aarch64.
///
/// `tanh` is a pure function, so hoisting it changes the number of calls and
/// never the result: the arithmetic stays bit-for-bit what it was.
pub(crate) fn tanh_gate(gate: &[f32]) -> Vec<f32> {
    gate.iter().map(|value| value.tanh()).collect()
}

/// `tokens[i] += residual[i] * gate[i]`, with `gate` already `tanh`'d.
fn add_scaled_residual_into(tokens: &mut [f32], residual: &[f32], gate: Option<&[f32]>) {
    match gate {
        Some(gate) => {
            for ((token, residual), gate) in tokens.iter_mut().zip(residual).zip(gate) {
                *token += *residual * gate;
            }
        }
        None => {
            // tokens[i] += residual[i]  (无门控残差加，无 tanh，AVX2/NEON SIMD)
            vec_add_into(residual, tokens);
        }
    }
}

pub(crate) fn add_modulated_residual(
    tokens: &mut [f32],
    residual: &[f32],
    gates: Option<&[f32]>,
) -> Result<(), String> {
    if tokens.len() != residual.len() || gates.is_some_and(|values| values.len() != tokens.len()) {
        return Err("Invalid Z-Image AdaLN residual buffers".into());
    }
    match gates {
        Some(gates) => {
            let gate = tanh_gate(gates);
            add_scaled_residual_into(tokens, residual, Some(&gate));
        }
        None => add_scaled_residual_into(tokens, residual, None),
    }
    Ok(())
}

/// Row-partitioned form of the `copy -> rms_norm -> add_modulated_residual`
/// tail that `run_block_gpu` runs after each projection it reads back.
///
/// `normed` holds the readback of a projection, `tokens` is the residual
/// accumulator it is added into, and `weight` / `gates` are this block's norm
/// gamma and AdaLN gate (both length `HIDDEN`).
///
/// The gated branch of `add_modulated_residual` is a scalar loop calling
/// `gate.tanh()` once per element, and at 512x512 each invocation covers
/// `rows * HIDDEN` = 3840 * 3840 elements. `run_block_gpu` does this twice per
/// block (after the output projection and after the FFN), so one denoise step
/// pays for it 34 * 2 times on the calling thread. Rows are disjoint slices of
/// every buffer, so splitting them across the pool is a pure re-partition: the
/// arithmetic per element, and therefore the result, is unchanged.
fn readback_norm_and_residual_rows(
    pool: &ComputePool,
    tokens: &mut [f32],
    normed: &mut [f32],
    projected: &[f32],
    weight: &[f32],
    gates: Option<&[f32]>,
    rows: usize,
) -> Result<(), String> {
    let width = HIDDEN;
    if projected.len() != rows * width
        || normed.len() != projected.len()
        || tokens.len() != projected.len()
        || weight.len() != width
        || gates.is_some_and(|values| values.len() != width)
    {
        return Err("Invalid Z-Image readback residual shapes".into());
    }
    // The gate is per-channel, so one `tanh` pass covers every row.
    let gates_tanh = gates.map(tanh_gate);
    // Raw pointers keep the closure independent of the borrow checker: each
    // worker only touches the rows it owns.
    let tokens_ptr = tokens.as_mut_ptr() as usize;
    let normed_ptr = normed.as_mut_ptr() as usize;
    let projected_ptr = projected.as_ptr() as usize;
    let weight_ptr = weight.as_ptr() as usize;
    let gates_ptr = gates_tanh
        .as_ref()
        .map_or(0, |values| values.as_ptr() as usize);
    pool.compute(move |ith, nth| {
        let per_worker = rows.div_ceil(nth);
        let start = (ith * per_worker).min(rows);
        let end = (start + per_worker).min(rows);
        if start >= end {
            return;
        }
        // SAFETY: row r is only visited by the worker owning it, and the four
        // row buffers are `rows * width` long and verified above. `projected`,
        // `weight` and the gates are read-only.
        let tokens =
            unsafe { std::slice::from_raw_parts_mut(tokens_ptr as *mut f32, rows * width) };
        let normed =
            unsafe { std::slice::from_raw_parts_mut(normed_ptr as *mut f32, rows * width) };
        let projected =
            unsafe { std::slice::from_raw_parts(projected_ptr as *const f32, rows * width) };
        let weight = unsafe { std::slice::from_raw_parts(weight_ptr as *const f32, width) };
        let gates = (gates_ptr != 0)
            .then(|| unsafe { std::slice::from_raw_parts(gates_ptr as *const f32, width) });
        for row in start..end {
            let begin = row * width;
            let end = begin + width;
            let out = &mut normed[begin..end];
            out.copy_from_slice(&projected[begin..end]);
            rms_norm_inplace(out, weight, RMS_EPSILON);
            // The row shapes were checked above, and the gate is already
            // `tanh`'d, so this cannot fail.
            add_scaled_residual_into(&mut tokens[begin..end], out, gates);
        }
    });
    Ok(())
}

fn real_image_row<'a>(
    tokens: &'a [f32],
    padded_text_rows: usize,
    real_image_rows: usize,
    padded_image_rows: usize,
    image_row: usize,
    width: usize,
) -> Result<&'a [f32], String> {
    if width == 0 || real_image_rows > padded_image_rows {
        return Err("Invalid Z-Image final image-row shape".into());
    }
    let total_rows = padded_text_rows
        .checked_add(padded_image_rows)
        .ok_or("Z-Image final row count overflow")?;
    let expected = checked_product(total_rows, width, "final token rows")?;
    if tokens.len() != expected {
        return Err(format!(
            "Invalid Z-Image final token length: expected {expected}, got {}",
            tokens.len()
        ));
    }
    if image_row >= real_image_rows {
        return Err(format!(
            "Invalid Z-Image real image row: {image_row} >= {real_image_rows}"
        ));
    }
    let row = padded_text_rows
        .checked_add(image_row)
        .ok_or("Z-Image final row offset overflow")?;
    let start = checked_product(row, width, "final row offset")?;
    Ok(&tokens[start..start + width])
}

fn sign_and_unpatchify_image(
    patches: &mut [f32],
    bias: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    output: &mut [f32],
) -> Result<(), String> {
    let (patch_height, patch_width, patch_width_channels) = patch_shape(channels, height, width)?;
    let patch_rows = checked_product(patch_height, patch_width, "output patch rows")?;
    let expected_patches =
        checked_product(patch_rows, patch_width_channels, "output patch values")?;
    let expected_output = channels
        .checked_mul(height)
        .and_then(|value| value.checked_mul(width))
        .ok_or("Z-Image latent shape overflow")?;
    if patches.len() != expected_patches
        || bias.len() != patch_width_channels
        || output.len() != expected_output
    {
        return Err("Invalid Z-Image final output buffers".into());
    }

    for patch in patches.chunks_exact_mut(patch_width_channels) {
        for (value, bias) in patch.iter_mut().zip(bias) {
            *value = -(*value + *bias);
        }
    }
    unpatchify_latent_into(patches, channels, height, width, output)
}

fn timestep_embedding(timestep: f32, output: &mut [f32]) -> Result<(), String> {
    if output.is_empty() || output.len() % 2 != 0 {
        return Err("Z-Image timestep embedding width must be positive and even".into());
    }
    let half = output.len() / 2;
    for index in 0..half {
        let frequency = (-10_000.0f32.ln() * index as f32 / half as f32).exp();
        let angle = timestep * frequency;
        output[index] = angle.cos();
        output[index + half] = angle.sin();
    }
    Ok(())
}

fn z_image_model_timestep(sigma: f32) -> f32 {
    1_000.0 - sigma * 1_000.0
}

pub(crate) fn rotate_interleaved_inplace(values: &mut [f32], rope: &[f32]) -> Result<(), String> {
    if values.len() != rope.len() || values.len() % 2 != 0 {
        return Err("Invalid compact Z-Image RoPE slice".into());
    }
    for (value, rotation) in values.chunks_exact_mut(2).zip(rope.chunks_exact(2)) {
        let first = value[0];
        let second = value[1];
        value[0] = first * rotation[0] - second * rotation[1];
        value[1] = first * rotation[1] + second * rotation[0];
    }
    Ok(())
}

pub(crate) fn attention_into(
    qkv: &[f32],
    tokens: usize,
    heads: usize,
    head_width: usize,
    scores: &mut [f32],
    output: &mut [f32],
    pool: &ComputePool,
) -> Result<(), String> {
    let hidden = checked_product(heads, head_width, "attention hidden")?;
    let qkv_width = checked_product(hidden, 3, "attention QKV")?;
    if qkv.len() != checked_product(tokens, qkv_width, "attention QKV rows")?
        || output.len() != checked_product(tokens, hidden, "attention output")?
        || scores.len() < tokens
    {
        return Err("Invalid Z-Image attention buffers".into());
    }
    let scale = 1.0 / (head_width as f32).sqrt();
    let value_base = hidden * 2;
    let query_blocks = tokens.div_ceil(ATTENTION_QUERY_BLOCK);
    let work_items = checked_product(heads, query_blocks, "attention work items")?;

    // Two things make this loop's cost memory, not arithmetic. Every K vector is
    // 512 KiB per head, and the serial form re-read the whole set once per
    // query: 514 GB of K traffic per denoise step, which at the ~46 GB/s this
    // box sustains in STREAM is the 10 s the profile was reporting. So queries
    // are processed in blocks and each K vector is loaded once for the block,
    // which divides the traffic by the block size. Second, a (query, head) pair
    // touches only `qkv` and one contiguous run of `output`, so the block form
    // is the serial form with a different loop order -- the products, and their
    // order, are unchanged, so this cannot move a bit.
    //
    // The score rows are per thread because the serial code reused the caller's
    // `scores` buffer for every pair; two threads sharing it would stomp.
    // The caller's `scores` buffer is one row long, which the block form cannot
    // use, so the single-threaded path keeps one query at a time. It is the
    // test and single-core path; the per-(query, key) products are the same
    // either way, so it still has to agree with the blocked one bit for bit.
    let threads = pool.n_threads().max(1);
    if threads == 1 {
        for head in 0..heads {
            for block in 0..query_blocks {
                let query_base = block * ATTENTION_QUERY_BLOCK;
                let query_count = (tokens - query_base).min(ATTENTION_QUERY_BLOCK);
                for local in 0..query_count {
                    let query = query_base + local;
                    attention_head_block(
                        qkv,
                        tokens,
                        head_width,
                        hidden,
                        qkv_width,
                        value_base,
                        scale,
                        &mut scores[..tokens],
                        query,
                        1,
                        head,
                        output.as_mut_ptr(),
                    );
                }
            }
        }
        return Ok(());
    }
    ATTENTION_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let needed = threads * ATTENTION_QUERY_BLOCK * tokens;
        if scratch.len() < needed {
            scratch.resize(needed, 0.0);
        }
        let scratch_ptr = scratch.as_mut_ptr();
        let output_ptr = output.as_mut_ptr();
        pool.compute(|thread, threads| {
            for item in (thread..work_items).step_by(threads) {
                let head = item / query_blocks;
                let block = item % query_blocks;
                let query_base = block * ATTENTION_QUERY_BLOCK;
                let query_count = (tokens - query_base).min(ATTENTION_QUERY_BLOCK);
                // SAFETY: `thread` indexes only this worker's rows, and the
                // `output` slice is this item's own queries for one head. The
                // work items partition (head, query block), so no two overlap.
                let rows = unsafe {
                    std::slice::from_raw_parts_mut(
                        scratch_ptr.add(thread * ATTENTION_QUERY_BLOCK * tokens),
                        query_count * tokens,
                    )
                };
                attention_head_block(
                    qkv,
                    tokens,
                    head_width,
                    hidden,
                    qkv_width,
                    value_base,
                    scale,
                    rows,
                    query_base,
                    query_count,
                    head,
                    output_ptr,
                );
            }
        });
    });
    Ok(())
}

/// Queries share a K vector while a block is in flight.
/// Queries that share each K vector.
///
/// The block's score rows are `ATTENTION_QUERY_BLOCK * tokens` floats, and at
/// 512x512 that is 33 KiB at 8, 66 KiB at 16 and 132 KiB at 32. Measured on a
/// full step: 8 -> 15.2 s, 16 -> 16.6 s, 32 -> 16.5 s, so past 8 the rows stop
/// fitting in L1 and the traffic saved is paid back in misses.
const ATTENTION_QUERY_BLOCK: usize = 8;

thread_local! {
    static ATTENTION_SCRATCH: std::cell::RefCell<Vec<f32>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// One (head, query block): the scores of every query in the block against
/// every key, then each query's softmax and value reduction.
#[allow(clippy::too_many_arguments)]
fn attention_head_block(
    qkv: &[f32],
    tokens: usize,
    head_width: usize,
    hidden: usize,
    qkv_width: usize,
    value_base: usize,
    scale: f32,
    scores: &mut [f32],
    query_base: usize,
    query_count: usize,
    head: usize,
    output: *mut f32,
) {
    // The key loop is outermost so each K vector is read once for the whole
    // query block rather than once per query.
    for key in 0..tokens {
        let key_start = key * qkv_width + hidden + head * head_width;
        let key_values = &qkv[key_start..key_start + head_width];
        for local in 0..query_count {
            let query = query_base + local;
            let query_start = query * qkv_width + head * head_width;
            scores[local * tokens + key] = dot_f32(
                &qkv[query_start..query_start + head_width],
                key_values,
                head_width,
            ) * scale;
        }
    }
    // `output` is [query][head][head_width], so a fixed head's runs for
    // consecutive queries are `hidden` apart, not adjacent.
    for local in 0..query_count {
        let query = query_base + local;
        let row = &mut scores[local * tokens..(local + 1) * tokens];
        softmax_inplace(row);
        let at = query * hidden + head * head_width;
        // SAFETY: `at + head_width <= tokens * hidden` because the caller
        // validated the shapes, and work items partition (head, query block),
        // so no other item writes this run.
        let out = unsafe { std::slice::from_raw_parts_mut(output.add(at), head_width) };
        attention_value_reduce(
            qkv,
            row,
            out,
            value_base + head * head_width,
            qkv_width,
            0,
            tokens,
            head_width,
        );
    }
}

pub(crate) fn layer_norm_no_affine(
    input: &[f32],
    output: &mut [f32],
    eps: f32,
) -> Result<(), String> {
    if input.is_empty() || input.len() != output.len() {
        return Err("Invalid Z-Image final LayerNorm buffers".into());
    }
    let sum = input.iter().map(|value| f64::from(*value)).sum::<f64>() as f32;
    let mean = sum / input.len() as f32;
    #[cfg(target_arch = "aarch64")]
    let variance = {
        let group = if crate::ops::scalar_mode() { 1 } else { 4 };
        let mut chunks = input.chunks_exact(group);
        let mut sum = 0.0f64;
        for chunk in &mut chunks {
            if group == 1 {
                let centered = chunk[0] - mean;
                sum += f64::from(centered * centered);
                continue;
            }
            let centered_0 = chunk[0] - mean;
            let centered_1 = chunk[1] - mean;
            let centered_2 = chunk[2] - mean;
            let centered_3 = chunk[3] - mean;
            sum += f64::from(
                (centered_0 * centered_0 + centered_1 * centered_1)
                    + (centered_2 * centered_2 + centered_3 * centered_3),
            );
        }
        sum += chunks
            .remainder()
            .iter()
            .map(|value| {
                let centered = *value - mean;
                f64::from(centered * centered)
            })
            .sum::<f64>();
        (sum / input.len() as f64) as f32
    };
    #[cfg(not(target_arch = "aarch64"))]
    let variance = (input
        .iter()
        .map(|value| {
            let centered = *value - mean;
            f64::from(centered * centered)
        })
        .sum::<f64>()
        / input.len() as f64) as f32;
    let inverse = 1.0 / (variance + eps).sqrt();
    for (output, input) in output.iter_mut().zip(input) {
        *output = (*input - mean) * inverse;
    }
    Ok(())
}

impl ZImageDit {
    pub(crate) fn load(
        source: Arc<dyn TensorSource>,
        pool: Arc<ComputePool>,
    ) -> Result<Self, String> {
        validate_component(source.as_ref(), Component::Dit)?;
        let context_refiners = (0..REFINER_LAYERS)
            .map(|layer| load_block(source.as_ref(), format!("context_refiner.{layer}"), false))
            .collect::<Result<Vec<_>, _>>()?;
        let noise_refiners = (0..REFINER_LAYERS)
            .map(|layer| load_block(source.as_ref(), format!("noise_refiner.{layer}"), true))
            .collect::<Result<Vec<_>, _>>()?;
        let layers = (0..MAIN_LAYERS)
            .map(|layer| load_block(source.as_ref(), format!("layers.{layer}"), true))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            cap_norm: load_f32_vector(source.as_ref(), "cap_embedder.0.weight", CAP_WIDTH)?,
            cap_bias: load_f32_vector(source.as_ref(), "cap_embedder.1.bias", HIDDEN)?,
            x_bias: load_f32_vector(source.as_ref(), "x_embedder.bias", HIDDEN)?,
            cap_pad_token: load_f16_vector(source.as_ref(), "cap_pad_token", HIDDEN)?,
            x_pad_token: load_f16_vector(source.as_ref(), "x_pad_token", HIDDEN)?,
            time_0_bias: load_f32_vector(source.as_ref(), "t_embedder.mlp.0.bias", TIME_HIDDEN)?,
            time_2_bias: load_f32_vector(source.as_ref(), "t_embedder.mlp.2.bias", TIME_WIDTH)?,
            context_refiners,
            noise_refiners,
            layers,
            final_modulation_bias: load_f32_vector(
                source.as_ref(),
                "final_layer.adaLN_modulation.1.bias",
                HIDDEN,
            )?,
            final_bias: load_f32_vector(source.as_ref(), "final_layer.linear.bias", PATCH_WIDTH)?,
            source,
            pool,
        })
    }

    pub(crate) fn predict_flow(
        &self,
        latent: &[f32],
        latent_side: usize,
        context: &[f32],
        context_tokens: usize,
        sigma: f32,
        scratch: &mut DitScratch,
    ) -> Result<(), String> {
        if latent_side == 0 || context_tokens == 0 {
            return Err("Z-Image latent side and context token count must be positive".into());
        }
        if !sigma.is_finite() || !(0.0..=1.0).contains(&sigma) {
            return Err("Z-Image sigma must be finite and within [0, 1]".into());
        }
        let latent_values = checked_product(
            LATENT_CHANNELS,
            checked_product(latent_side, latent_side, "latent spatial")?,
            "latent",
        )?;
        if latent.len() != latent_values {
            return Err(format!(
                "Invalid Z-Image latent length: expected {latent_values}, got {}",
                latent.len()
            ));
        }
        let context_values = checked_product(context_tokens, CAP_WIDTH, "context")?;
        if context.len() != context_values {
            return Err(format!(
                "Invalid Z-Image context length: expected {context_values}, got {}",
                context.len()
            ));
        }
        require_finite(latent, "latent")?;
        require_finite(context, "context")?;

        let t_total = std::time::Instant::now();
        let t_setup = std::time::Instant::now();
        let (patch_height, patch_width, _) =
            patch_shape(LATENT_CHANNELS, latent_side, latent_side)?;
        let image_tokens = checked_product(patch_height, patch_width, "image tokens")?;
        let padded_text = padded_to_sequence_multiple(context_tokens)?;
        let padded_image = padded_to_sequence_multiple(image_tokens)?;
        scratch.prepare(padded_text, padded_image, latent_values)?;

        timestep_embedding(z_image_model_timestep(sigma), &mut scratch.time_frequency)?;
        force_f32_linear_into(
            self.source.as_ref(),
            "t_embedder.mlp.0.weight",
            &scratch.time_frequency,
            &mut scratch.time_hidden,
            TIME_WIDTH,
            TIME_HIDDEN,
            &mut scratch.q8,
        )?;
        for (value, bias) in scratch.time_hidden.iter_mut().zip(&self.time_0_bias) {
            *value += *bias;
        }
        silu_inplace(&mut scratch.time_hidden);
        force_f32_linear_into(
            self.source.as_ref(),
            "t_embedder.mlp.2.weight",
            &scratch.time_hidden,
            &mut scratch.time,
            TIME_HIDDEN,
            TIME_WIDTH,
            &mut scratch.q8,
        )?;
        for (value, bias) in scratch.time.iter_mut().zip(&self.time_2_bias) {
            *value += *bias;
        }
        for row in 0..context_tokens {
            let normalized = &mut scratch.attention[..CAP_WIDTH];
            rms_norm(
                &context[row * CAP_WIDTH..(row + 1) * CAP_WIDTH],
                &self.cap_norm,
                normalized,
                RMS_EPSILON,
            );
            linear_into(
                self.source.as_ref(),
                "cap_embedder.1.weight",
                CAP_WIDTH,
                HIDDEN,
                normalized,
                &mut scratch.text[row * HIDDEN..(row + 1) * HIDDEN],
                &mut scratch.q8,
                self.pool.as_ref(),
            )?;
            for (value, bias) in scratch.text[row * HIDDEN..(row + 1) * HIDDEN]
                .iter_mut()
                .zip(&self.cap_bias)
            {
                *value += *bias;
            }
        }

        patchify_latent_into(
            latent,
            LATENT_CHANNELS,
            latent_side,
            latent_side,
            &mut scratch.patches,
        )?;
        for row in 0..image_tokens {
            linear_into(
                self.source.as_ref(),
                "x_embedder.weight",
                PATCH_WIDTH,
                HIDDEN,
                &scratch.patches[row * PATCH_WIDTH..(row + 1) * PATCH_WIDTH],
                &mut scratch.image[row * HIDDEN..(row + 1) * HIDDEN],
                &mut scratch.q8,
                self.pool.as_ref(),
            )?;
            for (value, bias) in scratch.image[row * HIDDEN..(row + 1) * HIDDEN]
                .iter_mut()
                .zip(&self.x_bias)
            {
                *value += *bias;
            }
        }

        scratch.text.truncate(context_tokens * HIDDEN);
        pad_rows_to_32(&mut scratch.text, context_tokens, &self.cap_pad_token)?;
        scratch.image.truncate(image_tokens * HIDDEN);
        pad_rows_to_32(&mut scratch.image, image_tokens, &self.x_pad_token)?;
        z_image_rope_into(context_tokens, latent_side, latent_side, &mut scratch.rope)?;

        let text_hidden = padded_text * HIDDEN;
        let image_hidden = padded_image * HIDDEN;
        let text_rope = padded_text * ROPE_HEAD_WIDTH;
        let image_rope = padded_image * ROPE_HEAD_WIDTH;
        #[cfg(feature = "parity-trace")]
        {
            crate::parity_trace::report(crate::parity_trace::checkpoint(
                "z_image.dit.prelude.text",
                None,
                &[HIDDEN, padded_text],
                &scratch.text[..text_hidden],
            ));
            crate::parity_trace::report(crate::parity_trace::checkpoint(
                "z_image.dit.prelude.image",
                None,
                &[HIDDEN, padded_image],
                &scratch.image[..image_hidden],
            ));
        }
        let t_setup_done = std::time::Instant::now();

        // Decide the backend once per render. A session that fails to build, or
        // a device that breaks mid-render, must not leave the first layers on
        // the GPU and the rest on the CPU: the two round differently and the
        // image would depend on where it failed.
        #[cfg(feature = "vulkan")]
        let mut gpu_enabled = crate::ops::gpu_matmul_active();

        for (_index, block) in self.context_refiners.iter().enumerate() {
            #[cfg(feature = "vulkan")]
            let mut session = if gpu_enabled {
                take_gpu_session(scratch, padded_text, &mut gpu_enabled)
            } else {
                None
            };
            #[cfg(not(feature = "vulkan"))]
            let mut session: Option<()> = None;
            let outcome = run_block_dispatch(
                self.source.as_ref(),
                self.pool.as_ref(),
                block,
                _index,
                padded_text,
                &mut scratch.text[..text_hidden],
                &scratch.rope[..text_rope],
                None,
                &mut scratch.qkv,
                &mut scratch.attention,
                &mut scratch.ffn,
                &mut scratch.scores,
                &mut scratch.modulation,
                &mut scratch.q8,
                #[cfg(feature = "vulkan")]
                session.as_mut(),
                #[cfg(not(feature = "vulkan"))]
                None::<&mut ()>,
            );
            outcome?;
            #[cfg(feature = "vulkan")]
            if let Some(session) = session {
                scratch.gpu.insert(padded_text, session);
            }
            #[cfg(not(feature = "vulkan"))]
            drop(session);
            #[cfg(feature = "parity-trace")]
            crate::parity_trace::report(crate::parity_trace::checkpoint(
                &format!("z_image.dit.context_refiner.{_index}"),
                Some(_index),
                &[HIDDEN, padded_text],
                &scratch.text[..text_hidden],
            ));
        }
        for (_index, block) in self.noise_refiners.iter().enumerate() {
            #[cfg(feature = "vulkan")]
            let mut session = if gpu_enabled {
                take_gpu_session(scratch, padded_image, &mut gpu_enabled)
            } else {
                None
            };
            #[cfg(not(feature = "vulkan"))]
            let mut session: Option<()> = None;
            let outcome = run_block_dispatch(
                self.source.as_ref(),
                self.pool.as_ref(),
                block,
                REFINER_LAYERS + _index,
                padded_image,
                &mut scratch.image[..image_hidden],
                &scratch.rope[text_rope..text_rope + image_rope],
                Some(&scratch.time),
                &mut scratch.qkv,
                &mut scratch.attention,
                &mut scratch.ffn,
                &mut scratch.scores,
                &mut scratch.modulation,
                &mut scratch.q8,
                #[cfg(feature = "vulkan")]
                session.as_mut(),
                #[cfg(not(feature = "vulkan"))]
                None::<&mut ()>,
            );
            outcome?;
            #[cfg(feature = "vulkan")]
            if let Some(session) = session {
                scratch.gpu.insert(padded_image, session);
            }
            #[cfg(not(feature = "vulkan"))]
            drop(session);
            #[cfg(feature = "parity-trace")]
            crate::parity_trace::report(crate::parity_trace::checkpoint(
                &format!("z_image.dit.noise_refiner.{_index}"),
                Some(_index),
                &[HIDDEN, padded_image],
                &scratch.image[..image_hidden],
            ));
        }

        scratch.tokens[..text_hidden].copy_from_slice(&scratch.text[..text_hidden]);
        scratch.tokens[text_hidden..text_hidden + image_hidden]
            .copy_from_slice(&scratch.image[..image_hidden]);
        let total_tokens = padded_text + padded_image;
        let total_hidden = text_hidden + image_hidden;
        let total_rope = text_rope + image_rope;
        for (_index, block) in self.layers.iter().enumerate() {
            #[cfg(feature = "vulkan")]
            let mut session = if gpu_enabled {
                take_gpu_session(scratch, total_tokens, &mut gpu_enabled)
            } else {
                None
            };
            #[cfg(not(feature = "vulkan"))]
            let mut session: Option<()> = None;
            let outcome = run_block_dispatch(
                self.source.as_ref(),
                self.pool.as_ref(),
                block,
                2 * REFINER_LAYERS + _index,
                total_tokens,
                &mut scratch.tokens[..total_hidden],
                &scratch.rope[..total_rope],
                Some(&scratch.time),
                &mut scratch.qkv,
                &mut scratch.attention,
                &mut scratch.ffn,
                &mut scratch.scores,
                &mut scratch.modulation,
                &mut scratch.q8,
                #[cfg(feature = "vulkan")]
                session.as_mut(),
                #[cfg(not(feature = "vulkan"))]
                None::<&mut ()>,
            );
            outcome?;
            #[cfg(feature = "vulkan")]
            if let Some(session) = session {
                scratch.gpu.insert(total_tokens, session);
            }
            #[cfg(not(feature = "vulkan"))]
            drop(session);
        }
        let t_layers_done = std::time::Instant::now();
        // Per-block count of projections the GPU took. This is the probe that
        // found the AdaLN latch: an empty list meant `run_block_gpu` had stopped
        // being called, so the render was silently on the CPU with no error in
        // the timings. Set RUST_GPU_DIAG=1 to see it.
        #[cfg(feature = "vulkan")]
        if gpu_diag_enabled() {
            if let Some(session) = scratch.gpu.get(&total_tokens) {
                let (blocks, projections) = GPU_BLOCKS_TAKEN.with(|c| {
                    let mut taken = c.borrow_mut();
                    let seen = (taken.0, taken.1);
                    *taken = (0, 0);
                    seen
                });
                eprintln!(
                    "[diag] sigma={sigma:.3} dispatches={} blocks_on_gpu={blocks} projections={projections}",
                    session.ops().recorded_dispatch_count(),
                );
            }
        }

        eprintln!(
            "[profile] sigma={:.3} setup={:.1}ms main_layers={:.1}ms total_so_far={:.1}ms",
            sigma,
            t_setup_done.duration_since(t_setup).as_secs_f64() * 1000.0,
            t_layers_done.duration_since(t_setup_done).as_secs_f64() * 1000.0,
            t_total.elapsed().as_secs_f64() * 1000.0,
        );

        for (output, input) in scratch.time_frequency.iter_mut().zip(&scratch.time) {
            *output = silu(*input);
        }
        linear_into(
            self.source.as_ref(),
            "final_layer.adaLN_modulation.1.weight",
            TIME_WIDTH,
            HIDDEN,
            &scratch.time_frequency,
            &mut scratch.modulation[..HIDDEN],
            &mut scratch.q8,
            self.pool.as_ref(),
        )?;
        for (value, bias) in scratch.modulation[..HIDDEN]
            .iter_mut()
            .zip(&self.final_modulation_bias)
        {
            *value += *bias;
        }
        resize_zeroed(
            &mut scratch.patches,
            checked_product(image_tokens, PATCH_WIDTH, "output patches")?,
            "Z-Image output patches",
        )?;
        for row in 0..image_tokens {
            let normalized = &mut scratch.attention[..HIDDEN];
            layer_norm_no_affine(
                real_image_row(
                    &scratch.tokens[..total_hidden],
                    padded_text,
                    image_tokens,
                    padded_image,
                    row,
                    HIDDEN,
                )?,
                normalized,
                FINAL_NORM_EPSILON,
            )?;
            scale_modulated_branch(normalized, Some(&scratch.modulation[..HIDDEN]))?;
            force_f32_linear_into(
                self.source.as_ref(),
                "final_layer.linear.weight",
                normalized,
                &mut scratch.patches[row * PATCH_WIDTH..(row + 1) * PATCH_WIDTH],
                HIDDEN,
                PATCH_WIDTH,
                &mut scratch.q8,
            )?;
        }
        sign_and_unpatchify_image(
            &mut scratch.patches,
            &self.final_bias,
            LATENT_CHANNELS,
            latent_side,
            latent_side,
            &mut scratch.velocity,
        )?;
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "z_image.dit.velocity",
            None,
            &[latent_side, latent_side, LATENT_CHANNELS],
            &scratch.velocity,
        ));
        require_finite(&scratch.velocity, "predicted flow")
    }

    pub(crate) fn denoise(
        &self,
        context: &[f32],
        context_tokens: usize,
        options: &ZImageOptions,
    ) -> Result<Vec<f32>, String> {
        if options.resolution == 0 || options.resolution % 8 != 0 {
            return Err("Z-Image resolution must be a positive multiple of 8".into());
        }
        let sigmas = z_image_sigmas(options.steps)?;
        let latent_side = options.resolution / 8;
        let latent_len = checked_product(
            LATENT_CHANNELS,
            checked_product(latent_side, latent_side, "latent spatial")?,
            "latent",
        )?;
        let mut latent = zeroed_f32("Z-Image initial noise", latent_len)?;
        TorchMt19937::new(options.seed as u64).fill_normal(&mut latent);
        #[cfg(feature = "parity-trace")]
        {
            crate::parity_trace::report(crate::parity_trace::checkpoint(
                "z_image.initial_noise",
                None,
                &[latent_side, latent_side, LATENT_CHANNELS],
                &latent,
            ));
            crate::parity_trace::report(crate::parity_trace::checkpoint(
                "z_image.sigmas",
                None,
                &[sigmas.len()],
                &sigmas,
            ));
            let timesteps = sigmas[..sigmas.len() - 1]
                .iter()
                .map(|sigma| sigma * 1_000.0)
                .collect::<Vec<_>>();
            crate::parity_trace::report(crate::parity_trace::checkpoint(
                "z_image.timesteps",
                None,
                &[timesteps.len()],
                &timesteps,
            ));
        }
        let mut scratch = DitScratch::new();
        // 重置 profile 计时器（首次 predict_flow 后会报告累计）
        PROFILE_TIMERS.with(|cell| {
            *cell.borrow_mut() = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        });
        #[cfg(feature = "vulkan")]
        gpu_profile_reset();
        for pair in sigmas.windows(2) {
            let sigma = pair[0];
            let sigma_next = pair[1];
            self.predict_flow(
                &latent,
                latent_side,
                context,
                context_tokens,
                sigma,
                &mut scratch,
            )?;
            euler_flow_step(&mut latent, &scratch.velocity, sigma, sigma_next)?;
            require_finite(&latent, "Euler latent")?;
        }
        #[cfg(feature = "vulkan")]
        gpu_profile_report(sigmas.len() - 1);
        #[cfg(feature = "vulkan")]
        {
            crate::vulkan::dump_submit_trace();
            crate::vulkan::ops::dump_dispatch_trace();
            crate::vulkan::ops::dump_dispatch_log();
        }
        // 输出累计的 profile
        let t = PROFILE_TIMERS.with(|cell| *cell.borrow());
        let total = t.0 + t.1 + t.2 + t.3 + t.4 + t.5 + t.6 + t.7 + t.8;
        let pct = |x: f64| if total > 0.0 { x / total * 100.0 } else { 0.0 };
        eprintln!(
            "\n[block-profile over {} denoise steps] total={:.1}ms",
            sigmas.len() - 1,
            total
        );
        eprintln!("  modulation:           {:8.1}ms ({:5.1}%)", t.0, pct(t.0));
        eprintln!("  rms_norm:              {:8.1}ms ({:5.1}%)", t.1, pct(t.1));
        eprintln!("  scale_modulated:      {:8.1}ms ({:5.1}%)", t.2, pct(t.2));
        eprintln!("  linear qkv:           {:8.1}ms ({:5.1}%)", t.3, pct(t.3));
        eprintln!(
            "  rope_neox_inplace:                {:8.1}ms ({:5.1}%)",
            t.4,
            pct(t.4)
        );
        eprintln!("  attention_into:       {:8.1}ms ({:5.1}%)", t.5, pct(t.5));
        eprintln!("  linear out:           {:8.1}ms ({:5.1}%)", t.6, pct(t.6));
        eprintln!("  linear ffn (w1+w3+w2): {:8.1}ms ({:5.1}%)", t.7, pct(t.7));
        eprintln!(
            "  other (zero-cost in for row): {:8.1}ms ({:5.1}%)",
            t.8,
            pct(t.8)
        );
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "z_image.final_latent",
            None,
            &[latent_side, latent_side, LATENT_CHANNELS],
            &latent,
        ));
        Ok(latent)
    }
}

#[allow(clippy::too_many_arguments)]
/// Route one block to the GPU, falling back to [`run_block`] on any problem.
///
/// `layer` identifies the weight matrices for the session's upload cache and is
/// ignored by the CPU path, which looks them up by name.
#[cfg(feature = "vulkan")]
#[allow(clippy::too_many_arguments)]
fn run_block_dispatch(
    source: &dyn TensorSource,
    pool: &ComputePool,
    block: &BlockWeights,
    layer: usize,
    rows: usize,
    tokens: &mut [f32],
    rope: &[f32],
    time: Option<&[f32]>,
    qkv: &mut [f32],
    attention: &mut [f32],
    ffn: &mut [f32],
    scores: &mut [f32],
    modulation: &mut [f32],
    q8: &mut Q8Scratch,
    session: Option<&mut crate::models::diffusion::z_image::dit_gpu::DitGpuSession>,
) -> Result<(), String> {
    if let Some(session) = session {
        #[cfg(feature = "vulkan")]
        let attention_on_gpu = gpu_attention_enabled();
        #[cfg(not(feature = "vulkan"))]
        let attention_on_gpu = false;
        match run_block_gpu(
            session,
            source,
            block,
            layer,
            rows,
            tokens,
            rope,
            time,
            qkv,
            attention,
            ffn,
            scores,
            modulation,
            q8,
            pool,
            attention_on_gpu,
        ) {
            Ok(()) => return Ok(()),
            Err(error) => {
                // A shape the device rejects leaves it healthy, so only a real
                // device failure trips the fuse. Switching backends mid-render
                // would change the output, so the choice is latched per render
                // by the caller rather than per block.
                eprintln!("[GPU] Z-Image block {layer} fell back to the CPU: {error}");
                if !error.contains("Unsupported") && !error.contains("dispatch failed") {
                    crate::vulkan::mark_gpu_broken(&error);
                }
            }
        }
    }
    run_block(
        source, pool, block, rows, tokens, rope, time, qkv, attention, ffn, scores, modulation, q8,
    )
}

/// Without the Vulkan feature the wrapper collapses to the CPU block, so the
/// call sites do not each need a cfg.
#[cfg(not(feature = "vulkan"))]
#[allow(clippy::too_many_arguments)]
fn run_block_dispatch(
    source: &dyn TensorSource,
    pool: &ComputePool,
    block: &BlockWeights,
    _layer: usize,
    rows: usize,
    tokens: &mut [f32],
    rope: &[f32],
    time: Option<&[f32]>,
    qkv: &mut [f32],
    attention: &mut [f32],
    ffn: &mut [f32],
    scores: &mut [f32],
    modulation: &mut [f32],
    q8: &mut Q8Scratch,
    _session: Option<&mut ()>,
) -> Result<(), String> {
    run_block(
        source, pool, block, rows, tokens, rope, time, qkv, attention, ffn, scores, modulation, q8,
    )
}

fn run_block(
    source: &dyn TensorSource,
    pool: &ComputePool,
    block: &BlockWeights,
    rows: usize,
    tokens: &mut [f32],
    rope: &[f32],
    time: Option<&[f32]>,
    qkv: &mut [f32],
    attention: &mut [f32],
    ffn: &mut [f32],
    scores: &mut [f32],
    modulation: &mut [f32],
    q8: &mut Q8Scratch,
) -> Result<(), String> {
    let hidden_len = checked_product(rows, HIDDEN, "block tokens")?;
    let qkv_len = checked_product(rows, QKV_WIDTH, "block QKV")?;
    let ffn_len = checked_product(rows, FFN_WIDTH, "block FFN")?;
    if tokens.len() != hidden_len
        || rope.len() != checked_product(rows, ROPE_HEAD_WIDTH, "block RoPE")?
        || qkv.len() < qkv_len
        || attention.len() < hidden_len
        || ffn.len() < ffn_len
        || scores.len() < rows
        || modulation.len() < HIDDEN * 4
    {
        return Err("Invalid Z-Image transformer scratch".into());
    }

    // DEBUG profile: 累计各阶段耗时
    let mut t_modulation = std::time::Duration::ZERO;
    let mut t_rms_norm = std::time::Duration::ZERO;
    let mut t_scale_mod = std::time::Duration::ZERO;
    let mut t_linear_qkv = std::time::Duration::ZERO;
    let mut t_rope = std::time::Duration::ZERO;
    let mut t_attention = std::time::Duration::ZERO;
    let mut t_linear_out = std::time::Duration::ZERO;
    let mut t_linear_ffn = std::time::Duration::ZERO;
    let mut t_residual = std::time::Duration::ZERO;
    let _t_other = std::time::Duration::ZERO;
    let block_start = std::time::Instant::now();

    let modulations = if let Some(weights) = &block.modulation {
        let time = time.ok_or("Missing Z-Image AdaLN input")?;
        let t_mod = std::time::Instant::now();
        linear_into_ggml(
            source,
            &weights.matrix,
            TIME_WIDTH,
            HIDDEN * 4,
            time,
            &mut modulation[..HIDDEN * 4],
            q8,
            pool,
        )?;
        for (value, bias) in modulation[..HIDDEN * 4].iter_mut().zip(&weights.bias) {
            *value += *bias;
        }
        let split = split_adaln_modulation(&modulation[..HIDDEN * 4], HIDDEN)?;
        t_modulation += t_mod.elapsed();
        Some(split)
    } else {
        if time.is_some() {
            return Err("Unexpected Z-Image AdaLN input".into());
        }
        None
    };

    // The AdaLN gate is per-channel, so `tanh` is evaluated once per block
    // instead of once per row.
    let tanh_msa = modulations.map(|values| tanh_gate(values.gate_msa));
    let tanh_mlp = modulations.map(|values| tanh_gate(values.gate_mlp));

    for row in 0..rows {
        {
            let token = &tokens[row * HIDDEN..(row + 1) * HIDDEN];
            let normalized = &mut attention[row * HIDDEN..(row + 1) * HIDDEN];
            let t = std::time::Instant::now();
            rms_norm(token, &block.attention_norm1, normalized, RMS_EPSILON);
            t_rms_norm += t.elapsed();
            let t = std::time::Instant::now();
            scale_modulated_branch(normalized, modulations.map(|values| values.scale_msa))?;
            t_scale_mod += t.elapsed();
            let t = std::time::Instant::now();
            linear_into(
                source,
                &block.qkv,
                HIDDEN,
                QKV_WIDTH,
                normalized,
                &mut qkv[row * QKV_WIDTH..(row + 1) * QKV_WIDTH],
                q8,
                pool,
            )?;
            t_linear_qkv += t.elapsed();
        }
    }

    let t = std::time::Instant::now();
    for row in 0..rows {
        let rotation = &rope[row * ROPE_HEAD_WIDTH..(row + 1) * ROPE_HEAD_WIDTH];
        let row_qkv = &mut qkv[row * QKV_WIDTH..(row + 1) * QKV_WIDTH];
        for head in 0..HEADS {
            let start = head * ROPE_HEAD_WIDTH;
            let query = &mut row_qkv[start..start + ROPE_HEAD_WIDTH];
            rms_norm_inplace(query, &block.q_norm, QK_RMS_EPSILON);
            rotate_interleaved_inplace(query, rotation)?;

            let key_start = HIDDEN + start;
            let key = &mut row_qkv[key_start..key_start + ROPE_HEAD_WIDTH];
            rms_norm_inplace(key, &block.k_norm, QK_RMS_EPSILON);
            rotate_interleaved_inplace(key, rotation)?;
        }
    }
    t_rope = t.elapsed();

    let t = std::time::Instant::now();
    attention_into(
        &qkv[..qkv_len],
        rows,
        HEADS,
        ROPE_HEAD_WIDTH,
        scores,
        &mut attention[..hidden_len],
        pool,
    )?;
    t_attention = t.elapsed();

    for row in 0..rows {
        let t = std::time::Instant::now();
        linear_into(
            source,
            &block.out,
            HIDDEN,
            HIDDEN,
            &attention[row * HIDDEN..(row + 1) * HIDDEN],
            &mut qkv[row * HIDDEN..(row + 1) * HIDDEN],
            q8,
            pool,
        )?;
        t_linear_out += t.elapsed();
        let projected = &mut qkv[row * HIDDEN..(row + 1) * HIDDEN];
        rms_norm_inplace(projected, &block.attention_norm2, RMS_EPSILON);
        add_scaled_residual_into(
            &mut tokens[row * HIDDEN..(row + 1) * HIDDEN],
            projected,
            tanh_msa.as_deref(),
        );
    }

    for row in 0..rows {
        {
            let token = &tokens[row * HIDDEN..(row + 1) * HIDDEN];
            let normalized = &mut attention[row * HIDDEN..(row + 1) * HIDDEN];
            let t = std::time::Instant::now();
            rms_norm(token, &block.ffn_norm1, normalized, RMS_EPSILON);
            t_rms_norm += t.elapsed();
            let t = std::time::Instant::now();
            scale_modulated_branch(normalized, modulations.map(|values| values.scale_mlp))?;
            t_scale_mod += t.elapsed();
            let t = std::time::Instant::now();
            linear_into(
                source,
                &block.w1,
                HIDDEN,
                FFN_WIDTH,
                normalized,
                &mut qkv[row * FFN_WIDTH..(row + 1) * FFN_WIDTH],
                q8,
                pool,
            )?;
            t_linear_ffn += t.elapsed();
            let t = std::time::Instant::now();
            linear_into(
                source,
                &block.w3,
                HIDDEN,
                FFN_WIDTH,
                normalized,
                &mut ffn[row * FFN_WIDTH..(row + 1) * FFN_WIDTH],
                q8,
                pool,
            )?;
            t_linear_ffn += t.elapsed();
        }
        silu_mul_inplace(
            &qkv[row * FFN_WIDTH..(row + 1) * FFN_WIDTH],
            &mut ffn[row * FFN_WIDTH..(row + 1) * FFN_WIDTH],
        );
        {
            let normalized = &mut attention[row * HIDDEN..(row + 1) * HIDDEN];
            let t = std::time::Instant::now();
            linear_into_scaled(
                source,
                &block.w2,
                FFN_WIDTH,
                HIDDEN,
                &ffn[row * FFN_WIDTH..(row + 1) * FFN_WIDTH],
                normalized,
                q8,
                pool,
                1.0 / 128.0,
            )?;
            t_linear_ffn += t.elapsed();
        }
        let normalized = &mut attention[row * HIDDEN..(row + 1) * HIDDEN];
        rms_norm_inplace(normalized, &block.ffn_norm2, RMS_EPSILON);
        let t = std::time::Instant::now();
        add_scaled_residual_into(
            &mut tokens[row * HIDDEN..(row + 1) * HIDDEN],
            normalized,
            tanh_mlp.as_deref(),
        );
        t_residual += t.elapsed();
    }

    // 累计到 thread_local
    let block_total = block_start.elapsed();
    let accounted = t_modulation
        + t_rms_norm
        + t_scale_mod
        + t_linear_qkv
        + t_rope
        + t_attention
        + t_linear_out
        + t_linear_ffn
        + t_residual;
    let other = block_total.saturating_sub(accounted);
    PROFILE_TIMERS.with(|cell| {
        let mut t = cell.borrow_mut();
        t.0 += t_modulation.as_secs_f64() * 1000.0;
        t.1 += t_rms_norm.as_secs_f64() * 1000.0;
        t.2 += t_scale_mod.as_secs_f64() * 1000.0;
        t.3 += t_linear_qkv.as_secs_f64() * 1000.0;
        t.4 += t_rope.as_secs_f64() * 1000.0;
        t.5 += t_attention.as_secs_f64() * 1000.0;
        t.6 += t_linear_out.as_secs_f64() * 1000.0;
        t.7 += t_linear_ffn.as_secs_f64() * 1000.0;
        t.8 += other.as_secs_f64() * 1000.0;
    });

    Ok(())
}

thread_local! {
    static PROFILE_TIMERS: std::cell::RefCell<(f64, f64, f64, f64, f64, f64, f64, f64, f64)> =
        std::cell::RefCell::new((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0));
}

/// The GPU block's own breakdown, because `PROFILE_TIMERS` is fed by the CPU
/// block and reads all zeroes on this path -- which is what made the CPU
/// attention share of a step unknowable from the profile output.
thread_local! {}

#[cfg(feature = "vulkan")]
fn gpu_diag_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("RUST_GPU_DIAG").is_ok())
}

/// How many blocks in the step took the GPU path, and how many projections each
/// bound. Diagnostic only, and the number that matters is the count: zero when
/// the device has been latched off.
#[cfg(feature = "vulkan")]
thread_local! {
    static GPU_BLOCKS_TAKEN: std::cell::RefCell<(usize, usize)> =
        const { std::cell::RefCell::new((0, 0)) };
}

#[cfg(feature = "vulkan")]
thread_local! {
    static GPU_PROFILE_TIMERS: std::cell::RefCell<[f64; 10]> =
        const { std::cell::RefCell::new([0.0; 10]) };
}

const GPU_PHASE_LABELS: [&str; 9] = [
    "modulation (host)",
    "norm+adaln+qkv (gpu)",
    "rope (host)",
    "attention (host)",
    "out proj (gpu)",
    "ffn: main stack (gpu)",
    "ffn: refiner",
    "  host norm+residual (of ffn)",
    "  host silu (of ffn)",
];

/// Slot 3 wraps both the device and the CPU attention branch, so its host/gpu
/// suffix cannot be a constant. `RUST_GPU_ATTENTION=0` moves ~27 s of the step
/// (measured: 10.8 s -> 27.0 s over 8 steps at 512x512, seed 42) into this slot,
/// which is what the runtime value reports.
#[cfg(feature = "vulkan")]
fn gpu_phase_label(slot: usize) -> &'static str {
    match slot {
        3 if gpu_attention_enabled() => "attention (gpu)",
        3 => "attention (host)",
        _ => GPU_PHASE_LABELS[slot],
    }
}

#[cfg(feature = "vulkan")]
fn gpu_profile_add(slot: usize, started: std::time::Instant) {
    GPU_PROFILE_TIMERS.with(|cell| {
        cell.borrow_mut()[slot] += started.elapsed().as_secs_f64() * 1e3;
    });
}

#[cfg(feature = "vulkan")]
fn gpu_profile_reset() {
    GPU_PROFILE_TIMERS.with(|cell| *cell.borrow_mut() = [0.0; 10]);
}

#[cfg(feature = "vulkan")]
fn gpu_profile_report(steps: usize) {
    let t = GPU_PROFILE_TIMERS.with(|cell| *cell.borrow());
    // Slots 7 and 8 are subsets of slot 5, so the total stops at the first
    // non-overlapping 7; counting them again would report a step that never
    // happened.
    const DISJOINT: usize = 7;
    let total: f64 = t[..DISJOINT].iter().sum();
    if total <= 0.0 {
        return;
    }
    let pct = |x: f64| x / total * 100.0;
    eprintln!("\n[gpu-block-profile over {steps} denoise steps] total={total:.1}ms");
    for (slot, label) in GPU_PHASE_LABELS.iter().enumerate() {
        let label = gpu_phase_label(slot);
        let value = t[slot];
        if value == 0.0 && label.starts_with("  ") {
            continue;
        }
        eprintln!("  {label:22} {value:9.1}ms ({:5.1}%)", pct(value));
    }
}

pub(crate) fn time_snr_shift(alpha: f32, t: f32) -> f32 {
    if alpha == 1.0 {
        t
    } else {
        alpha * t / (1.0 + (alpha - 1.0) * t)
    }
}

pub(crate) fn z_image_sigmas(steps: usize) -> Result<Vec<f32>, String> {
    if steps == 0 {
        return Err("Z-Image steps must be positive".into());
    }
    if steps == 1 {
        return Ok(vec![time_snr_shift(3.0, 1.0), 0.0]);
    }
    let stride = 999.0 / (steps - 1) as f32;
    let mut result = (0..steps)
        .map(|index| {
            let timestep = (-stride).mul_add(index as f32, 999.0);
            time_snr_shift(3.0, (timestep + 1.0) / 1000.0)
        })
        .collect::<Vec<_>>();
    result.push(0.0);
    Ok(result)
}

fn zeroed_f32(name: &str, len: usize) -> Result<Vec<f32>, String> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|error| format!("Failed to allocate {name}: {error}"))?;
    values.resize(len, 0.0);
    Ok(values)
}

fn patch_shape(
    channels: usize,
    height: usize,
    width: usize,
) -> Result<(usize, usize, usize), String> {
    if channels == 0 || height == 0 || width == 0 {
        return Err("Z-Image latent dimensions must be positive".into());
    }
    let patch_height = height
        .checked_add(PATCH_SIZE - 1)
        .ok_or("Z-Image latent shape overflow")?
        / PATCH_SIZE;
    let patch_width = width
        .checked_add(PATCH_SIZE - 1)
        .ok_or("Z-Image latent shape overflow")?
        / PATCH_SIZE;
    let patch_width_channels = channels
        .checked_mul(PATCH_SIZE * PATCH_SIZE)
        .ok_or("Z-Image patch width overflow")?;
    Ok((patch_height, patch_width, patch_width_channels))
}

pub(crate) fn patchify_latent(
    latent: &[f32],
    channels: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>, String> {
    let mut output = Vec::new();
    patchify_latent_into(latent, channels, height, width, &mut output)?;
    Ok(output)
}

fn patchify_latent_into(
    latent: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    output: &mut Vec<f32>,
) -> Result<(), String> {
    let expected = channels
        .checked_mul(height)
        .and_then(|value| value.checked_mul(width))
        .ok_or("Z-Image latent shape overflow")?;
    if latent.len() != expected {
        return Err(format!(
            "Invalid Z-Image latent length: expected {expected}, got {}",
            latent.len()
        ));
    }
    let (patch_height, patch_width, patch_width_channels) = patch_shape(channels, height, width)?;
    let output_len = patch_height
        .checked_mul(patch_width)
        .and_then(|value| value.checked_mul(patch_width_channels))
        .ok_or("Z-Image patch shape overflow")?;
    resize_zeroed(output, output_len, "Z-Image patches")?;
    output.fill(0.0);

    for patch_y in 0..patch_height {
        for patch_x in 0..patch_width {
            let token = patch_y * patch_width + patch_x;
            for inner_y in 0..PATCH_SIZE {
                let y = patch_y * PATCH_SIZE + inner_y;
                if y >= height {
                    continue;
                }
                for inner_x in 0..PATCH_SIZE {
                    let x = patch_x * PATCH_SIZE + inner_x;
                    if x >= width {
                        continue;
                    }
                    let patch_offset = (inner_y * PATCH_SIZE + inner_x) * channels;
                    for channel in 0..channels {
                        let source = (channel * height + y) * width + x;
                        output[token * patch_width_channels + patch_offset + channel] =
                            latent[source];
                    }
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn unpatchify_latent(
    patches: &[f32],
    channels: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>, String> {
    let (patch_height, patch_width, patch_width_channels) = patch_shape(channels, height, width)?;
    let expected = patch_height
        .checked_mul(patch_width)
        .and_then(|value| value.checked_mul(patch_width_channels))
        .ok_or("Z-Image patch shape overflow")?;
    if patches.len() != expected {
        return Err(format!(
            "Invalid Z-Image patch length: expected {expected}, got {}",
            patches.len()
        ));
    }
    let output_len = channels
        .checked_mul(height)
        .and_then(|value| value.checked_mul(width))
        .ok_or("Z-Image latent shape overflow")?;
    let mut output = zeroed_f32("Z-Image latent", output_len)?;
    unpatchify_latent_into(patches, channels, height, width, &mut output)?;
    Ok(output)
}

fn unpatchify_latent_into(
    patches: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    output: &mut [f32],
) -> Result<(), String> {
    let (patch_height, patch_width, patch_width_channels) = patch_shape(channels, height, width)?;
    let expected = patch_height
        .checked_mul(patch_width)
        .and_then(|value| value.checked_mul(patch_width_channels))
        .ok_or("Z-Image patch shape overflow")?;
    if patches.len() != expected {
        return Err(format!(
            "Invalid Z-Image patch length: expected {expected}, got {}",
            patches.len()
        ));
    }
    let output_len = channels
        .checked_mul(height)
        .and_then(|value| value.checked_mul(width))
        .ok_or("Z-Image latent shape overflow")?;
    if output.len() != output_len {
        return Err(format!(
            "Invalid Z-Image latent output length: expected {output_len}, got {}",
            output.len()
        ));
    }

    for channel in 0..channels {
        for y in 0..height {
            for x in 0..width {
                let token = (y / PATCH_SIZE) * patch_width + x / PATCH_SIZE;
                let patch_offset = ((y % PATCH_SIZE) * PATCH_SIZE + x % PATCH_SIZE) * channels;
                output[(channel * height + y) * width + x] =
                    patches[token * patch_width_channels + patch_offset + channel];
            }
        }
    }
    Ok(())
}

fn padded_to_sequence_multiple(value: usize) -> Result<usize, String> {
    value
        .checked_add(SEQUENCE_MULTIPLE - 1)
        .map(|value| value / SEQUENCE_MULTIPLE * SEQUENCE_MULTIPLE)
        .ok_or_else(|| "Z-Image sequence length overflow".into())
}

pub(crate) fn z_image_rope(
    text_tokens: usize,
    image_width: usize,
    image_height: usize,
) -> Result<Vec<f32>, String> {
    let mut output = Vec::new();
    z_image_rope_into(text_tokens, image_width, image_height, &mut output)?;
    Ok(output)
}

fn z_image_rope_into(
    text_tokens: usize,
    image_width: usize,
    image_height: usize,
    output: &mut Vec<f32>,
) -> Result<(), String> {
    if text_tokens == 0 || image_width == 0 || image_height == 0 {
        return Err("Z-Image RoPE dimensions must be positive".into());
    }
    let axes_sum = ROPE_AXES.iter().try_fold(0usize, |sum, axis| {
        if axis % 2 != 0 {
            return Err("Z-Image RoPE axes must be even".to_string());
        }
        sum.checked_add(*axis)
            .ok_or_else(|| "Z-Image RoPE head width overflow".into())
    })?;
    if axes_sum != ROPE_HEAD_WIDTH {
        return Err("Z-Image RoPE axes must match the attention head width".into());
    }

    let patch_width = image_width
        .checked_add(PATCH_SIZE - 1)
        .ok_or("Z-Image image shape overflow")?
        / PATCH_SIZE;
    let patch_height = image_height
        .checked_add(PATCH_SIZE - 1)
        .ok_or("Z-Image image shape overflow")?
        / PATCH_SIZE;
    let image_tokens = patch_width
        .checked_mul(patch_height)
        .ok_or("Z-Image image token count overflow")?;
    let padded_text = padded_to_sequence_multiple(text_tokens)?;
    let padded_image = padded_to_sequence_multiple(image_tokens)?;
    let position_count = padded_text
        .checked_add(padded_image)
        .ok_or("Z-Image position count overflow")?;
    let output_len = position_count
        .checked_mul(ROPE_HEAD_WIDTH)
        .ok_or("Z-Image RoPE output size overflow")?;
    resize_zeroed(output, output_len, "Z-Image RoPE")?;

    for position_index in 0..position_count {
        let positions = if position_index < padded_text {
            [(position_index + 1) as f32, 0.0, 0.0]
        } else {
            let image_index = position_index - padded_text;
            if image_index < image_tokens {
                [
                    (padded_text + 1) as f32,
                    (image_index / patch_width) as f32,
                    (image_index % patch_width) as f32,
                ]
            } else {
                [0.0, 0.0, 0.0]
            }
        };

        let mut output_index = position_index * ROPE_HEAD_WIDTH;
        for (axis, dimension) in ROPE_AXES.iter().copied().enumerate() {
            let half = dimension / 2;
            let end = (dimension as f32 - 2.0) / dimension as f32;
            let step = end / (half - 1) as f32;
            for frequency in 0..half {
                let scale = frequency as f32 * step;
                let omega = 1.0 / ROPE_THETA.powf(scale);
                let angle = positions[axis] * omega;
                let (cosine, sine) = rope_sin_cos(angle);
                output[output_index] = cosine;
                output[output_index + 1] = sine;
                output_index += 2;
            }
        }
    }
    Ok(())
}

/// Fetch, or build, the batched session for a sequence length, temporarily
/// moving it out of the scratch.
///
/// The session owns the uploaded weights, so it has to live somewhere for the
/// whole render, but holding a borrow into `scratch` would conflict with the
/// buffers `run_block` needs. Taking it out for the duration of one block and
/// putting it back on the way out avoids that, at the cost of a map insert per
/// block -- negligible against a dispatch.
///
/// `enabled` is latched off on the first failure so the rest of the render
/// stays on one backend.
#[cfg(feature = "vulkan")]
fn take_gpu_session(
    scratch: &mut DitScratch,
    rows: usize,
    enabled: &mut bool,
) -> Option<crate::models::diffusion::z_image::dit_gpu::DitGpuSession> {
    if !*enabled {
        return None;
    }
    if !scratch.gpu.contains_key(&rows) {
        let Some(context) = crate::ops::get_vulkan_context() else {
            *enabled = false;
            return None;
        };
        // The attention regions are 134 MB at the 1056-token shape, so they are
        // only reserved when the device attention is actually going to run.
        #[cfg(feature = "vulkan")]
        let with_attention = gpu_attention_enabled();
        #[cfg(not(feature = "vulkan"))]
        let with_attention = false;
        match crate::models::diffusion::z_image::dit_gpu::DitGpuSession::new_with_attention(
            context,
            rows,
            with_attention,
        ) {
            Ok(session) => {
                scratch.gpu.insert(rows, session);
            }
            Err(error) => {
                eprintln!("[GPU] Z-Image DiT session unavailable ({error}); using the CPU");
                *enabled = false;
                return None;
            }
        }
    }
    scratch.gpu.remove(&rows)
}

/// Whether to bind the F16 refiner stacks to the GPU.
///
/// On: the four refiner blocks' FFN drops from 5.72 s to 3.32 s of a step and
/// the render agrees with the CPU slightly better, 2.17/255 against 2.26,
/// because the kernel's f16 rounding matches what the CPU row path does.
///
/// Whether to bind the F16 refiner stacks to the GPU.
///
/// The context refiner has no AdaLN weights and no time input, so its
/// `modulations` is `None` -- the fused QKV chain takes `Option<&[f32]>` and
/// skips the AdaLN dispatch when it is absent, which is what `scale_modulated_branch`
/// does with a missing scale on the CPU.
///
/// `RUST_GPU_ATTENTION=0` puts the DiT attention back on the CPU row path.
///
/// On by default. The chain was measured against a CPU render of the same seed
/// and the difference did not grow: 28.96 dB against 28.43 dB for the CPU
/// attention render, both away from the same CPU reference, so the device path
/// lands inside the divergence the rest of the GPU path already carries rather
/// than adding to it. Turning it off is for when bit-level agreement with the CPU
/// output matters, which the GPU path has never provided.
#[cfg(feature = "vulkan")]
fn gpu_attention_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("RUST_GPU_ATTENTION")
            .map(|value| value != "0")
            .unwrap_or(true)
    })
}

/// `RUST_GPU_F16=0` keeps every F16 projection on the CPU row path.
///
/// The name used to be `RUST_GPU_F16_REF` and it used to switch the refiner
/// stacks only. It now switches all of them, because the main stack can
/// take them: the FFN down projection is the exception and stays on the CPU
/// whatever this says.
#[cfg(feature = "vulkan")]
fn f16_projections_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("RUST_GPU_F16")
            .map(|value| value != "0")
            .unwrap_or(true)
    })
}

/// Bind the F16 refiner weights without dispatching on them.
///
/// This separates the two things enabling the refiner does, which is the only
/// way to tell "1.4 GB of F16 weights sitting next to the Q8 ones costs the
/// main stack something per block" from "the F16 path is being taken costs
/// something per block". Diagnostic only: `bind_block_weights` reporting a
/// projection as bound is what routes the block onto the device, so this
/// returns the set it will actually use.
#[cfg(feature = "vulkan")]
fn f16_refiner_resident_only() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("RUST_GPU_F16_RESIDENT").is_ok())
}

/// Upload and bind this block's projections, once per render.
///
/// The main stack is Q8_0 and binds all five. The two refiner stacks are F16 in
/// the GGUF and bind nothing unless the F16 projections are enabled, so by default
/// every refiner projection falls through to the per-row CPU path below.
#[cfg(feature = "vulkan")]
fn bind_block_weights(
    session: &mut crate::models::diffusion::z_image::dit_gpu::DitGpuSession,
    source: &dyn TensorSource,
    block: &BlockWeights,
    layer: usize,
) -> std::collections::HashSet<crate::models::diffusion::z_image::dit_gpu::Projection> {
    use crate::models::diffusion::z_image::dit_gpu::Projection;

    let mut bound = std::collections::HashSet::new();
    // The F16 weights get uploaded either way when this is set; only the
    // decision to dispatch on them changes, which is the whole point.
    let resident_only = f16_refiner_resident_only() && f16_projections_enabled();
    for (projection, name) in [
        (Projection::Qkv, &block.qkv),
        (Projection::Out, &block.out),
        (Projection::W1, &block.w1),
        (Projection::W2, &block.w2),
        (Projection::W3, &block.w3),
    ] {
        if session.has_weight(layer, projection) {
            bound.insert(projection);
            continue;
        }
        let Some(info) = source.tensor_info(name) else {
            continue;
        };
        // Q8_0 for the main stack, F16 for the refiner stacks: the GPU has a
        // tiled kernel for each, and re-quantizing the refiner to Q8_0 would
        // move it to the device at the cost of its precision.
        let format = match info.ggml_type {
            GGMLType::Q8_0 => crate::vulkan::ops::GpuWeightFormat::Q8_0,
            // The F16 device matmul is the refiner's contract, and the refiner
            // stacks are the only place it was measured: they have no AdaLN
            // weights and no time input. The main stack differs -- its
            // activations carry the AdaLN modulation and the time embedding --
            // and dispatching it with the same kernel does not survive a
            // second step. Measured on the F16 DiT (128x128): the first step
            // (sigma 1.000) matched the CPU render to 58.3 dB, and the second
            // step (sigma 0.003) came back with every flow value NaN, 1024 of
            // 1024. The CPU render of the same spec is finite, so the F16
            // weights are not at fault; the device path is.
            //
            // So the F16 weights bind for the refiner stacks only, and a model
            // whose main stack is F16 keeps that stack on the CPU row path,
            // which is the same policy the K-quant DiT gets (TODO-032). The
            // F16 main stack on the device is a gap in the shared float matmul,
            // tracked as TODO-076.
            //
            // The F16 tiled kernel is also off by default. It is 7x faster than
            // the CPU row path on the refiner's shapes (3.74 s -> 0.52 s of a
            // step) and agrees with it to 2.17/255, but with the refiner on the
            // device the main stack's FFN slot measured 6.68 s against 3.81 s
            // before, and 8.00 s with the refiner back on the CPU -- so the step
            // total did not move and the regression is not explained. The slot
            // is not stable enough across instrumentation changes to attribute
            // it, so this stays opt-in until it is.
            GGMLType::F16 if f16_projections_enabled() => {
                // The FFN down projection is the one projection the device
                // path cannot take in F16. The CPU path writes it with
                // `linear_into_scaled(.., 1.0 / 128.0)`, which scales the
                // activations down before they are rounded to F16 -- and
                // rounding is what has a range. The device path has no such
                // pre-scale, so the F16 intermediate is rounded as it stands:
                // at the second step of a render it is around 3.6e6, which is
                // past the 65504 an F16 holds, and the projection came back
                // with 53760 infinities in it. Those infinities are the
                // NaNs: the next block's tokens came back with them, and the
                // flow with them.
                //
                // The matmul is linear, so scaling the input changes nothing
                // but the rounding -- which is exactly what has to change. The
                // device path has no way to scale the FFN intermediate (it
                // never leaves the device), so the projection stays on the
                // CPU row path for the main stack, where the pre-scale is
                // already part of the contract.
                if matches!(projection, Projection::W2) && layer >= 2 * REFINER_LAYERS {
                    continue;
                }
                crate::vulkan::ops::GpuWeightFormat::F16
            }
            _ => continue,
        };
        let Some(bytes) = source.tensor_slice(name) else {
            continue;
        };
        if session
            .bind_weight_as(layer, projection, bytes, format)
            .is_ok()
            && !resident_only
        {
            bound.insert(projection);
        }
    }
    bound
}

/// The GPU twin of [`run_block`].
///
/// Same arithmetic in the same order, but the five projections become five
/// dispatches covering the whole sequence instead of one per row per
/// projection. A step therefore issues 120 dispatches rather than 184,320,
/// which is the difference between paying the 128 us submit-and-fence floor
/// once per projection and paying it per row.
///
/// Element-wise work -- rms_norm, the AdaLN scale, silu, the residual add --
/// stays on the CPU, using the same functions in the same order as
/// `run_block`. The buffer roles are copied too: w1 lands in `qkv`, w3 in
/// `ffn`, `silu_mul_inplace` folds w3 into w1's slot, and w2 reads `ffn` with
/// the 1/128 scale. Getting any of that wrong is what produced a 64/255
/// difference from the CPU path, so it is spelled out here rather than
/// reshuffled.
#[cfg(feature = "vulkan")]
#[allow(clippy::too_many_arguments)]
fn run_block_gpu(
    session: &mut crate::models::diffusion::z_image::dit_gpu::DitGpuSession,
    source: &dyn TensorSource,
    block: &BlockWeights,
    layer: usize,
    rows: usize,
    tokens: &mut [f32],
    rope: &[f32],
    time: Option<&[f32]>,
    qkv: &mut [f32],
    attention: &mut [f32],
    ffn: &mut [f32],
    scores: &mut [f32],
    modulation: &mut [f32],
    q8: &mut Q8Scratch,
    pool: &ComputePool,
    attention_on_gpu: bool,
) -> Result<(), String> {
    use crate::models::diffusion::z_image::dit_gpu::Projection;

    let hidden_len = rows * HIDDEN;
    let qkv_len = rows * QKV_WIDTH;
    let ffn_len = rows * FFN_WIDTH;
    let bound = bind_block_weights(session, source, block, layer);
    GPU_BLOCKS_TAKEN.with(|cell| {
        let mut taken = cell.borrow_mut();
        taken.0 += 1;
        taken.1 += bound.len();
    });

    let t_phase = std::time::Instant::now();
    // --- AdaLN, identical to the CPU path ------------------------------------
    let modulations = if let Some(weights) = &block.modulation {
        let time = time.ok_or("Missing Z-Image AdaLN input")?;
        linear_into_ggml(
            source,
            &weights.matrix,
            TIME_WIDTH,
            HIDDEN * 4,
            time,
            &mut modulation[..HIDDEN * 4],
            q8,
            pool,
        )?;
        for (value, bias) in modulation[..HIDDEN * 4].iter_mut().zip(&weights.bias) {
            *value += *bias;
        }
        let split = split_adaln_modulation(&modulation[..HIDDEN * 4], HIDDEN)?;
        Some(split)
    } else {
        if time.is_some() {
            return Err("Unexpected Z-Image AdaLN input".into());
        }
        None
    };

    // The AdaLN gate is per-channel, so `tanh` is evaluated once per block
    // instead of once per row.
    let tanh_msa = modulations.map(|values| tanh_gate(values.gate_msa));
    let tanh_mlp = modulations.map(|values| tanh_gate(values.gate_mlp));

    gpu_profile_add(0, t_phase);
    let t_phase = std::time::Instant::now();

    // --- QKV: normalise, modulate and project in one command buffer ----------
    let layout = *session.layout();
    if bound.contains(&Projection::Qkv) {
        // The normed and modulated activations are consumed by the QKV matmul
        // and by nothing else, so the GPU keeps them: no upload, no download,
        // and the per-row host loop is gone.
        session
            .ops()
            .write_f32(layout.x, &tokens[..hidden_len])
            .map_err(|e| format!("Z-Image DiT token upload failed: {e}"))?;
        // `modulations` is None for the context refiner, which has no AdaLN
        // weights and no time input. The CPU branch passes that straight
        // through to `scale_modulated_branch`; unwrapping it here turned a
        // legitimate shape into an error, and the error latched the GPU off for
        // every remaining step of the render.
        // When attention also runs on the device, Q/K norm and RoPE fold into the
        // same command buffer and the projection never reaches the host. The CPU
        // attention path still needs it there, and still rotates it below.
        let fused_qk_rope = attention_on_gpu;
        if fused_qk_rope {
            session
                .ensure_rope(rope, rows)
                .map_err(|e| format!("Z-Image DiT RoPE table upload failed: {e}"))?;
        }
        session
            .record_attention_qkv(
                layer,
                &block.attention_norm1,
                modulations.map(|values| values.scale_msa),
                &block.q_norm,
                &block.k_norm,
                fused_qk_rope,
            )
            .map_err(|e| format!("Z-Image DiT fused QKV dispatch failed: {e}"))?;
        if !fused_qk_rope {
            qkv[..qkv_len].copy_from_slice(session.readback(qkv_len));
        }
    } else {
        for row in 0..rows {
            let token = &tokens[row * HIDDEN..(row + 1) * HIDDEN];
            let normalized = &mut attention[row * HIDDEN..(row + 1) * HIDDEN];
            rms_norm(token, &block.attention_norm1, normalized, RMS_EPSILON);
            scale_modulated_branch(normalized, modulations.map(|values| values.scale_msa))?;
        }
        for row in 0..rows {
            linear_into(
                source,
                &block.qkv,
                HIDDEN,
                QKV_WIDTH,
                &attention[row * HIDDEN..(row + 1) * HIDDEN],
                &mut qkv[row * QKV_WIDTH..(row + 1) * QKV_WIDTH],
                q8,
                pool,
            )?;
        }
    }

    gpu_profile_add(1, t_phase);
    let t_phase = std::time::Instant::now();

    // --- RoPE on Q and K, per row and per head, same as the CPU path ----------
    //
    // Already applied on the device by `record_attention_qkv` when attention is
    // fused; this loop is the CPU attention path and the no-GPU path.
    let qkv_normed_on_device = bound.contains(&Projection::Qkv) && attention_on_gpu;
    if !qkv_normed_on_device {
        for row in 0..rows {
            let rotation = &rope[row * ROPE_HEAD_WIDTH..(row + 1) * ROPE_HEAD_WIDTH];
            let row_qkv = &mut qkv[row * QKV_WIDTH..(row + 1) * QKV_WIDTH];
            for head in 0..HEADS {
                let start = head * ROPE_HEAD_WIDTH;
                let query = &mut row_qkv[start..start + ROPE_HEAD_WIDTH];
                rms_norm_inplace(query, &block.q_norm, QK_RMS_EPSILON);
                rotate_interleaved_inplace(query, rotation)?;
                let key_start = HIDDEN + start;
                let key = &mut row_qkv[key_start..key_start + ROPE_HEAD_WIDTH];
                rms_norm_inplace(key, &block.k_norm, QK_RMS_EPSILON);
                rotate_interleaved_inplace(key, rotation)?;
            }
        }
    }

    gpu_profile_add(2, t_phase);
    let t_phase = std::time::Instant::now();

    // --- attention -----------------------------------------------------------
    // The GPU chain reads the RoPE'd QKV straight out of the arena, so the row
    // the CPU just rotated has to go back up. That upload is ~48 MB per block at
    // this shape, which is far less than the arithmetic it replaces, and it buys
    // back the single largest stage in the step.
    if attention_on_gpu {
        // Copy the regions out first: `layout()` borrows the session, and the
        // recording below needs it mutably.
        let regions = *session.layout();
        // The fused path leaves the normed, rotated QKV in the arena already.
        // Uploading the host copy on top of it would undo the fusion.
        if !qkv_normed_on_device {
            session
                .ops()
                .write_f32(regions.qkv, &qkv[..qkv_len])
                .map_err(|error| error.to_string())?;
        }
        session
            .record_diy_attention(rows, regions.attention_scores, regions.attention_out)
            .map_err(|error| error.to_string())?;
        session
            .ops()
            .read_f32_into(regions.attention_out, &mut attention[..hidden_len])
            .map_err(|error| error.to_string())?;
    } else {
        attention_into(
            &qkv[..qkv_len],
            rows,
            HEADS,
            ROPE_HEAD_WIDTH,
            scores,
            &mut attention[..hidden_len],
            pool,
        )?;
    }

    gpu_profile_add(3, t_phase);
    let t_phase = std::time::Instant::now();

    // --- output projection, then norm and residual per row -------------------
    if bound.contains(&Projection::Out) {
        session
            .project(
                layer,
                Projection::Out,
                layout.x,
                &attention[..hidden_len],
                layout.out,
            )
            .map_err(|e| format!("Z-Image DiT out dispatch failed: {e}"))?;
        let projected = session.readback(hidden_len);
        readback_norm_and_residual_rows(
            pool,
            tokens,
            &mut qkv[..hidden_len],
            projected,
            &block.attention_norm2,
            modulations.map(|values| values.gate_msa),
            rows,
        )?;
    } else {
        for row in 0..rows {
            let out = &mut qkv[row * HIDDEN..(row + 1) * HIDDEN];
            linear_into(
                source,
                &block.out,
                HIDDEN,
                HIDDEN,
                &attention[row * HIDDEN..(row + 1) * HIDDEN],
                out,
                q8,
                pool,
            )?;
            rms_norm_inplace(out, &block.attention_norm2, RMS_EPSILON);
            add_scaled_residual_into(
                &mut tokens[row * HIDDEN..(row + 1) * HIDDEN],
                out,
                tanh_msa.as_deref(),
            );
        }
    }

    gpu_profile_add(4, t_phase);
    let t_phase = std::time::Instant::now();

    // --- FFN ------------------------------------------------------------------
    let gate_on_gpu = bound.contains(&Projection::W1);
    let up_on_gpu = bound.contains(&Projection::W3);
    let down_on_gpu = bound.contains(&Projection::W2);
    for row in 0..rows {
        let token = &tokens[row * HIDDEN..(row + 1) * HIDDEN];
        let normalized = &mut attention[row * HIDDEN..(row + 1) * HIDDEN];
        rms_norm(token, &block.ffn_norm1, normalized, RMS_EPSILON);
        scale_modulated_branch(normalized, modulations.map(|values| values.scale_mlp))?;
    }

    let ffn_start = std::time::Instant::now();
    let batch_limit: usize = std::env::var("FFN_BATCH_MAX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(usize::MAX);
    if gate_on_gpu && up_on_gpu && down_on_gpu && layer < batch_limit {
        // One command buffer for the whole FFN. All three projections run at
        // scale 1.0, so nothing has to cross the bus between w1, w3, the SiLU
        // product and w2 -- the gate/up buffers are `ffn_len` wide and reading
        // them back was the single largest host cost in the step.
        //
        // `x` has to be refreshed here. The unfused path uploaded the current
        // activations into it on every `project_scaled` call, but slot 1 and
        // slot 4 both write regions that overlap `x` in time, so whatever the
        // fused QKV chain left there is stale by now. Without this the batched
        // chain multiplies the wrong input and the render comes out at ~5 dB.
        session
            .ops()
            .write_f32(layout.x, &attention[..hidden_len])
            .map_err(|e| format!("Z-Image DiT FFN activation upload failed: {e}"))?;
        let commands = session
            .begin()
            .map_err(|e| format!("Z-Image DiT FFN begin failed: {e}"))?;
        let commands = session
            .record_ffn(commands, layer, ffn_len)
            .map_err(|e| format!("Z-Image DiT FFN record failed: {e}"))?;
        commands
            .submit_and_wait()
            .map_err(|e| format!("Z-Image DiT FFN submit failed: {e}"))?;
        // `readback` returns whatever the last `read_into` staged, and a
        // recorded-but-not-read dispatch never stages anything -- so without
        // this the norm+residual tail consumes the out-projection's leftovers.
        session
            .read_projection(Projection::W2, layout.out)
            .map_err(|e| format!("Z-Image DiT FFN readback failed: {e}"))?;
        let t_ffn = std::time::Instant::now();
        let down = session.readback(hidden_len);
        readback_norm_and_residual_rows(
            pool,
            tokens,
            &mut attention[..hidden_len],
            down,
            &block.ffn_norm2,
            modulations.map(|values| values.gate_mlp),
            rows,
        )?;
        gpu_profile_add(7, t_ffn);
    } else if gate_on_gpu {
        // w1's output is the silu'd side, so it goes to the `gate` region and
        // the product is formed on the host before w2 sees it.
        session
            .project_scaled(
                layer,
                Projection::W1,
                layout.x,
                &attention[..hidden_len],
                layout.gate,
                1.0,
            )
            .map_err(|e| format!("Z-Image DiT w1 dispatch failed: {e}"))?;
        let t_ffn = std::time::Instant::now();
        let mut gate = session.readback(ffn_len).to_vec();
        gpu_profile_add(7, t_ffn);
        let t_ffn = std::time::Instant::now();
        if up_on_gpu {
            session
                .project(
                    layer,
                    Projection::W3,
                    layout.x,
                    &attention[..hidden_len],
                    layout.up,
                )
                .map_err(|e| format!("Z-Image DiT w3 dispatch failed: {e}"))?;
            let up = session.readback(ffn_len);
            let t_silu = std::time::Instant::now();
            for index in 0..ffn_len {
                let gate_value = gate[index];
                gate[index] = (gate_value / (1.0 + (-gate_value).exp())) * up[index];
            }
            gpu_profile_add(8, t_silu);
        } else {
            for row in 0..rows {
                let input = &attention[row * HIDDEN..(row + 1) * HIDDEN];
                linear_into(
                    source,
                    &block.w3,
                    HIDDEN,
                    FFN_WIDTH,
                    input,
                    &mut ffn[row * FFN_WIDTH..(row + 1) * FFN_WIDTH],
                    q8,
                    pool,
                )?;
                for index in 0..FFN_WIDTH {
                    let at = row * FFN_WIDTH + index;
                    let gate_value = gate[at];
                    gate[at] = (gate_value / (1.0 + (-gate_value).exp())) * ffn[at];
                }
            }
        }
        // w2 reads the activated buffer, which the CPU path keeps in `ffn`.
        if down_on_gpu {
            // 1.0, not the 1/128 `run_block` writes: that one is a no-op
            // because `linear_into_scaled_impl` applies its scale twice and
            // they cancel. See `DitGpuSession::project_scaled`.
            session
                .project_scaled(layer, Projection::W2, layout.gate, &gate, layout.out, 1.0)
                .map_err(|e| format!("Z-Image DiT w2 dispatch failed: {e}"))?;
            let down = session.readback(hidden_len);
            readback_norm_and_residual_rows(
                pool,
                tokens,
                &mut attention[..hidden_len],
                down,
                &block.ffn_norm2,
                modulations.map(|values| values.gate_mlp),
                rows,
            )?;
        } else {
            for row in 0..rows {
                let out = &mut attention[row * HIDDEN..(row + 1) * HIDDEN];
                linear_into_scaled(
                    source,
                    &block.w2,
                    FFN_WIDTH,
                    HIDDEN,
                    &gate[row * FFN_WIDTH..(row + 1) * FFN_WIDTH],
                    out,
                    q8,
                    pool,
                    1.0 / 128.0,
                )?;
                rms_norm_inplace(out, &block.ffn_norm2, RMS_EPSILON);
                add_scaled_residual_into(
                    &mut tokens[row * HIDDEN..(row + 1) * HIDDEN],
                    out,
                    tanh_mlp.as_deref(),
                );
            }
        }
    } else {
        // No FFN projection is on the GPU: this is `run_block` verbatim.
        for row in 0..rows {
            let input = &attention[row * HIDDEN..(row + 1) * HIDDEN];
            linear_into(
                source,
                &block.w1,
                HIDDEN,
                FFN_WIDTH,
                input,
                &mut qkv[row * FFN_WIDTH..(row + 1) * FFN_WIDTH],
                q8,
                pool,
            )?;
            linear_into(
                source,
                &block.w3,
                HIDDEN,
                FFN_WIDTH,
                input,
                &mut ffn[row * FFN_WIDTH..(row + 1) * FFN_WIDTH],
                q8,
                pool,
            )?;
            silu_mul_inplace(
                &mut qkv[row * FFN_WIDTH..(row + 1) * FFN_WIDTH],
                &mut ffn[row * FFN_WIDTH..(row + 1) * FFN_WIDTH],
            );
            let out = &mut attention[row * HIDDEN..(row + 1) * HIDDEN];
            linear_into_scaled(
                source,
                &block.w2,
                FFN_WIDTH,
                HIDDEN,
                &ffn[row * FFN_WIDTH..(row + 1) * FFN_WIDTH],
                out,
                q8,
                pool,
                1.0 / 128.0,
            )?;
            rms_norm_inplace(out, &block.ffn_norm2, RMS_EPSILON);
            add_scaled_residual_into(
                &mut tokens[row * HIDDEN..(row + 1) * HIDDEN],
                out,
                tanh_mlp.as_deref(),
            );
        }
    }

    // The FFN splits by backend: the main stack's five projections bind Q8_0
    // and run on the device, while the refiner blocks are F16 in the GGUF and
    // fall through to the per-row CPU path.
    // The three stacks are laid out refiner-first: context_refiners take layers
    // 0..REFINER_LAYERS, noise_refiners REFINER_LAYERS..2*REFINER_LAYERS, and
    // the main stack 2*REFINER_LAYERS onward. The earlier MAIN_LAYERS bound
    // sliced through the main stack, so this slot was summing two stacks.
    if layer < 2 * REFINER_LAYERS {
        gpu_profile_add(6, ffn_start);
    } else {
        gpu_profile_add(5, ffn_start);
    }

    Ok(())
}

#[cfg(all(test, feature = "vulkan"))]
mod tests {
    use super::*;

    /// How far the device may drift from the host chain, in units of
    /// `f32::EPSILON * pair_norm`.
    ///
    /// The reason it is not zero: the device's `sqrt` is not required to be
    /// correctly rounded (SPIR-V allows about 2.5 ULP), while the host chain
    /// uses the hardware's correctly rounded `sqrt`. `f32_norm.glsl` refines
    /// the hardware root with one Newton step, but that step assumes a true
    /// `fma` and a correctly rounded division, neither of which SPIR-V
    /// guarantees either. On a device whose `sqrt` is correctly rounded the
    /// chain is bit-identical; on Intel's integrated graphics the reciprocal
    /// RMS scale comes out one ULP above the host's.
    ///
    /// A plain bit-space ULP distance is the wrong ruler once the rotation
    /// runs: `a*cos - b*sin` cancels two O(1) values, so an output near zero
    /// has a tiny absolute error that is a huge number of ULPs. The error is
    /// bounded by the scale's relative error times the pair's magnitude, and
    /// rotation preserves pair magnitude, so both members of an interleaved
    /// pair share the same normalizing scale.
    const QK_NORM_EPSILON_STEPS: f64 = 16.0;

    /// Run the fused interleaved Q/K norm + RoPE on `rows` rows of synthetic
    /// data and compare it with the host chain.
    ///
    /// Returns the worst error in epsilon steps, so the caller can print how
    /// much of the allowance the device actually used.
    fn check_interleaved_qk_norm_rope(rows: usize) -> Result<f64, String> {
        use crate::ops::float::enable_gpu;

        enable_gpu();
        let Some(context) = crate::ops::get_vulkan_context() else {
            eprintln!("skipped: no Vulkan context");
            return Ok(0.0);
        };
        // The production shape, not a toy one: the whole point of the 512x512
        // block is 3840 tokens across 30 heads, and a stride or span mistake that
        // happens to survive a handful of rows does not necessarily survive
        // 3840 of them.
        let dim = ROPE_HEAD_WIDTH;
        let heads = HEADS;
        let q_span = HEADS * ROPE_HEAD_WIDTH;
        let qkv_width = QKV_WIDTH;
        // `z_image_rope` pads the text run to its own alignment, so the token
        // count is read off the table rather than assumed -- deriving it the
        // other way round silently asks for a table of the wrong length.
        let table = z_image_rope(512, 52 * PATCH_SIZE, 64 * PATCH_SIZE).expect("rope table");
        let available = table.len() / ROPE_HEAD_WIDTH;
        let rows = rows.min(available);
        assert_eq!(available * ROPE_HEAD_WIDTH, table.len());
        let rope = &table[..rows * dim];
        let qkv_len = rows * qkv_width;

        // Deterministic spread over a few orders of magnitude, so the norm
        // reduction sees a realistic mix instead of values clustered near 1.
        let input: Vec<f32> = (0..qkv_len)
            .map(|i| {
                let a = ((i * 2654435761usize) % 4096) as f32 / 4096.0;
                let b = ((i / 7 + 13) % 4096) as f32 / 4096.0;
                (a * 2.0 - 1.0) * (0.125 + 1.875 * b)
            })
            .collect();
        let q_norm: Vec<f32> = (0..dim)
            .map(|i| 0.8 + 0.4 * ((i * 31 % 97) as f32 / 97.0))
            .collect();
        let k_norm: Vec<f32> = (0..dim)
            .map(|i| 0.7 + 0.5 * ((i * 17 % 89) as f32 / 89.0))
            .collect();

        let mut expected = input.clone();
        for row in 0..rows {
            let rotation = &rope[row * dim..(row + 1) * dim];
            let row_qkv = &mut expected[row * qkv_width..(row + 1) * qkv_width];
            for head in 0..heads {
                let start = head * dim;
                let query = &mut row_qkv[start..start + dim];
                rms_norm_inplace(query, &q_norm, QK_RMS_EPSILON);
                rotate_interleaved_inplace(query, rotation).expect("host rope");
                let key_start = q_span + start;
                let key = &mut row_qkv[key_start..key_start + dim];
                rms_norm_inplace(key, &k_norm, QK_RMS_EPSILON);
                rotate_interleaved_inplace(key, rotation).expect("host rope");
            }
        }

        let mut ops = crate::vulkan::ops::Qwen3Ops::new_with_size(
            context,
            (qkv_len * 4 + rope.len() * 4).next_multiple_of(1 << 20) + (1 << 20),
            8,
        )
        .expect("ops");
        let qkv = crate::vulkan::ops::ArenaRegion {
            offset: 0,
            size: qkv_len * 4,
        };
        let table_region = crate::vulkan::ops::ArenaRegion {
            offset: qkv_len * 4,
            size: rope.len() * 4,
        };
        ops.write_f32(qkv, &input).expect("write qkv");
        ops.write_f32(table_region, rope).expect("write rope");

        let upload = |values: &[f32]| unsafe {
            context.upload_static(
                &values
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
        };
        let bindings = ops
            .bind_buffers(&[upload(&q_norm).expect("q"), upload(&k_norm).expect("k")])
            .expect("bind norms");

        let commands = crate::vulkan::ops::TokenCommands::begin(context).expect("begin");
        ops.record_qk_norm_rope_interleaved_rows(
            &commands,
            bindings,
            qkv,
            qkv,
            heads,
            heads,
            dim,
            table_region,
            qkv_width,
            qkv_width,
            q_span,
            QK_RMS_EPSILON,
            true,
            true,
            rows,
        )
        .expect("record");
        commands.submit_and_wait().expect("submit");

        let got = ops.read_f32(qkv, qkv_len).expect("read");
        // V is the third span of the row and the shader never receives it:
        // a mis-derived K base lands there instead of failing. That one stays
        // a bitwise check; Q and K get the pair-scaled tolerance.
        let v_start = 2 * q_span;
        let mut worst = 0.0f64;
        let mut bad: Vec<usize> = Vec::new();
        let mut bit_differences = 0usize;
        for row in 0..rows {
            let row_base = row * qkv_width;
            for &span in &[0usize, q_span] {
                for head in 0..heads {
                    let head_base = row_base + span + head * dim;
                    for pair in (0..dim).step_by(2) {
                        let first = head_base + pair;
                        let second = first + 1;
                        let pair_norm = ((expected[first] as f64).powi(2)
                            + (expected[second] as f64).powi(2))
                        .sqrt();
                        let denominator =
                            f64::from(f32::EPSILON) * pair_norm.max(f64::MIN_POSITIVE);
                        for index in [first, second] {
                            let actual = got[index];
                            let want = expected[index];
                            if actual.to_bits() != want.to_bits() {
                                bit_differences += 1;
                            }
                            let error = (f64::from(actual) - f64::from(want)).abs() / denominator;
                            worst = worst.max(error);
                            if !(error <= QK_NORM_EPSILON_STEPS) {
                                bad.push(index);
                            }
                        }
                    }
                }
            }
        }
        for row in 0..rows {
            let row_base = row * qkv_width;
            for index in row_base + v_start..row_base + qkv_width {
                if got[index].to_bits() != expected[index].to_bits() {
                    bad.push(index);
                }
            }
        }
        if !bad.is_empty() {
            let shown: Vec<usize> = bad.iter().copied().take(8).collect();
            let detail: Vec<_> = shown.iter().map(|&i| (i, got[i], expected[i])).collect();
            return Err(format!(
                "interleaved Q/K norm+RoPE diverges from the host chain at {} places \
                 (rows={rows} heads={heads} dim={dim}, worst {worst:.3} epsilon steps, \
                 first {detail:?}; bad starts {shown:?})",
                bad.len()
            ));
        }
        eprintln!("bit differences: {bit_differences} values, worst {worst:.3} epsilon steps");
        Ok(worst)
    }

    /// The fused interleaved Q/K norm + RoPE must match the host chain.
    ///
    /// `qk_norm_rope` is the NeoX layout and cannot serve the DiT, so this pins
    /// the variant that can: the same serial norm reduction, but a rotation that
    /// pairs *adjacent* elements the way `rotate_interleaved_inplace` does.
    ///
    /// Two properties this has to get right, which a comparison that only checks
    /// "the picture still looks fine" would not catch:
    ///
    /// * the rotation pairing -- NeoX reads `lane` against `lane + 64`, interleaved
    ///   reads `2 * lane` against `2 * lane + 1`;
    /// * that V, the third span of the row, is left completely alone. The shader
    ///   only ever receives the Q and K regions, so a mis-derived K base would
    ///   silently land on V instead of failing.
    ///
    /// The comparison is a pair-scaled epsilon window rather than bit
    /// equality; the reason and the measurement are in
    /// `QK_NORM_EPSILON_STEPS` above.
    #[cfg(feature = "vulkan")]
    #[test]
    fn gpu_interleaved_qk_norm_rope_matches_the_host_chain() {
        use crate::ops::float::enable_gpu;

        enable_gpu();
        let Some(context) = crate::ops::get_vulkan_context() else {
            eprintln!("skipped: no Vulkan context");
            return;
        };
        // The production shape needs an arena past the software ICD's
        // `maxStorageBufferRange`, and a software device is not an
        // accelerator anyway -- the same skip the other device tests take.
        // The reduced-shape test below is the one CI runs.
        if context.is_software_icd() {
            eprintln!("skipped: software ICD");
            return;
        }
        let worst = check_interleaved_qk_norm_rope(3840).expect("interleaved Q/K norm+RoPE");
        eprintln!("worst {worst:.3} epsilon steps");
    }

    /// The same guard at a shape a software ICD can hold.
    ///
    /// The production shape's arena is larger than Lavapipe's
    /// `maxStorageBufferRange`, so the guard above never ran anywhere: on CI
    /// it took the "skipped: software ICD" branch every time. This one fits,
    /// so the check is real on the software ICD and in CI.
    #[cfg(feature = "vulkan")]
    #[test]
    fn gpu_interleaved_qk_norm_rope_matches_the_host_chain_at_reduced_shape() {
        let worst = check_interleaved_qk_norm_rope(256).expect("interleaved Q/K norm+RoPE");
        eprintln!("worst {worst:.3} epsilon steps");
    }

    /// The fused AdaLN modulation must match `scale_modulated_branch` exactly.
    ///
    /// This is the operator that keeps the normalised rows on the device: the CPU
    /// path runs it per row on the host, and a fused chain runs it as a dispatch
    /// against an arena region. If the two disagree, every downstream projection in
    /// the block sees a different input, which is the class of bug that produced a
    /// 64/255 image earlier.
    #[cfg(all(test, feature = "vulkan"))]
    #[test]
    fn gpu_adaln_modulate_matches_the_cpu_branch() {
        use crate::ops::float::enable_gpu;

        enable_gpu();
        let Some(context) = crate::ops::get_vulkan_context() else {
            eprintln!("skipped: no Vulkan context");
            return;
        };
        // 32 rows, since the session pads the sequence to a multiple of the
        // shader's 32-value block.
        let rows = 32usize;
        // The session sizes its arena from the real block dimensions, so the test
        // has to use the real width too -- writing 256-wide rows into a
        // 3840-wide region would be testing the wrong offsets.
        let width = HIDDEN;
        let values: Vec<f32> = (0..rows * width)
            .map(|i| ((i % 61) as f32 / 61.0) - 0.5)
            .collect();
        let scale: Vec<f32> = (0..width).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();

        let mut expected = values.clone();
        for row in 0..rows {
            scale_modulated_branch(&mut expected[row * width..(row + 1) * width], Some(&scale))
                .unwrap();
        }

        let mut session =
            crate::models::diffusion::z_image::dit_gpu::DitGpuSession::new(context, rows)
                .expect("session");
        let bytes: Vec<u8> = scale.iter().flat_map(|value| value.to_le_bytes()).collect();
        let buffer = unsafe { context.upload_static(&bytes) }.expect("upload");
        let bindings = session
            .ops_mut()
            .bind_buffers(std::slice::from_ref(&buffer))
            .expect("bind");

        let layout = *session.layout();
        session.ops().write_f32(layout.x, &values).expect("write");
        let commands = session.begin().expect("begin");
        session
            .ops()
            .record_adaln_modulate_rows(&commands, bindings, layout.x, width, rows, width)
            .expect("record");
        commands.submit_and_wait().expect("submit");
        let mut got = vec![0.0; rows * width];
        session.ops().read_f32_into(layout.x, &mut got).unwrap();

        let max_abs = expected
            .iter()
            .zip(got.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "modulate: max_abs={max_abs:.3e} expected[0]={:.6} got[0]={:.6}",
            expected[0], got[0]
        );
        assert!(
            max_abs < 1e-6,
            "fused AdaLN modulate diverges from scale_modulated_branch by {max_abs:e}"
        );
    }

    /// The fused chain the GPU block now runs: rms_norm into `normed`, then AdaLN
    /// in place. The CPU equivalent is the per-row `rms_norm` plus
    /// `scale_modulated_branch` that the unfused path used, and the QKV matmul sees
    /// whatever lands in the input region -- so this is the boundary where a
    /// mismatch would turn into a visibly different image rather than a caught
    /// error.
    #[cfg(feature = "vulkan")]
    #[test]
    fn gpu_fused_norm_and_modulate_match_the_per_row_cpu_chain() {
        use crate::models::diffusion::z_image::dit_gpu::NormKind;
        use crate::ops::float::enable_gpu;

        enable_gpu();
        let Some(context) = crate::ops::get_vulkan_context() else {
            eprintln!("skipped: no Vulkan context");
            return;
        };
        let rows = 32usize;
        let width = HIDDEN;
        let tokens: Vec<f32> = (0..rows * width)
            .map(|i| ((i % 61) as f32 / 61.0) - 0.5)
            .collect();
        let gamma: Vec<f32> = (0..width).map(|i| 0.9 + (i % 13) as f32 * 0.01).collect();
        let scale: Vec<f32> = (0..width).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();

        let mut expected = tokens.clone();
        for row in 0..rows {
            let slice = &mut expected[row * width..(row + 1) * width];
            rms_norm(
                &tokens[row * width..(row + 1) * width],
                &gamma,
                slice,
                RMS_EPSILON,
            );
            scale_modulated_branch(slice, Some(&scale)).unwrap();
        }

        let mut session =
            crate::models::diffusion::z_image::dit_gpu::DitGpuSession::new(context, rows)
                .expect("session");
        let layout = *session.layout();
        session.ops().write_f32(layout.x, &tokens).expect("write");
        session
            .bind_norm(0, NormKind::AttentionNorm1, &gamma)
            .expect("norm");
        session.bind_modulation(&scale).expect("modulation");
        let norm = session
            .norm_bindings(0, NormKind::AttentionNorm1)
            .expect("norm bindings");
        let modulation = session.modulation_bindings().expect("modulation bindings");

        // AdaLN runs in place, so the normed values have to be snapshotted between
        // the two dispatches to tell which stage diverged.
        let commands = session.begin().expect("begin");
        session
            .ops()
            .record_rms_norm_rows(
                &commands,
                norm,
                layout.x,
                layout.normed,
                width,
                RMS_EPSILON,
                rows,
                width,
                width,
            )
            .expect("rms_norm");
        commands.submit_and_wait().expect("submit norm");
        let mut normed = vec![0.0; rows * width];
        session
            .ops()
            .read_f32_into(layout.normed, &mut normed)
            .unwrap();

        let mut expected_normed = tokens.clone();
        for row in 0..rows {
            let target = &mut expected_normed[row * width..(row + 1) * width];
            rms_norm(
                &tokens[row * width..(row + 1) * width],
                &gamma,
                target,
                RMS_EPSILON,
            );
        }

        let commands = session.begin().expect("begin");
        session
            .ops()
            .record_adaln_modulate_rows(&commands, modulation, layout.normed, width, rows, width)
            .expect("adaln");
        commands.submit_and_wait().expect("submit adaln");
        let mut got = vec![0.0; rows * width];
        session
            .ops()
            .read_f32_into(layout.normed, &mut got)
            .unwrap();

        let norm_error = normed
            .iter()
            .zip(expected_normed.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_abs = got
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("chain: norm-only vs cpu={norm_error:e} full vs cpu={max_abs:e}");
        assert!(
            norm_error < 1e-5,
            "fused rms_norm diverges from the CPU norm by {norm_error}"
        );
        assert!(
            max_abs < 1e-4,
            "fused norm+AdaLN diverges from the per-row CPU chain by {max_abs}"
        );
    }

    /// Compare the batched GPU projection against the per-row CPU one, element by
    /// element, on a single block's QKV weight.
    ///
    /// The end-to-end comparison is useless for locating a mismatch: one step is 30
    /// blocks, each mixing a projection with a norm, a modulation and a residual, so
    /// a 64/255 image difference could come from anywhere. This isolates the one
    /// operation that differs -- one dispatch over all rows instead of one per row
    /// -- and reports where the first element goes wrong.
    #[cfg(all(test, feature = "vulkan"))]
    #[test]
    fn gpu_batched_qkv_matches_the_per_row_cpu_projection() {
        use crate::ops::float::enable_gpu;

        enable_gpu();
        let Some(context) = crate::ops::get_vulkan_context() else {
            eprintln!("skipped: no Vulkan context");
            return;
        };

        // A small row count keeps the test fast; the kernel is row-count agnostic.
        let rows = 32usize;
        let source = crate::models::diffusion::z_image::test_source();
        // Q8_0 row layout: 34 bytes per 32 values -- an f16 scale then 32 int8.
        let mut weight = Vec::with_capacity(QKV_WIDTH * (HIDDEN / 32) * 34);
        for row in 0..QKV_WIDTH {
            for block in 0..HIDDEN / 32 {
                let scale = f16::from_f32(1.0 / 32.0);
                weight.extend_from_slice(&scale.to_bits().to_le_bytes());
                for k in 0..32 {
                    let index = block * 32 + k;
                    weight.push((((row * 31 + index * 7) % 255) as i16 - 127) as i8 as u8);
                }
            }
        }
        let source = source.with_raw_tensor(
            "qkv",
            &[HIDDEN as u64, QKV_WIDTH as u64],
            GGMLType::Q8_0,
            weight,
        );

        let input: Vec<f32> = (0..rows * HIDDEN)
            .map(|i| ((i % 97) as f32 / 97.0) - 0.5)
            .collect();

        // CPU: one row at a time, exactly as run_block does it.
        let mut cpu = vec![0f32; rows * QKV_WIDTH];
        let mut scratch = Q8Scratch::new(HIDDEN);
        let pool = ComputePool::new(1);
        for row in 0..rows {
            linear_into(
                &source,
                "qkv",
                HIDDEN,
                QKV_WIDTH,
                &input[row * HIDDEN..(row + 1) * HIDDEN],
                &mut cpu[row * QKV_WIDTH..(row + 1) * QKV_WIDTH],
                &mut scratch,
                &pool,
            )
            .unwrap();
        }

        // GPU: one dispatch for the whole sequence.
        let mut session =
            crate::models::diffusion::z_image::dit_gpu::DitGpuSession::new(context, rows)
                .expect("session");
        session
            .bind_weight(
                0,
                crate::models::diffusion::z_image::dit_gpu::Projection::Qkv,
                source.tensor_slice("qkv").unwrap(),
            )
            .expect("bind");
        let layout = *session.layout();
        session
            .project(
                0,
                crate::models::diffusion::z_image::dit_gpu::Projection::Qkv,
                layout.x,
                &input,
                layout.qkv,
            )
            .expect("project");
        let gpu = session.readback(rows * QKV_WIDTH);

        let first_bad = cpu
            .iter()
            .zip(gpu.iter())
            .position(|(a, b)| (a - b).abs() > 1e-3);
        let max_abs = cpu
            .iter()
            .zip(gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("qkv: rows={rows} cpu[0]={:.6} gpu[0]={:.6}", cpu[0], gpu[0]);
        eprintln!("qkv: first_bad={first_bad:?} max_abs={max_abs:.3e}");
        assert_eq!(first_bad, None, "batched qkv diverges from the CPU path");
    }

    /// The FFN down projection is the one that carries a scale: `run_block` folds
    /// 1/128 into it via `linear_into_scaled`, and `project_scaled` has to
    /// reproduce that exactly. Checking it separately matters because a silent
    /// factor of 128 here survives a full render as a plausible-looking image.
    #[cfg(all(test, feature = "vulkan"))]
    #[test]
    fn gpu_batched_down_projection_reproduces_the_cpu_scale() {
        use crate::ops::float::enable_gpu;

        enable_gpu();
        let Some(context) = crate::ops::get_vulkan_context() else {
            eprintln!("skipped: no Vulkan context");
            return;
        };
        let rows = 32usize;
        let ffn_width = FFN_WIDTH;
        let source = crate::models::diffusion::z_image::test_source();
        let mut weight = Vec::with_capacity(HIDDEN * (ffn_width / 32) * 34);
        for row in 0..HIDDEN {
            for block in 0..ffn_width / 32 {
                let scale = f16::from_f32(1.0 / 64.0);
                weight.extend_from_slice(&scale.to_bits().to_le_bytes());
                for k in 0..32 {
                    let index = block * 32 + k;
                    weight.push((((row * 17 + index * 5) % 255) as i16 - 127) as i8 as u8);
                }
            }
        }
        let source = source.with_raw_tensor(
            "w2",
            &[ffn_width as u64, HIDDEN as u64],
            GGMLType::Q8_0,
            weight,
        );
        let input: Vec<f32> = (0..rows * ffn_width)
            .map(|i| ((i % 89) as f32 / 89.0) - 0.5)
            .collect();

        let mut cpu = vec![0f32; rows * HIDDEN];
        let mut scratch = Q8Scratch::new(ffn_width);
        let pool = ComputePool::new(1);
        for row in 0..rows {
            // run_block passes 1/128 here, but linear_into_scaled_impl applies its
            // scale twice and they cancel, so plain linear_into is what the CPU
            // path actually computes.
            linear_into(
                &source,
                "w2",
                ffn_width,
                HIDDEN,
                &input[row * ffn_width..(row + 1) * ffn_width],
                &mut cpu[row * HIDDEN..(row + 1) * HIDDEN],
                &mut scratch,
                &pool,
            )
            .unwrap();
        }

        let mut session =
            crate::models::diffusion::z_image::dit_gpu::DitGpuSession::new(context, rows)
                .expect("session");
        session
            .bind_weight(
                0,
                crate::models::diffusion::z_image::dit_gpu::Projection::W2,
                source.tensor_slice("w2").unwrap(),
            )
            .expect("bind");
        let layout = *session.layout();
        // The FFN width does not fit the session's HIDDEN-sized `x` region, so the
        // input goes through its own buffer: this test is about the scale, not
        // about reusing the QKV staging.
        let input_region = layout.gate;
        let output_region = layout.out;
        session
            .project_scaled(
                0,
                crate::models::diffusion::z_image::dit_gpu::Projection::W2,
                input_region,
                &input,
                output_region,
                1.0,
            )
            .unwrap_or_else(|e| panic!("project failed: {e}"));
        let gpu = session.readback(rows * HIDDEN);

        let first_bad = cpu
            .iter()
            .zip(gpu.iter())
            .position(|(a, b)| (a - b).abs() > 1e-3);
        let max_abs = cpu
            .iter()
            .zip(gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("w2: cpu[0]={:.6} gpu[0]={:.6}", cpu[0], gpu[0]);
        eprintln!("w2: first_bad={first_bad:?} max_abs={max_abs:.3e}");
        assert_eq!(
            first_bad, None,
            "scaled down projection diverges from the CPU path"
        );
    }

    use super::super::Q8Scratch;
    #[cfg(target_os = "macos")]
    use super::ROPE_HEAD_WIDTH;
    use super::{
        add_modulated_residual, attention_into, euler_flow_step, force_f32_linear_into,
        layer_norm_no_affine, pad_rows_to_32, patchify_latent, patchify_latent_into,
        real_image_row, require_finite, rotate_interleaved_inplace, scale_modulated_branch,
        sign_and_unpatchify_image, split_adaln_modulation, time_snr_shift, timestep_embedding,
        unpatchify_latent, z_image_model_timestep, z_image_rope, z_image_sigmas, ZImageDit,
    };
    use crate::core::tensor::{GGMLType, MetaValue, TensorInfo, TensorSource};
    use crate::core::thread_pool::ComputePool;
    use crate::ops::silu_mul_inplace;
    use half::f16;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    struct CountingMatrixSource {
        info: TensorInfo,
        bytes: Vec<u8>,
        slice_calls: AtomicUsize,
    }

    impl TensorSource for CountingMatrixSource {
        fn metadata(&self, _key: &str) -> Option<&MetaValue> {
            None
        }

        fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
            (name == self.info.name).then_some(&self.info)
        }

        fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
            if name != self.info.name {
                return None;
            }
            self.slice_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Some(&self.bytes)
        }
    }

    #[test]
    fn force_f32_linear_reads_mapped_rows_and_reuses_scratch() {
        let source = CountingMatrixSource {
            info: TensorInfo {
                name: "w".into(),
                dims: vec![2, 2],
                ggml_type: GGMLType::F16,
                offset: 0,
            },
            bytes: [1.0, 2.0, 3.0, 4.0]
                .into_iter()
                .flat_map(|value| f16::from_f32(value).to_bits().to_le_bytes())
                .collect(),
            slice_calls: AtomicUsize::new(0),
        };
        let mut scratch = Q8Scratch::new(2);
        let mut output = [0.0; 2];

        force_f32_linear_into(&source, "w", &[5.0, 6.0], &mut output, 2, 2, &mut scratch).unwrap();
        let row_ptr = scratch.force_f32_row.as_ptr();
        force_f32_linear_into(&source, "w", &[5.0, 6.0], &mut output, 2, 2, &mut scratch).unwrap();

        assert_eq!(output, [17.0, 39.0]);
        assert_eq!(
            source
                .slice_calls
                .load(std::sync::atomic::Ordering::Relaxed),
            2
        );
        assert_eq!(scratch.force_f32_row.as_ptr(), row_ptr);
        assert_eq!(scratch.force_f32_row.len(), 2);
    }

    #[cfg(not(target_arch = "aarch64"))]
    #[test]
    fn non_aarch64_force_f32_projection_is_feature_independent() {
        let weights = (0..128)
            .map(|index| (((index * 37) % 101) as f32 - 50.0) / 7.0)
            .flat_map(|value| f16::from_f32(value).to_bits().to_le_bytes())
            .collect();
        let source = CountingMatrixSource {
            info: TensorInfo {
                name: "w".into(),
                dims: vec![128, 1],
                ggml_type: GGMLType::F16,
                offset: 0,
            },
            bytes: weights,
            slice_calls: AtomicUsize::new(0),
        };
        let input = (0..128)
            .map(|index| (((index * 53 + 11) % 97) as f32 - 48.0) / 11.0)
            .collect::<Vec<_>>();
        let mut scratch = Q8Scratch::new(128);
        let mut output = [0.0];

        force_f32_linear_into(&source, "w", &input, &mut output, 128, 1, &mut scratch).unwrap();

        let expected = if crate::ops::has_avx2_fma() {
            0x41d3_f6d4
        } else {
            0x41d3_f6d2
        };
        assert_eq!(output[0].to_bits(), expected);
    }

    #[test]
    fn discrete_flow_schedule_has_eight_steps_and_a_zero_tail() {
        let sigmas = z_image_sigmas(8).unwrap();
        assert_eq!(sigmas.len(), 9);
        assert_eq!(sigmas[0].to_bits(), time_snr_shift(3.0, 1.0).to_bits());
        assert_eq!(sigmas[8].to_bits(), 0.0f32.to_bits());
    }

    #[test]
    fn discrete_flow_schedule_preserves_the_oracle_f32_operation_order() {
        let sigmas = z_image_sigmas(8).unwrap();
        assert_eq!(
            sigmas
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            [
                0x3f80_0000,
                0x3f72_8a8b,
                0x3f61_eb66,
                0x3f4c_df23,
                0x3f31_5ba2,
                0x3f0b_dbbc,
                0x3eab_764c,
                0x3b44_397b,
                0x0000_0000,
            ],
        );
    }

    #[test]
    fn discrete_flow_schedule_rejects_zero_steps() {
        assert_eq!(
            z_image_sigmas(0).unwrap_err(),
            "Z-Image steps must be positive"
        );
    }

    #[test]
    fn z_image_rope_axes_sum_to_the_128_wide_head() {
        assert_eq!(z_image_rope(32, 64, 64).unwrap().len(), (32 + 1024) * 128);
    }

    #[test]
    fn z_image_rope_pads_text_and_image_positions_independently() {
        let rope = z_image_rope(1, 2, 2).unwrap();
        assert_eq!(rope.len(), 64 * 128);
        assert!((rope[0] - 1.0f32.cos()).abs() < 1e-6);
        assert!((rope[1] - 1.0f32.sin()).abs() < 1e-6);

        let image = 32 * 128;
        assert!((rope[image] - 33.0f32.cos()).abs() < 1e-6);
        assert!((rope[image + 1] - 33.0f32.sin()).abs() < 1e-6);

        let image_padding = 33 * 128;
        assert_eq!(&rope[image_padding..image_padding + 2], &[1.0, 0.0]);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn default_z_image_rope_uses_the_oracle_paired_sincos_rounding() {
        let rope = z_image_rope(27, 2, 2).unwrap();
        let frequency_nine = 26 * ROPE_HEAD_WIDTH + 9 * 2;

        assert_eq!(rope[frequency_nine].to_bits(), 0x3ebc_bf5e);
        assert_eq!(rope[frequency_nine + 1].to_bits(), 0x3f6d_f840);
    }

    #[test]
    fn z_image_rope_rejects_invalid_shapes() {
        assert!(z_image_rope(0, 64, 64).is_err());
        assert!(z_image_rope(1, 0, 64).is_err());
        assert!(z_image_rope(1, usize::MAX, 64).is_err());
    }

    #[test]
    fn patch_layout_keeps_channels_inside_each_spatial_position() {
        let latent = [0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0];
        assert_eq!(
            patchify_latent(&latent, 2, 2, 2).unwrap(),
            [0.0, 10.0, 1.0, 11.0, 2.0, 12.0, 3.0, 13.0]
        );
    }

    #[test]
    fn latent_patch_round_trip_preserves_spatial_and_channel_order() {
        let latent = (0..16 * 64 * 64)
            .map(|value| value as f32)
            .collect::<Vec<_>>();
        let patches = patchify_latent(&latent, 16, 64, 64).unwrap();
        assert_eq!(patches.len(), 1024 * 64);
        assert_eq!(unpatchify_latent(&patches, 16, 64, 64).unwrap(), latent);
    }

    #[test]
    fn patching_rejects_bad_lengths_and_overflowing_shapes() {
        assert!(patchify_latent(&[], 16, 64, 64).is_err());
        assert!(patchify_latent(&[], usize::MAX, 2, 2).is_err());
        assert!(unpatchify_latent(&[], 16, 64, 64).is_err());
    }

    #[test]
    fn reused_patch_buffer_zeros_out_of_bounds_spatial_slots() {
        let mut patches = Vec::new();
        patchify_latent_into(&[1.0, 2.0, 3.0, 4.0], 1, 2, 2, &mut patches).unwrap();
        patchify_latent_into(&[9.0], 1, 1, 1, &mut patches).unwrap();
        assert_eq!(patches, [9.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn padding_uses_the_learned_token_not_zero_context() {
        let mut values = vec![1.0; 31 * 3840];
        pad_rows_to_32(&mut values, 31, &[2.0; 3840]).unwrap();
        assert_eq!(&values[31 * 3840..32 * 3840], &[2.0; 3840]);
    }

    #[test]
    fn euler_flow_update_consumes_the_next_sigma_once() {
        let mut latent = [2.0, -3.0];
        euler_flow_step(&mut latent, &[0.5, -0.25], 0.9, 0.4).unwrap();
        assert_eq!(latent, [1.75, -2.875]);
    }

    #[test]
    fn euler_flow_update_matches_oracle_f32_operation_order() {
        let mut latent = [
            0xbf47_e58f,
            0xbe2f_424b,
            0xbc4d_e09e,
            0x3e90_c463,
            0x3eba_ff16,
            0xbdfb_af09,
            0xbe20_a342,
            0x3e0c_b0c7,
            0x3c9e_f68c,
            0x3c6d_6b43,
            0x3ee4_8f89,
            0x3de2_1439,
        ]
        .map(f32::from_bits);
        let velocity = [
            0xbea2_870c,
            0x3e53_6422,
            0x3ec5_f690,
            0x3f3d_548a,
            0x3dbc_6fa1,
            0x3db6_9ed8,
            0xbf33_b988,
            0x3dd8_4fd2,
            0x3d76_0810,
            0x3efb_5a6f,
            0xbe4e_3b12,
            0x3ddf_8298,
        ]
        .map(f32::from_bits);
        let expected = [
            0xbf3f_29b2,
            0xbe45_fa72,
            0xbd5d_adba,
            0x3e50_2416,
            0x3eb5_eef1,
            0xbe07_a7cc,
            0xbda6_bf64,
            0x3e01_1103,
            0x3c54_282a,
            0xbd1c_c26d,
            0x3eef_a49f,
            0x3dca_0ea3,
        ];

        euler_flow_step(
            &mut latent,
            &velocity,
            f32::from_bits(0x3f4c_df23),
            f32::from_bits(0x3f31_5ba2),
        )
        .unwrap();

        assert_eq!(latent.map(f32::to_bits), expected);
    }

    #[test]
    fn euler_flow_update_rejects_mismatched_lengths_before_mutation() {
        let mut latent = [2.0, -3.0];
        let before = latent;
        assert_eq!(
            euler_flow_step(&mut latent, &[0.5], 0.9, 0.4).unwrap_err(),
            "Invalid Z-Image Euler buffer lengths: latent 2, velocity 1"
        );
        assert_eq!(latent, before);
    }

    #[test]
    fn final_image_rows_use_the_padded_text_offset_and_skip_image_padding() {
        let tokens = [
            1.0, 2.0, // padded text row 0
            3.0, 4.0, // padded text row 1
            10.0, 11.0, // real image row 0
            20.0, 21.0, // real image row 1
            90.0, 91.0, // padded image row
        ];
        assert_eq!(
            real_image_row(&tokens, 2, 2, 3, 0, 2).unwrap(),
            &[10.0, 11.0]
        );
        assert_eq!(
            real_image_row(&tokens, 2, 2, 3, 1, 2).unwrap(),
            &[20.0, 21.0]
        );
        assert!(real_image_row(&tokens, 2, 2, 3, 2, 2).is_err());
    }

    #[test]
    fn final_sign_bias_and_unpatchify_use_channel_major_layout() {
        let mut patches = [0.0, 10.0, 1.0, 11.0, 2.0, 12.0, 3.0, 13.0];
        let bias = [100.0, 200.0, 100.0, 200.0, 100.0, 200.0, 100.0, 200.0];
        let mut velocity = [0.0; 8];
        sign_and_unpatchify_image(&mut patches, &bias, 2, 2, 2, &mut velocity).unwrap();
        assert_eq!(
            velocity,
            [-100.0, -101.0, -102.0, -103.0, -210.0, -211.0, -212.0, -213.0]
        );
    }

    #[test]
    fn final_image_helpers_reject_invalid_lengths() {
        assert!(real_image_row(&[0.0; 8], 2, 2, 3, 0, 2).is_err());
        assert!(real_image_row(&[0.0; 8], 2, 4, 3, 0, 2).is_err());

        let mut short_patches = [0.0; 7];
        let mut velocity = [0.0; 8];
        assert!(
            sign_and_unpatchify_image(&mut short_patches, &[0.0; 8], 2, 2, 2, &mut velocity)
                .is_err()
        );

        let mut patches = [0.0; 8];
        assert!(
            sign_and_unpatchify_image(&mut patches, &[0.0; 7], 2, 2, 2, &mut velocity).is_err()
        );
        assert!(
            sign_and_unpatchify_image(&mut patches, &[0.0; 8], 2, 2, 2, &mut [0.0; 7]).is_err()
        );
    }

    #[test]
    fn adaln_chunk_order_applies_attention_before_feed_forward() {
        let gate_msa = 0.5f32.atanh();
        let gate_mlp = 0.25f32.atanh();
        let values = [1.0, 2.0, gate_msa, gate_msa, 3.0, 4.0, gate_mlp, gate_mlp];
        let modulation = split_adaln_modulation(&values, 2).unwrap();
        assert_eq!(modulation.scale_msa, &[1.0, 2.0]);
        assert_eq!(modulation.gate_msa, &[gate_msa, gate_msa]);
        assert_eq!(modulation.scale_mlp, &[3.0, 4.0]);
        assert_eq!(modulation.gate_mlp, &[gate_mlp, gate_mlp]);

        let mut attention_branch = [10.0, 20.0];
        scale_modulated_branch(&mut attention_branch, Some(modulation.scale_msa)).unwrap();
        assert_eq!(attention_branch, [20.0, 60.0]);

        let mut tokens = [100.0, 200.0];
        add_modulated_residual(&mut tokens, &[8.0, 4.0], Some(modulation.gate_msa)).unwrap();
        assert_eq!(tokens, [104.0, 202.0]);

        let mut feed_forward_branch = tokens;
        scale_modulated_branch(&mut feed_forward_branch, Some(modulation.scale_mlp)).unwrap();
        assert_eq!(feed_forward_branch, [416.0, 1010.0]);

        add_modulated_residual(&mut tokens, &[4.0, 8.0], Some(modulation.gate_mlp)).unwrap();
        assert_eq!(tokens, [105.0, 204.0]);
    }

    #[test]
    fn adaln_helpers_reject_invalid_lengths() {
        assert!(split_adaln_modulation(&[0.0; 7], 2).is_err());
        assert!(scale_modulated_branch(&mut [1.0, 2.0], Some(&[1.0])).is_err());
        assert!(add_modulated_residual(&mut [1.0, 2.0], &[1.0], Some(&[0.0, 0.0])).is_err());
    }

    /// The AdaLN gate is per-channel, so the hot paths `tanh` it once per
    /// block instead of once per row. `tanh` is a pure function, so the hoisted
    /// form has to be bit-for-bit the per-row one.
    #[test]
    fn the_hoisted_gate_matches_the_per_row_form_for_every_row() {
        let rows = 3;
        let gate: Vec<f32> = (0..HIDDEN).map(|i| (i as f32) * 0.001 - 0.5).collect();
        let residual: Vec<f32> = (0..rows * HIDDEN).map(|i| (i as f32) * 0.37).collect();
        let tokens: Vec<f32> = (0..rows * HIDDEN).map(|i| (i as f32) * -0.11).collect();

        let mut per_row = tokens.clone();
        for row in 0..rows {
            let begin = row * HIDDEN;
            let end = begin + HIDDEN;
            add_modulated_residual(&mut per_row[begin..end], &residual[begin..end], Some(&gate))
                .unwrap();
        }

        let tanh = tanh_gate(&gate);
        for (value, expected) in tanh.iter().zip(&gate) {
            assert_eq!(*value, expected.tanh());
        }

        let mut hoisted = tokens.clone();
        for row in 0..rows {
            let begin = row * HIDDEN;
            let end = begin + HIDDEN;
            add_scaled_residual_into(&mut hoisted[begin..end], &residual[begin..end], Some(&tanh));
        }

        assert_eq!(per_row, hoisted);
    }

    /// `add_modulated_residual` 无 gates 路径走 `vec_add_into`（AVX2/NEON SIMD），
    /// 行为：tokens[i] += residual[i]。覆盖 8-lane SIMD 边界 + DiT 真实宽度 (HIDDEN=3840)。
    #[test]
    fn add_modulated_residual_no_gates_adds_residual() {
        for &len in &[
            0usize, 1, 3, 4, 5, 7, 8, 9, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256,
            257, 1024, 3840,
        ] {
            let mut tokens: Vec<f32> = (0..len).map(|i| (i as f32).sin() * 1.7).collect();
            let residual: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.013).cos() * 0.9).collect();
            let mut expected = tokens.clone();
            for (t, r) in expected.iter_mut().zip(&residual) {
                *t += *r;
            }
            add_modulated_residual(&mut tokens, &residual, None).unwrap();
            assert_eq!(tokens.len(), expected.len(), "length mismatch at len={len}");
            for (i, (&actual, &want)) in tokens.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    want.to_bits(),
                    "add_modulated_residual None-branch mismatch at i={i}, len={len}: \
                     actual={actual:?} (bits={:#x}), expected={want:?} (bits={:#x})",
                    actual.to_bits(),
                    want.to_bits()
                );
            }
        }
    }

    /// 无 gates 路径的长度校验：tokens.len() != residual.len() 应报错。
    #[test]
    fn add_modulated_residual_no_gates_rejects_mismatched_length() {
        assert!(add_modulated_residual(&mut [1.0, 2.0], &[1.0], None).is_err());
        assert!(add_modulated_residual(&mut [1.0], &[1.0, 2.0], None).is_err());
    }

    /// 空切片路径不 panic。
    #[test]
    fn add_modulated_residual_no_gates_empty_is_noop() {
        let mut tokens: Vec<f32> = vec![];
        let residual: Vec<f32> = vec![];
        add_modulated_residual(&mut tokens, &residual, None).unwrap();
        assert!(tokens.is_empty());
    }

    #[test]
    fn adaln_scale_preserves_the_oracle_add_then_multiply_order() {
        let mut values = [0.1f32];

        scale_modulated_branch(&mut values, Some(&[0.1])).unwrap();

        assert_eq!(values[0].to_bits(), 0x3de1_47ae);
    }

    #[test]
    fn timestep_embedding_uses_pinned_cos_then_sin_layout() {
        let mut embedding = [0.0; 4];
        timestep_embedding(1.0, &mut embedding).unwrap();
        assert!((embedding[0] - 1.0f32.cos()).abs() < 1e-6);
        assert!((embedding[1] - 0.01f32.cos()).abs() < 1e-6);
        assert!((embedding[2] - 1.0f32.sin()).abs() < 1e-6);
        assert!((embedding[3] - 0.01f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn z_image_model_timestep_runs_from_zero_to_one_thousand() {
        assert_eq!(z_image_model_timestep(1.0).to_bits(), 0.0f32.to_bits());
        assert_eq!(
            z_image_model_timestep(f32::from_bits(0x3f72_8a8b)).to_bits(),
            0x4252_4b40,
        );
        assert_eq!(z_image_model_timestep(0.0).to_bits(), 1_000.0f32.to_bits());
    }

    #[test]
    fn compact_rope_rotates_interleaved_values_once() {
        let mut values = [1.0, 2.0, 3.0, 4.0];
        rotate_interleaved_inplace(&mut values, &[0.0, 1.0, 1.0, 0.0]).unwrap();
        assert_eq!(values, [-2.0, 1.0, 3.0, 4.0]);
    }

    #[test]
    fn attention_reads_qkv_rows_and_softmaxes_each_query() {
        let qkv = [
            0.0, 0.0, 0.0, 0.0, 2.0, 4.0, // token 0: q, k, v
            0.0, 0.0, 0.0, 0.0, 6.0, 8.0, // token 1: q, k, v
        ];
        let mut scores = [0.0; 2];
        let mut output = [0.0; 4];
        let pool = ComputePool::new(1);
        attention_into(&qkv, 2, 1, 2, &mut scores, &mut output, &pool).unwrap();
        assert_eq!(output, [4.0, 6.0, 4.0, 6.0]);
    }

    #[test]
    fn attention_matches_the_ggml_neon_softmax_and_value_reduction() {
        let values = [
            0x0000_0000,
            0x403d_2208,
            0x40b4_af83,
            0x40fa_aa24,
            0x4115_2052,
            0x411f_9965,
            0x411b_d0cc,
            0x410a_1d0e,
            0x40d8_25f1,
            0x4088_c2f5,
            0x3fb4_a234,
            0xbfc9_ea2c,
            0xc08d_9b49,
            0xc0dc_15d0,
            0xc10b_73c0,
            0xc11c_67a2,
            0xc11f_62e7,
            0xc114_215d,
            0xc0f7_48dd,
            0xc0b0_3824,
            0xc032_d36f,
            0x3e2c_2d21,
            0x4047_6300,
            0x40b9_19ca,
            0x40fd_f949,
            0x4116_147c,
            0x411f_c456,
            0x411b_2eaf,
            0x4108_bc5c,
            0x40d4_2664,
            0x4083_e0bf,
            0x3f9f_4d2a,
        ]
        .map(f32::from_bits);
        let mut qkv = Vec::with_capacity(32 * 3);
        for (token, value) in values.into_iter().enumerate() {
            qkv.extend_from_slice(&[
                (token as f32 - 16.0) * 0.125,
                ((token % 7) as f32 - 3.0) * 0.2,
                value,
            ]);
        }
        let mut scores = [0.0f32; 32];
        let mut output = [0.0f32; 32];

        let pool = ComputePool::new(1);
        attention_into(&qkv, 32, 1, 1, &mut scores, &mut output, &pool).unwrap();

        // The reduction follows ggml's NEON structure, which is what the pin
        // was taken from; the host's dispatch is not that structure on every
        // architecture, and x86 lands one ulp away. Keep the exact comparison
        // where the pin came from and allow that ulp elsewhere -- a wrong
        // softmax or a wrong value order is off by far more.
        let expected = 0x3ffa_6cf2;
        let actual = output[5].to_bits();
        let allowed = if cfg!(target_arch = "aarch64") { 0 } else { 1 };
        let ulp = (actual as i64 - expected as i64).abs();
        assert!(
            ulp <= allowed,
            "output[5] = {actual:#010x}, pinned {expected:#010x} ({ulp} ulp, \
             {allowed} allowed on this platform)"
        );
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn silu_mul_inplace_matches_ggml_neon_activation_dit() {
        let gate = [
            0xbf68_5c00,
            0xbf56_7800,
            0xbf01_5000,
            0xbe0b_4000,
            0xbed0_7c00,
            0xbf22_3c00,
            0xbf90_7400,
            0xbf23_dc00,
        ]
        .map(f32::from_bits);
        let mut up = [
            0xbe9b_5c00,
            0x3f44_0000,
            0xbef3_f400,
            0xbf05_3600,
            0x3f70_ec00,
            0x3e79_d800,
            0x3d84_d000,
            0xbece_bc00,
        ]
        .map(f32::from_bits);

        silu_mul_inplace(&gate, &mut up);

        assert_eq!(
            up.map(f32::to_bits),
            [
                0x3da2_273a,
                0xbe46_5c2c,
                0x3db9_7ff0,
                0x3d07_14a2,
                0xbe1c_cd08,
                0xbd5b_8df1,
                0xbc92_8b91,
                0x3db6_bb17,
            ],
        );
    }

    #[test]
    fn final_layer_norm_uses_population_variance_without_affine() {
        let mut output = [0.0; 2];
        layer_norm_no_affine(&[1.0, 3.0], &mut output, 0.0).unwrap();
        assert_eq!(output, [-1.0, 1.0]);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn final_layer_norm_matches_pinned_ggml_neon_grouped_variance() {
        let input = [
            0xc01a_4848,
            0x404c_1d2f,
            0xbf89_0156,
            0xc1c7_e8b9,
            0x3f34_c413,
            0xbf02_850b,
            0xc15b_691e,
            0xbf98_2314,
        ]
        .map(f32::from_bits);
        let mut output = [0.0; 8];

        layer_norm_no_affine(&input, &mut output, 1e-6).unwrap();

        assert_eq!(
            output.map(f32::to_bits),
            [
                0x3e95_1080,
                0x3f6b_d537,
                0x3ee2_46e3,
                0xc00f_f369,
                0x3f24_4ed0,
                0x3f01_488c,
                0xbf7b_065c,
                0x3edb_7776,
            ],
        );
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn final_layer_norm_rounds_sum_before_mean_division() {
        let input = [
            0x3e9a_0c08,
            0x40f6_5c66,
            0x40ac_07c6,
            0xc0e6_1fe7,
            0x3f82_fce7,
            0x4195_4a54,
            0x418c_624c,
            0x414b_5970,
            0xc1c9_8097,
            0x41a8_12a0,
            0x418c_4c3d,
            0xc0fe_7d2c,
        ]
        .map(f32::from_bits);
        let mut output = [0.0; 12];

        layer_norm_no_affine(&input, &mut output, 1e-6).unwrap();

        assert_eq!(
            output.map(f32::to_bits),
            [
                0xbebb_44a9,
                0x3e47_81c9,
                0x3c9a_20e1,
                0xbf6e_f9b8,
                0xbe9f_3cf1,
                0x3f83_44b8,
                0x3f70_f0b1,
                0x3f13_1365,
                0xc013_056d,
                0x3f9a_0a6f,
                0x3f70_bb34,
                0xbf7d_bed7,
            ],
        );
    }

    #[test]
    fn dit_boundaries_reject_non_finite_values() {
        assert!(require_finite(&[0.0, -1.0], "context").is_ok());
        for (value, counts) in [
            (f32::NAN, "nan=1, inf=0 (+inf=0, -inf=0)"),
            (f32::from_bits(0xffc0_0000), "nan=1, inf=0 (+inf=0, -inf=0)"),
            (f32::INFINITY, "nan=0, inf=1 (+inf=1, -inf=0)"),
            (f32::NEG_INFINITY, "nan=0, inf=1 (+inf=0, -inf=1)"),
        ] {
            assert_eq!(
                require_finite(&[0.0, value], "context").unwrap_err(),
                format!("Non-finite Z-Image context: len=2, {counts}, finite_range=[0.000,0.000], first_bad_idx=1")
            );
        }
    }

    #[test]
    #[ignore = "requires Z_IMAGE_DIT"]
    fn dit_loader_accepts_supplied_tensor_signature() {
        let source = Arc::new(
            crate::core::loader::GGUFLoader::from_file(
                std::env::var("Z_IMAGE_DIT").expect("missing Z_IMAGE_DIT"),
            )
            .unwrap(),
        );
        ZImageDit::load(source, Arc::new(ComputePool::new(1))).unwrap();
    }

    /// How much is the Q8_0 grouped matmul's tiling worth?
    ///
    /// `q8_matmul_grouped_dp4a` gives one workgroup per (token, output column) pair,
    /// so every weight byte is loaded, multiplied and discarded for exactly one
    /// token. Inside the render on the aarch64 box that measured 108 GOP/s at this shape,
    /// against PyTorch's ~5900 GOP/s. `q8_matmul_tiled_dp4a` keeps a weight load
    /// alive across eight tokens, which is the only reason a GEMM beats a GEMV.
    ///
    /// Two numbers per kernel, because the gap between them is the trap. `hot`
    /// re-reads one weight matrix, which stays resident in L2 and reports over
    /// 100,000 GOP/s. `stream` cycles eight distinct matrices the way the render
    /// cycles 150, and is the honest one.
    ///
    /// Ignored because it takes tens of seconds; run it with `--ignored`.
    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "multi-second GPU benchmark, not a correctness gate"]
    fn zimage_tiled_matmul_beats_the_one_token_per_weight_kernel() {
        use crate::ops::float::enable_gpu;

        enable_gpu();
        let Some(context) = crate::ops::get_vulkan_context() else {
            eprintln!("skipped: no Vulkan context");
            return;
        };
        let rows = 1056usize;
        let projection = crate::models::diffusion::z_image::dit_gpu::Projection::W2;
        let n_in = projection.n_in();
        let n_out = projection.n_out();
        let (input, _) = tiled_bench_synthetic(rows, n_in, n_out);

        // Eight distinct 42 MB matrices: 335 MB, well past any plausible L2.
        const LAYERS: usize = 8;
        let mut session =
            crate::models::diffusion::z_image::dit_gpu::DitGpuSession::new(context, rows)
                .expect("session");
        if !session.ops().supports_tiled_q8() {
            eprintln!("skipped: tiled Q8_0 is unavailable on this device or disabled by DP4A=0");
            return;
        }
        for layer in 0..LAYERS {
            let (_, weight) = tiled_bench_synthetic(rows + layer, n_in, n_out);
            session
                .bind_weight(layer, projection, &weight)
                .expect("bind weight");
        }
        let layout = *session.layout();
        session.ops().write_f32(layout.gate, &input).expect("write");
        let layers: Vec<usize> = (0..LAYERS).collect();

        // Correctness first: tiled has to agree with the kernel in production.
        let (_, grouped_out) = session
            .bench_projection(0, projection, layout.gate, layout.out, false, 1)
            .expect("grouped");
        let (_, tiled_out) = session
            .bench_projection(0, projection, layout.gate, layout.out, true, 1)
            .expect("tiled");
        let max_abs = tiled_out
            .iter()
            .zip(grouped_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let scale = grouped_out
            .iter()
            .map(|value| value.abs())
            .fold(0.0f32, f32::max);
        eprintln!("rows={rows} n_in={n_in} n_out={n_out}  max|Δ| {max_abs:e} (scale {scale:e})");

        let work = 2.0 * (rows * n_in * n_out) as f64;
        let mut streaming = [0.0f64; 2];
        for (index, (label, tiled)) in [
            ("grouped (one token per weight)", false),
            ("tiled (eight tokens per weight)", true),
        ]
        .into_iter()
        .enumerate()
        {
            let hot = session
                .bench_projection(0, projection, layout.gate, layout.out, tiled, 5)
                .expect("hot")
                .0;
            let stream = session
                .bench_projection_streaming(&layers, projection, layout.gate, layout.out, tiled, 3)
                .expect("stream")
                * 1e3;
            streaming[index] = stream;
            eprintln!("{label}");
            eprintln!(
                "  L2-hot, one matrix     {hot:8.2} ms  {:9.0} GOP/s",
                work / (hot / 1e3) / 1e9
            );
            eprintln!(
                "  streaming, 8 matrices  {stream:8.2} ms  {:9.0} GOP/s",
                work / (stream / 1e3) / 1e9
            );
        }
        eprintln!("\n  streaming speedup: {:.2}x", streaming[0] / streaming[1]);

        assert!(
            max_abs <= scale * 1e-3,
            "tiled matmul diverges from the grouped one by {max_abs} (scale {scale})"
        );
        assert!(
            streaming[1] < streaming[0],
            "tiled matmul is not faster when streaming: {:.2} ms vs {:.2} ms",
            streaming[1],
            streaming[0]
        );
    }

    /// Deterministic f32 activations and Q8_0 weights. The `salt` shifts the
    /// generator so different layers get different matrices, which is what makes
    /// the streaming measurement read memory rather than L2.
    fn tiled_bench_synthetic(rows: usize, n_in: usize, n_out: usize) -> (Vec<f32>, Vec<u8>) {
        let mut state =
            0x2545_f491_4f6c_dd1d_u64 ^ (rows as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let input: Vec<f32> = (0..rows * n_in)
            .map(|_| (next() % 255) as f32 / 127.0 - 1.0)
            .collect();
        // Q8_0 is 34 bytes per 32 elements: an f16 scale then 32 int8.
        let mut weight = vec![0u8; n_out * n_in / 32 * 34];
        for chunk in weight.chunks_exact_mut(34) {
            chunk[0] = 0x2c;
            chunk[1] = 0x00;
            for slot in chunk[2..].iter_mut() {
                *slot = (next() % 255) as u8;
            }
        }
        (input, weight)
    }

    /// Splitting attention across threads must not move a bit.
    ///
    /// A (query, head) pair reads only `qkv` and writes one contiguous run of
    /// `output`, so the parallel path is the serial path with the loop order
    /// changed -- but the score row had to become per-thread to make that true,
    /// and that is exactly the kind of change that can silently corrupt a row if
    /// two threads are ever handed the same scratch. This compares the two
    /// directly at the real shape, single-threaded versus the whole pool.
    #[test]
    fn parallel_attention_matches_the_serial_loop_bitwise() {
        let tokens = 256usize;
        let heads = 4usize;
        let head_width = 16usize;
        let hidden = heads * head_width;
        let qkv: Vec<f32> = (0..tokens * hidden * 3)
            .map(|i| ((i % 97) as f32 / 97.0) - 0.5)
            .collect();
        let mut serial = vec![0f32; tokens * hidden];
        let mut parallel = vec![0f32; tokens * hidden];
        let mut scores = vec![0f32; tokens];

        let one = ComputePool::new(1);
        let many = ComputePool::new(8);
        attention_into(
            &qkv,
            tokens,
            heads,
            head_width,
            &mut scores,
            &mut serial,
            &one,
        )
        .unwrap();
        attention_into(
            &qkv,
            tokens,
            heads,
            head_width,
            &mut scores,
            &mut parallel,
            &many,
        )
        .unwrap();

        let mut first_bad = None;
        for (index, (a, b)) in serial.iter().zip(parallel.iter()).enumerate() {
            if a.to_bits() != b.to_bits() && first_bad.is_none() {
                first_bad = Some((index, *a, *b));
            }
        }
        eprintln!(
            "parallel vs serial: {} outputs, first difference {first_bad:?}",
            serial.len()
        );
        assert!(
            first_bad.is_none(),
            "parallel attention differs from serial at {first_bad:?}"
        );
    }

    /// Removed: the scores-only comparison no longer has a valid premise.
    ///
    /// `record_diy_attention` records the whole chain, and softmax normalises the
    /// score row in place, so reading `attention_scores` after the call returns
    /// probabilities rather than raw scores. `gpu_diy_attention_chain_matches_the_
    /// cpu_reference` covers this stage with strictly more reach: the scores are its
    /// first step, so a layout or ordering fault there lands in the final delta at
    /// order 1 rather than the 7.6e-5 the chain actually reports.

    /// The whole GPU attention chain against a CPU reference at the real shape.
    ///
    /// The gate for putting DiT attention on the device. Two things make the
    /// reference more than a transcription of `attention_into`:
    ///
    /// The GPU rounds to f16 where the CPU path stays in f32 -- the probabilities
    /// coming out of softmax, and the score and value reads in the reduction. The
    /// reference rounds at the same two points, so a layout or ordering mistake
    /// shows up as a large delta instead of hiding inside f16 noise.
    ///
    /// `attention_into` also accumulates the softmax denominator in f64 while the
    /// kernel sums in f32 with a Kahan correction. The reference sums in f64 like
    /// the CPU does, which leaves a residue far below the tolerance.
    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "builds a scores region of rows x HEADS x rows"]
    fn gpu_diy_attention_chain_matches_the_cpu_reference() {
        use crate::ops::float::enable_gpu;
        use crate::ops::float::{f16_to_f32, f32_to_f16};

        fn round_f16(value: f32) -> f32 {
            f16_to_f32(f32_to_f16(value))
        }

        enable_gpu();
        let Some(context) = crate::ops::get_vulkan_context() else {
            eprintln!("skipped: no Vulkan context");
            return;
        };
        let rows = 256usize;
        let heads = HEADS;
        let head_dim = ROPE_HEAD_WIDTH;
        let mut session =
            crate::models::diffusion::z_image::dit_gpu::DitGpuSession::new_with_attention(
                context, rows, true,
            )
            .expect("session");
        let layout = *session.layout();

        let qkv: Vec<f32> = (0..rows * QKV_WIDTH)
            .map(|i| (((i * 37 + 11) % 211) as f32 / 211.0) - 0.5)
            .collect();
        session.ops().write_f32(layout.qkv, &qkv).expect("write");

        // Reference, in the GPU's rounding convention.
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut expected = vec![0f32; rows * HIDDEN];
        let mut row = vec![0f32; rows];
        for query in 0..rows {
            for head in 0..heads {
                for token in 0..rows {
                    let q = &qkv[query * QKV_WIDTH + head * head_dim
                        ..query * QKV_WIDTH + (head + 1) * head_dim];
                    let k = &qkv[token * QKV_WIDTH + HIDDEN + head * head_dim
                        ..token * QKV_WIDTH + HIDDEN + (head + 1) * head_dim];
                    let mut sum = 0f32;
                    for d in 0..head_dim {
                        // The kernel reads both operands as f16.
                        sum += round_f16(q[d]) * round_f16(k[d]);
                    }
                    row[token] = round_f16(sum * scale);
                }
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut denominator = 0f64;
                for value in row.iter_mut() {
                    *value = (*value - max).exp();
                    denominator += f64::from(*value);
                }
                let norm = round_f16(1.0 / denominator as f32);
                for value in row.iter_mut() {
                    *value = round_f16(*value * norm);
                }
                let out = &mut expected
                    [query * HIDDEN + head * head_dim..query * HIDDEN + (head + 1) * head_dim];
                for token in 0..rows {
                    let v = &qkv[token * QKV_WIDTH + 2 * HIDDEN + head * head_dim
                        ..token * QKV_WIDTH + 2 * HIDDEN + (head + 1) * head_dim];
                    for d in 0..head_dim {
                        out[d] += row[token] * round_f16(v[d]);
                    }
                }
            }
        }

        session
            .record_diy_attention(rows, layout.attention_scores, layout.attention_out)
            .expect("gpu attention");
        let mut got = vec![0.0; rows * HIDDEN];
        session
            .ops()
            .read_f32_into(layout.attention_out, &mut got)
            .expect("read");

        let mut max_abs = 0f32;
        let mut worst = 0usize;
        for (i, (a, b)) in got.iter().zip(expected.iter()).enumerate() {
            if (a - b).abs() > max_abs {
                max_abs = (a - b).abs();
                worst = i;
            }
        }
        let scale_of = expected.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        eprintln!(
            "gpu vs cpu attention: rows={rows} max|Δ|={max_abs:e} (scale {scale_of:e}) at \
         query {} dim {}: got {:.6} want {:.6}",
            worst / HIDDEN,
            worst % HIDDEN,
            got[worst],
            expected[worst]
        );
        // Only the summation order may differ now, so this is a tight bound.
        assert!(
            max_abs <= scale_of * 1e-3,
            "GPU attention diverges from the reference by {max_abs} (scale {scale_of})"
        );
    }

    /// How the GPU attention chain compares with the CPU attention it replaces.
    ///
    /// This is the number behind the end-to-end win: attention was the largest
    /// stage in a step, and the chain covers scores, softmax and the value
    /// reduction, so unlike the scores-only measurement it is the whole cost.
    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "benchmark, seconds per shape"]
    fn gpu_diy_attention_chain_beats_the_cpu_attention() {
        use crate::ops::float::enable_gpu;
        use std::time::Instant;

        enable_gpu();
        let Some(context) = crate::ops::get_vulkan_context() else {
            eprintln!("skipped: no Vulkan context");
            return;
        };
        let heads = HEADS;
        let head_dim = ROPE_HEAD_WIDTH;
        let mut session =
            crate::models::diffusion::z_image::dit_gpu::DitGpuSession::new_with_attention(
                context, 1056, true,
            )
            .expect("session");
        let layout = *session.layout();
        for rows in [256usize, 1056] {
            // Sized for the largest shape below, so the smaller one only under-fills
            // the regions rather than overflowing them.
            // The session is sized for 1056 rows, the largest shape measured here.
            let qkv: Vec<f32> = (0..rows * QKV_WIDTH)
                .map(|i| (((i * 37 + 11) % 211) as f32 / 211.0) - 0.5)
                .collect();
            session.ops().write_f32(layout.qkv, &qkv).expect("write");
            let scale = 1.0 / (head_dim as f32).sqrt();

            let cpu = Instant::now();
            let mut expected = vec![0f32; rows * HIDDEN];
            let mut row = vec![0f32; rows];
            for query in 0..rows {
                for head in 0..heads {
                    for token in 0..rows {
                        let q = &qkv[query * QKV_WIDTH + head * head_dim
                            ..query * QKV_WIDTH + (head + 1) * head_dim];
                        let k = &qkv[token * QKV_WIDTH + HIDDEN + head * head_dim
                            ..token * QKV_WIDTH + HIDDEN + (head + 1) * head_dim];
                        let mut sum = 0f32;
                        for d in 0..head_dim {
                            sum += q[d] * k[d];
                        }
                        row[token] = sum * scale;
                    }
                    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut denominator = 0f64;
                    for value in row.iter_mut() {
                        *value = (*value - max).exp();
                        denominator += f64::from(*value);
                    }
                    let norm = 1.0 / denominator as f32;
                    for value in row.iter_mut() {
                        *value *= norm;
                    }
                    let out = &mut expected
                        [query * HIDDEN + head * head_dim..query * HIDDEN + (head + 1) * head_dim];
                    for token in 0..rows {
                        let v = &qkv[token * QKV_WIDTH + 2 * HIDDEN + head * head_dim
                            ..token * QKV_WIDTH + 2 * HIDDEN + (head + 1) * head_dim];
                        for d in 0..head_dim {
                            out[d] += row[token] * v[d];
                        }
                    }
                }
            }
            let cpu = cpu.elapsed().as_secs_f64();

            let mut best = f64::INFINITY;
            for _ in 0..3 {
                let start = Instant::now();
                session
                    .record_diy_attention(rows, layout.attention_scores, layout.attention_out)
                    .expect("gpu attention");
                best = best.min(start.elapsed().as_secs_f64());
            }
            let macs = 2.0 * rows as f64 * heads as f64 * rows as f64 * head_dim as f64;
            eprintln!(
                "attention rows={rows}: cpu {:.1} ms | gpu {:.1} ms | {:.1}x | {:.0} GOP/s",
                cpu * 1e3,
                best * 1e3,
                cpu / best,
                macs / best / 1e9
            );
        }
    }

    /// Is the Q8 main stack already at the machine's streaming limit?
    ///
    /// The QKV chain in `record_attention_qkv` reports 28.2 ms under a single fence
    /// for rms_norm, AdaLN and the QKV matmul together. The matmul alone reads
    /// 3840 x 11520 Q8_0 weights, which at the rate the FFN projections stream should
    /// cost well over 28 ms on its own -- the chain total being smaller than the
    /// matmul's own floor is a contradiction, and one of the two numbers is wrong.
    ///
    /// This measures each projection the render actually runs, streaming eight
    /// distinct matrices the way the render cycles its layers, so the numbers are
    /// honest rather than L2-hot. It answers whether the FFN is at the roof (and so
    /// has nothing left) or whether the QKV projection is running short of what its
    /// shape implies -- which would point at the chain's other two stages instead.
    #[test]
    #[ignore = "multi-second GPU benchmark, not a correctness gate"]
    #[cfg(feature = "vulkan")]
    fn zimage_projection_shapes_stream_at_the_machine_limit() {
        use crate::ops::float::enable_gpu;

        enable_gpu();
        let Some(context) = crate::ops::get_vulkan_context() else {
            eprintln!("skipped: no Vulkan context");
            return;
        };
        let rows = 1056usize;
        let mut session =
            crate::models::diffusion::z_image::dit_gpu::DitGpuSession::new(context, rows)
                .expect("session");
        let layout = *session.layout();
        const LAYERS: usize = 8;
        for projection in [
            crate::models::diffusion::z_image::dit_gpu::Projection::Qkv,
            crate::models::diffusion::z_image::dit_gpu::Projection::Out,
            crate::models::diffusion::z_image::dit_gpu::Projection::W1,
            crate::models::diffusion::z_image::dit_gpu::Projection::W2,
        ] {
            let n_in = projection.n_in();
            let n_out = projection.n_out();
            for layer in 0..LAYERS {
                let (_, weight) = tiled_bench_synthetic(rows + layer, n_in, n_out);
                session
                    .bind_weight(layer, projection, &weight)
                    .expect("bind");
            }
            let layers: Vec<usize> = (0..LAYERS).collect();
            // QKV is 11520 wide, so it needs the qkv region; the rest fit in `out`.
            let output = if n_out > HIDDEN {
                layout.qkv
            } else {
                layout.out
            };
            let ms = session
                .bench_projection_streaming(&layers, projection, layout.gate, output, true, 3)
                .expect("stream")
                * 1e3;
            let gop = 2.0 * (rows * n_in * n_out) as f64 / (ms / 1e3) / 1e9;
            eprintln!("{projection:?} {n_in}x{n_out}: {ms:7.2} ms  {gop:6.0} GOP/s");
        }
    }

    /// What the QKV chain spends time on once the matmul is accounted for.
    ///
    /// `record_attention_qkv` puts rms_norm, AdaLN and the matmul under a single
    /// fence, so subtracting the matmul's separately measured time is the only way
    /// to see the other two -- and doing that across sessions is how the 1.55 s
    /// "missing time" was invented earlier. This measures each stage on its own,
    /// in one session, at the shape the render uses.
    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "GPU benchmark, not a correctness gate"]
    fn zimage_qkv_norm_and_adaln_cost_at_the_render_shape() {
        use crate::models::diffusion::z_image::dit_gpu::NormKind;
        use crate::ops::float::enable_gpu;
        use std::time::Instant;

        enable_gpu();
        let Some(context) = crate::ops::get_vulkan_context() else {
            eprintln!("skipped: no Vulkan context");
            return;
        };
        let rows = 1056usize;
        let hidden = HIDDEN;
        let mut session =
            crate::models::diffusion::z_image::dit_gpu::DitGpuSession::new(context, rows)
                .expect("session");
        let layout = *session.layout();
        let (rms_gamma, _) = tiled_bench_synthetic(rows, hidden, hidden);
        let scale: Vec<f32> = (0..hidden * 6).map(|i| 0.01 * (i % 7) as f32).collect();
        session
            .bind_norm(0, NormKind::AttentionNorm1, &rms_gamma[..hidden])
            .expect("bind norm");
        session.bind_modulation(&scale).expect("bind modulation");
        let norm = session
            .norm_bindings(0, NormKind::AttentionNorm1)
            .expect("norm");
        let mod_bind = session.modulation_bindings().expect("modulation");
        session
            .ops()
            .write_f32(layout.x, &vec![0.5f32; rows * hidden])
            .expect("write");

        let mut best_rms = f64::INFINITY;
        let mut best_adaln = f64::INFINITY;
        for _ in 0..5 {
            let mut commands = session.begin().expect("begin");
            session
                .ops()
                .record_rms_norm_rows(
                    &commands,
                    norm,
                    layout.x,
                    layout.normed,
                    hidden,
                    RMS_EPSILON,
                    rows,
                    hidden,
                    hidden,
                )
                .expect("rms");
            let start = Instant::now();
            commands.submit_and_wait().expect("submit");
            best_rms = best_rms.min(start.elapsed().as_secs_f64());

            let mut commands = session.begin().expect("begin");
            session
                .ops()
                .record_adaln_modulate_rows(
                    &commands,
                    mod_bind,
                    layout.normed,
                    hidden,
                    rows,
                    hidden,
                )
                .expect("adaln");
            let start = Instant::now();
            commands.submit_and_wait().expect("submit");
            best_adaln = best_adaln.min(start.elapsed().as_secs_f64());
        }
        eprintln!(
        "rows={rows} hidden={hidden}: rms_norm {:.3} ms | adaln_modulate {:.3} ms | sum {:.3} ms",
        best_rms * 1e3,
        best_adaln * 1e3,
        (best_rms + best_adaln) * 1e3
    );
        eprintln!(
            "  bytes moved: rms {:.1} MB, adaln {:.1} MB",
            3.0 * rows as f64 * hidden as f64 * 4.0 / 1e6,
            2.0 * rows as f64 * hidden as f64 * 4.0 / 1e6
        );
    }
}
