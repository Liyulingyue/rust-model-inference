//! Vidu-S3 Avatar-Mini dense DiT and its streaming KV cache.

use std::sync::{Arc, Mutex};

use crate::compute::linear::{LinearBinding, LinearExecutor, LinearMode};
use crate::compute::{ComputeError, ComputePolicy};
use crate::core::tensor::{GGMLType, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::ops::convrot;
use crate::ops::kernel::{QuantizedTensor, Weight};
use crate::ops::nn::{attention_online, load_float_values, AttentionSpec};
use crate::ops::{rms_norm_inplace, rms_unit_inplace, silu_mul_inplace, vec_add_into};

use super::rope::{add_identity_all, add_identity_per_token, apply_rotary, Rotary};

pub(crate) const HIDDEN: usize = 4096;
pub(crate) const HEADS: usize = 32;
pub(crate) const HEAD_DIM: usize = 128;
pub(crate) const LAYERS: usize = 24;
pub(crate) const FFN: usize = 10880;
pub(crate) const VIDEO_CHANNELS: usize = 48;
pub(crate) const TEXT_DIM: usize = 3584;
pub(crate) const AUDIO_CHANNELS: usize = 64 + 768;
pub(crate) const REFERENCE_EMBEDDINGS: usize = 8;
pub(crate) const SINK_CHUNKS: usize = 2;
pub(crate) const WINDOW_CHUNKS: usize = 5;
pub(crate) const BODY_FRAMES: usize = 3;
pub(crate) const ROPE_INTERPOLATE_FACTOR: f32 = 8.333333333333334;
pub(crate) const RMS_EPS: f32 = 1e-6;

struct ViduLinear {
    weight: &'static Weight<'static>,
    bias: Option<Vec<f32>>,
    n_in: usize,
    n_out: usize,
    convrot: Option<usize>,
    id: usize,
}

impl ViduLinear {
    fn run(
        &self,
        executor: &mut LinearExecutor<'static, 'static>,
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, String> {
        if rows == 0
            || self.n_in == 0
            || self.n_out == 0
            || input.len() != rows.saturating_mul(self.n_in)
        {
            return Err("invalid Vidu linear input shape".into());
        }
        let mut prepared = input.to_vec();
        if let Some(group) = self.convrot {
            convrot::transform_rows(&mut prepared, rows, self.n_in, group)?;
        }
        let id = executor.id(self.id).map_err(|error| error.to_string())?;
        let mut output = vec![0.0f32; rows * self.n_out];
        let tile = executor.max_rows().min(rows);
        for start in (0..rows).step_by(tile) {
            let count = tile.min(rows - start);
            executor
                .run(
                    id,
                    &prepared[start * self.n_in..(start + count) * self.n_in],
                    count,
                    &mut output[start * self.n_out..(start + count) * self.n_out],
                )
                .map_err(|error: ComputeError| error.to_string())?;
        }
        if let Some(bias) = &self.bias {
            for row in output.chunks_exact_mut(self.n_out) {
                vec_add_into(bias, row);
            }
        }
        Ok(output)
    }
}

struct WeightLoader<'a> {
    source: &'a dyn TensorSource,
    bindings: Vec<&'static Weight<'static>>,
}

impl<'a> WeightLoader<'a> {
    fn new(source: &'a dyn TensorSource) -> Self {
        Self {
            source,
            bindings: Vec::new(),
        }
    }

    fn linear(
        &mut self,
        name: &str,
        bias: Option<&str>,
        n_in: usize,
        n_out: usize,
    ) -> Result<ViduLinear, String> {
        let info = self
            .source
            .tensor_info(name)
            .ok_or_else(|| format!("Missing Vidu tensor: {name}"))?;
        if info.dims != [n_in as u64, n_out as u64] {
            return Err(format!(
                "Invalid Vidu tensor {name}: shape {:?}; expected {:?}",
                info.dims,
                [n_in as u64, n_out as u64]
            ));
        }
        if !matches!(info.ggml_type, GGMLType::Q8_0 | GGMLType::F32) {
            return Err(format!(
                "Unsupported Vidu linear storage {:?} for {name}",
                info.ggml_type
            ));
        }
        let bytes = self
            .source
            .tensor_slice(name)
            .ok_or_else(|| format!("Missing Vidu tensor data: {name}"))?;
        // SAFETY: the caller keeps the source alive for the model lifetime.
        let bytes: &'static [u8] = unsafe { std::mem::transmute(bytes) };
        let weight = Weight::from_quantized(QuantizedTensor::from_bytes(
            bytes,
            info.ggml_type,
            n_in,
            n_out,
        ));
        let id = self.bindings.len();
        self.bindings.push(Box::leak(Box::new(weight)));
        let bias = bias
            .map(|name| load_float_values(self.source, name, &[n_out as u64]))
            .transpose()?;
        let convrot = if info.ggml_type == GGMLType::Q8_0 {
            Some(
                convrot::choose_group(n_in, 256)
                    .ok_or_else(|| format!("{name} has no convrot group"))?,
            )
        } else {
            None
        };
        Ok(ViduLinear {
            weight: self.bindings[id],
            bias,
            n_in,
            n_out,
            convrot,
            id,
        })
    }
}

struct ViduBlockWeights {
    x_qkv: ViduLinear,
    a_qkv: ViduLinear,
    c_qkv: ViduLinear,
    x_proj: ViduLinear,
    a_proj: ViduLinear,
    c_proj: Option<ViduLinear>,
    x_fc1: ViduLinear,
    x_fc2: ViduLinear,
    a_fc1: ViduLinear,
    a_fc2: ViduLinear,
    c_fc1: Option<ViduLinear>,
    c_fc2: Option<ViduLinear>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    a_q_norm: Vec<f32>,
    a_k_norm: Vec<f32>,
    c_q_norm: Vec<f32>,
    c_k_norm: Vec<f32>,
    r_embed: Vec<f32>,
}

struct ViduWeights {
    patch_embed: ViduLinear,
    patch_norm: Vec<f32>,
    a_embed: ViduLinear,
    a_norm: Vec<f32>,
    c_embed: ViduLinear,
    blocks: Vec<ViduBlockWeights>,
    final_linear: ViduLinear,
    x_modulation: Vec<f32>,
    a_modulation: Vec<f32>,
    c_modulation: Vec<f32>,
    final_scale: Vec<f32>,
}

impl ViduWeights {
    fn load(source: &dyn TensorSource) -> Result<(Self, Vec<&'static Weight<'static>>), String> {
        let mut loader = WeightLoader::new(source);
        let patch_embed = loader.linear(
            "patch_embed.0.weight",
            Some("patch_embed.0.bias"),
            VIDEO_CHANNELS,
            HIDDEN,
        )?;
        let patch_norm = load_float_values(source, "patch_embed.1.weight", &[HIDDEN as u64])?;
        let a_embed = loader.linear(
            "a_embed.0.weight",
            Some("a_embed.0.bias"),
            AUDIO_CHANNELS,
            HIDDEN,
        )?;
        let a_norm = load_float_values(source, "a_embed.1.weight", &[HIDDEN as u64])?;
        let c_embed = loader.linear(
            "c_embed.y_proj.weight",
            Some("c_embed.y_proj.bias"),
            TEXT_DIM,
            HIDDEN,
        )?;
        let mut blocks = Vec::with_capacity(LAYERS);
        for layer in 0..LAYERS {
            let prefix = format!("vidu_blocks.{layer}");
            let attention = format!("{prefix}.self_attention");
            let x_mlp = format!("{prefix}.x_mlp");
            let a_mlp = format!("{prefix}.a_mlp");
            let c_mlp = format!("{prefix}.c_mlp");
            let last = layer + 1 == LAYERS;
            let c_proj = if last {
                None
            } else {
                Some(loader.linear(&format!("{attention}.c_proj.weight"), None, HIDDEN, HIDDEN)?)
            };
            let c_fc1 = if last {
                None
            } else {
                Some(loader.linear(&format!("{c_mlp}.linear_fc1.weight"), None, HIDDEN, 2 * FFN)?)
            };
            let c_fc2 = if last {
                None
            } else {
                Some(loader.linear(&format!("{c_mlp}.linear_fc2.weight"), None, FFN, HIDDEN)?)
            };
            blocks.push(ViduBlockWeights {
                x_qkv: loader.linear(
                    &format!("{attention}.x_qkv.weight"),
                    None,
                    HIDDEN,
                    3 * HIDDEN,
                )?,
                a_qkv: loader.linear(
                    &format!("{attention}.a_qkv.weight"),
                    None,
                    HIDDEN,
                    3 * HIDDEN,
                )?,
                c_qkv: loader.linear(
                    &format!("{attention}.c_qkv.weight"),
                    None,
                    HIDDEN,
                    3 * HIDDEN,
                )?,
                x_proj: loader.linear(
                    &format!("{attention}.x_proj.weight"),
                    None,
                    HIDDEN,
                    HIDDEN,
                )?,
                a_proj: loader.linear(
                    &format!("{attention}.a_proj.weight"),
                    None,
                    HIDDEN,
                    HIDDEN,
                )?,
                c_proj,
                x_fc1: loader.linear(
                    &format!("{x_mlp}.linear_fc1.weight"),
                    None,
                    HIDDEN,
                    2 * FFN,
                )?,
                x_fc2: loader.linear(&format!("{x_mlp}.linear_fc2.weight"), None, FFN, HIDDEN)?,
                a_fc1: loader.linear(
                    &format!("{a_mlp}.linear_fc1.weight"),
                    None,
                    HIDDEN,
                    2 * FFN,
                )?,
                a_fc2: loader.linear(&format!("{a_mlp}.linear_fc2.weight"), None, FFN, HIDDEN)?,
                c_fc1,
                c_fc2,
                q_norm: load_float_values(
                    source,
                    &format!("{attention}.q_layernorm.weight"),
                    &[HEAD_DIM as u64],
                )?,
                k_norm: load_float_values(
                    source,
                    &format!("{attention}.k_layernorm.weight"),
                    &[HEAD_DIM as u64],
                )?,
                a_q_norm: load_float_values(
                    source,
                    &format!("{attention}.a_q_layernorm.weight"),
                    &[HEAD_DIM as u64],
                )?,
                a_k_norm: load_float_values(
                    source,
                    &format!("{attention}.a_k_layernorm.weight"),
                    &[HEAD_DIM as u64],
                )?,
                c_q_norm: load_float_values(
                    source,
                    &format!("{attention}.c_q_layernorm.weight"),
                    &[HEAD_DIM as u64],
                )?,
                c_k_norm: load_float_values(
                    source,
                    &format!("{attention}.c_k_layernorm.weight"),
                    &[HEAD_DIM as u64],
                )?,
                r_embed: load_float_values(
                    source,
                    &format!("{attention}.r_embed.weight"),
                    &[HEAD_DIM as u64, REFERENCE_EMBEDDINGS as u64],
                )?,
            });
        }
        let final_linear = loader.linear(
            "final_layer.linear.weight",
            Some("final_layer.linear.bias"),
            HIDDEN,
            VIDEO_CHANNELS,
        )?;
        let x_modulation = load_float_values(
            source,
            "x_modulation_table",
            &[HIDDEN as u64, 4, 4, LAYERS as u64],
        )?;
        let a_modulation = load_float_values(
            source,
            "a_modulation_table",
            &[HIDDEN as u64, 4, LAYERS as u64],
        )?;
        let c_modulation = load_float_values(
            source,
            "c_modulation_table",
            &[HIDDEN as u64, 4, LAYERS as u64],
        )?;
        let final_scale = load_float_values(source, "final_scale_table", &[HIDDEN as u64, 4])?;
        if let Some(info) = source.tensor_info("c_embed.y_embedding") {
            if info.dims != [TEXT_DIM as u64, 4096] {
                return Err("Invalid c_embed.y_embedding shape".into());
            }
        }
        Ok((
            Self {
                patch_embed,
                patch_norm,
                a_embed,
                a_norm,
                c_embed,
                blocks,
                final_linear,
                x_modulation,
                a_modulation,
                c_modulation,
                final_scale,
            },
            loader.bindings,
        ))
    }
}

#[derive(Clone)]
struct Kv {
    key: Vec<f32>,
    value: Vec<f32>,
}

impl Kv {
    fn new(key: Vec<f32>, value: Vec<f32>) -> Self {
        Self { key, value }
    }

    fn tokens(&self) -> usize {
        self.key.len() / (HEADS * HEAD_DIM)
    }
}

struct LayerKv {
    video_key: Vec<f32>,
    video_value: Vec<f32>,
    audio_key: Vec<f32>,
    audio_value: Vec<f32>,
}

pub(crate) struct HistoryEntry {
    layers: Vec<LayerKv>,
}

struct BlockConditions {
    reference: Option<Kv>,
    audio: Kv,
    caption: Kv,
    context: Option<Kv>,
}

struct PreparedConditions {
    blocks: Vec<BlockConditions>,
    raw_audio: Vec<Kv>,
}

pub(crate) struct ReferenceLatent {
    pub values: Vec<f32>,
    pub height: usize,
    pub width: usize,
}

pub(crate) struct DitRequest<'a> {
    pub video: &'a [f32],
    pub caption: &'a [f32],
    pub audio: &'a [f32],
    pub references: &'a [ReferenceLatent],
    pub context: Option<&'a [f32]>,
    pub frames: usize,
    pub height: usize,
    pub width: usize,
    pub step: usize,
    pub write: bool,
}

pub(crate) struct ViduDitModel {
    _source: Box<dyn TensorSource>,
    weights: ViduWeights,
    executor: Mutex<LinearExecutor<'static, 'static>>,
    pool: Arc<ComputePool>,
    policy: ComputePolicy,
}

impl ViduDitModel {
    pub(crate) fn load(
        source: Box<dyn TensorSource>,
        policy: ComputePolicy,
        pool: Arc<ComputePool>,
    ) -> Result<Self, String> {
        let (weights, bindings) = ViduWeights::load(source.as_ref())?;
        let executor = LinearExecutor::new(
            policy,
            bindings
                .into_iter()
                .map(|weight| LinearBinding {
                    weight,
                    mode: LinearMode::Prepared,
                })
                .collect(),
            64,
            pool.clone(),
        )
        .map_err(|error| format!("Vidu DiT executor: {error}"))?;
        Ok(Self {
            _source: source,
            weights,
            executor: Mutex::new(executor),
            pool,
            policy,
        })
    }

    pub(crate) fn policy(&self) -> ComputePolicy {
        self.policy
    }

    pub(crate) fn pool(&self) -> &Arc<ComputePool> {
        &self.pool
    }

    pub(crate) fn forward(
        &self,
        history: &mut Vec<HistoryEntry>,
        request: &DitRequest<'_>,
    ) -> Result<Vec<f32>, String> {
        let frames = request.frames;
        let height = request.height;
        let width = request.width;
        if frames == 0
            || height == 0
            || width == 0
            || request.step > 3
            || request.video.len() != VIDEO_CHANNELS * frames * height * width
            || request.caption.len() % TEXT_DIM != 0
            || request.audio.len() % AUDIO_CHANNELS != 0
        {
            return Err("invalid Vidu DiT request shape".into());
        }
        let audio_tokens = request.audio.len() / AUDIO_CHANNELS;
        let history_frames = history
            .iter()
            .map(|entry| entry.layers[0].video_key.len() / (HEADS * HEAD_DIM))
            .try_fold(0usize, |total, tokens| {
                (tokens % (height * width) == 0)
                    .then_some(total + tokens / (height * width))
                    .ok_or("Vidu history grid does not match the current latent")
            })?;
        let history_audio = history
            .iter()
            .map(|entry| entry.layers[0].audio_key.len() / (HEADS * HEAD_DIM))
            .sum();
        let video_rope =
            Rotary::video(&[(frames, height, width)], history_frames, HEAD_DIM, false)?;
        let history_rope = Rotary::video(&[(history_frames, height, width)], 0, HEAD_DIM, false)?;
        let audio_rope = Rotary::temporal(
            history_audio,
            audio_tokens,
            HEAD_DIM / 4,
            ROPE_INTERPOLATE_FACTOR,
        )?;
        let history_audio_rope =
            Rotary::temporal(0, history_audio, HEAD_DIM / 4, ROPE_INTERPOLATE_FACTOR)?;
        let context_segment = Rotary::temporal(1, 1, HEAD_DIM, 1.0)?;

        let mut executor = self
            .executor
            .lock()
            .map_err(|_| "Vidu DiT executor lock poisoned".to_string())?;
        let tokens = frames * height * width;
        let mut video_tokens = video_to_tokens(request.video, frames, height, width);
        let mut hidden = self
            .weights
            .patch_embed
            .run(&mut executor, &video_tokens, tokens)?;
        norm_rows(&mut hidden, HIDDEN, Some(&self.weights.patch_norm))?;
        video_tokens.clear();

        let conditions = self.prepare_conditions(
            &mut executor,
            request.caption,
            request.audio,
            request.references,
            request.context,
            &video_rope,
            &audio_rope,
            &history_audio_rope,
            &context_segment,
            history,
            frames * height * width,
            height,
            width,
        )?;
        let mut saved = Vec::with_capacity(LAYERS);
        for layer in 0..LAYERS {
            let block = &self.weights.blocks[layer];
            let x_mod = x_mod_slice(&self.weights.x_modulation, layer, request.step);
            let mut normalized = hidden.clone();
            norm_rows(&mut normalized, HIDDEN, None)?;
            scale_rows(&mut normalized, HIDDEN, x_mod[0])?;
            let (attended, video_kv) = video_attention(
                block,
                &mut executor,
                &normalized,
                &conditions.blocks[layer],
                history,
                layer,
                &video_rope,
                &history_rope,
                tokens,
            )?;
            // The official block adds norm(attended) * gate to the residual.
            let mut residual = attended;
            norm_rows(&mut residual, HIDDEN, None)?;
            scale_rows(&mut residual, HIDDEN, x_mod[1])?;
            vec_add_into(&residual, &mut hidden);

            let mut mlp_input = hidden.clone();
            norm_rows(&mut mlp_input, HIDDEN, None)?;
            scale_rows(&mut mlp_input, HIDDEN, x_mod[2])?;
            let fc1 = block.x_fc1.run(&mut executor, &mlp_input, tokens)?;
            let (gate, mut up) = split_gate_up(&fc1, tokens, FFN)?;
            silu_mul_inplace(&gate, &mut up);
            let fc2 = block.x_fc2.run(&mut executor, &up, tokens)?;
            let mut mlp_residual = fc2;
            norm_rows(&mut mlp_residual, HIDDEN, None)?;
            scale_rows(&mut mlp_residual, HIDDEN, x_mod[3])?;
            vec_add_into(&mlp_residual, &mut hidden);

            if request.write {
                let raw_audio = &conditions.raw_audio[layer];
                saved.push(LayerKv {
                    video_key: video_kv.key,
                    video_value: video_kv.value,
                    audio_key: raw_audio.key.clone(),
                    audio_value: raw_audio.value.clone(),
                });
            }
        }
        if request.write {
            history.push(HistoryEntry { layers: saved });
            if history.len() > SINK_CHUNKS + WINDOW_CHUNKS {
                let tail = history.split_off(history.len() - WINDOW_CHUNKS);
                history.truncate(SINK_CHUNKS);
                history.extend(tail);
            }
        }
        let mut final_input = hidden;
        norm_rows(&mut final_input, HIDDEN, None)?;
        scale_rows(
            &mut final_input,
            HIDDEN,
            final_scale_slice(&self.weights.final_scale, request.step),
        )?;
        let output = self
            .weights
            .final_linear
            .run(&mut executor, &final_input, tokens)?;
        Ok(tokens_to_video(&output, frames, height, width))
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_conditions(
        &self,
        executor: &mut LinearExecutor<'static, 'static>,
        caption_input: &[f32],
        audio_input: &[f32],
        references: &[ReferenceLatent],
        context: Option<&[f32]>,
        video_rope: &Rotary,
        audio_rope: &Rotary,
        history_audio_rope: &Rotary,
        context_segment: &Rotary,
        history: &[HistoryEntry],
        video_tokens: usize,
        height: usize,
        width: usize,
    ) -> Result<PreparedConditions, String> {
        let caption_tokens = caption_input.len() / TEXT_DIM;
        let audio_tokens = audio_input.len() / AUDIO_CHANNELS;
        let mut caption = self
            .weights
            .c_embed
            .run(executor, caption_input, caption_tokens)?;
        let mut audio = self
            .weights
            .a_embed
            .run(executor, audio_input, audio_tokens)?;
        norm_rows(&mut audio, HIDDEN, Some(&self.weights.a_norm))?;

        let mut reference_tokens = Vec::new();
        let mut reference_grids = Vec::new();
        let mut reference_ids = Vec::new();
        if !references.is_empty() {
            for (index, reference) in references.iter().enumerate() {
                if reference.height == 0 || reference.width == 0 {
                    return Err("Vidu reference latent has an empty grid".into());
                }
                let tokens = reference.height * reference.width;
                reference_tokens.extend(latent_to_tokens(
                    &reference.values,
                    1,
                    reference.height,
                    reference.width,
                )?);
                reference_grids.push((1, reference.height, reference.width));
                reference_ids.extend(std::iter::repeat_n(index + 1, tokens));
            }
        }
        let reference_rope = if reference_grids.is_empty() {
            None
        } else {
            Some(Rotary::video(&reference_grids, 0, HEAD_DIM, true)?)
        };
        let mut reference_hidden = if reference_tokens.is_empty() {
            None
        } else {
            let tokens = reference_tokens.len() / VIDEO_CHANNELS;
            let mut hidden = self
                .weights
                .patch_embed
                .run(executor, &reference_tokens, tokens)?;
            norm_rows(&mut hidden, HIDDEN, Some(&self.weights.patch_norm))?;
            Some(hidden)
        };
        let mut context_hidden = if let Some(context) = context {
            let tokens = video_tokens;
            if context.len() != VIDEO_CHANNELS * tokens {
                return Err("Vidu context latent shape mismatch".into());
            }
            let mut hidden = self.weights.patch_embed.run(
                executor,
                &latent_to_tokens(context, 3, height, width)?,
                tokens,
            )?;
            norm_rows(&mut hidden, HIDDEN, Some(&self.weights.patch_norm))?;
            Some(hidden)
        } else {
            None
        };

        let mut blocks = Vec::with_capacity(LAYERS);
        let mut raw_audio = Vec::with_capacity(LAYERS);
        let history_audio_tokens = history
            .iter()
            .map(|entry| entry.layers[0].audio_key.len() / (HEADS * HEAD_DIM))
            .sum();
        for layer in 0..LAYERS {
            let block = &self.weights.blocks[layer];
            let c_mod = c_mod_slice(&self.weights.c_modulation, layer);
            let a_mod = a_mod_slice(&self.weights.a_modulation, layer);
            let mut caption_norm = caption.clone();
            norm_rows(&mut caption_norm, HIDDEN, None)?;
            scale_rows(&mut caption_norm, HIDDEN, c_mod[0])?;
            let mut audio_norm = audio.clone();
            norm_rows(&mut audio_norm, HIDDEN, None)?;
            scale_rows(&mut audio_norm, HIDDEN, a_mod[0])?;

            let (caption_out, audio_out, caption_kv, audio_kv, raw) = prepare_attention_conditions(
                block,
                executor,
                &caption_norm,
                &audio_norm,
                caption_tokens,
                audio_tokens,
                history,
                layer,
                history_audio_rope,
                audio_rope,
                history_audio_tokens,
            )?;
            if let Some(caption_out) = caption_out {
                let mut updated = caption.clone();
                let mut normalized = caption_out;
                norm_rows(&mut normalized, HIDDEN, None)?;
                scale_rows(&mut normalized, HIDDEN, c_mod[1])?;
                vec_add_into(&normalized, &mut updated);
                let mut mlp_input = updated.clone();
                norm_rows(&mut mlp_input, HIDDEN, None)?;
                scale_rows(&mut mlp_input, HIDDEN, c_mod[2])?;
                let fc1 = block
                    .c_fc1
                    .as_ref()
                    .ok_or("missing Vidu caption fc1")?
                    .run(executor, &mlp_input, caption_tokens)?;
                let (gate, mut up) = split_gate_up(&fc1, caption_tokens, FFN)?;
                silu_mul_inplace(&gate, &mut up);
                let fc2 = block
                    .c_fc2
                    .as_ref()
                    .ok_or("missing Vidu caption fc2")?
                    .run(executor, &up, caption_tokens)?;
                let mut mlp_residual = fc2;
                norm_rows(&mut mlp_residual, HIDDEN, None)?;
                scale_rows(&mut mlp_residual, HIDDEN, c_mod[3])?;
                vec_add_into(&mlp_residual, &mut updated);
                caption = updated;
            }
            let mut updated_audio = audio.clone();
            let mut normalized = audio_out;
            norm_rows(&mut normalized, HIDDEN, None)?;
            scale_rows(&mut normalized, HIDDEN, a_mod[1])?;
            vec_add_into(&normalized, &mut updated_audio);
            let mut mlp_input = updated_audio.clone();
            norm_rows(&mut mlp_input, HIDDEN, None)?;
            scale_rows(&mut mlp_input, HIDDEN, a_mod[2])?;
            let fc1 = block.a_fc1.run(executor, &mlp_input, audio_tokens)?;
            let (gate, mut up) = split_gate_up(&fc1, audio_tokens, FFN)?;
            silu_mul_inplace(&gate, &mut up);
            let fc2 = block.a_fc2.run(executor, &up, audio_tokens)?;
            let mut mlp_residual = fc2;
            norm_rows(&mut mlp_residual, HIDDEN, None)?;
            scale_rows(&mut mlp_residual, HIDDEN, a_mod[3])?;
            vec_add_into(&mlp_residual, &mut updated_audio);
            audio = updated_audio;

            let x_mod = x_mod_slice(&self.weights.x_modulation, layer, 0);
            let reference_kv = if let (Some(hidden), Some(rope)) =
                (reference_hidden.as_mut(), reference_rope.as_ref())
            {
                let tokens = hidden.len() / HIDDEN;
                let mut normalized = hidden.clone();
                norm_rows(&mut normalized, HIDDEN, None)?;
                scale_rows(&mut normalized, HIDDEN, x_mod[0])?;
                let (projected, kv) = prepare_reference(
                    block,
                    executor,
                    &normalized,
                    tokens,
                    rope,
                    None,
                    Some(&reference_ids),
                    false,
                )?;
                let mut updated = hidden.clone();
                let mut normalized = projected.clone();
                norm_rows(&mut normalized, HIDDEN, None)?;
                scale_rows(&mut normalized, HIDDEN, x_mod[1])?;
                vec_add_into(&normalized, &mut updated);
                let mut mlp_input = updated.clone();
                norm_rows(&mut mlp_input, HIDDEN, None)?;
                scale_rows(&mut mlp_input, HIDDEN, x_mod[2])?;
                let fc1 = block.x_fc1.run(executor, &mlp_input, tokens)?;
                let (gate, mut up) = split_gate_up(&fc1, tokens, FFN)?;
                silu_mul_inplace(&gate, &mut up);
                let fc2 = block.x_fc2.run(executor, &up, tokens)?;
                let mut mlp_residual = fc2;
                norm_rows(&mut mlp_residual, HIDDEN, None)?;
                scale_rows(&mut mlp_residual, HIDDEN, x_mod[3])?;
                vec_add_into(&mlp_residual, &mut updated);
                *hidden = updated;
                Some(kv)
            } else {
                None
            };
            let context_kv = if let Some(hidden) = context_hidden.as_mut() {
                let tokens = hidden.len() / HIDDEN;
                let mut normalized = hidden.clone();
                norm_rows(&mut normalized, HIDDEN, None)?;
                scale_rows(&mut normalized, HIDDEN, x_mod[0])?;
                let (projected, kv) = prepare_reference(
                    block,
                    executor,
                    &normalized,
                    tokens,
                    video_rope,
                    Some(context_segment),
                    None,
                    true,
                )?;
                let mut updated = hidden.clone();
                let mut normalized = projected.clone();
                norm_rows(&mut normalized, HIDDEN, None)?;
                scale_rows(&mut normalized, HIDDEN, x_mod[1])?;
                vec_add_into(&normalized, &mut updated);
                let mut mlp_input = updated.clone();
                norm_rows(&mut mlp_input, HIDDEN, None)?;
                scale_rows(&mut mlp_input, HIDDEN, x_mod[2])?;
                let fc1 = block.x_fc1.run(executor, &mlp_input, tokens)?;
                let (gate, mut up) = split_gate_up(&fc1, tokens, FFN)?;
                silu_mul_inplace(&gate, &mut up);
                let fc2 = block.x_fc2.run(executor, &up, tokens)?;
                let mut mlp_residual = fc2;
                norm_rows(&mut mlp_residual, HIDDEN, None)?;
                scale_rows(&mut mlp_residual, HIDDEN, x_mod[3])?;
                vec_add_into(&mlp_residual, &mut updated);
                *hidden = updated;
                Some(kv)
            } else {
                None
            };
            blocks.push(BlockConditions {
                reference: reference_kv,
                audio: audio_kv,
                caption: caption_kv,
                context: context_kv,
            });
            raw_audio.push(raw);
        }
        Ok(PreparedConditions { blocks, raw_audio })
    }
}

fn prepare_attention_conditions(
    block: &ViduBlockWeights,
    executor: &mut LinearExecutor<'static, 'static>,
    caption: &[f32],
    audio: &[f32],
    caption_tokens: usize,
    audio_tokens: usize,
    history: &[HistoryEntry],
    layer: usize,
    history_audio_rope: &Rotary,
    audio_rope: &Rotary,
    history_audio_tokens: usize,
) -> Result<(Option<Vec<f32>>, Vec<f32>, Kv, Kv, Kv), String> {
    let c_qkv = block.c_qkv.run(executor, caption, caption_tokens)?;
    let (mut cq, mut ck, cv) = split_qkv(&c_qkv, caption_tokens)?;
    norm_heads(&mut cq, HEADS, HEAD_DIM, Some(&block.c_q_norm))?;
    norm_heads(&mut ck, HEADS, HEAD_DIM, Some(&block.c_k_norm))?;
    let caption_out = if let Some(project) = &block.c_proj {
        let attended = attention(&cq, &ck, &cv, caption_tokens, caption_tokens)?;
        Some(project.run(executor, &attended, caption_tokens)?)
    } else {
        None
    };
    let a_qkv = block.a_qkv.run(executor, audio, audio_tokens)?;
    let (mut aq, mut ak, av) = split_qkv(&a_qkv, audio_tokens)?;
    norm_heads(&mut aq, HEADS, HEAD_DIM, Some(&block.a_q_norm))?;
    norm_heads(&mut ak, HEADS, HEAD_DIM, Some(&block.a_k_norm))?;
    let raw = Kv::new(ak.clone(), av.clone());
    apply_rotary(&mut aq, audio_tokens, HEADS, HEAD_DIM, audio_rope)?;
    apply_rotary(&mut ak, audio_tokens, HEADS, HEAD_DIM, audio_rope)?;
    let audio_kv = Kv::new(ak.clone(), av.clone());

    let mut keys = Vec::new();
    let mut values = Vec::new();
    if history_audio_tokens > 0 {
        let mut history_keys = Vec::new();
        let mut history_values = Vec::new();
        for entry in history {
            let layer = &entry.layers[layer];
            history_keys.extend_from_slice(&layer.audio_key);
            history_values.extend_from_slice(&layer.audio_value);
        }
        apply_rotary(
            &mut history_keys,
            history_audio_tokens,
            HEADS,
            HEAD_DIM,
            history_audio_rope,
        )?;
        keys.extend_from_slice(&history_keys);
        values.extend_from_slice(&history_values);
    }
    keys.extend_from_slice(&ak);
    values.extend_from_slice(&av);
    keys.extend_from_slice(&ck);
    values.extend_from_slice(&cv);
    let key_tokens = history_audio_tokens + audio_tokens + caption_tokens;
    let attended = attention(&aq, &keys, &values, audio_tokens, key_tokens)?;
    let audio_out = block.a_proj.run(executor, &attended, audio_tokens)?;
    Ok((caption_out, audio_out, Kv::new(ck, cv), audio_kv, raw))
}

#[allow(clippy::too_many_arguments)]
fn prepare_reference(
    block: &ViduBlockWeights,
    executor: &mut LinearExecutor<'static, 'static>,
    input: &[f32],
    tokens: usize,
    rope: &Rotary,
    segment: Option<&Rotary>,
    reference_ids: Option<&[usize]>,
    zero_identity: bool,
) -> Result<(Vec<f32>, Kv), String> {
    let qkv = block.x_qkv.run(executor, input, tokens)?;
    let (mut q, mut k, v) = split_qkv(&qkv, tokens)?;
    norm_heads(&mut q, HEADS, HEAD_DIM, Some(&block.q_norm))?;
    norm_heads(&mut k, HEADS, HEAD_DIM, Some(&block.k_norm))?;
    apply_rotary(&mut q, tokens, HEADS, HEAD_DIM, rope)?;
    apply_rotary(&mut k, tokens, HEADS, HEAD_DIM, rope)?;
    if let Some(segment) = segment {
        apply_rotary(&mut q, tokens, HEADS, HEAD_DIM, segment)?;
        apply_rotary(&mut k, tokens, HEADS, HEAD_DIM, segment)?;
    }
    if zero_identity {
        add_identity_all(&mut q, tokens, HEADS, HEAD_DIM, &block.r_embed[..HEAD_DIM])?;
        add_identity_all(&mut k, tokens, HEADS, HEAD_DIM, &block.r_embed[..HEAD_DIM])?;
    } else if let Some(ids) = reference_ids {
        let mut identities = Vec::with_capacity(tokens * HEAD_DIM);
        for &id in ids {
            if id >= REFERENCE_EMBEDDINGS {
                return Err("Vidu reference identity index out of range".into());
            }
            identities.extend_from_slice(&block.r_embed[id * HEAD_DIM..(id + 1) * HEAD_DIM]);
        }
        add_identity_per_token(&mut q, tokens, HEADS, HEAD_DIM, &identities)?;
        add_identity_per_token(&mut k, tokens, HEADS, HEAD_DIM, &identities)?;
    }
    let attended = attention(&q, &k, &v, tokens, tokens)?;
    let projected = block.x_proj.run(executor, &attended, tokens)?;
    Ok((projected, Kv::new(k, v)))
}

#[allow(clippy::too_many_arguments)]
fn video_attention(
    block: &ViduBlockWeights,
    executor: &mut LinearExecutor<'static, 'static>,
    input: &[f32],
    conditions: &BlockConditions,
    history: &[HistoryEntry],
    layer: usize,
    video_rope: &Rotary,
    history_rope: &Rotary,
    tokens: usize,
) -> Result<(Vec<f32>, Kv), String> {
    let qkv = block.x_qkv.run(executor, input, tokens)?;
    let (mut q, mut k, v) = split_qkv(&qkv, tokens)?;
    norm_heads(&mut q, HEADS, HEAD_DIM, Some(&block.q_norm))?;
    norm_heads(&mut k, HEADS, HEAD_DIM, Some(&block.k_norm))?;
    let current = Kv::new(k.clone(), v.clone());
    apply_rotary(&mut q, tokens, HEADS, HEAD_DIM, video_rope)?;
    apply_rotary(&mut k, tokens, HEADS, HEAD_DIM, video_rope)?;
    add_identity_all(&mut q, tokens, HEADS, HEAD_DIM, &block.r_embed[..HEAD_DIM])?;
    add_identity_all(&mut k, tokens, HEADS, HEAD_DIM, &block.r_embed[..HEAD_DIM])?;

    let mut keys = Vec::new();
    let mut values = Vec::new();
    let mut key_tokens = 0usize;
    if let Some(reference) = &conditions.reference {
        keys.extend_from_slice(&reference.key);
        values.extend_from_slice(&reference.value);
        key_tokens += reference.tokens();
    }
    if let Some(context) = &conditions.context {
        keys.extend_from_slice(&context.key);
        values.extend_from_slice(&context.value);
        key_tokens += context.tokens();
    }
    if !history.is_empty() {
        let history_tokens: usize = history
            .iter()
            .map(|entry| entry.layers[layer].video_key.len() / (HEADS * HEAD_DIM))
            .sum();
        let mut history_keys = Vec::new();
        let mut history_values = Vec::new();
        for entry in history {
            history_keys.extend_from_slice(&entry.layers[layer].video_key);
            history_values.extend_from_slice(&entry.layers[layer].video_value);
        }
        apply_rotary(
            &mut history_keys,
            history_tokens,
            HEADS,
            HEAD_DIM,
            history_rope,
        )?;
        add_identity_all(
            &mut history_keys,
            history_tokens,
            HEADS,
            HEAD_DIM,
            &block.r_embed[..HEAD_DIM],
        )?;
        keys.extend_from_slice(&history_keys);
        values.extend_from_slice(&history_values);
        key_tokens += history_tokens;
    }
    keys.extend_from_slice(&k);
    values.extend_from_slice(&v);
    key_tokens += tokens;
    keys.extend_from_slice(&conditions.audio.key);
    values.extend_from_slice(&conditions.audio.value);
    key_tokens += conditions.audio.tokens();
    keys.extend_from_slice(&conditions.caption.key);
    values.extend_from_slice(&conditions.caption.value);
    key_tokens += conditions.caption.tokens();
    let attended = attention(&q, &keys, &values, tokens, key_tokens)?;
    let projected = block.x_proj.run(executor, &attended, tokens)?;
    Ok((projected, current))
}

fn attention(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    query_tokens: usize,
    key_tokens: usize,
) -> Result<Vec<f32>, String> {
    attention_online(
        query,
        key,
        value,
        AttentionSpec {
            query_tokens,
            key_tokens,
            query_heads: HEADS,
            key_value_heads: HEADS,
            head_dim: HEAD_DIM,
            causal: false,
            scale: (HEAD_DIM as f32).sqrt().recip(),
        },
    )
}

fn split_qkv(data: &[f32], tokens: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    let stride = HEADS * 3 * HEAD_DIM;
    if data.len() != tokens.saturating_mul(stride) {
        return Err("invalid Vidu QKV shape".into());
    }
    let mut q = vec![0.0f32; tokens * HEADS * HEAD_DIM];
    let mut k = vec![0.0f32; tokens * HEADS * HEAD_DIM];
    let mut v = vec![0.0f32; tokens * HEADS * HEAD_DIM];
    for token in 0..tokens {
        for head in 0..HEADS {
            let source = (token * HEADS + head) * 3 * HEAD_DIM;
            let target = (token * HEADS + head) * HEAD_DIM;
            q[target..target + HEAD_DIM].copy_from_slice(&data[source..source + HEAD_DIM]);
            k[target..target + HEAD_DIM]
                .copy_from_slice(&data[source + HEAD_DIM..source + 2 * HEAD_DIM]);
            v[target..target + HEAD_DIM]
                .copy_from_slice(&data[source + 2 * HEAD_DIM..source + 3 * HEAD_DIM]);
        }
    }
    Ok((q, k, v))
}

fn split_gate_up(
    data: &[f32],
    tokens: usize,
    width: usize,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    if data.len() != tokens.saturating_mul(width).saturating_mul(2) {
        return Err("invalid Vidu gated MLP shape".into());
    }
    let mut gate = vec![0.0f32; tokens * width];
    let mut up = vec![0.0f32; tokens * width];
    for token in 0..tokens {
        let source = token * 2 * width;
        gate[token * width..(token + 1) * width].copy_from_slice(&data[source..source + width]);
        up[token * width..(token + 1) * width]
            .copy_from_slice(&data[source + width..source + 2 * width]);
    }
    Ok((gate, up))
}

fn norm_rows(values: &mut [f32], width: usize, weight: Option<&[f32]>) -> Result<(), String> {
    if width == 0 || !values.len().is_multiple_of(width) {
        return Err("invalid Vidu normalization shape".into());
    }
    if let Some(weight) = weight {
        if weight.len() != width {
            return Err("invalid Vidu normalization weight".into());
        }
    }
    for row in values.chunks_exact_mut(width) {
        if let Some(weight) = weight {
            rms_norm_inplace(row, weight, RMS_EPS);
        } else {
            rms_unit_inplace(row, RMS_EPS);
        }
    }
    Ok(())
}

fn norm_heads(
    values: &mut [f32],
    heads: usize,
    head_dim: usize,
    weight: Option<&[f32]>,
) -> Result<(), String> {
    if heads == 0 || head_dim == 0 || !values.len().is_multiple_of(heads * head_dim) {
        return Err("invalid Vidu head normalization shape".into());
    }
    for head in values.chunks_exact_mut(head_dim) {
        if let Some(weight) = weight {
            if weight.len() != head_dim {
                return Err("invalid Vidu head normalization weight".into());
            }
            rms_norm_inplace(head, weight, RMS_EPS);
        } else {
            rms_unit_inplace(head, RMS_EPS);
        }
    }
    Ok(())
}

fn scale_rows(values: &mut [f32], width: usize, scale: &[f32]) -> Result<(), String> {
    if width == 0 || scale.len() != width || !values.len().is_multiple_of(width) {
        return Err("invalid Vidu row scale shape".into());
    }
    for row in values.chunks_exact_mut(width) {
        for (value, scale) in row.iter_mut().zip(scale) {
            *value *= *scale;
        }
    }
    Ok(())
}

fn x_mod_slice(table: &[f32], layer: usize, step: usize) -> [&[f32]; 4] {
    let stride = 4 * HIDDEN;
    let base = (layer * 4 + step) * stride;
    std::array::from_fn(|kind| &table[base + kind * HIDDEN..base + (kind + 1) * HIDDEN])
}

fn a_mod_slice(table: &[f32], layer: usize) -> [&[f32]; 4] {
    let base = layer * 4 * HIDDEN;
    std::array::from_fn(|kind| &table[base + kind * HIDDEN..base + (kind + 1) * HIDDEN])
}

fn c_mod_slice(table: &[f32], layer: usize) -> [&[f32]; 4] {
    a_mod_slice(table, layer)
}

fn final_scale_slice(table: &[f32], step: usize) -> &[f32] {
    &table[step * HIDDEN..(step + 1) * HIDDEN]
}

fn video_to_tokens(video: &[f32], frames: usize, height: usize, width: usize) -> Vec<f32> {
    let plane = height * width;
    let mut output = vec![0.0f32; frames * plane * VIDEO_CHANNELS];
    for frame in 0..frames {
        for pixel in 0..plane {
            let token = frame * plane + pixel;
            for channel in 0..VIDEO_CHANNELS {
                output[token * VIDEO_CHANNELS + channel] =
                    video[(channel * frames + frame) * plane + pixel];
            }
        }
    }
    output
}

fn latent_to_tokens(
    latent: &[f32],
    frames: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>, String> {
    if latent.len() != VIDEO_CHANNELS * frames * height * width {
        return Err("Vidu latent token shape mismatch".into());
    }
    Ok(video_to_tokens(latent, frames, height, width))
}

fn tokens_to_video(tokens: &[f32], frames: usize, height: usize, width: usize) -> Vec<f32> {
    let plane = height * width;
    let mut output = vec![0.0f32; VIDEO_CHANNELS * frames * plane];
    for frame in 0..frames {
        for pixel in 0..plane {
            let token = frame * plane + pixel;
            for channel in 0..VIDEO_CHANNELS {
                output[(channel * frames + frame) * plane + pixel] =
                    tokens[token * VIDEO_CHANNELS + channel];
            }
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::diffusion::vidu_s3::source::QuantizedSafetensors;
    use std::io::Write;

    #[test]
    #[ignore = "requires RMI_VIDU_MODEL_DIR and the 14 GiB DiT checkpoint"]
    fn real_weight_head_forward_writes_trace() {
        let directory = std::env::var_os("RMI_VIDU_MODEL_DIR")
            .map(std::path::PathBuf::from)
            .expect("set RMI_VIDU_MODEL_DIR");
        let output_path = std::env::var_os("RMI_VIDU_TRACE_OUT")
            .map(std::path::PathBuf::from)
            .expect("set RMI_VIDU_TRACE_OUT");
        let source = QuantizedSafetensors::open(&directory.join("dit_int8.safetensors")).unwrap();
        let model = ViduDitModel::load(
            Box::new(source),
            ComputePolicy::Cpu,
            Arc::new(ComputePool::new(8)),
        )
        .unwrap();
        let video = (0..VIDEO_CHANNELS)
            .map(|index| ((index * 17 % 101) as f32 - 50.0) / 50.0)
            .collect::<Vec<_>>();
        let caption = (0..2 * TEXT_DIM)
            .map(|index| ((index * 13 % 97) as f32 - 48.0) / 48.0)
            .collect::<Vec<_>>();
        let audio = (0..8 * AUDIO_CHANNELS)
            .map(|index| ((index * 7 % 89) as f32 - 44.0) / 44.0)
            .collect::<Vec<_>>();
        let mut history = Vec::new();
        let output = model
            .forward(
                &mut history,
                &DitRequest {
                    video: &video,
                    caption: &caption,
                    audio: &audio,
                    references: &[],
                    context: None,
                    frames: 1,
                    height: 1,
                    width: 1,
                    step: 0,
                    write: true,
                },
            )
            .unwrap();
        let mut file = std::fs::File::create(output_path).unwrap();
        for value in output {
            file.write_all(&value.to_le_bytes()).unwrap();
        }
    }
}
